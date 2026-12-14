package qwen4_exp

import (
	"fmt"
	"math/rand/v2"
	"testing"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
)

// The MXFP8 SIMD-group matrix product matches the stock quantized matmul
// within bf16 rounding, whole and split, across verify row counts.
func TestMXFP8MMAMatchesQuantizedMatmul(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		if !mlx.MetalIsAvailable() {
			t.Skip("Metal unavailable")
		}
		random := rand.New(rand.NewPCG(3, 5))
		for _, c := range []struct{ outputs, inputs int }{
			{260, 8192},
			{8192, 256},
			{2048, 512},
			{512, 2048},
			{1, 2048},
			{1, 128},
		} {
			w := randomMXFP8(random, c.outputs, c.inputs)
			for _, rows := range []int{1, 3, 8, 16, 24, 32} {
				values := make([]float32, rows*c.inputs)
				for i := range values {
					values[i] = float32(random.NormFloat64())
				}
				x := mlx.FromValues(values, rows, c.inputs).AsType(mlx.DTypeBFloat16)
				want := mlx.QuantizedMatmul(x, w.w, w.scales, nil, true, 32, 8, "mxfp8", nil)
				requireBF16Close(t, fmt.Sprintf("project %dx%d rows %d", c.outputs, c.inputs, rows), mmaMXFP8(x, w), want)
				for _, split := range []int{1, 4} {
					mma := mxfp8MMA(x, w.w, w.scales, split, 2)
					if mma == nil {
						t.Fatalf("%dx%d rows %d split %d: MMA kernel declined a supported shape", c.outputs, c.inputs, rows, split)
					}
					requireBF16Close(t, fmt.Sprintf("mma %dx%d/%d rows %d", c.outputs, c.inputs, split, rows), mma, want)
				}
			}
		}
	})
}

func TestMXFP8FusedWeightLayouts(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		if !mlx.MetalIsAvailable() {
			t.Skip("Metal unavailable")
		}
		const inputs, streams, hidden = 512, 4, 8
		const outputs = streams * hidden
		x := mlx.Zeros(mlx.DTypeBFloat16, 1, inputs)
		normed := mlx.Zeros(mlx.DTypeBFloat16, 1, outputs)
		w := randomMXFP8(rand.New(rand.NewPCG(7, 19)), outputs, inputs)
		for name, bad := range map[string]mxfp8Weight{
			"code dtype":  {w.w.AsType(mlx.DTypeUint8), w.scales},
			"scale dtype": {w.w, w.scales.AsType(mlx.DTypeFloat32)},
			"scale rank":  {w.w, w.scales.Reshape(outputs, inputs/32, 1)},
		} {
			if hcUpMix(bad.linear(), x, normed, streams, hidden, streams) != nil {
				t.Errorf("up mix accepted invalid %s", name)
			}
			if mid, _ := mxfp8SharedExpert(x, bad.linear(), w.linear(), nil); mid != nil {
				t.Errorf("shared expert accepted invalid %s", name)
			}
		}
	})
}

func TestMXFP8MMAMixedScales(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		if !mlx.MetalIsAvailable() {
			t.Skip("Metal unavailable")
		}
		// The first block contributes 2^126 * 1 * 2^-126. The next has
		// zero codes, but its scale used to flush the first block to zero.
		const inputs, outputs = 512, 1024
		values := make([]float32, inputs)
		values[0] = 0x1p126
		x := mlx.FromValues(values, 1, inputs).AsType(mlx.DTypeBFloat16)
		codes := make([]uint32, outputs*inputs/4)
		scales := make([]uint8, outputs*inputs/32)
		for i := range outputs {
			codes[i*inputs/4] = 0x38
			scales[i*inputs/32] = 1
			scales[i*inputs/32+1] = 254
		}
		w := mxfp8Weight{mlx.FromValues(codes, outputs, inputs/4), mlx.FromValues(scales, outputs, inputs/32)}
		split, tiles := mxfp8MMASplit(outputs/8, inputs/32)
		mma := mxfp8MMA(x, w.w, w.scales, split, tiles)
		if split != 8 || mma == nil {
			t.Fatalf("expected split-8 MMA, got split %d, declined %t", split, mma == nil)
		}
		want := stockMXFP8(x, w)
		for name, got := range map[string]*mlx.Array{"project": mxfp8Project(w.linear(), x), "mma": mma} {
			gv, wv := bf16Floats(t, name, got, want)
			for i := range wv {
				if wv[i] != 1 || gv[i] != wv[i] {
					t.Errorf("%s[%d] = %v, stock = %v, want 1", name, i, gv[i], wv[i])
					break
				}
			}
		}
	})
}

// The MMA with the connection's silu folded into its epilogue matches the
// graph path — the projection through mxfp8Project, then the compiled silu —
// raw columns and silu'd head separately, at the packed down projection's
// real dimensions.
func TestMXFP8MMASiLUMatchesGraph(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		if !mlx.MetalIsAvailable() {
			t.Skip("Metal unavailable")
		}
		random := rand.New(rand.NewPCG(9, 13))
		// The connection's packed down projection: the mix-down head, then
		// the per-stream inject logits that stay raw.
		const outputs, inputs, siluWidth = 260, 8192, 256
		const count = 4
		w := randomMXFP8(random, outputs, inputs)
		countArr := mlx.NewScalarArray(count).AsType(mlx.DTypeBFloat16)
		for _, rows := range []int{1, 4, 8, 16, 24, 32} {
			values := make([]float32, rows*inputs)
			for i := range values {
				values[i] = float32(random.NormFloat64())
			}
			x := mlx.FromValues(values, 1, rows, inputs).AsType(mlx.DTypeBFloat16)
			want := mxfp8Project(w.linear(), x)
			wantSilu := hyperConnectionSiLU(want.Slice(mlx.Slice(), mlx.Slice(), mlx.Slice(0, siluWidth)), countArr)
			raw, silu := mxfp8ProjectSiLU(w.linear(), x, count, siluWidth)
			if raw == nil {
				t.Fatalf("rows %d: fused down+silu declined a supported shape", rows)
			}
			label := fmt.Sprintf("silu %dx%d rows %d", outputs, inputs, rows)
			requireBF16Close(t, label+" raw", raw, want)
			requireBF16Close(t, label, silu, wantSilu)
			logBF16Identical(t, label+" raw", raw, want)
			logBF16Identical(t, label, silu, wantSilu)
		}
	})
}

// The flat contracts: a [1, rows, K] activation runs the same launch as its
// reshaped 2-D form — bit for bit, the same bytes in and out — and returns
// the caller's shape, so the projection wrappers drop their reshape pairs.
func TestMXFP8MMAFlatRowsMatchReshaped(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		if !mlx.MetalIsAvailable() {
			t.Skip("Metal unavailable")
		}
		random := rand.New(rand.NewPCG(7, 11))
		for _, c := range []struct{ outputs, inputs int }{
			{260, 8192},
			{8192, 256},
			{2048, 512},
		} {
			w := randomMXFP8(random, c.outputs, c.inputs)
			for _, rows := range []int{1, 3, 8, 16, 32} {
				values := make([]float32, rows*c.inputs)
				for i := range values {
					values[i] = float32(random.NormFloat64())
				}
				x2 := mlx.FromValues(values, rows, c.inputs).AsType(mlx.DTypeBFloat16)
				x3 := mlx.FromValues(values, 1, rows, c.inputs).AsType(mlx.DTypeBFloat16)
				want := mxfp8MMA(x2, w.w, w.scales, 1, 2)
				if want == nil {
					t.Fatalf("%dx%d rows %d: MMA kernel declined a supported shape", c.outputs, c.inputs, rows)
				}
				got := mxfp8MMA(x3, w.w, w.scales, 1, 2)
				if got == nil {
					t.Fatalf("%dx%d rows %d: flat MMA declined a supported shape", c.outputs, c.inputs, rows)
				}
				if got.Dim(0) != 1 || got.Dim(1) != rows || got.Dim(2) != c.outputs {
					t.Fatalf("flat MMA shape %v, want [1 %d %d]", got.Dims(), rows, c.outputs)
				}
				requireBF16Identical(t, fmt.Sprintf("flat mma %dx%d rows %d", c.outputs, c.inputs, rows), got, want)
				if raw2, silu2 := mxfp8MMASiLU(x2, w.w, w.scales, 1, 2, 4, 16); raw2 != nil {
					raw3, silu3 := mxfp8MMASiLU(x3, w.w, w.scales, 1, 2, 4, 16)
					if raw3 == nil {
						t.Fatalf("flat SiLU MMA declined a supported shape")
					}
					requireBF16Identical(t, fmt.Sprintf("flat silu raw %dx%d rows %d", c.outputs, c.inputs, rows), raw3, raw2)
					requireBF16Identical(t, fmt.Sprintf("flat silu head %dx%d rows %d", c.outputs, c.inputs, rows), silu3, silu2)
				}
			}
		}
	})
}

// TestMXFP8MMADeclinesToStock checks the MMA's rank and row predicates: a 4-D
// activation and a 33-row forward must make the launch decline, and the
// production entry must keep the stock matmul, byte for byte.
func TestMXFP8MMADeclinesToStock(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		if !mlx.MetalIsAvailable() {
			t.Skip("Metal unavailable")
		}
		random := rand.New(rand.NewPCG(43, 5))
		const outputs, inputs = 64, 64
		w := randomMXFP8(random, outputs, inputs)
		split, tilesPerGroup := mxfp8MMASplit((outputs+7)/8, inputs/32)
		rows := func(shape ...int) *mlx.Array {
			n := 1
			for _, d := range shape {
				n *= d
			}
			values := make([]float32, n)
			for i := range values {
				values[i] = float32(random.NormFloat64())
			}
			return mlx.FromValues(values, shape...).AsType(mlx.DTypeBFloat16)
		}
		for _, c := range []struct {
			name string
			x    *mlx.Array
		}{
			{"4-D activation", rows(1, 1, 2, inputs)},
			{"33 rows", rows(33, inputs)},
		} {
			if got := mxfp8MMA(c.x, w.w, w.scales, split, tilesPerGroup); got != nil {
				t.Fatalf("%s: MMA took a shape it must decline", c.name)
			}
			if f := requireBF16Match(t, c.name, mxfp8Project(w.linear(), c.x), stockMXFP8(c.x, w)); f != 1 {
				t.Fatalf("%s: mxfp8Project did not keep the stock matmul: %.1f%% bit-identical", c.name, 100*f)
			}
		}
	})
}

// TestMXFP8ProjectSiLUDeclines checks the fused down+silu entry's shape
// predicates: wide weights and deep forwards return nils, leaving the caller
// on the projection-plus-compiled-silu graph.
func TestMXFP8ProjectSiLUDeclines(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		if !mlx.MetalIsAvailable() {
			t.Skip("Metal unavailable")
		}
		random := rand.New(rand.NewPCG(47, 7))
		rows := func(shape ...int) *mlx.Array {
			n := 1
			for _, d := range shape {
				n *= d
			}
			values := make([]float32, n)
			for i := range values {
				values[i] = float32(random.NormFloat64())
			}
			return mlx.FromValues(values, shape...).AsType(mlx.DTypeBFloat16)
		}
		for _, c := range []struct {
			name      string
			w         mxfp8Weight
			x         *mlx.Array
			siluWidth int
		}{
			{"wide weight", randomMXFP8(random, 1024, 1024), rows(1, 2, 1024), 256},
			{"33 rows", randomMXFP8(random, 64, 64), rows(1, 33, 64), 8},
		} {
			raw, silu := mxfp8ProjectSiLU(c.w.linear(), c.x, 4, c.siluWidth)
			if raw != nil || silu != nil {
				t.Fatalf("%s: fused down+silu took a shape it must decline", c.name)
			}
		}
	})
}
