package mlx

import (
	"math"
	"testing"

	"github.com/ollama/ollama/mlx/mlxthread/mlxthreadtest"
)

func TestRotateTailMatchesGraph(t *testing.T) {
	skipHeavy(t)
	withMLXThread(t, func(t *mlxthreadtest.T) {
		type testCase struct {
			dtype              DType
			b, l, h, w, rotary int
			inverse            bool
		}
		cases := []testCase{
			{DTypeBFloat16, 2, 5, 3, 48, 24, false},
			{DTypeBFloat16, 2, 5, 3, 48, 24, true},
		}
		if CUDAIsAvailable() {
			// More rows than a grid axis holds.
			cases = append(cases, testCase{DTypeFloat32, 1, 1100, 64, 16, 8, false})
		}
		for _, tc := range cases {
			Scoped(func() {
				dtype, b, l, h, w, rotary, inverse := tc.dtype, tc.b, tc.l, tc.h, tc.w, tc.rotary, tc.inverse
				data := make([]float32, b*l*h*w)
				for i := range data {
					data[i] = float32(math.Sin(float64(i)*0.31) * 2)
				}
				x := FromValues(data, b, l, h, w).AsType(dtype)
				positions := make([]int32, b*l)
				for i := range positions {
					positions[i] = int32(i*997 + 13)
				}
				frequencies := make([]float32, rotary/2)
				for i := range frequencies {
					frequencies[i] = float32(math.Pow(10000, -float64(2*i)/float64(rotary)))
				}
				p := FromValues(positions, b, l)
				got := RotateTail(x, p, frequencies, inverse)
				if (MetalIsAvailable() || CUDAIsAvailable()) && got.name != "ROTATE_TAIL" {
					t.Fatal("rotate-tail kernel was skipped")
				}
				want := rotateTailGraph(x, p, FromValues(frequencies, len(frequencies)), inverse)
				g, wv := got.AsType(DTypeFloat32), want.AsType(DTypeFloat32)
				Eval(g, wv)
				if got.DType() != dtype {
					t.Fatalf("dtype %v, want %v", got.DType(), dtype)
				}
				gs, ws := g.Floats(), wv.Floats()
				for i := range gs {
					if math.Float32bits(gs[i]) != math.Float32bits(ws[i]) {
						t.Fatalf("%+v [%d] = %g, want %g", tc, i, gs[i], ws[i])
					}
				}
			})
		}
	})
}

// The kernel matches the graph bit for bit, so the graph shows that the
// inverse undoes the rotation.
func TestRotateTailInverseRestores(t *testing.T) {
	withMLXThread(t, func(t *mlxthreadtest.T) {
		data := make([]float32, 2*3*4*16)
		for i := range data {
			data[i] = float32(math.Cos(float64(i) * 0.7))
		}
		x := FromValues(data, 2, 3, 4, 16)
		p := FromValues([]int32{5, 6, 7, 900, 901, 902}, 2, 3)
		frequencies := FromValues([]float32{1, 0.1, 0.01}, 3)
		back := rotateTailGraph(rotateTailGraph(x, p, frequencies, false), p, frequencies, true)
		Eval(back)
		for i, v := range back.Floats() {
			if math.Abs(float64(v-data[i])) > 1e-5 {
				t.Fatalf("[%d] = %g, want %g", i, v, data[i])
			}
		}
	})
}
