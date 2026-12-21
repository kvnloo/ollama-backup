package inkling2

import (
	"math"
	"testing"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
)

func TestRouteSigmoidTopK(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		mlx.Scoped(func() {
			if !mlx.MetalIsAvailable() {
				t.Skip("requires Metal")
			}
			logits := patternArray(mlx.DTypeFloat32, []int{3, 128}, 0, 0.05, 37, 101)
			bias := patternArray(mlx.DTypeFloat32, []int{128}, 0, 0.001, 11, 29)
			checkRouteSigmoidTopK(t, logits, bias, 8, 2.5)
			// Seven logit levels tie many scores.
			const experts, topK, scale = 128, 8, 2.5
			zero := mlx.Zeros(mlx.DTypeFloat32, experts)
			checkRouteSigmoidTopK(t, patternArray(mlx.DTypeFloat32, []int{5, experts}, 0, 0.5, 3, 7), zero, topK, scale)

			// NaN logits still choose distinct, valid experts.
			values := make([]float32, 2*128)
			for i := range values {
				values[i] = float32(math.NaN())
			}
			values[128+5] = 1
			indices, _ := routeSigmoidTopK(mlx.FromValues(values, 2, experts), zero, topK, scale)
			if indices == nil {
				t.Fatal("kernel did not run")
			}
			ids := indices.AsType(mlx.DTypeInt32).Ints()
			for r := range 2 {
				seen := map[int32]bool{}
				for _, id := range ids[r*8 : (r+1)*8] {
					if id < 0 || id >= 128 || seen[id] {
						t.Fatalf("row %d chose %v from NaN logits", r, ids[r*8:(r+1)*8])
					}
					seen[id] = true
				}
			}
			if ids[8] != 5 {
				t.Errorf("row 1 first choice %d, want the one finite logit 5", ids[8])
			}

			// Gates that all underflow still share the weight. Row 0 ties every
			// expert at -100; row 1 spreads the chosen logits from -100 to -107.
			low := make([]float32, 2*experts)
			for i := range experts {
				low[i] = -100
				low[experts+i] = -100 - float32(i)
			}
			_, weights := routeSigmoidTopK(mlx.FromValues(low, 2, experts), zero, topK, scale)
			if weights == nil {
				t.Fatal("kernel did not run")
			}
			got := weights.Floats()
			var total float64
			for k := range 8 {
				total += math.Exp(-float64(k))
			}
			for k := range 8 {
				if got[k] != scale/topK {
					t.Errorf("tied underflow weight %d = %v, want %v", k, got[k], scale/topK)
				}
				want := scale * math.Exp(-float64(k)) / total
				if math.Abs(float64(got[8+k])-want) > 1e-6*want {
					t.Errorf("spread underflow weight %d = %v, want %v", k, got[8+k], want)
				}
			}

			// Only one chosen gate underflows: sigmoid(-87) stays normal while
			// sigmoid(-89) does not, and the weights must still split about 88/12.
			for i := range experts {
				low[i] = -120
			}
			low[0], low[1] = -87, -89
			_, mixed := routeSigmoidTopK(mlx.FromValues(low[:experts], 1, experts), zero, topK, scale)
			if mixed == nil {
				t.Fatal("kernel did not run")
			}
			split := mixed.Floats()
			for k, want := range []float64{1 / (1 + math.Exp(-2)), 1 / (1 + math.Exp(2))} {
				if math.Abs(float64(split[k])-scale*want) > 1e-6*scale {
					t.Errorf("mixed underflow weight %d = %v, want %v", k, split[k], scale*want)
				}
			}
		})
	})
}

func checkRouteSigmoidTopK(t *mlxtest.T, logits, bias *mlx.Array, topK int, scale float64) {
	t.Helper()
	rows, experts := logits.Dim(0), logits.Dim(1)
	indices, weights := routeSigmoidTopK(logits, bias, topK, float32(scale))
	if indices == nil {
		t.Fatal("kernel did not run")
	}
	l := logits.Floats()
	b := make([]float32, experts)
	if bias != nil {
		b = bias.Floats()
	}
	ids, ws := indices.AsType(mlx.DTypeInt32).Ints(), weights.Floats()
	sigmoid := func(x float32) float64 { return 1 / (1 + math.Exp(-float64(x))) }
	for r := range rows {
		// Highest biased score first, ties to the lower index.
		taken := map[int]bool{}
		var total float64
		for k := range topK {
			best := -1
			for e := range experts {
				s := sigmoid(l[r*experts+e]) + float64(b[e])
				if !taken[e] && (best < 0 || s > sigmoid(l[r*experts+best])+float64(b[best])) {
					best = e
				}
			}
			taken[best] = true
			if int(ids[r*topK+k]) != best {
				t.Fatalf("row %d choice %d = %d, want %d", r, k, ids[r*topK+k], best)
			}
			total += sigmoid(l[r*experts+best])
		}
		for k := range topK {
			want := sigmoid(l[r*experts+int(ids[r*topK+k])]) / total * scale
			if math.Abs(float64(ws[r*topK+k])-want) > 1e-5 {
				t.Fatalf("row %d weight %d = %g, want %g", r, k, ws[r*topK+k], want)
			}
		}
	}
}
