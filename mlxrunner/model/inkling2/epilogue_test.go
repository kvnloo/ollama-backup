package inkling2

import (
	"slices"
	"testing"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
)

func TestGateUpFloatBank(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		mlx.Scoped(func() {
			weight := mlx.Arange(0, 2*32*64, 1, mlx.DTypeFloat32).Reshape(2, 32, 64)
			e := routedExperts{GateUp: expertBank{Weight: weight}, topK: 1, gateCap: 2, upCap: 7}
			flat := mlx.AddScalar(mlx.Zeros(mlx.DTypeFloat32, 2, 64), 1)
			ids := mlx.FromValues([]uint32{1, 0}, 2, 1)
			scores := mlx.FromValues([]float32{0.25, 0.75}, 2, 1)
			got := e.gateUpInput(flat, ids, scores)
			pair := mlx.GatherMM(flat.Reshape(2, 1, 1, 64), weight.Transpose(0, 2, 1), nil, ids, false)
			gate, up := splitGateUp(pair)
			want := weightedSwiGLU(gate, up, scores, 2, 7, mlx.DTypeFloat32)
			if !slices.Equal(got.Floats(), want.Floats()) {
				t.Error("float bank changed on the existing GatherMM route")
			}
		})
	})
}
