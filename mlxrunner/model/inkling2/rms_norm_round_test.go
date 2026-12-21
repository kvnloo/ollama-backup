package inkling2

import (
	"testing"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
)

func TestRMSNormRoundBF16(t *testing.T) {
	withMLXThread(t, func(t *mlxtest.T) {
		if !mlx.MetalIsAvailable() {
			t.Skip("requires Metal")
		}
		// The FP32 sum of squares can round the normalizer differently.
		const rows, epsilon, tolerance = 3, 1e-6, 1.0 / 128
		x := patternArray(mlx.DTypeFloat32, []int{rows, 256}, 0.2, 0.03, 13, 211)
		w := patternArray(mlx.DTypeFloat32, []int{256}, 1, 0.01, 5, 37)
		requireClose(t, "weighted", rmsNormRoundBF16(x, w, epsilon), mlx.RMSNormFn(x, w, epsilon), tolerance)

		a, b := patternArray(mlx.DTypeFloat32, []int{rows, 2304}, 0.2, 0.03, 13, 211), patternArray(mlx.DTypeFloat32, []int{rows, 2304}, 0.1, 0.02, 17, 223)
		want := mlx.Concatenate([]*mlx.Array{mlx.RMSNormFn(a, nil, epsilon), mlx.RMSNormFn(b, nil, epsilon)}, -1)
		requireClose(t, "pair", rmsNormPairRoundBF16(a, b, epsilon).Reshape(rows, 2*2304), want, tolerance)
	})
}
