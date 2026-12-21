package mlx

import (
	"testing"

	"github.com/ollama/ollama/mlx/mlxthread/mlxthreadtest"
)

func TestDepthwiseConvSiLUMatchesGraph(t *testing.T) {
	withMLXThread(t, func(t *mlxthreadtest.T) {
		for _, tc := range []struct {
			dtype      DType
			bias       bool
			B, T, C, K int
		}{
			{DTypeBFloat16, false, 1, 1, 64, 4},
			{DTypeBFloat16, false, 1, 333, 64, 4},
			{DTypeBFloat16, false, 3, 7, 64, 4},
			{DTypeFloat32, true, 2, 5, 96, 2},
		} {
			x := patternArray(tc.dtype, []int{tc.B, tc.T + tc.K - 1, tc.C}, 0.02, 0.004, 41, 263)
			w := patternArray(tc.dtype, []int{tc.C, tc.K}, 0.1, 0.01, 7, 53)
			var bias *Array
			if tc.bias {
				bias = patternArray(tc.dtype, []int{tc.C}, -0.3, 0.02, 11, 37)
			}
			conv := Conv1d(x, Reshape(w, int32(tc.C), int32(tc.K), 1), bias, 1, 0, 1, int32(tc.C))
			if err := requireExact("y", DepthwiseConvSiLU(x, w, bias, tc.T), conv.Multiply(conv.Sigmoid())); err != nil {
				t.Errorf("%+v: %v", tc, err)
			}
		}
	})
}
