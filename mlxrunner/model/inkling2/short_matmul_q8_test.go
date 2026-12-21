package inkling2

import (
	"math/rand/v2"
	"testing"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
)

// TestShortMatmulQ8 checks the 8-bit short and grouped matmuls, and the stock
// product of a width they decline, against the FP32 dequantized product, and
// that a row does not depend on the others.
// TestProjectConvMatchesSeparate covers the fused projection + convolution.
func TestShortMatmulQ8(t *testing.T) {
	withMLXThread(t, func(t *mlxtest.T) {
		if !mlx.MetalIsAvailable() {
			t.Skip("Metal unavailable")
		}
		rng := rand.New(rand.NewPCG(11, 13))
		const rows, n, k = 3, 520, 3072
		dense := func(q8 *q8Linear) *mlx.Array {
			return mlx.Dequantize(q8.Weight, q8.Scales, q8.Biases, q8Group, 8, "affine", nil).AsType(mlx.DTypeFloat32).Transpose(1, 0)
		}
		q8 := newQ8Linear(draftTestValues(rng, 0.05, n, k))
		x := draftTestValues(rng, 0.5, rows, k)
		got := shortMatmulQ8(x, q8.Weight, q8.Scales, q8.Biases)
		if got == nil {
			t.Fatal("kernel declined")
		}
		requireClose(t, "short product", got, x.AsType(mlx.DTypeFloat32).Matmul(dense(q8)), 1e-2)
		first := mlx.Slice(0, 1)
		requireIdentical(t, "row alone", shortMatmulQ8(x.Slice(first, mlx.Slice()), q8.Weight, q8.Scales, q8.Biases), got.Slice(first, mlx.Slice()))

		// The grouped kernel with one group equals the plain one.
		grouped := groupedShortMatmul(x, rows, k, 0, [2]int{n, n}, q8.Weight, q8.Scales, q8.Biases, nil, 0)
		if grouped == nil {
			t.Fatal("grouped kernel declined")
		}
		requireIdentical(t, "grouped product", grouped, got)

		narrow := newQ8Linear(draftTestValues(rng, 0.05, 64, 192))
		x = draftTestValues(rng, 0.5, rows, 192)
		if shortMatmulQ8(x, narrow.Weight, narrow.Scales, narrow.Biases) != nil {
			t.Fatal("kernel ran for a width it cannot stride")
		}
		requireClose(t, "stock product", projectTargetQ8(nil, narrow, x.Reshape(1, rows, 192)).Reshape(rows, 64),
			x.AsType(mlx.DTypeFloat32).Matmul(dense(narrow)), 1e-2)
	})
}
