package inkling2

import (
	"testing"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
)

// checkTopKValues compares topKValues with a per-row Go reference: value
// descending, index ascending on ties.
func checkTopKValues(t *mlxtest.T, name string, x *mlx.Array, k int) {
	t.Helper()
	rows, n := x.Dim(0), x.Dim(1)
	values, indices := topKValues(x, k)
	x, values = x.AsType(mlx.DTypeFloat32), values.AsType(mlx.DTypeFloat32)
	mlx.Eval(x, values, indices)
	gotValues, gotIndices, row := values.Floats(), indices.Ints(), x.Floats()
	for r := range rows {
		for j, want := range topKIDs(row[r*n:(r+1)*n], k) {
			if got := gotIndices[r*k+j]; int(got) != want || gotValues[r*k+j] != row[r*n+want] {
				t.Fatalf("%s row %d slot %d: got (%v, %d), want (%v, %d)", name, r, j, gotValues[r*k+j], got, row[r*n+want], want)
			}
		}
	}
}

// topKValues takes the selection kernel for up to 64 values, and sorts for
// more or when the kernel declines.
func TestTopKValues(t *testing.T) {
	mlxtest.SkipHeavy(t)
	withMLXThread(t, func(t *mlxtest.T) {
		tied := func(rows, n int) *mlx.Array {
			x := mlx.MulScalar(mlx.Sin(mlx.MulScalar(mlx.Arange(0, float64(rows*n), 1, mlx.DTypeFloat32), 0.37)), 24)
			return x.AsType(mlx.DTypeInt32).AsType(mlx.DTypeFloat32).Reshape(rows, n)
		}
		vocabulary, small := tied(2, testVocabulary), tied(3, 997).AsType(mlx.DTypeBFloat16)
		for _, k := range []int{40, 64, 65} {
			if v, _ := topKFast(vocabulary, k); (v != nil) != (mlx.MetalIsAvailable() && k <= 64) {
				t.Fatalf("k=%d: selection kernel ran %t", k, v != nil)
			}
		}
		checkTopKValues(t, "vocabulary", vocabulary, 40)
		checkTopKValues(t, "k above 64", small, 100)
		func() {
			saved := topKSelectKernel
			topKSelectKernel = unavailableKernel()
			defer func() { topKSelectKernel = saved }()
			if v, i := topKFast(small, 40); v != nil || i != nil {
				t.Fatal("topKFast returned output with its kernel unavailable")
			}
			checkTopKValues(t, "declined kernel", small, 40)
		}()
		// k outside [1, n) is rejected loudly instead of emitting padding.
		x := mlx.FromValues([]float32{3, 1, 2}, 3)
		for _, k := range []int{0, -1, 3, 4} {
			if !panics(func() { topKValues(x, k) }) {
				t.Errorf("topKValues(k=%d) returned without panicking", k)
			}
		}
	})
}

func panics(fn func()) (panicked bool) {
	defer func() { panicked = recover() != nil }()
	fn()
	return false
}
