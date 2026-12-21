package inkling2

import (
	"math"
	"testing"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
)

func TestShortProductTiles(t *testing.T) {
	for _, tc := range []struct{ rows, tile, columns int }{
		{1, 1, 2},
		{2, 2, 2},
		{3, 4, 2},
		{5, 8, 2},
		{8, 8, 2},
		{9, 16, 3},
		{16, 16, 3},
	} {
		if got := shortRowsCompiled(tc.rows); got != tc.tile {
			t.Errorf("%d rows: compiled for %d, want %d", tc.rows, got, tc.tile)
		}
		if got := vocabularyColumns(tc.rows); got != tc.columns {
			t.Errorf("%d rows: %d vocabulary columns, want %d", tc.rows, got, tc.columns)
		}
	}
}

// Three rows leave the kernel's four-row tile partly filled.
// TestRouterLogitsRowStable checks a full eight-row tile and each row alone.
func TestShortMatmul(t *testing.T) {
	withMLXThread(t, func(t *mlxtest.T) {
		if !mlx.MetalIsAvailable() {
			t.Skip("requires Metal")
		}
		const rows, width, columns = 3, 3072, 100
		w := patternArray(mlx.DTypeBFloat16, []int{columns, width}, 0, 0.01, 7, 97)
		x := patternArray(mlx.DTypeBFloat16, []int{rows, width}, 0.1, 0.02, 11, 89)
		if shortMatmul(mlx.Zeros(mlx.DTypeBFloat16, 9, width), w) != nil {
			t.Fatal("selected the short product for nine rows")
		}
		product := shortMatmul(x, w)
		if product == nil {
			t.Fatal("kernel did not run")
		}
		got := product.AsType(mlx.DTypeFloat32).Floats()
		want := x.AsType(mlx.DTypeFloat32).Matmul(w.AsType(mlx.DTypeFloat32).Transpose(1, 0)).Floats()
		for i := range want {
			if math.Abs(float64(got[i]-want[i])) > 1e-2*math.Abs(float64(want[i]))+1e-4 {
				t.Fatalf("row %d column %d = %g, want %g", i/columns, i%columns, got[i], want[i])
			}
		}
	})
}
