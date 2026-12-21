package mlx

import (
	"testing"

	"github.com/ollama/ollama/mlx/mlxthread/mlxthreadtest"
)

func TestGELUCompiledMatchesEager(t *testing.T) {
	withMLXThread(t, func(t *mlxthreadtest.T) {
		EnableCompile()
		input := FromValues([]float32{-6, -2, -0.5, 0, 0.5, 2, 6}, 7).AsType(DTypeBFloat16)
		if err := requireClose("GELU", GELU(input), gelu(input), 1e-2); err != nil {
			t.Fatal(err)
		}
	})
}

func BenchmarkGELUEager(b *testing.B) {
	benchmarkGELU(b, gelu)
}

func BenchmarkGELUCompiled(b *testing.B) {
	benchmarkGELU(b, GELU)
}

func benchmarkGELU(b *testing.B, fn func(*Array) *Array) {
	thread := mlxTestThread(b)
	if err := thread.Do(b.Context(), func() error {
		EnableCompile()
		input := AddScalar(Zeros(DTypeBFloat16, 1, 4096, 8192), 1)
		Eval(input)
		defer ClearCache()

		Scoped(func() { Eval(fn(input)) })

		b.ResetTimer()
		for range b.N {
			Scoped(func() { Eval(fn(input)) })
		}
		return nil
	}); err != nil {
		b.Fatal(err)
	}
}

func TestReLUSquared(t *testing.T) {
	var got []float32
	withMLXThread(t, func(t *mlxthreadtest.T) {
		DisableCompile()
		defer EnableCompile()
		x := FromValues([]float32{-2, -0, 0.5, 2}, 4)

		y := ReLUSquared(x)
		Eval(y)
		got = append(got, y.Floats()...)
	})

	want := []float32{0, 0, 0.25, 4}
	if len(got) != len(want) {
		t.Fatalf("got %d values, want %d", len(got), len(want))
	}
	for i, v := range got {
		if v != want[i] {
			t.Errorf("got[%d]=%v want %v", i, v, want[i])
		}
	}
}
