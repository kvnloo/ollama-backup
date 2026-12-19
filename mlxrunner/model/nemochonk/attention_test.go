package nemochonk

import (
	"encoding/json"
	"math/rand"
	"testing"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
	"github.com/ollama/ollama/mlxrunner/batch"
	"github.com/ollama/ollama/mlxrunner/nn"
)

// Past the top-k, attention must not build tensors over every query and key:
// the dense path's [L, K] mask and selection arrays, and on backends that
// cannot fuse the mask, [H, L, K] FP32 scores (1 GiB here). With 256 queries
// over 32,768 keys, the indexed kernel stays under the bound and the dense
// path, even where Metal fuses the mask, goes over it.
func TestSparseAttentionPeakMemory(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		const (
			dim, H, D, Hi, Di = 128, 32, 64, 1, 32
			L, K              = 256, 32768
		)
		var cfg Config
		if err := json.Unmarshal([]byte(`{"dsa": {"topk": 64, "n_heads": 1, "head_dim": 32, "norm_eps": 1e-6}}`), &cfg); err != nil {
			t.Fatal(err)
		}
		cfg.HeadDim, cfg.NumHeads = D, H

		r := rand.New(rand.NewSource(1))
		normal := func(dims ...int) *mlx.Array {
			n := 1
			for _, d := range dims {
				n *= d
			}
			v := make([]float32, n)
			for i := range v {
				v[i] = float32(r.NormFloat64()) * 0.1
			}
			return mlx.FromValues(v, dims...).AsType(mlx.DTypeBFloat16)
		}
		a := &sparseMQA{
			IndexQNorm:   &nn.LayerNorm{Weight: mlx.AddScalar(mlx.Zeros(mlx.DTypeFloat32, dim), 1), Bias: mlx.Zeros(mlx.DTypeFloat32, dim), Eps: 1e-6},
			IndexWQ:      nn.NewLinear(normal(Hi*Di, dim), nil),
			IndexWK:      nn.NewLinear(normal(Di, dim), nil),
			IndexWeights: nn.NewLinear(normal(Hi, dim), nil),
		}
		x := normal(1, L, dim)
		q := normal(1, H, L, D)
		k := normal(1, 1, K, D)
		stored := normal(1, 1, K, D+Di) // values, then the index keys
		b := &batch.Batch{
			InputIDs:     mlx.Zeros(mlx.DTypeInt32, 1, L),
			SeqOffsets:   []int32{K - L},
			SeqQueryLens: []int32{L},
		}
		mlx.Eval(a.IndexQNorm.Weight, a.IndexQNorm.Bias, x, q, k, stored)

		before := mlx.ActiveMemory()
		peak := mlx.MeasurePeakMemory(func() {
			out := a.attend(b, q, x, nn.NewKVHistory(k, stored, nil), 0.125, &cfg)
			mlx.Eval(out)
		})
		if grew := peak - before; grew > 192<<20 {
			t.Errorf("sparse attention grew memory by %d MiB, want under 192 MiB", grew>>20)
		}
	})
}
