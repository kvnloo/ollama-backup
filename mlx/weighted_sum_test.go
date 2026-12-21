package mlx

import (
	"fmt"
	"math"
	"testing"

	"github.com/ollama/ollama/mlx/mlxthread/mlxthreadtest"
)

func TestGatherWeightedSum(t *testing.T) {
	withMLXThread(t, func(t *mlxthreadtest.T) {
		type testCase struct {
			dtype   DType
			n, k, d int
			gather  bool
		}
		cases := []testCase{{DTypeBFloat16, 8, 22, 64, true}} // as served
		if CUDAIsAvailable() {
			cases = append(cases, testCase{DTypeBFloat16, 8, 22, 64, false}, testCase{DTypeFloat32, 32, 22, 33, true})
		}
		for _, tc := range cases {
			Scoped(func() {
				dtype, gather, N, K, D := tc.dtype, tc.gather, tc.n, tc.k, tc.d
				data := make([]float32, N*K*D)
				for i := range data {
					data[i] = float32(math.Sin(float64(i) * 0.17))
				}
				// Exercise the kernel's contiguous-input conversion too.
				values := Transpose(FromValues(data, D, N*K), 1, 0).AsType(dtype)
				weights := make([]float32, N*K)
				permutation := make([]int32, N*K)
				for i := range weights {
					weights[i] = float32(0.2 + 0.1*math.Cos(float64(i)*0.23))
					permutation[i] = int32(N*K - 1 - i)
				}
				scores := FromValues(weights, N, K)
				var indices *Array
				if gather {
					indices = FromValues(permutation, N, K)
				}
				got := GatherWeightedSum(values, scores, indices)
				if MetalIsAvailable() && got.name != "WEIGHTED_SUM" {
					t.Fatal("Metal weighted-sum kernel was skipped")
				}
				if got.DType() != dtype || got.Dim(0) != N || got.Dim(1) != D {
					t.Fatalf("unexpected output dtype/shape: %v %v", got.DType(), got.Dims())
				}
				fp32 := Contiguous(values.AsType(DTypeFloat32), false)
				Eval(fp32)
				v := fp32.Floats()
				want := make([]float32, N*D)
				for n := range N {
					for d := range D {
						var sum float64
						for k := range K {
							slot := n*K + k
							row := slot
							if gather {
								row = int(permutation[slot])
							}
							sum += float64(v[row*D+d]) * float64(weights[slot])
						}
						want[n*D+d] = float32(sum)
					}
				}
				expected := FromValues(want, N, D).AsType(dtype).AsType(DTypeFloat32)
				actual := got.AsType(DTypeFloat32)
				graph := gatherWeightedSumGraph(values, scores, indices).AsType(DTypeFloat32)
				Eval(actual, expected, graph)
				label := fmt.Sprintf("%+v", tc)
				gotValues := actual.Floats()
				for name, reference := range map[string]*Array{"oracle": expected, "fallback": graph} {
					for i, want := range reference.Floats() {
						tolerance := 2e-6 * math.Max(1, math.Abs(float64(want)))
						// Permit one final output ULP when FP32 accumulation
						// straddles a low-precision rounding boundary.
						if dtype != DTypeFloat32 {
							tolerance = math.Max(2e-6, math.Ldexp(1, math.Ilogb(math.Abs(float64(want)))-7))
						}
						got := gotValues[i]
						if math.IsNaN(float64(got)) || math.Abs(float64(got-want)) > tolerance {
							t.Errorf("%s %s[%d]=%g, want %g (tolerance %g)", label, name, i, got, want, tolerance)
							break
						}
					}
				}
			})
		}
	})
}

func TestGatherWeightedSumPreservesFP32Scores(t *testing.T) {
	withMLXThread(t, func(t *mlxthreadtest.T) {
		// Only the first two of the experts have values.
		const experts, width = 22, 64
		data, weights := make([]float32, experts*width), make([]float32, experts)
		for i := range width {
			data[i], data[width+i] = 1024, -1024
		}
		weights[0], weights[1] = 0.5001, 0.5
		order := Arange(0, experts, 1, DTypeInt32).Reshape(1, experts)
		got := GatherWeightedSum(FromValues(data, experts, width).AsType(DTypeBFloat16), FromValues(weights, 1, experts), order).AsType(DTypeFloat32)
		want := AddScalar(Zeros(DTypeFloat32, 1, width), (float32(0.5001)-0.5)*1024).AsType(DTypeBFloat16).AsType(DTypeFloat32)
		reportMamba2Failures(t, appendArrayCloseError(nil, "FP32 scores", got, want, 0))
	})
}
