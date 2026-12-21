package inkling2

import (
	"fmt"
	"math"
	"math/rand/v2"
	"testing"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
)

// checkExact fails unless every output of a fused launch equals its stock
// sequence bit for bit.
func checkExact(t *mlxtest.T, name string, got, want []*mlx.Array) {
	t.Helper()
	if len(got) != len(want) {
		t.Fatalf("%s: %d outputs, want %d", name, len(got), len(want))
	}
	for i := range got {
		if got[i] == nil || want[i] == nil {
			t.Fatalf("%s output %d: fused launch ran %t, stock ran %t", name, i, got[i] != nil, want[i] != nil)
		}
		if err := requireExact(fmt.Sprintf("%s output %d", name, i), got[i], want[i]); err != nil {
			t.Fatal(err)
		}
	}
}

// convState builds one BF16 convolution state [1, taps-1, width].
func convState(rng *rand.Rand, taps, width int) *mlx.Array {
	return draftTestValues(rng, 0.2, 1, taps-1, width)
}

// The fused output projection and convolution matches the short matmul plus
// the short convolution bit for bit in its product, result and next state:
// BF16 weights added to a residual, and 8-bit weights at a block boundary,
// which has none.
func TestProjectConvMatchesSeparate(t *testing.T) {
	withMLXThread(t, func(t *mlxtest.T) {
		requireMetal(t)
		const width, columns, taps = 3072, 2304, 4
		scale := float32(1 / math.Sqrt(taps+1))
		weight := patternArray(mlx.DTypeBFloat16, []int{columns, width}, 0, 0.02, 7, 97)
		conv := patternArray(mlx.DTypeBFloat16, []int{taps, columns}, 0.1, 0.01, 3, 107)
		state := convState(rand.New(rand.NewPCG(7, 11)), taps, columns)
		input := func(tokens int) *mlx.Array {
			return patternArray(mlx.DTypeBFloat16, []int{tokens, width}, 0.1, 0.03, 11, 89)
		}

		// Three tokens leave the kernel's four-row tile partly filled.
		x := input(3)
		residual := patternArray(mlx.DTypeFloat32, []int{1, 3, columns}, -0.2, 0.05, 13, 109)
		out, product, next := projectConv(x, weight, nil, nil, state, conv, residual, scale, mlx.DTypeFloat32)
		stock := shortMatmul(x, weight)
		want, wantNext := shortConvolutionAdd(state, stock.Reshape(1, 3, columns), conv, residual, scale, mlx.DTypeFloat32)
		checkExact(t, "BF16", []*mlx.Array{out, product, next}, []*mlx.Array{want, stock, wantNext})

		q8 := newQ8Linear(weight)
		out, product, next = projectConv(x, q8.Weight, q8.Scales, q8.Biases, state, conv, nil, scale, mlx.DTypeBFloat16)
		stock = shortMatmulQ8(x, q8.Weight, q8.Scales, q8.Biases)
		want, wantNext = shortConvolution(state, stock.Reshape(1, 3, columns), conv, nil, 0, scale)
		checkExact(t, "8-bit", []*mlx.Array{out, product, next}, []*mlx.Array{want, stock, wantNext})

		if out, _, _ := projectConv(input(9), weight, nil, nil, state, conv, nil, scale, mlx.DTypeBFloat16); out != nil {
			t.Fatal("the fused launch ran for nine tokens")
		}
	})
}

// The fused expert tail, the routed expert sum followed by the feed-forward
// convolution, matches expertSum plus the stock convolution bit for bit.
func TestExpertSumConvMatchesSeparate(t *testing.T) {
	withMLXThread(t, func(t *mlxtest.T) {
		requireMetal(t)
		const tokens, topK, width, taps, maxProduct = 3, 8, 2304, 4, 1536
		const routes = tokens * topK
		scale := float32(1 / math.Sqrt(taps+1))
		inner := patternArray(mlx.DTypeFloat32, []int{routes, width}, 0, 1.0/19, 397, 15011)
		amax := patternArray(mlx.DTypeFloat32, []int{routes}, 4, 0.5, 3, 13)
		maxima := patternArray(mlx.DTypeFloat32, []int{16}, 9, 0.5, 5, 13)
		ids := make([]uint32, routes)
		for i := range ids {
			ids[i] = uint32(i * 7 % 16)
		}
		idArray := mlx.FromValues(ids, tokens, topK)
		denominator := mlx.FromValue(float32(2688))
		state := convState(rand.New(rand.NewPCG(19, 23)), taps, width)
		conv := patternArray(mlx.DTypeBFloat16, []int{taps, width}, 0.1, 0.01, 3, 107)
		residual := patternArray(mlx.DTypeFloat32, []int{1, tokens, width}, -0.2, 0.05, 13, 109)
		out, sum, next := expertSumConv(inner, amax, maxima, denominator, idArray, state, conv, residual, topK, maxProduct, scale, mlx.DTypeFloat32)
		stock := expertSum(inner, amax, maxima, denominator, idArray, nil, topK, maxProduct)
		want, wantNext := shortConvolutionAdd(state, stock.Reshape(1, tokens, width), conv, residual, scale, mlx.DTypeFloat32)
		checkExact(t, "expert_sum_conv", []*mlx.Array{out, sum, next}, []*mlx.Array{want, stock, wantNext})
	})
}

// inputsConvTest is a global layer's attention-input prologue with the key and
// value convolutions fused in, over rows sequences of eight tokens.
type inputsConvTest struct {
	all, kState, vState, tau                             *mlx.Array
	kWeight, vWeight, qScale, rScale, projection         *mlx.Array
	heads, kvHeads, width, taps, qRows, kRows, positions int
	scale                                                float32
}

func newInputsConvTest(rows int) inputsConvTest {
	const heads, kvHeads, relDim, distances, taps, width, tokens = 24, 8, 16, 1024, 4, 128, 8
	const kvWidth = kvHeads * width
	c := inputsConvTest{
		heads: heads, kvHeads: kvHeads, width: width, taps: taps, positions: tokens,
		qRows: heads * (2*width + relDim + 1), kRows: kvWidth + kvHeads*taps,
		scale: float32(1 / math.Sqrt(2*taps+1)),
	}
	rng := rand.New(rand.NewPCG(29, 31))
	c.all = draftTestValues(rng, 1, rows, tokens, c.qRows+2*c.kRows)
	c.kState, c.vState = draftTestValues(rng, 0.2, rows, taps-1, kvWidth), draftTestValues(rng, 0.2, rows, taps-1, kvWidth)
	c.kWeight = patternArray(mlx.DTypeBFloat16, []int{taps, kvWidth}, 0.5, 0.1, 3, 107)
	c.vWeight = patternArray(mlx.DTypeBFloat16, []int{taps, kvWidth}, 0.4, 0.1, 5, 101)
	c.qScale = patternArray(mlx.DTypeBFloat16, []int{heads, width}, 1, 0.1, 3, 13)
	c.rScale = patternArray(mlx.DTypeBFloat16, []int{heads, relDim}, 1, 0.1, 7, 23)
	c.projection = patternArray(mlx.DTypeBFloat16, []int{relDim, distances}, 0.1, 0.01, 11, 29)
	c.tau = patternArray(mlx.DTypeFloat32, []int{rows, tokens}, 1, 0.05, 3, 17)
	return c
}

func (c inputsConvTest) launch() []*mlx.Array {
	out := make([]*mlx.Array, 7)
	out[0], out[1], out[2], out[3], out[4], out[5], out[6] = relativeAttentionInputsConv(c.all, c.qRows, c.qRows+c.kRows, true,
		c.kState, c.vState, c.kWeight, c.vWeight, c.qScale, c.rScale, c.projection, c.tau, c.heads, c.kvHeads, 22.6, 8, 1e-6, c.scale)
	return out
}

// The fused prologue matches the stock convolutions plus
// relativeAttentionInputs bit for bit, next states included, with each token's
// temperature.
func TestInputsConvMatchesSeparate(t *testing.T) {
	withMLXThread(t, func(t *mlxtest.T) {
		requireMetal(t)
		c := newInputsConvTest(1)
		// convolve runs one stock convolution on the columns that start at from.
		convolve := func(from int, state, weight *mlx.Array) (y, next *mlx.Array) {
			taps := from + c.kvHeads*c.width
			return shortConvolution(state, columns(c.all, from, taps), weight, columns(c.all, taps, from+c.kRows), c.kvHeads, c.scale)
		}
		k, kNext := convolve(c.qRows, c.kState, c.kWeight)
		v, vNext := convolve(c.qRows+c.kRows, c.vState, c.vWeight)
		if k == nil || v == nil {
			t.Fatal("a stock convolution declined")
		}
		q, keys, values, table, sink := relativeAttentionInputs(c.all, k, v, c.qScale, c.rScale, c.projection, c.tau, c.heads, c.kvHeads, 22.6, 8, 1e-6)
		checkExact(t, "inputs_conv", c.launch(), []*mlx.Array{q, keys, values, table, sink, kNext, vNext})
	})
}

// Each sequence of a batched prologue matches its own launch bit for bit, so a
// batched verify row computes what a lone one does.
func TestInputsConvBatchedMatchesRows(t *testing.T) {
	withMLXThread(t, func(t *mlxtest.T) {
		requireMetal(t)
		const rows = 2
		c := newInputsConvTest(rows)
		got := c.launch()
		want := make([][]*mlx.Array, len(got))
		for r := range rows {
			row := func(a *mlx.Array) *mlx.Array {
				dims := a.Dims()
				dims[0] = 1
				return a.Reshape(rows, a.Size()/rows).Slice(mlx.Slice(r, r+1), mlx.Slice()).Reshape(dims...)
			}
			one := c
			one.all, one.kState, one.vState, one.tau = row(c.all), row(c.kState), row(c.vState), row(c.tau)
			for i, output := range one.launch() {
				if output == nil {
					t.Fatal("a single-row launch declined")
				}
				want[i] = append(want[i], output)
			}
		}
		joined := make([]*mlx.Array, len(want))
		for i := range want {
			joined[i] = mlx.Concatenate(want[i], 0)
		}
		checkExact(t, "batched_inputs_conv", got, joined)
	})
}
