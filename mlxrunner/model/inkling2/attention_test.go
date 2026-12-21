package inkling2

import (
	"fmt"
	"math"
	"math/rand/v2"
	"slices"
	"testing"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
	"github.com/ollama/ollama/mlxrunner/batch"
	"github.com/ollama/ollama/mlxrunner/cache"
	"github.com/ollama/ollama/mlxrunner/nn"
)

func TestAttentionRoundsAfterGate(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		mlx.Scoped(func() {
			const heads, kvHeads, headDim, distances = 24, 8, 128, 1024
			fill := func(n float32, shape ...int) *mlx.Array {
				return mlx.AddScalar(mlx.Zeros(mlx.DTypeBFloat16, shape...), n)
			}
			b := &batch.Batch{
				InputIDs: mlx.Zeros(mlx.DTypeInt32, 1, 1), SeqOffsets: []int32{0}, SeqQueryLens: []int32{1},
			}
			q, k, v := fill(0, 1, heads, 1, headDim), fill(0, 1, kvHeads, 1, headDim), fill(8, 1, kvHeads, 1, headDim)
			store := cache.NewKVCache()
			defer store.Free()
			history := store.Update(b, k, v)
			for _, tc := range []struct {
				name             string
				bias, gate, want float32
			}{
				// 8 * sigmoid(bias + 2) * sigmoid(gate), rounded after the gate.
				{"attention output", 0, 2, 6.21875},
				{"relative bias and sink", 1.0 / 128, 0, 3.53125},
			} {
				for _, h := range []*nn.KVHistory{history, nil} {
					attended := relativeSDPA(b, q, k, v, fill(tc.bias, 1, heads, 1, distances), fill(-2, 1, heads, 1, 1), h, 0, 1, nil)
					out := gateAttention(attended, fill(tc.gate, 1, heads, 1, 1), mlx.DTypeBFloat16)
					for i, got := range out.AsType(mlx.DTypeFloat32).Floats() {
						if got != tc.want {
							t.Fatalf("%s (cached %t): gated output %d = %v, want %v", tc.name, h != nil, i, got, tc.want)
						}
					}
				}
			}
		})
	})
}

func TestRelativeAttentionWithTokenDependentSinks(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		mlx.Scoped(func() {
			b := &batch.Batch{
				InputIDs:     mlx.Zeros(mlx.DTypeInt32, 1, 2),
				SeqOffsets:   []int32{0},
				SeqQueryLens: []int32{2},
			}
			const bias, sink = 0.75, 1.25
			bf16 := func(values ...float32) *mlx.Array {
				return mlx.FromValues(values, 1, 1, 2, 1).AsType(mlx.DTypeBFloat16)
			}
			qk := mlx.Zeros(mlx.DTypeFloat32, 1, 1, 2, 1)
			values := mlx.FromValues([]float32{4, 10}, 1, 1, 2, 1)
			// The dot product scale does not affect the relative bias or sinks.
			got := relativeSDPA(b, qk, qk, values, bf16(bias, bias), bf16(0, sink), nil, 0, 0.5, nil).Floats()
			// The one learned distance is a token's own; the first token is
			// past it for the second query.
			own := math.Exp(bias)
			want := []float64{4 * own / (own + 1), (4 + 10*own) / (1 + own + math.Exp(sink))}
			if len(got) != len(want) {
				t.Fatalf("attention produced %d values, want %d", len(got), len(want))
			}
			for i := range want {
				if !(math.Abs(float64(got[i])-want[i]) <= 1e-5) {
					t.Errorf("query %d: attention = %g, want %g", i, got[i], want[i])
				}
			}
		})
	})
}

func TestRelativeAttentionMatchesSerialAfterCacheRestore(t *testing.T) {
	for _, tc := range []struct {
		name   string
		window int
	}{{"full", 0}, {"sliding", 1024}} {
		t.Run(tc.name, func(t *testing.T) {
			mlxtest.Run(t, func(t *mlxtest.T) {
				mlx.Scoped(func() {
					const (
						prefix   = 1037
						block    = 8
						accepted = 3
					)
					rng := rand.New(rand.NewPCG(5, 19))
					values := func(heads, tokens, width int) *mlx.Array {
						data := make([]float32, heads*tokens*width)
						for i := range data {
							data[i] = float32(rng.NormFloat64())
						}
						return mlx.FromValues(data, 1, heads, tokens, width).AsType(mlx.DTypeBFloat16)
					}
					q := values(24, block, 64)
					k, v := values(2, prefix+block, 64), values(2, prefix+block, 64)
					relative, sink := values(24, block, 1024), values(24, block, 1)
					querySlice := func(x *mlx.Array, start, end int) *mlx.Array {
						return x.Slice(mlx.Slice(), mlx.Slice(), mlx.Slice(start, end), mlx.Slice())
					}
					batchOf := func(start, length int) *batch.Batch {
						return &batch.Batch{
							InputIDs: mlx.Zeros(mlx.DTypeInt32, 1, length), SeqOffsets: []int32{int32(start)}, SeqQueryLens: []int32{int32(length)},
						}
					}
					prefill := func() cache.Cache {
						var c cache.Cache
						if tc.window > 0 {
							c = cache.NewOrderedWindowKVCache(tc.window)
						} else {
							c = cache.NewKVCache()
						}
						c.(cache.Attention).Update(batchOf(0, prefix), querySlice(k, 0, prefix), querySlice(v, 0, prefix))
						return c
					}
					decode := func(c cache.Cache, start, end int) *mlx.Array {
						b := batchOf(prefix+start, end-start)
						history := c.(cache.Attention).Update(b, querySlice(k, prefix+start, prefix+end), querySlice(v, prefix+start, prefix+end))
						return relativeSDPA(b, querySlice(q, start, end), nil, nil, querySlice(relative, start, end), querySlice(sink, start, end), history, tc.window, 0.125, nil)
					}
					serial := prefill()
					defer serial.Free()
					want := make([]*mlx.Array, block)
					for i := range block {
						want[i] = decode(serial, i, i+1)
					}
					blockCache := prefill()
					defer blockCache.Free()
					blockCache.PrepareSnapshots([]int{prefix + accepted})
					logicalValues := func(x *mlx.Array) []float32 {
						return mlx.Contiguous(x.AsType(mlx.DTypeFloat32), false).Floats()
					}
					got := logicalValues(decode(blockCache, 0, block))
					if !slices.Equal(got, logicalValues(mlx.Concatenate(want, 2))) {
						t.Error("block attention differs from serial decode")
					}
					snapshots := blockCache.TakeSnapshots()
					if len(snapshots) != 1 || snapshots[0] == nil {
						t.Fatal("speculative block did not capture its rollback boundary")
					}
					defer snapshots[0].Close()
					if !blockCache.Restore(snapshots[0], prefix+accepted) {
						t.Fatal("cache could not restore the accepted prefix")
					}
					got = logicalValues(decode(blockCache, accepted, block))
					if !slices.Equal(got, logicalValues(mlx.Concatenate(want[accepted:], 2))) {
						t.Error("attention after rollback differs from serial decode")
					}
				})
			})
		})
	}
}

func TestRelativeAttentionKeepsDistancesAfterWindowRestore(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		mlx.Scoped(func() {
			const window = 4
			run := func(c *cache.RotatingKVCache, start, length int) []float32 {
				b := &batch.Batch{
					InputIDs:     mlx.Zeros(mlx.DTypeInt32, 1, length),
					SeqOffsets:   []int32{int32(start)},
					SeqQueryLens: []int32{int32(length)},
				}
				q := mlx.Zeros(mlx.DTypeFloat32, 1, 1, length, 1)
				values := mlx.Arange(float64(start+1), float64(start+length+1), 1, mlx.DTypeFloat32).
					Reshape(1, 1, length, 1)
				row := mlx.FromValues([]float32{0, -0.3, -0.8, -1.7}, 1, 1, 1, window)
				table := mlx.BroadcastTo(row.AsType(mlx.DTypeBFloat16), 1, 1, int32(length), window)
				sinks := mlx.Zeros(mlx.DTypeFloat32, 1, 1, length, 1)
				history := c.Update(b, q, values)
				return relativeSDPA(b, q, nil, nil, table, sinks, history, window, 1, nil).Floats()
			}

			cold := cache.NewRotatingKVCache(window)
			defer cold.Free()
			cold.PrepareSnapshots([]int{6})
			prefill := run(cold, 0, 8)
			snapshots := cold.TakeSnapshots()
			if len(snapshots) != 1 || snapshots[0] == nil {
				t.Fatal("expected a snapshot in the oversize prefill")
			}
			defer snapshots[0].Close()
			want := append(prefill[6:], run(cold, 8, 1)...)

			warm := cache.NewRotatingKVCache(window)
			defer warm.Free()
			if !warm.Restore(snapshots[0], 6) {
				t.Fatal("failed to restore the prefill snapshot")
			}
			got := append(run(warm, 6, 2), run(warm, 8, 1)...)
			if len(want) != 3 || len(got) != len(want) {
				t.Fatalf("expected three attention values, got %d restored and %d cold", len(got), len(want))
			}
			for i := range want {
				if !(math.Abs(float64(got[i]-want[i])) <= 1e-5) {
					t.Errorf("position %d: restored attention = %g, cold attention = %g", 6+i, got[i], want[i])
				}
			}
		})
	})
}

func TestRelativePositionDecodeBias(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		mlx.Scoped(func() {
			const extent = 1024
			// Select one query from a query-major table, as in speculative verification.
			table := mlx.Arange(0, float64(3*24*extent), 1, mlx.DTypeFloat32).AsType(mlx.DTypeBFloat16).Reshape(1, 3, 24, extent).Transpose(0, 2, 1, 3).Slice(mlx.Slice(), mlx.Slice(), mlx.Slice(1, 2), mlx.Slice())
			sink := mlx.Arange(0, 3*24, 1, mlx.DTypeFloat32).AsType(mlx.DTypeBFloat16).Reshape(1, 3, 24, 1).Transpose(0, 2, 1, 3).Slice(mlx.Slice(), mlx.Slice(), mlx.Slice(1, 2), mlx.Slice())
			for _, keys := range []int{1, 17, 1023} {
				got := relativePositionDecodeBias(table, sink, keys)
				if got == nil {
					t.Skip("requires a qualified relative-attention Metal device")
				}
				want := relativeBiasGraph(table, sink, keys)
				if !slices.Equal(got.Floats(), want.Floats()) {
					t.Fatalf("keys=%d: decode shader differs from graph", keys)
				}
			}
		})
	})
}

func TestRelativeAttentionInputsMatchGraph(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		if !mlx.MetalIsAvailable() {
			t.Skip("requires Metal")
		}
		const heads, kvHeads, width, rel, distances, taps, tokens = 24, 8, 128, 16, 1024, 4, 9
		pattern := func(dtype mlx.DType, scale float32, seed int, shape ...int) *mlx.Array {
			n := 1
			for _, d := range shape {
				n *= d
			}
			values := make([]float32, n)
			for i := range values {
				values[i] = float32((i*seed)%997-498) * scale
			}
			return mlx.FromValues(values, shape...).AsType(dtype)
		}
		close := func(name string, got, want *mlx.Array) {
			g := mlx.Contiguous(got.AsType(mlx.DTypeFloat32), false).Floats()
			w := mlx.Contiguous(want.AsType(mlx.DTypeFloat32), false).Floats()
			var peak float64
			for _, v := range w {
				peak = max(peak, math.Abs(float64(v)))
			}
			for i := range w {
				// Sums of squares and the table product round in another order.
				if math.Abs(float64(g[i]-w[i])) > peak/64 {
					t.Fatalf("%s element %d = %g, want %g", name, i, g[i], w[i])
				}
			}
		}
		mlx.Scoped(func() {
			stride := heads*(2*width+rel+1) + 2*kvHeads*(width+taps)
			source := pattern(mlx.DTypeBFloat16, 0.01, 31, 1, tokens, stride)
			k := pattern(mlx.DTypeBFloat16, 0.02, 17, 1, tokens, kvHeads*width)
			v := pattern(mlx.DTypeBFloat16, 0.03, 23, 1, tokens, kvHeads*width)
			queryScale := pattern(mlx.DTypeBFloat16, 0.002, 7, heads, width)
			relativeScale := pattern(mlx.DTypeBFloat16, 0.003, 13, heads, rel)
			projection := pattern(mlx.DTypeBFloat16, 0.001, 19, rel, distances)
			// launch runs the kernel on tokens [from, to).
			launch := func(from, to int, tau *mlx.Array) []*mlx.Array {
				rows := func(x *mlx.Array) *mlx.Array { return x.Slice(mlx.Slice(), mlx.Slice(from, to), mlx.Slice()) }
				out := make([]*mlx.Array, 5)
				out[0], out[1], out[2], out[3], out[4] = relativeAttentionInputs(rows(source), rows(k), rows(v), queryScale, relativeScale,
					projection, tau, heads, kvHeads, 22.6, 8, 1e-6)
				if out[0] == nil {
					t.Fatalf("kernel did not run for tokens %d to %d", from, to)
				}
				return out
			}

			// A verification block with a temperature for each token.
			const block = shortTargetRows
			tokenTau := mlx.AddScalar(mlx.MulScalar(mlx.Arange(0, block, 1, mlx.DTypeFloat32), 0.01), 1).Reshape(1, block)
			tau := tokenTau.Reshape(1, block, 1, 1)
			got := launch(0, block, tokenTau)
			first := mlx.Slice(0, block)
			cols := func(a, b int) *mlx.Array { return source.Slice(mlx.Slice(), first, mlx.Slice(a, b)) }
			kv := func(x *mlx.Array) *mlx.Array {
				return x.Slice(mlx.Slice(), first, mlx.Slice()).Reshape(1, block, kvHeads, width)
			}
			wantQ := clipL2(cols(0, heads*width).Reshape(1, block, heads, width), queryScale, tau, 22.6).Transpose(0, 2, 1, 3)
			r := clipL2(cols(heads*width, heads*(width+rel)).Reshape(1, block, heads, rel), relativeScale, tau, 8)
			close("q", got[0], wantQ)
			close("k", got[1], clipL2(kv(k), nil, nil, 22.6).Transpose(0, 2, 1, 3))
			close("v", got[2], mlx.RMSNormFn(kv(v), nil, 1e-6).Transpose(0, 2, 1, 3))
			close("table", got[3], r.Matmul(projection).Transpose(0, 2, 1, 3))
			start := heads * (2*width + rel)
			close("sink", got[4], cols(start, start+heads).Transpose(0, 2, 1).ExpandDims(-1))

			// The last token must match decode bit for bit even when
			// the device chooses a different layout for a single token.
			batched := launch(0, tokens, nil)
			for i, output := range batched {
				batched[i] = output.Slice(mlx.Slice(), mlx.Slice(), mlx.Slice(tokens-1, tokens), mlx.Slice())
			}
			checkPrologueOutputs(t, "last token", batched, launch(tokens-1, tokens, nil))
		})
	})
}

// stackedTestLayer returns a layer whose attention projection stacks qRows,
// kvRows and kvRows rows, with rank-64 loop controllers. A matrix layer has a
// residual query and input norm for each projection; otherwise one query and
// norm serve all three, as in a local layer.
func stackedTestLayer(rng *rand.Rand, width, qRows, kvRows int, matrix bool) decoderLayer {
	projection := draftTestValues(rng, 0.02, qRows+2*kvRows, width)
	rows := func(start, end int) *nn.Linear {
		return nn.NewLinear(projection.Slice(mlx.Slice(start, end), mlx.Slice()), nil)
	}
	norm := func() *mlx.Array { return mlx.AddScalar(draftTestValues(rng, 0.1, width).AsType(mlx.DTypeFloat32), 1) }
	l := decoderLayer{Attention: selfAttention{
		Projection: nn.NewLinear(projection, nil),
		QueryRows:  rows(0, qRows), KeyRows: rows(qRows, qRows+kvRows), ValueRows: rows(qRows+kvRows, qRows+2*kvRows),
	}}
	if matrix {
		l.AttentionQuery = draftTestValues(rng, 1, 3, width)
		l.AttentionNorm = []*mlx.Array{norm(), norm(), norm()}
	} else {
		l.AttentionQuery = draftTestValues(rng, 1, width)
		shared := norm()
		l.AttentionNorm = []*mlx.Array{shared, shared, shared}
	}
	l.AttentionNorms = mlx.Stack(l.AttentionNorm, 0)
	const rank = 64
	l.Controllers = newLoopControllers(draftTestValues(rng, 0.02, 4, rank, 2*width), draftTestValues(rng, 0.05, 4, rank, 2*width).AsType(mlx.DTypeFloat32))
	l.MessageProjections = make([]messageGate, 4)
	for i := range l.MessageProjections {
		l.MessageProjections[i] = l.Controllers.gate(i)
	}
	return l
}

// separateProjections is the attention projection without the stacked launch:
// each row group multiplies its own normalized input.
func separateProjections(l decoderLayer, state residualStream, messages *mlx.Array, cfg textConfig) *mlx.Array {
	mixed := state.mix(l.AttentionQuery, cfg.NormalizeResidualValues)
	groups := []*nn.Linear{l.Attention.QueryRows, l.Attention.KeyRows, l.Attention.ValueRows}
	products := make([]*mlx.Array, len(groups))
	for i, rows := range groups {
		input := mixed
		if l.AttentionQuery.NumDims() == 2 {
			input = selectMessage(mixed, i)
		}
		if messages != nil {
			input = l.MessageProjections[i].apply(input, messages, i)
		}
		products[i] = projectTarget(rows, modelRMS(input, l.AttentionNorm[i], cfg.NormEps))
	}
	return mlx.Concatenate(products, -1)
}

// A short forward whose query, key and value inputs differ multiplies the
// whole stacked projection in one launch. A global layer's mixtures reproduce
// the separate normalized products bit for bit. A looped visit's controllers
// round the gated inputs times the norm weights to BF16 and scale the sums by
// the inverse RMS, where modelRMS rounds the normalized inputs, so those
// products stay within a BF16 rounding of their largest values.
func TestStackedProjectionMatchesSeparateProducts(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		if !mlx.MetalIsAvailable() {
			t.Skip("requires Metal")
		}
		const width, qRows, kvRows = 2304, 200, 48
		rng := rand.New(rand.NewPCG(37, 41))
		cfg := textConfig{NormalizeResidualValues: true, NormEps: 1e-5}
		mlx.Scoped(func() {
			for _, matrix := range []bool{true, false} {
				l := stackedTestLayer(rng, width, qRows, kvRows, matrix)
				for _, sh := range [][2]int{{1, 1}, {2, 3}} {
					for _, looped := range []bool{false, true} {
						mlx.Scoped(func() {
							b, n := sh[0], sh[1]
							name := fmt.Sprintf("matrix %t, looped %t, B=%d T=%d", matrix, looped, b, n)
							state := residualTestStream(rng, b, n, width)
							var messages *mlx.Array
							if looped {
								messages = residualTestStream(rng, b, n, width).mix(draftTestValues(rng, 1, 4, width), true)
							}
							got := l.stackedProjection(state, messages, cfg)
							if !matrix && !looped {
								if got != nil {
									t.Fatalf("%s: a shared input took the stacked projection", name)
								}
								return
							}
							rows := b * n
							runs := groupedShortMatmul(mlx.Zeros(mlx.DTypeBFloat16, rows, width), rows, width, 0,
								[2]int{qRows, qRows + kvRows}, l.Attention.Projection.Weight, nil, nil, nil, 0) != nil
							if looped {
								inputs := 1
								if matrix {
									inputs = 3
								}
								runs = runs && loopControllerDown(state.mix(l.AttentionQuery, true), inputs, messages, 0, 3, l.Controllers.AttentionDown, residualEpsilon) != nil
							} else {
								sources := append(slices.Clone(state.blocks), state.partial)
								runs = runs && blockResidualMixNorm(sources, l.AttentionQuery, l.AttentionNorms, residualEpsilon, cfg.NormEps) != nil
							}
							if (got != nil) != runs {
								t.Fatalf("%s: stacked projection ran %t, its kernels accept the inputs %t", name, got != nil, runs)
							}
							if got == nil {
								t.Logf("%s: the stacked kernels decline on this device", name)
								return
							}
							want := separateProjections(l, state, messages, cfg)
							if looped {
								requireClose(t, name, got, want, 1.0/64)
							} else {
								requireIdentical(t, name, got, want)
							}
						})
					}
				}
			}

			// Long forwards, the first layer and unnormalized residual values keep
			// the separate products.
			l := stackedTestLayer(rng, width, qRows, kvRows, true)
			long := residualTestStream(rng, 1, shortTargetRows+1, width)
			short := residualTestStream(rng, 1, 4, width)
			for _, tc := range []struct {
				name  string
				state residualStream
				cfg   textConfig
			}{
				{"long forward", long, cfg},
				{"no residual blocks", residualStream{partial: short.partial}, cfg},
				{"unnormalized values", short, textConfig{NormEps: cfg.NormEps}},
			} {
				if l.stackedProjection(tc.state, nil, tc.cfg) != nil {
					t.Fatalf("%s: took the stacked projection", tc.name)
				}
			}
		})
	})
}

// forwardStacked reads the query, key and value products as column views of
// the whole stacked product and attends exactly as forward does from separate
// products: global layers with dynamic convolutions and local layers with
// fixed ones, through a block and the one after it.
const testAttentionTaps, testAttentionHidden = 4, 256

// testAttention returns a Mini-shaped attention layer, global (window 0, with
// per-token convolution taps) or local, with the widths of its query and key
// projections.
func testAttention(rng *rand.Rand, window int) (a selfAttention, qRows, kvRows int) {
	const heads, kvHeads, headDim, relative, distances = 24, 8, 128, 16, 1024
	const width, kvWidth, taps = heads * headDim, kvHeads * headDim, testAttentionTaps
	dynamic := 0
	if window == 0 {
		dynamic = kvHeads
	}
	qRows, kvRows = 2*width+heads*relative+heads, kvWidth+dynamic*taps
	return selfAttention{
		QueryRows:          nn.NewLinear(mlx.Zeros(mlx.DTypeBFloat16, qRows, 8), nil),
		KeyRows:            nn.NewLinear(mlx.Zeros(mlx.DTypeBFloat16, kvRows, 8), nil),
		Output:             nn.NewLinear(draftTestValues(rng, 0.02, testAttentionHidden, width), nil),
		PositionProjection: draftTestValues(rng, 0.1, relative, distances),
		QueryScale:         draftTestValues(rng, 1, heads, headDim),
		RelativeScale:      draftTestValues(rng, 1, heads, relative),
		KeyConv:            shortConv{Weight: draftTestValues(rng, 0.5, taps, kvWidth), heads: dynamic},
		ValueConv:          shortConv{Weight: draftTestValues(rng, 0.5, taps, kvWidth), heads: dynamic},
		headDim:            headDim, heads: heads, kvHeads: kvHeads, window: window,
		rmsEpsilon: 1e-6, qkClip: 22.6, relativeClip: 8,
	}, qRows, kvRows
}

// testAttentionCaches returns the KV and convolution caches of a.
func testAttentionCaches(a selfAttention) []cache.Cache {
	kvWidth := a.kvHeads * a.headDim
	var kv cache.Cache = cache.NewKVCache()
	if a.window > 0 {
		kv = cache.NewOrderedWindowKVCache(a.window)
	}
	return []cache.Cache{kv, cache.NewRecurrentCache(testAttentionTaps-1, int32(kvWidth), 1, 1, 1), cache.NewRecurrentCache(testAttentionTaps-1, int32(kvWidth), 1, 1, 1)}
}

func TestForwardStackedMatchesSeparateProducts(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		if !mlx.MetalIsAvailable() {
			t.Skip("the stacked route runs only on Metal")
		}
		const prefix = 8
		rng := rand.New(rand.NewPCG(43, 47))
		mlx.Scoped(func() {
			for _, window := range []int{0, 1024} {
				a, qRows, kvRows := testAttention(rng, window)
				mlx.Scoped(func() {
					const tokens = 3
					name := fmt.Sprintf("window %d", window)
					separate, stacked := testAttentionCaches(a), testAttentionCaches(a)
					defer closeCaches(separate)
					defer closeCaches(stacked)
					step := func(offset, n int) (b *batch.Batch, qp, kp, vp *mlx.Array) {
						b = &batch.Batch{InputIDs: mlx.Zeros(mlx.DTypeInt32, 1, n), SeqOffsets: []int32{int32(offset)}, SeqQueryLens: []int32{int32(n)}}
						return b, draftTestValues(rng, 1, 1, n, qRows), draftTestValues(rng, 1, 1, n, kvRows), draftTestValues(rng, 1, 1, n, kvRows)
					}
					attend := func(caches []cache.Cache, b *batch.Batch, qp, kp, vp *mlx.Array) *mlx.Array {
						return a.attend(qp, kp, vp, mlx.DTypeBFloat16, b, caches[0], caches[1], caches[2], false)
					}
					b, qp, kp, vp := step(0, prefix)
					requireIdentical(t, name+" prefix", attend(stacked, b, qp, kp, vp), attend(separate, b, qp, kp, vp))
					b, qp, kp, vp = step(prefix, tokens)
					got := a.forwardStacked(mlx.Concatenate([]*mlx.Array{qp, kp, vp}, 2), b, stacked[0], stacked[1], stacked[2], false)
					requireIdentical(t, name, got, attend(separate, b, qp, kp, vp))
					b, qp, kp, vp = step(prefix+tokens, tokens)
					requireIdentical(t, name+" next step", attend(stacked, b, qp, kp, vp), attend(separate, b, qp, kp, vp))
				})
			}
		})
	})
}

// When the fused relative-attention inputs decline (always off Metal; a table
// that is not a multiple of 128 distances here), attention normalizes the
// convolved keys and values itself and stays close to the fused route.
func TestAttendFallsBackFromFusedInputs(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		const tokens = shortTargetRows
		rng := rand.New(rand.NewPCG(53, 59))
		mlx.Scoped(func() {
			a, qRows, kvRows := testAttention(rng, 0)
			fused, fallback := testAttentionCaches(a), testAttentionCaches(a)
			defer closeCaches(fused)
			defer closeCaches(fallback)
			b := &batch.Batch{InputIDs: mlx.Zeros(mlx.DTypeInt32, 1, tokens), SeqOffsets: []int32{0}, SeqQueryLens: []int32{tokens}}
			qp, kp, vp := draftTestValues(rng, 1, 1, tokens, qRows), draftTestValues(rng, 1, 1, tokens, kvRows), draftTestValues(rng, 1, 1, tokens, kvRows)
			want := a.attend(qp, kp, vp, mlx.DTypeBFloat16, b, fused[0], fused[1], fused[2], false)
			// The block reads only its first distances.
			a.PositionProjection = a.PositionProjection.Slice(mlx.Slice(), mlx.Slice(0, 1000))
			got := a.attend(qp, kp, vp, mlx.DTypeBFloat16, b, fallback[0], fallback[1], fallback[2], false)
			requireDrift(t, "unfused inputs", got, want, 2e-2)
		})
	})
}
