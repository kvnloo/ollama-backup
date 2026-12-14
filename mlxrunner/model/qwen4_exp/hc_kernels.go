package qwen4_exp

import (
	"math"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlxrunner/nn"
)

// Hyper-connection glue fused around the connection's two projections. Each
// returns nil when the Metal kernel cannot take the inputs, and the caller
// keeps the graph path, which stays the reference.

// hcActivationMetal is the connection's bf16 elementwise chain as MLX computes
// it, with every step's result rounded to bf16.
const hcActivationMetal = mlxSigmoidMetal + `
// mlx_silu is silu(x / count) as the compiled graph computes it in bf16: the
// divide, the sigmoid and the product each round to bf16.
template <typename T>
inline T mlx_silu(T x, float count) {
    T a = T(float(x) / count);
    return T(float(a) * float(mlx_sigmoid<T>(float(a))));
}
`

// hcStreamRows checks the flat stream layout before sizing the grid. The
// output shape keeps the leading dimensions, so a matching total size alone
// cannot establish how many rows the kernel can write.
func hcStreamRows(x *mlx.Array, streams, hidden int) int {
	if x.NumDims() != 2 && x.NumDims() != 3 || streams < 1 || hidden < 1 ||
		streams > math.MaxInt32/hidden || x.Dim(-1) != streams*hidden {
		return 0
	}
	return x.Size() / (streams * hidden)
}

// hcUpMix is the connection's up projection with its stream mix folded into
// the epilogue: x [B, L, inputs] in BF16 against an MXFP8 weight [streams *
// hidden, inputs] whose output column s * hidden + j gates stream s of normed
// [B, L, streams*hidden], so branch holds sum(normed * sigmoid(mix)) /
// streams per row and hidden offset, as hcMix computes from a materialized
// mix. It returns x's shape with the last dimension replaced by hidden, in
// BF16, or nil when the Metal kernel cannot take the inputs: the kernel reads
// the rows flat, which the caller's reshape used to materialize.
func hcUpMix(l nn.LinearLayer, x, normed *mlx.Array, streams, hidden int, count float32) *mlx.Array {
	q := mxfp8Linear(l)
	if q == nil || normed.DType() != mlx.DTypeBFloat16 {
		return nil
	}
	rows := mxfp8ProjectionShape(x, q.Weight, q.Scales, 32, 32)
	if rows == 0 || hcStreamRows(normed, streams, hidden) != rows || hidden%8 != 0 ||
		streams > mxfp8MMAMaxSimdgroups || q.Weight.Dim(0) != streams*hidden {
		return nil
	}
	// One threadgroup per 8 hidden columns, its streams SIMD groups the
	// streams' mix tiles of those columns: the same geometry as the plain up
	// projection's launch, so the fold costs no occupancy.
	out, ok := hcUpMixKernel.ApplyMetal(mlx.KernelLaunch{
		Inputs: []*mlx.Array{x, q.Weight, q.Scales, normed},
		DTypes: []mlx.KernelDTypeArg{{Name: "T", DType: mlx.DTypeBFloat16}},
		Ints: []mlx.KernelIntArg{
			{Name: "Rank", Value: x.NumDims()},
			{Name: "RowTiles", Value: (rows + 7) / 8},
			{Name: "Inputs", Value: x.Dim(-1)},
			{Name: "Streams", Value: streams},
			{Name: "Hidden", Value: hidden},
			{Name: "CountBits", Value: int(math.Float32bits(count))},
		},
		Outputs:     []mlx.KernelOutput{{Name: "branch", Shape: kernelTailShape(x, hidden), DType: mlx.DTypeBFloat16}},
		Grid:        [3]int{hidden / 8 * 32 * streams, 1, 1},
		ThreadGroup: [3]int{32 * streams, 1, 1},
	})
	if !ok {
		return nil
	}
	return out[0]
}

var hcUpMixKernel = mlx.NewKernel(mlx.KernelSpec{
	Name:    "qwen4_exp_hc_up_mix",
	Inputs:  []string{"x", "weight", "scales", "normed"},
	Outputs: []string{"branch"},
	Metal: mlx.KernelSource{Header: mxfp8MMACore + hcActivationMetal, Source: `
uint rows = (Rank == 3) ? uint(x_shape[0]) * uint(x_shape[1]) : uint(x_shape[0]);
uint sg = simdgroup_index_in_threadgroup;
uint hb = threadgroup_position_in_grid.x;
uint tile = sg * (Hidden / 8) + hb;
threadgroup float partial[Streams][RowTiles * 2][32];
float c[RowTiles * 2];
uint fm, fn;
uint lane = thread_index_in_simdgroup;
mxfp8_mma_tile<T, RowTiles, Inputs, Streams * Hidden, 1>(x, rows, weight, scales, tile, sg, lane, partial[0][0], c, fm, fn);
uint j = hb * 8 + fm;
float fcount = as_type<float>(uint(CountBits));
#pragma unroll
for (uint i = 0; i < RowTiles * 2; ++i) {
    uint m = (i / 2) * 8 + fn + (i % 2);
    // The gate rounds to bf16 as the up projection's output would, and each
    // product as the graph's multiply does.
    T gate = mlx_sigmoid<T>(float(T(c[i])));
    T nv = normed[(min(m, rows - 1) * Streams + sg) * Hidden + j];
    partial[sg][i][lane] = float(T(float(nv) * float(gate)));
}
threadgroup_barrier(mem_flags::mem_threadgroup);
// The stream sum accumulates in bf16 like the graph's, each SIMD group
// reducing its share of the row tiles, then divides by the stream count.
for (uint i = sg; i < RowTiles * 2; i += Streams) {
    uint m = (i / 2) * 8 + fn + (i % 2);
    if (m >= rows) {
        continue;
    }
    T sum = T(0.0f);
    for (uint s = 0; s < Streams; ++s) {
        sum = T(float(sum) + partial[s][i][lane]);
    }
    branch[m * Hidden + j] = T(float(sum) / fcount);
}
`},
})

// hcMix is a connection's branch input: the streams of normed
// [B, L, streams*hidden], each gated by sigmoid(mix of the same shape),
// averaged over the S streams. Each step rounds to normed's dtype in the
// graph's order, so the result matches hcUpMix's fused epilogue at any row
// count. It returns [B, L, hidden] in normed's dtype, or nil when the Metal
// kernel cannot take the inputs.
func hcMix(normed, mix *mlx.Array, streams, hidden int) *mlx.Array {
	if !mlx.MetalIsAvailable() {
		return nil
	}
	rows := hcStreamRows(normed, streams, hidden)
	if rows < 1 || hcStreamRows(mix, streams, hidden) != rows {
		return nil
	}
	out, ok := hcMixKernel.ApplyMetal(mlx.KernelLaunch{
		Inputs:      []*mlx.Array{normed, mix},
		DTypes:      []mlx.KernelDTypeArg{{Name: "T", DType: normed.DType()}},
		Ints:        []mlx.KernelIntArg{{Name: "Streams", Value: streams}, {Name: "Hidden", Value: hidden}},
		Outputs:     []mlx.KernelOutput{{Name: "branch", Shape: kernelTailShape(normed, hidden), DType: normed.DType()}},
		Grid:        [3]int{hidden, rows, 1},
		ThreadGroup: [3]int{min(hidden, 256), 1, 1},
	})
	if !ok {
		return nil
	}
	return out[0]
}

var hcMixKernel = mlx.NewKernel(mlx.KernelSpec{
	Name:    "qwen4_exp_hc_mix",
	Inputs:  []string{"normed", "mix"},
	Outputs: []string{"branch"},
	Metal: mlx.KernelSource{Header: mlxSigmoidMetal, Source: `
uint j = thread_position_in_grid.x, row = thread_position_in_grid.y;
if (j >= Hidden) {
    return;
}
T sum = T(0.0f);
for (uint s = 0; s < Streams; ++s) {
    uint i = (row * Streams + s) * Hidden + j;
    T gated = T(float(normed[i]) * float(mlx_sigmoid<T>(float(mix[i]))));
    sum = T(float(sum) + float(gated));
}
branch[row * Hidden + j] = T(float(sum) / float(Streams));
`},
})

// hcInjectRows requires one logit per stream within each packed row.
func hcInjectRows(residual, branch, logits *mlx.Array, streams, hidden, stride, offset int) int {
	if !mlx.MetalIsAvailable() || stride < streams || stride > math.MaxInt32 || offset < 0 || offset > stride-streams {
		return 0
	}
	rows := hcStreamRows(residual, streams, hidden)
	if rows < 1 || branch.Size() != rows*hidden || logits.Size() != rows*stride {
		return 0
	}
	return rows
}

// hcInject adds a branch result back into the residual streams: residual
// [rows, S, H] plus 2*sigmoid(logit/S) times branch [rows, H], where each
// row's S logits sit at logitOffset within packed rows of logitStride
// elements (the connection's packed input projection output).
// hcInject reads the residual [B, L, streams*hidden], branch [B, L, hidden]
// and logits [B, L, logitStride] flat, so the caller passes them as they
// arrive; it returns the residual's shape. streamCount and hidden come as
// parameters, not from the arrays' dimensions.
func hcInject(residual, branch, logits *mlx.Array, streamCount, hidden, logitStride, logitOffset int) *mlx.Array {
	rows := hcInjectRows(residual, branch, logits, streamCount, hidden, logitStride, logitOffset)
	if rows == 0 {
		return nil
	}
	out, ok := hcInjectKernel.ApplyMetal(mlx.KernelLaunch{
		Inputs: []*mlx.Array{residual, branch, logits},
		DTypes: []mlx.KernelDTypeArg{{Name: "T", DType: residual.DType()}},
		Ints: []mlx.KernelIntArg{
			{Name: "Streams", Value: streamCount},
			{Name: "Hidden", Value: hidden},
			{Name: "LogitStride", Value: logitStride},
			{Name: "LogitOffset", Value: logitOffset},
		},
		Outputs:     []mlx.KernelOutput{{Name: "out", Shape: kernelTailShape(residual, streamCount*hidden), DType: residual.DType()}},
		Grid:        [3]int{streamCount * hidden, rows, 1},
		ThreadGroup: [3]int{min(streamCount*hidden, 256), 1, 1},
	})
	if !ok {
		return nil
	}
	return out[0]
}

const hcInjectWeight = `
inline float hc_inject_weight(float logit, float streams) {
    return 2.0f / (1.0f + metal::precise::exp(-logit / streams));
}
`

var hcInjectKernel = mlx.NewKernel(mlx.KernelSpec{
	Name:    "qwen4_exp_hc_inject",
	Inputs:  []string{"residual", "branch", "logits"},
	Outputs: []string{"out"},
	Metal: mlx.KernelSource{Header: hcInjectWeight, Source: `
uint i = thread_position_in_grid.x, row = thread_position_in_grid.y;
if (i >= Streams * Hidden) {
    return;
}
uint s = i / Hidden, j = i % Hidden;
float w = hc_inject_weight(float(logits[row * LogitStride + LogitOffset + s]), float(Streams));
out[row * Streams * Hidden + i] = T(float(residual[row * Streams * Hidden + i]) + w * float(branch[row * Hidden + j]));
`},
})

// hcInjectNorm is hcInject followed by the next connection's stream RMS norm
// over each stream of the injected residual, with weight [S, H] already
// offset by one. It returns the residual and its normalization.
// hcInjectNorm reads the same flat inputs as hcInject and returns both the
// injected residual and its stream norm in the residual's shape.
func hcInjectNorm(residual, branch, logits *mlx.Array, streamCount, hidden, logitStride, logitOffset int, weight *mlx.Array, eps float32) (*mlx.Array, *mlx.Array) {
	rows := hcInjectRows(residual, branch, logits, streamCount, hidden, logitStride, logitOffset)
	const threads = 256
	if rows == 0 || hidden%threads != 0 || weight.Size() != streamCount*hidden {
		return nil, nil
	}
	shape := kernelTailShape(residual, streamCount*hidden)
	out, ok := hcInjectNormKernel.ApplyMetal(mlx.KernelLaunch{
		Inputs: []*mlx.Array{residual, branch, logits, weight},
		DTypes: []mlx.KernelDTypeArg{{Name: "T", DType: residual.DType()}},
		Ints: []mlx.KernelIntArg{
			{Name: "Streams", Value: streamCount},
			{Name: "Hidden", Value: hidden},
			{Name: "LogitStride", Value: logitStride},
			{Name: "LogitOffset", Value: logitOffset},
			{Name: "Threads", Value: threads},
			{Name: "EpsBits", Value: int(math.Float32bits(eps))},
		},
		Outputs: []mlx.KernelOutput{
			{Name: "out", Shape: shape, DType: residual.DType()},
			{Name: "normed", Shape: shape, DType: residual.DType()},
		},
		Grid:        [3]int{threads, streamCount, rows},
		ThreadGroup: [3]int{threads, 1, 1},
	})
	if !ok {
		return nil, nil
	}
	return out[0], out[1]
}

var hcInjectNormKernel = mlx.NewKernel(mlx.KernelSpec{
	Name:    "qwen4_exp_hc_inject_norm",
	Inputs:  []string{"residual", "branch", "logits", "weight"},
	Outputs: []string{"out", "normed"},
	Metal: mlx.KernelSource{Header: hcInjectWeight, Source: `
uint t = thread_index_in_threadgroup;
uint s = threadgroup_position_in_grid.y, row = threadgroup_position_in_grid.z;
constexpr uint per = Hidden / Threads;
uint base = (row * Streams + s) * Hidden;
float w = hc_inject_weight(float(logits[row * LogitStride + LogitOffset + s]), float(Streams));
float v[per];
float square = 0.0f;
for (uint k = 0; k < per; ++k) {
    uint j = k * Threads + t;
    // The norm reads the stored residual, as the unfused path does.
    T stored = T(float(residual[base + j]) + w * float(branch[row * Hidden + j]));
    out[base + j] = stored;
    v[k] = float(stored);
    square += v[k] * v[k];
}
threadgroup float partial[32];
square = simd_sum(square);
if (thread_index_in_simdgroup == 0) {
    partial[simdgroup_index_in_threadgroup] = square;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
if (simdgroup_index_in_threadgroup == 0) {
    float total = thread_index_in_simdgroup < Threads / 32 ? partial[thread_index_in_simdgroup] : 0.0f;
    total = simd_sum(total);
    if (thread_index_in_simdgroup == 0) {
        partial[0] = total;
    }
}
threadgroup_barrier(mem_flags::mem_threadgroup);
float invRMS = metal::precise::rsqrt(partial[0] / float(Hidden) + as_type<float>(uint(EpsBits)));
for (uint k = 0; k < per; ++k) {
    uint j = k * Threads + t;
    normed[base + j] = T(v[k] * invRMS * float(weight[s * Hidden + j]));
}
`},
})
