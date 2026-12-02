#include <cuda_fp16.h>
#include <stdint.h>

using uint = unsigned int;
constexpr uint warp = 32;
constexpr uint threads = 128;

__device__ float warp_sum(float value) {
    for (uint offset = warp / 2; offset; offset /= 2)
        value += __shfl_down_sync(0xffffffff, value, offset);
    return value;
}

__device__ float block_sum(float value, float *shared) {
    const uint lane = threadIdx.x % warp;
    value = warp_sum(value);
    if (lane == 0) shared[threadIdx.x / warp] = value;
    __syncthreads();
    if (threadIdx.x == 0) {
        value = 0;
        for (uint i = 0; i < blockDim.x / warp; ++i) value += shared[i];
        shared[0] = value;
    }
    __syncthreads();
    value = shared[0];
    __syncthreads();
    return value;
}

__device__ float scalar(const char *row, uint kind, uint column) {
    if (kind == 0) return reinterpret_cast<const float *>(row)[column];
    if (kind == 1) return __half2float(reinterpret_cast<const __half *>(row)[column]);
    return __uint_as_float(uint(reinterpret_cast<const uint16_t *>(row)[column]) << 16);
}

__device__ size_t row_bytes(uint kind, uint width) {
    return kind == 3 ? size_t(width / 32) * 34 : size_t(width) * (kind == 0 ? 4 : 2);
}

__device__ float q8_scale(const char *block) {
    return __half2float(*reinterpret_cast<const __half *>(block));
}

// Compact word-aligned planes, matching KIND_Q{4,5,6}_K in weights.rs.
enum : uint { kind_q4k = 10, kind_q5k = 11, kind_q6k = 12 };
template <uint kind>
constexpr bool k_quant = kind == kind_q4k || kind == kind_q5k || kind == kind_q6k;

template <uint kind>
constexpr uint k_group_width = kind == kind_q6k ? 16 : 32;

struct KRow {
    const uint *low;
    const uint *high;
    const char *scales;
    const __half *bases;
};

template <uint kind>
__device__ __forceinline__ KRow k_row(const char *weights, uint width, uint stored, uint row) {
    constexpr uint high_bytes = kind == kind_q4k ? 0 : kind == kind_q5k ? 32 : 64;
    const size_t blocks = size_t(stored) * (width / 256);
    const size_t first = size_t(row) * (width / 256);
    const char *high = weights + blocks * 128;
    const char *scales = high + blocks * high_bytes;
    return {
        reinterpret_cast<const uint *>(weights + first * 128),
        reinterpret_cast<const uint *>(high + first * high_bytes),
        scales + first * 16,
        kind == kind_q6k ? reinterpret_cast<const __half *>(scales + blocks * 16) + first : nullptr
    };
}

struct KScale {
    float scale;
    float minimum;
};

template <uint kind>
__device__ __forceinline__ KScale k_scale(KRow row, uint group) {
    if constexpr (kind == kind_q6k) {
        const float d = __half2float(__ldg(row.bases + group / 16));
        return {d * __ldg(reinterpret_cast<const signed char *>(row.scales) + group), 0.0f};
    } else {
        const uint4 meta = __ldg(reinterpret_cast<const uint4 *>(row.scales) + group / 8);
        const uint g = group % 8;
        const uint upper = meta.w >> (2 * g);
        const uint scale = ((meta.y >> (4 * g)) & 15) | ((upper & 3) << 4);
        const uint minimum = ((meta.z >> (4 * g)) & 15) | ((upper >> 12) & 48);
        return {
            __half2float(__ushort_as_half(static_cast<uint16_t>(meta.x))) * scale,
            __half2float(__ushort_as_half(static_cast<uint16_t>(meta.x >> 16))) * minimum
        };
    }
}

template <uint kind>
__device__ __forceinline__ int2 k_codes(uint low, uint high, uint chunk) {
    constexpr uint nibbles = 0x0f0f0f0f;
    uint a = low & nibbles, b = (low >> 4) & nibbles;
    if constexpr (kind != kind_q4k) {
        constexpr uint bits = kind == kind_q6k ? 2 : 1;
        constexpr uint mask = kind == kind_q6k ? 0x03030303 : 0x01010101;
        high >>= (chunk % (k_group_width<kind> / 8)) * (2 * bits);
        a |= (high & mask) << 4;
        b |= ((high >> bits) & mask) << 4;
    }
    if constexpr (kind == kind_q6k) {
        // Subtract 32 in each byte without borrowing across byte boundaries.
        a = ((a | 0x80808080u) - 0x20202020u) ^ 0x80808080u;
        b = ((b | 0x80808080u) - 0x20202020u) ^ 0x80808080u;
    }
    return make_int2(static_cast<int>(a), static_cast<int>(b));
}

template <uint kind>
__device__ __forceinline__ int2 k_load_codes(KRow row, uint chunk) {
    const uint high = kind == kind_q4k ? 0 : __ldg(row.high + chunk / (k_group_width<kind> / 8));
    return k_codes<kind>(__ldg(row.low + chunk), high, chunk);
}

// Match the CPU decoder's FP32 rounding before using the weight in a dot.
// The build disables FMA contraction.
template <uint kind>
__device__ __forceinline__ float k_value(int codes, uint byte, KScale params) {
    const float value = params.scale * static_cast<signed char>(codes >> (8 * byte));
    if constexpr (kind == kind_q6k) return value;
    return value - params.minimum;
}

template <uint kind>
__device__ __forceinline__ float k_embedding(const char *weights, uint width, uint stored,
                                             uint id, uint column) {
    const KRow row = k_row<kind>(weights, width, stored, id);
    const int2 codes = k_load_codes<kind>(row, column / 8);
    const KScale params = k_scale<kind>(row, column / k_group_width<kind>);
    return k_value<kind>(column % 8 < 4 ? codes.x : codes.y, column % 4, params);
}

extern "C" __global__ void embedding(const char *weights, const uint *ids, float *out,
                                     uint kind, uint width, uint stored) {
    const uint channel = blockIdx.x * blockDim.x + threadIdx.x;
    if (channel >= width) return;
    const uint id = ids[blockIdx.y];
    float weight;
    switch (kind) {
    case kind_q4k: weight = k_embedding<kind_q4k>(weights, width, stored, id, channel); break;
    case kind_q5k: weight = k_embedding<kind_q5k>(weights, width, stored, id, channel); break;
    case kind_q6k: weight = k_embedding<kind_q6k>(weights, width, stored, id, channel); break;
    default:
        const char *row = weights + size_t(id) * row_bytes(kind, width);
        const char *block = row + size_t(channel / warp) * 34;
        weight = kind == 3 ? q8_scale(block) * static_cast<signed char>(block[2 + channel % warp])
                           : scalar(row, kind, channel);
    }
    out[size_t(blockIdx.y) * width + channel] = weight;
}

// One warp per row, reusing each loaded weight for up to four prefill tokens.
template <uint tile>
__device__ void project(const char *weights, const float *input, float *out,
                        uint kind, uint width, uint rows, uint batch, float cap) {
    const uint row_id = (blockIdx.x * blockDim.x + threadIdx.x) / warp;
    if (row_id >= rows) return;
    const uint lane = threadIdx.x % warp;
    const uint token = blockIdx.y * tile;
    const char *row = weights + size_t(row_id) * row_bytes(kind, width);
    float sums[tile] = {};
    for (uint column = lane; column < width; column += warp) {
        float weight;
        if (kind == 3) {
            const char *block = row + size_t(column / warp) * 34;
            const float scale = __shfl_sync(0xffffffff, lane == 0 ? q8_scale(block) : 0.0f, 0);
            weight = scale * static_cast<signed char>(block[2 + lane]);
        } else {
            weight = scalar(row, kind, column);
        }
        #pragma unroll
        for (uint i = 0; i < tile; ++i)
            if (token + i < batch) sums[i] += weight * input[size_t(token + i) * width + column];
    }
    #pragma unroll
    for (uint i = 0; i < tile; ++i) {
        const float sum = warp_sum(sums[i]);
        if (lane == 0 && token + i < batch)
            out[size_t(token + i) * rows + row_id] = cap == 0 ? sum : cap * tanhf(sum / cap);
    }
}

extern "C" __global__ void matvec(const char *weights, const float *input, float *out,
                                  uint kind, uint width, uint rows, uint batch, float cap) {
    project<1>(weights, input, out, kind, width, rows, batch, cap);
}

extern "C" __global__ void matbatch(const char *weights, const float *input, float *out,
                                    uint kind, uint width, uint rows, uint batch, float cap) {
    project<4>(weights, input, out, kind, width, rows, batch, cap);
}

template <uint kind, uint tile>
__device__ void project_k(const char *weights, const float *input, float *out, uint width,
                          uint stored, uint rows, uint batch, float cap) {
    const uint row_id = (blockIdx.x * blockDim.x + threadIdx.x) / warp;
    if (row_id >= rows) return;
    const uint lane = threadIdx.x % warp;
    const uint token = blockIdx.y * tile;
    constexpr uint chunks_per_group = k_group_width<kind> / 8;
    constexpr uint groups = warp / chunks_per_group;
    const uint group = lane / chunks_per_group;
    const KRow row = k_row<kind>(weights, width, stored, row_id);
    float sums[tile] = {};
    // Each step loads 32 contiguous words; the first lanes load and decode one
    // scale and (when present) one high-bit word per sub-block, then broadcast.
    // K-quant rows are a whole number of 256-value super-blocks.
    for (uint base = 0; base < width / 8; base += warp) {
        const uint chunk = base + lane;
        const uint low = __ldg(row.low + chunk);
        uint high = 0;
        KScale params = {};
        if (lane < groups) {
            const uint sub = base / chunks_per_group + lane;
            params = k_scale<kind>(row, sub);
            if constexpr (kind != kind_q4k) high = __ldg(row.high + sub);
        }
        params.scale = __shfl_sync(0xffffffff, params.scale, group);
        if constexpr (kind != kind_q6k)
            params.minimum = __shfl_sync(0xffffffff, params.minimum, group);
        if constexpr (kind != kind_q4k) high = __shfl_sync(0xffffffff, high, group);
        const int2 codes = k_codes<kind>(low, high, chunk);
        float w[8];
        #pragma unroll
        for (uint j = 0; j < 4; ++j) {
            w[j] = k_value<kind>(codes.x, j, params);
            w[4 + j] = k_value<kind>(codes.y, j, params);
        }
        #pragma unroll
        for (uint i = 0; i < tile; ++i) {
            if (token + i < batch) {
                const auto *x =
                    reinterpret_cast<const float4 *>(input + size_t(token + i) * width) + 2 * chunk;
                const float4 a = __ldg(x), b = __ldg(x + 1);
                sums[i] += ((w[0] * a.x + w[1] * a.y) + (w[2] * a.z + w[3] * a.w)) +
                           ((w[4] * b.x + w[5] * b.y) + (w[6] * b.z + w[7] * b.w));
            }
        }
    }
    #pragma unroll
    for (uint i = 0; i < tile; ++i) {
        const float sum = warp_sum(sums[i]);
        if (lane == 0 && token + i < batch)
            out[size_t(token + i) * rows + row_id] = cap == 0 ? sum : cap * tanhf(sum / cap);
    }
}

#define K_ENTRY(name, kind, tile)                                                             \
    extern "C" __global__ void name(const char *weights, const float *input, float *out,       \
                                    uint width, uint stored, uint rows, uint batch, float cap) { \
        project_k<kind, tile>(weights, input, out, width, stored, rows, batch, cap);             \
    }
K_ENTRY(matvec_q4k, kind_q4k, 1)
K_ENTRY(matbatch_q4k, kind_q4k, 4)
K_ENTRY(matvec_q5k, kind_q5k, 1)
K_ENTRY(matbatch_q5k, kind_q5k, 4)
K_ENTRY(matvec_q6k, kind_q6k, 1)
K_ENTRY(matbatch_q6k, kind_q6k, 4)

// One block per row for unquantized matrices with few rows (the router has 128, the
// loop controllers' down projection 64). With one warp per row, those launch too few
// warps to keep memory busy. Each thread accumulates in the same order for every tile
// size, so decode and prefill rows match bit for bit. Expects grid.x == rows.
template <uint tile>
__device__ void project_wide(const char *weights, const float *input, float *out,
                             uint kind, uint width, uint rows, uint batch, float cap) {
    __shared__ float reduce[32];
    const uint row_id = blockIdx.x;
    const uint token = blockIdx.y * tile;
    const char *row = weights + size_t(row_id) * row_bytes(kind, width);
    float sums[tile] = {};
    for (uint column = threadIdx.x; column < width; column += blockDim.x) {
        const float weight = scalar(row, kind, column);
        #pragma unroll
        for (uint i = 0; i < tile; ++i)
            if (token + i < batch) sums[i] += weight * input[size_t(token + i) * width + column];
    }
    #pragma unroll
    for (uint i = 0; i < tile; ++i) {
        const float sum = block_sum(sums[i], reduce);
        if (threadIdx.x == 0 && token + i < batch)
            out[size_t(token + i) * rows + row_id] = cap == 0 ? sum : cap * tanhf(sum / cap);
    }
}

// An F32 matrix stored column-major (kind 7): one thread per output row, so a warp
// reads 32 consecutive floats of each column. Each row sums its columns in order.
extern "C" __global__ void matvec_columns(const float *weights, const float *input, float *out,
                                          uint width, uint rows) {
    const uint row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) return;
    const float *x = input + size_t(blockIdx.y) * width;
    float sum = 0;
    for (uint column = 0; column < width; ++column)
        sum += weights[size_t(column) * rows + row] * x[column];
    out[size_t(blockIdx.y) * rows + row] = sum;
}

// matvec_columns for `columns_tile` tokens per block: each weight load serves every
// token of the tile (one token per block re-read the whole matrix from L2 per token).
// Each output keeps the same single-thread sum over columns in order.
constexpr uint columns_tile = 8;
constexpr uint columns_step = 64;

extern "C" __global__ void matbatch_columns(const float *weights, const float *input,
                                            float *out, uint width, uint rows, uint batch) {
    __shared__ float x[columns_tile][columns_step];
    // The host's COLUMNS_TILE must match: a smaller grid would leave tokens unwritten.
    if (gridDim.y * columns_tile < batch) __trap();
    const uint row = blockIdx.x * blockDim.x + threadIdx.x;
    const uint token = blockIdx.y * columns_tile;
    float sums[columns_tile] = {};
    for (uint base = 0; base < width; base += columns_step) {
        __syncthreads();
        for (uint i = threadIdx.x; i < columns_tile * columns_step; i += blockDim.x) {
            const uint t = i / columns_step, column = base + i % columns_step;
            x[t][i % columns_step] = token + t < batch && column < width
                ? input[size_t(token + t) * width + column] : 0.0f;
        }
        __syncthreads();
        if (row < rows) {
            const uint end = min(columns_step, width - base);
            for (uint c = 0; c < end; ++c) {
                const float weight = weights[size_t(base + c) * rows + row];
                #pragma unroll
                for (uint t = 0; t < columns_tile; ++t) sums[t] += weight * x[t][c];
            }
        }
    }
    if (row >= rows) return;
    #pragma unroll
    for (uint t = 0; t < columns_tile; ++t)
        if (token + t < batch) out[size_t(token + t) * rows + row] = sums[t];
}

// project_wide for 4 tokens and `wide_rows` rows per block: each input load serves every row and
// each weight load every token of the block. All outputs reduce in one pass with
// block_sum's tree (warp_sum, then the warps' partials summed in order from zero), so the
// bits match. Requires blockDim.x == 32 * wide_warps.
constexpr uint wide_rows = 4;
constexpr uint wide_warps = 16;

extern "C" __global__ void matbatch_wide_tiles(const char *weights, const float *input,
                                               float *out, uint kind, uint width, uint rows,
                                               uint batch, float cap) {
    constexpr uint tile = 4;
    __shared__ float partial[wide_warps][wide_rows * tile];
    // The host's WIDE_THREADS and WIDE_ROW_TILE must match: more warps would write past
    // `partial`, a smaller grid would leave rows unwritten.
    if (blockDim.x > wide_warps * warp || gridDim.x * wide_rows < rows) __trap();
    const uint row0 = blockIdx.x * wide_rows;
    const uint token = blockIdx.y * tile;
    float sums[wide_rows][tile] = {};
    for (uint column = threadIdx.x; column < width; column += blockDim.x) {
        float x[tile];
        #pragma unroll
        for (uint i = 0; i < tile; ++i)
            x[i] = token + i < batch ? input[size_t(token + i) * width + column] : 0.0f;
        #pragma unroll
        for (uint r = 0; r < wide_rows; ++r) {
            if (row0 + r < rows) {
                const float weight =
                    scalar(weights + size_t(row0 + r) * row_bytes(kind, width), kind, column);
                #pragma unroll
                for (uint i = 0; i < tile; ++i) sums[r][i] += weight * x[i];
            }
        }
    }
    const uint lane = threadIdx.x % warp;
    #pragma unroll
    for (uint r = 0; r < wide_rows; ++r) {
        #pragma unroll
        for (uint i = 0; i < tile; ++i) {
            const float value = warp_sum(sums[r][i]);
            if (lane == 0) partial[threadIdx.x / warp][r * tile + i] = value;
        }
    }
    __syncthreads();
    if (threadIdx.x >= wide_rows * tile) return;
    const uint r = threadIdx.x / tile, i = threadIdx.x % tile;
    if (row0 + r >= rows || token + i >= batch) return;
    float sum = 0;
    for (uint w = 0; w < blockDim.x / warp; ++w) sum += partial[w][threadIdx.x];
    out[size_t(token + i) * rows + row0 + r] = cap == 0 ? sum : cap * tanhf(sum / cap);
}

extern "C" __global__ void matvec_wide(const char *weights, const float *input, float *out,
                                       uint kind, uint width, uint rows, uint batch, float cap) {
    project_wide<1>(weights, input, out, kind, width, rows, batch, cap);
}


// Q8_0 repacked at load (kind 4): all int8 values row-major, then one fp16 scale per
// 32 values. The original 34-byte blocks are only 2-byte aligned, which forced byte
// loads; here each lane reads 8 contiguous values, so a warp reads 256 contiguous
// bytes per step. Each lane accumulates in the same order for every tile size, so
// decode and prefill rows match bit for bit. Requires width % 128 == 0 (8-value
// steps never cross a 32-value scale block). `stored` is the matrix's full row count, which
// locates the scales; `rows` may be smaller (the LM head skips padded vocabulary rows).
template <uint tile>
__device__ void project_q8r(const char *weights, const float *input, float *out,
                            uint width, uint stored, uint rows, uint batch, float cap) {
    const uint row_id = (blockIdx.x * blockDim.x + threadIdx.x) / warp;
    if (row_id >= rows) return;
    const uint lane = threadIdx.x % warp;
    const uint token = blockIdx.y * tile;
    const int *values = reinterpret_cast<const int *>(weights + size_t(row_id) * width);
    const __half *scales = reinterpret_cast<const __half *>(weights + size_t(stored) * width) +
                           size_t(row_id) * (width / 32);
    float sums[tile] = {};
    // Each lane reads 8 bytes (8 values) per step: with 4-byte loads the large dense
    // projections reached only about 160-170 GB/s. Rows of 1,152 values (expert down)
    // end in a partial step. Every lane keeps the same order for every tile size.
    const uint chunks = width / 8;
    const int2 *pairs = reinterpret_cast<const int2 *>(values);
    #pragma unroll 1
    for (uint chunk = lane; chunk < chunks; chunk += warp) {
        const int2 packed = __ldg(pairs + chunk);
        const float scale = __half2float(__ldg(scales + chunk / 4));
        const float w0 = static_cast<signed char>(packed.x);
        const float w1 = static_cast<signed char>(packed.x >> 8);
        const float w2 = static_cast<signed char>(packed.x >> 16);
        const float w3 = static_cast<signed char>(packed.x >> 24);
        const float w4 = static_cast<signed char>(packed.y);
        const float w5 = static_cast<signed char>(packed.y >> 8);
        const float w6 = static_cast<signed char>(packed.y >> 16);
        const float w7 = static_cast<signed char>(packed.y >> 24);
        #pragma unroll
        for (uint i = 0; i < tile; ++i) {
            if (token + i < batch) {
                const float4 *x =
                    reinterpret_cast<const float4 *>(input + size_t(token + i) * width) + 2 * chunk;
                const float4 a = __ldg(x), c = __ldg(x + 1);
                sums[i] += scale * ((((w0 * a.x + w1 * a.y) + w2 * a.z) + w3 * a.w) +
                                    (((w4 * c.x + w5 * c.y) + w6 * c.z) + w7 * c.w));
            }
        }
    }
    #pragma unroll
    for (uint i = 0; i < tile; ++i) {
        const float sum = warp_sum(sums[i]);
        if (lane == 0 && token + i < batch)
            out[size_t(token + i) * rows + row_id] = cap == 0 ? sum : cap * tanhf(sum / cap);
    }
}

// Batched variant of `project_q8r`: each warp projects `rows_per_warp` consecutive
// rows, so every token's input chunk is loaded once and reused by all of them instead
// of once per row. Each row keeps the same lane order, expression and `warp_sum`
// reduction, so outputs are bit-identical to `matvec_q8r`. Two rows per warp beat
// four (102 registers limit occupancy): DSpark code decode 32.9 against 34.0 tokens/s.
template <uint tile, uint rows_per_warp>
__device__ void project_q8r_rows(const char *weights, const float *input, float *out,
                                 uint width, uint stored, uint rows, uint batch, float cap) {
    const uint warp_id = (blockIdx.x * blockDim.x + threadIdx.x) / warp;
    const uint lane = threadIdx.x % warp;
    const uint first_row = warp_id * rows_per_warp;
    const uint token = blockIdx.y * tile;
    const uint chunks = width / 8;
    float sums[rows_per_warp][tile] = {};
    #pragma unroll 1
    for (uint chunk = lane; chunk < chunks; chunk += warp) {
        float4 a[tile], c[tile];
        #pragma unroll
        for (uint i = 0; i < tile; ++i) {
            if (token + i < batch) {
                const float4 *x =
                    reinterpret_cast<const float4 *>(input + size_t(token + i) * width) + 2 * chunk;
                a[i] = __ldg(x);
                c[i] = __ldg(x + 1);
            }
        }
        #pragma unroll
        for (uint r = 0; r < rows_per_warp; ++r) {
            const uint row_id = first_row + r;
            if (row_id < rows) {
                const int *values =
                    reinterpret_cast<const int *>(weights + size_t(row_id) * width);
                const __half *scales =
                    reinterpret_cast<const __half *>(weights + size_t(stored) * width) +
                    size_t(row_id) * (width / 32);
                const int2 packed = __ldg(reinterpret_cast<const int2 *>(values) + chunk);
                const float scale = __half2float(__ldg(scales + chunk / 4));
                const float w0 = static_cast<signed char>(packed.x);
                const float w1 = static_cast<signed char>(packed.x >> 8);
                const float w2 = static_cast<signed char>(packed.x >> 16);
                const float w3 = static_cast<signed char>(packed.x >> 24);
                const float w4 = static_cast<signed char>(packed.y);
                const float w5 = static_cast<signed char>(packed.y >> 8);
                const float w6 = static_cast<signed char>(packed.y >> 16);
                const float w7 = static_cast<signed char>(packed.y >> 24);
                #pragma unroll
                for (uint i = 0; i < tile; ++i) {
                    if (token + i < batch) {
                        sums[r][i] += scale * ((((w0 * a[i].x + w1 * a[i].y) + w2 * a[i].z) +
                                                w3 * a[i].w) +
                                               (((w4 * c[i].x + w5 * c[i].y) + w6 * c[i].z) +
                                                w7 * c[i].w));
                    }
                }
            }
        }
    }
    // Every lane reaches these reductions, including for rows past `rows` (their sums
    // stay zero), so the shuffles do not see a partially active warp.
    #pragma unroll
    for (uint r = 0; r < rows_per_warp; ++r) {
        const uint row_id = first_row + r;
        #pragma unroll
        for (uint i = 0; i < tile; ++i) {
            const float sum = warp_sum(sums[r][i]);
            if (lane == 0 && row_id < rows && token + i < batch)
                out[size_t(token + i) * rows + row_id] = cap == 0 ? sum : cap * tanhf(sum / cap);
        }
    }
}

extern "C" __global__ void matvec_q8r(const char *weights, const float *input, float *out,
                                      uint width, uint stored, uint rows, uint batch,
                                      float cap) {
    project_q8r<1>(weights, input, out, width, stored, rows, batch, cap);
}

// Two rows per warp, so one input fetch serves both rows.
extern "C" __global__ void matbatch_q8r(const char *weights, const float *input, float *out,
                                        uint width, uint stored, uint rows, uint batch,
                                        float cap) {
    project_q8r_rows<4, 2>(weights, input, out, width, stored, rows, batch, cap);
}

// Up to eight repacked Q8_0 matrices that read the same input, in one launch:
// blockIdx.z picks the matrix. The vector variant runs the single-matrix body and the
// batched variant its two-rows-per-warp body, so outputs are bit-identical to
// separate launches.
constexpr uint max_projections = 8;
struct Projections {
    const char *weights[max_projections];
    float *out[max_projections];
    uint stored[max_projections];
};

#define MULTI_ENTRY(name, tile)                                                                \
    extern "C" __global__ void name(Projections projections, const float *input, uint width, \
                                    uint batch) {                                            \
        const uint z = blockIdx.z;                                                           \
        project_q8r<tile>(projections.weights[z], input, projections.out[z], width,          \
                          projections.stored[z], projections.stored[z], batch, 0.0f);        \
    }
#define MULTI_ROWS_ENTRY(name, tile, rows_per_warp)                                            \
    extern "C" __global__ void name(Projections projections, const float *input, uint width, \
                                    uint batch) {                                            \
        const uint z = blockIdx.z;                                                           \
        project_q8r_rows<tile, rows_per_warp>(                                               \
            projections.weights[z], input, projections.out[z], width,                        \
            projections.stored[z], projections.stored[z], batch, 0.0f);                      \
    }
MULTI_ENTRY(matvec_multi_q8r, 1)
MULTI_ROWS_ENTRY(matbatch_multi_q8r, 4, 2)

// E4M3 as FP16: the sign moves to bit 15 and the other seven bits to bits 7..14, which
// encodes value / 256 exactly (subnormals included). Callers fold the 256 into a scale.
__device__ float e4m3_over_256(uint byte) {
    return __half2float(__ushort_as_half(
        static_cast<unsigned short>(((byte & 0x80u) << 8) | ((byte & 0x7Fu) << 7))));
}

// Native NVFP4 repacked by the host (kind 5): packed values row-major (two per byte, low
// nibble first), then one E4M3 scale byte per 16 values, then one FP32 expert factor
// per row. Each lane reads 4 bytes (8 values) per step; the block dot is scaled per
// block and the factor is applied once per row. Same lane order for every tile size.
template <uint tile>
__device__ void project_nv4r(const char *weights, const float *input, float *out,
                             uint width, uint stored, uint rows, uint batch, float cap) {
    const uint row_id = (blockIdx.x * blockDim.x + threadIdx.x) / warp;
    if (row_id >= rows) return;
    const uint lane = threadIdx.x % warp;
    const uint token = blockIdx.y * tile;
    const uint chunks = width / 8;
    const uint *values = reinterpret_cast<const uint *>(weights + size_t(row_id) * (width / 2));
    const unsigned char *scales = reinterpret_cast<const unsigned char *>(weights) +
                                  size_t(stored) * (width / 2) + size_t(row_id) * (width / 16);
    const float factor = __ldg(reinterpret_cast<const float *>(
        weights + size_t(stored) * (width / 2 + width / 16)) + row_id);
    float sums[tile] = {};
    #pragma unroll 2
    for (uint chunk = lane; chunk < chunks; chunk += warp) {
        const uint packed = __ldg(values + chunk);
        // The weights below are value / 2^14, so the block scale carries the 2^14.
        const float scale = e4m3_over_256(__ldg(scales + chunk / 2)) * (256.0f * 16384.0f);
        float w[8];
        // An E2M1 code's magnitude bits placed in FP16 bits 9..11 (and its sign in bit 15)
        // encode value / 2^14 exactly, subnormal 0.5 included. Scaling by a power of two
        // leaves every product and sum exact relative to decoding the values directly,
        // so results are unchanged.
        #pragma unroll
        for (uint j = 0; j < 8; ++j) {
            const uint code = packed >> (4 * j);
            w[j] = __half2float(__ushort_as_half(
                static_cast<unsigned short>(((code & 0x7u) << 9) | ((code & 0x8u) << 12))));
        }
        #pragma unroll
        for (uint i = 0; i < tile; ++i) {
            if (token + i < batch) {
                const float4 *x =
                    reinterpret_cast<const float4 *>(input + size_t(token + i) * width) + 2 * chunk;
                const float4 a = __ldg(x), b = __ldg(x + 1);
                const float block = (((w[0] * a.x + w[1] * a.y) + (w[2] * a.z + w[3] * a.w)) +
                                     ((w[4] * b.x + w[5] * b.y) + (w[6] * b.z + w[7] * b.w)));
                sums[i] += scale * block;
            }
        }
    }
    #pragma unroll
    for (uint i = 0; i < tile; ++i) {
        const float sum = warp_sum(sums[i]) * factor;
        if (lane == 0 && token + i < batch)
            out[size_t(token + i) * rows + row_id] = cap == 0 ? sum : cap * tanhf(sum / cap);
    }
}

// Four IQ4_NL codes in the low 16 bits become four signed bytes. Permute from
// each half of GGML's kvalues_iq4nl table, then select by each code's bit 3.
// The table lives in registers, with no divergent constant-memory loads.
__device__ uint nl4_lookup4(uint codes) {
    const uint select = codes & 0x7777u;
    const uint lo = __byte_perm(0xbfad9881u, 0xf6eaddcfu, select);
    const uint hi = __byte_perm(0x26190d01u, 0x71594535u, select);
    const uint mask = __byte_perm(0x0000ff00u, 0, (codes >> 3) & 0x1111u);
    return (lo & ~mask) | (hi & mask);
}

__device__ void nl4_unpack(uint packed, float *w) {
    const uint lo = nl4_lookup4(packed), hi = nl4_lookup4(packed >> 16);
    #pragma unroll
    for (uint j = 0; j < 4; ++j) {
        w[j] = static_cast<signed char>(lo >> (8 * j));
        w[4 + j] = static_cast<signed char>(hi >> (8 * j));
    }
}

// Host-repacked IQ4_NL (kind 8): row-major u32s of eight consecutive codes, low
// nibble first, followed by row-major FP16 scales, one per 32 codes. No row factor.
__device__ float nl4_scale(const char *weights, uint width, uint stored, uint row, uint block) {
    const __half *scales = reinterpret_cast<const __half *>(weights + size_t(stored) * (width / 2));
    return __half2float(__ldg(scales + size_t(row) * (width / 32) + block));
}

template <uint tile>
__device__ void project_nl4r(const char *weights, const float *input, float *out,
                             uint width, uint stored, uint rows, uint batch, float cap) {
    const uint row_id = (blockIdx.x * blockDim.x + threadIdx.x) / warp;
    if (row_id >= rows) return;
    const uint lane = threadIdx.x % warp;
    const uint token = blockIdx.y * tile;
    const uint chunks = width / 8;
    const uint *values = reinterpret_cast<const uint *>(weights + size_t(row_id) * (width / 2));
    float sums[tile] = {};
    for (uint base = 0; base < chunks; base += warp) {
        const uint chunk = base + lane;
        const bool valid = chunk < chunks;
        const bool leader = lane % 4 == 0 && valid;
        float w[8];
        nl4_unpack(valid ? __ldg(values + chunk) : 0, w);
        const float scale = leader ? nl4_scale(weights, width, stored, row_id, chunk / 4) : 0.0f;
        #pragma unroll
        for (uint i = 0; i < tile; ++i) {
            if (token + i < batch) {
                float dot = 0.0f;
                if (valid) {
                    const float4 *x = reinterpret_cast<const float4 *>(
                        input + size_t(token + i) * width) + 2 * chunk;
                    const float4 a = __ldg(x), b = __ldg(x + 1);
                    dot = ((w[0] * a.x + w[1] * a.y) + (w[2] * a.z + w[3] * a.w)) +
                          ((w[4] * b.x + w[5] * b.y) + (w[6] * b.z + w[7] * b.w));
                }
                // Four coalesced lane loads per block. The leader scales the block
                // dot once, after reducing it in the same order for every tile size.
                dot += __shfl_down_sync(0xffffffff, dot, 1, 4);
                dot += __shfl_down_sync(0xffffffff, dot, 2, 4);
                if (leader) sums[i] += scale * dot;
            }
        }
    }
    #pragma unroll
    for (uint i = 0; i < tile; ++i) {
        const float sum = warp_sum(sums[i]);
        if (lane == 0 && token + i < batch)
            out[size_t(token + i) * rows + row_id] = cap == 0 ? sum : cap * tanhf(sum / cap);
    }
}

// Compact IQ expert layouts (kinds 13–16): FP32 row factors, row-major packed
// block payloads, then row-major FP16 block scales. See cuda/weights.rs.
enum : uint { kind_iq2xxs = 13, kind_iq2xs = 14, kind_iq2s = 15, kind_iq3xxs = 16 };
template <uint kind>
constexpr bool iq_expert = kind >= kind_iq2xxs && kind <= kind_iq3xxs;

// Lookup tables from ggml/src/ggml-common.h in ggml-org/llama.cpp (MIT).
// Source revision: 671b25ad2d9df945af67d59d0131d5ad65bfd0ff.
// Grid words store magnitudes from the least significant byte first.
//
// MIT License
//
// Copyright (c) 2023-2026 The ggml authors
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.
// Divergent indices use Pascal's read-only cache. Per-CTA staging would copy
// up to 8 KiB and add a barrier for just a few rows, with random shared-bank
// accesses after the copy.
__device__ static const uint64_t iq2xxs_grid[256] = {
    0x0808080808080808ULL, 0x080808080808082bULL, 0x0808080808081919ULL, 0x0808080808082b08ULL,
    0x0808080808082b2bULL, 0x0808080808190819ULL, 0x0808080808191908ULL, 0x08080808082b0808ULL,
    0x08080808082b082bULL, 0x08080808082b2b08ULL, 0x08080808082b2b2bULL, 0x0808080819080819ULL,
    0x0808080819081908ULL, 0x0808080819190808ULL, 0x0808080819192b08ULL, 0x08080808192b0819ULL,
    0x08080808192b1908ULL, 0x080808082b080808ULL, 0x080808082b08082bULL, 0x080808082b082b2bULL,
    0x080808082b2b082bULL, 0x0808081908080819ULL, 0x0808081908081908ULL, 0x0808081908190808ULL,
    0x0808081908191919ULL, 0x0808081919080808ULL, 0x080808192b081908ULL, 0x080808192b192b08ULL,
    0x0808082b08080808ULL, 0x0808082b0808082bULL, 0x0808082b082b082bULL, 0x0808082b2b08082bULL,
    0x0808190808080819ULL, 0x0808190808081908ULL, 0x0808190808190808ULL, 0x08081908082b0819ULL,
    0x08081908082b1908ULL, 0x0808190819080808ULL, 0x080819081908082bULL, 0x0808190819082b08ULL,
    0x08081908192b0808ULL, 0x080819082b080819ULL, 0x080819082b081908ULL, 0x080819082b190808ULL,
    0x080819082b2b1908ULL, 0x0808191908080808ULL, 0x080819190808082bULL, 0x0808191908082b08ULL,
    0x08081919082b0808ULL, 0x080819191908192bULL, 0x08081919192b2b19ULL, 0x080819192b080808ULL,
    0x080819192b190819ULL, 0x0808192b08082b19ULL, 0x0808192b08190808ULL, 0x0808192b19080808ULL,
    0x0808192b2b081908ULL, 0x0808192b2b2b1908ULL, 0x08082b0808080808ULL, 0x08082b0808081919ULL,
    0x08082b0808082b08ULL, 0x08082b0808191908ULL, 0x08082b08082b2b08ULL, 0x08082b0819080819ULL,
    0x08082b0819081908ULL, 0x08082b0819190808ULL, 0x08082b081919082bULL, 0x08082b082b082b08ULL,
    0x08082b1908081908ULL, 0x08082b1919080808ULL, 0x08082b2b0808082bULL, 0x08082b2b08191908ULL,
    0x0819080808080819ULL, 0x0819080808081908ULL, 0x0819080808190808ULL, 0x08190808082b0819ULL,
    0x0819080819080808ULL, 0x08190808192b0808ULL, 0x081908082b081908ULL, 0x081908082b190808ULL,
    0x081908082b191919ULL, 0x0819081908080808ULL, 0x0819081908082b08ULL, 0x08190819082b0808ULL,
    0x0819081919190808ULL, 0x0819081919192b2bULL, 0x081908192b080808ULL, 0x0819082b082b1908ULL,
    0x0819082b19081919ULL, 0x0819190808080808ULL, 0x0819190808082b08ULL, 0x08191908082b0808ULL,
    0x08191908082b1919ULL, 0x0819190819082b19ULL, 0x081919082b080808ULL, 0x0819191908192b08ULL,
    0x08191919192b082bULL, 0x0819192b08080808ULL, 0x0819192b0819192bULL, 0x08192b0808080819ULL,
    0x08192b0808081908ULL, 0x08192b0808190808ULL, 0x08192b0819080808ULL, 0x08192b082b080819ULL,
    0x08192b1908080808ULL, 0x08192b1908081919ULL, 0x08192b192b2b0808ULL, 0x08192b2b19190819ULL,
    0x082b080808080808ULL, 0x082b08080808082bULL, 0x082b080808082b2bULL, 0x082b080819081908ULL,
    0x082b0808192b0819ULL, 0x082b08082b080808ULL, 0x082b08082b08082bULL, 0x082b0819082b2b19ULL,
    0x082b081919082b08ULL, 0x082b082b08080808ULL, 0x082b082b0808082bULL, 0x082b190808080819ULL,
    0x082b190808081908ULL, 0x082b190808190808ULL, 0x082b190819080808ULL, 0x082b19081919192bULL,
    0x082b191908080808ULL, 0x082b191919080819ULL, 0x082b1919192b1908ULL, 0x082b192b2b190808ULL,
    0x082b2b0808082b08ULL, 0x082b2b08082b0808ULL, 0x082b2b082b191908ULL, 0x082b2b2b19081908ULL,
    0x1908080808080819ULL, 0x1908080808081908ULL, 0x1908080808190808ULL, 0x1908080808192b08ULL,
    0x19080808082b0819ULL, 0x19080808082b1908ULL, 0x1908080819080808ULL, 0x1908080819082b08ULL,
    0x190808081919192bULL, 0x19080808192b0808ULL, 0x190808082b080819ULL, 0x190808082b081908ULL,
    0x190808082b190808ULL, 0x1908081908080808ULL, 0x19080819082b0808ULL, 0x19080819192b0819ULL,
    0x190808192b080808ULL, 0x190808192b081919ULL, 0x1908082b08080819ULL, 0x1908082b08190808ULL,
    0x1908082b19082b08ULL, 0x1908082b1919192bULL, 0x1908082b192b2b08ULL, 0x1908190808080808ULL,
    0x1908190808082b08ULL, 0x19081908082b0808ULL, 0x190819082b080808ULL, 0x190819082b192b19ULL,
    0x190819190819082bULL, 0x19081919082b1908ULL, 0x1908192b08080808ULL, 0x19082b0808080819ULL,
    0x19082b0808081908ULL, 0x19082b0808190808ULL, 0x19082b0819080808ULL, 0x19082b0819081919ULL,
    0x19082b1908080808ULL, 0x19082b1919192b08ULL, 0x19082b19192b0819ULL, 0x19082b192b08082bULL,
    0x19082b2b19081919ULL, 0x19082b2b2b190808ULL, 0x1919080808080808ULL, 0x1919080808082b08ULL,
    0x1919080808190819ULL, 0x1919080808192b19ULL, 0x19190808082b0808ULL, 0x191908082b080808ULL,
    0x191908082b082b08ULL, 0x1919081908081908ULL, 0x191908191908082bULL, 0x191908192b2b1908ULL,
    0x1919082b2b190819ULL, 0x191919082b190808ULL, 0x191919082b19082bULL, 0x1919191908082b2bULL,
    0x1919192b08080819ULL, 0x1919192b19191908ULL, 0x19192b0808080808ULL, 0x19192b0808190819ULL,
    0x19192b0808192b19ULL, 0x19192b08192b1908ULL, 0x19192b1919080808ULL, 0x19192b2b08082b08ULL,
    0x192b080808081908ULL, 0x192b080808190808ULL, 0x192b080819080808ULL, 0x192b0808192b2b08ULL,
    0x192b081908080808ULL, 0x192b081919191919ULL, 0x192b082b08192b08ULL, 0x192b082b192b0808ULL,
    0x192b190808080808ULL, 0x192b190808081919ULL, 0x192b191908190808ULL, 0x192b19190819082bULL,
    0x192b19192b081908ULL, 0x192b2b081908082bULL, 0x2b08080808080808ULL, 0x2b0808080808082bULL,
    0x2b08080808082b2bULL, 0x2b08080819080819ULL, 0x2b0808082b08082bULL, 0x2b08081908081908ULL,
    0x2b08081908192b08ULL, 0x2b08081919080808ULL, 0x2b08082b08190819ULL, 0x2b08190808080819ULL,
    0x2b08190808081908ULL, 0x2b08190808190808ULL, 0x2b08190808191919ULL, 0x2b08190819080808ULL,
    0x2b081908192b0808ULL, 0x2b08191908080808ULL, 0x2b0819191908192bULL, 0x2b0819192b191908ULL,
    0x2b08192b08082b19ULL, 0x2b08192b19080808ULL, 0x2b08192b192b0808ULL, 0x2b082b080808082bULL,
    0x2b082b1908081908ULL, 0x2b082b2b08190819ULL, 0x2b19080808081908ULL, 0x2b19080808190808ULL,
    0x2b190808082b1908ULL, 0x2b19080819080808ULL, 0x2b1908082b2b0819ULL, 0x2b1908190819192bULL,
    0x2b1908192b080808ULL, 0x2b19082b19081919ULL, 0x2b19190808080808ULL, 0x2b191908082b082bULL,
    0x2b19190819081908ULL, 0x2b19191919190819ULL, 0x2b192b082b080819ULL, 0x2b192b19082b0808ULL,
    0x2b2b08080808082bULL, 0x2b2b080819190808ULL, 0x2b2b08082b081919ULL, 0x2b2b081908082b19ULL,
    0x2b2b082b08080808ULL, 0x2b2b190808192b08ULL, 0x2b2b2b0819190808ULL, 0x2b2b2b1908081908ULL,
};

__device__ static const uint64_t iq2xs_grid[512] = {
    0x0808080808080808ULL, 0x080808080808082bULL, 0x0808080808081919ULL, 0x0808080808082b08ULL,
    0x0808080808082b2bULL, 0x0808080808190819ULL, 0x0808080808191908ULL, 0x080808080819192bULL,
    0x0808080808192b19ULL, 0x08080808082b0808ULL, 0x08080808082b082bULL, 0x08080808082b1919ULL,
    0x08080808082b2b08ULL, 0x0808080819080819ULL, 0x0808080819081908ULL, 0x080808081908192bULL,
    0x0808080819082b19ULL, 0x0808080819190808ULL, 0x080808081919082bULL, 0x0808080819191919ULL,
    0x0808080819192b08ULL, 0x08080808192b0819ULL, 0x08080808192b1908ULL, 0x080808082b080808ULL,
    0x080808082b08082bULL, 0x080808082b081919ULL, 0x080808082b082b08ULL, 0x080808082b190819ULL,
    0x080808082b191908ULL, 0x080808082b192b19ULL, 0x080808082b2b0808ULL, 0x0808081908080819ULL,
    0x0808081908081908ULL, 0x080808190808192bULL, 0x0808081908082b19ULL, 0x0808081908190808ULL,
    0x080808190819082bULL, 0x0808081908191919ULL, 0x0808081908192b08ULL, 0x0808081908192b2bULL,
    0x08080819082b0819ULL, 0x08080819082b1908ULL, 0x0808081919080808ULL, 0x080808191908082bULL,
    0x0808081919081919ULL, 0x0808081919082b08ULL, 0x0808081919190819ULL, 0x0808081919191908ULL,
    0x08080819192b0808ULL, 0x08080819192b2b08ULL, 0x080808192b080819ULL, 0x080808192b081908ULL,
    0x080808192b190808ULL, 0x0808082b08080808ULL, 0x0808082b0808082bULL, 0x0808082b08081919ULL,
    0x0808082b08082b08ULL, 0x0808082b08190819ULL, 0x0808082b08191908ULL, 0x0808082b082b0808ULL,
    0x0808082b19080819ULL, 0x0808082b19081908ULL, 0x0808082b19190808ULL, 0x0808082b19191919ULL,
    0x0808082b2b080808ULL, 0x0808082b2b082b2bULL, 0x0808190808080819ULL, 0x0808190808081908ULL,
    0x080819080808192bULL, 0x0808190808082b19ULL, 0x0808190808190808ULL, 0x080819080819082bULL,
    0x0808190808191919ULL, 0x0808190808192b08ULL, 0x08081908082b0819ULL, 0x08081908082b1908ULL,
    0x0808190819080808ULL, 0x080819081908082bULL, 0x0808190819081919ULL, 0x0808190819082b08ULL,
    0x0808190819190819ULL, 0x0808190819191908ULL, 0x080819081919192bULL, 0x08081908192b0808ULL,
    0x080819082b080819ULL, 0x080819082b081908ULL, 0x080819082b190808ULL, 0x0808191908080808ULL,
    0x080819190808082bULL, 0x0808191908081919ULL, 0x0808191908082b08ULL, 0x0808191908190819ULL,
    0x0808191908191908ULL, 0x08081919082b0808ULL, 0x0808191919080819ULL, 0x0808191919081908ULL,
    0x0808191919190808ULL, 0x08081919192b0819ULL, 0x080819192b080808ULL, 0x0808192b08080819ULL,
    0x0808192b08081908ULL, 0x0808192b08190808ULL, 0x0808192b082b192bULL, 0x0808192b19080808ULL,
    0x0808192b1908082bULL, 0x0808192b2b081908ULL, 0x08082b0808080808ULL, 0x08082b080808082bULL,
    0x08082b0808081919ULL, 0x08082b0808082b08ULL, 0x08082b0808082b2bULL, 0x08082b0808190819ULL,
    0x08082b0808191908ULL, 0x08082b08082b0808ULL, 0x08082b08082b1919ULL, 0x08082b0819080819ULL,
    0x08082b0819081908ULL, 0x08082b0819190808ULL, 0x08082b0819192b08ULL, 0x08082b082b080808ULL,
    0x08082b082b2b0808ULL, 0x08082b082b2b2b2bULL, 0x08082b1908080819ULL, 0x08082b1908081908ULL,
    0x08082b1908190808ULL, 0x08082b1919080808ULL, 0x08082b192b080819ULL, 0x08082b192b082b19ULL,
    0x08082b2b08080808ULL, 0x08082b2b082b0808ULL, 0x08082b2b082b2b08ULL, 0x08082b2b2b19192bULL,
    0x08082b2b2b2b0808ULL, 0x0819080808080819ULL, 0x0819080808081908ULL, 0x081908080808192bULL,
    0x0819080808082b19ULL, 0x0819080808190808ULL, 0x081908080819082bULL, 0x0819080808191919ULL,
    0x0819080808192b08ULL, 0x08190808082b0819ULL, 0x08190808082b1908ULL, 0x0819080819080808ULL,
    0x081908081908082bULL, 0x0819080819081919ULL, 0x0819080819082b08ULL, 0x0819080819190819ULL,
    0x0819080819191908ULL, 0x08190808192b0808ULL, 0x08190808192b2b2bULL, 0x081908082b080819ULL,
    0x081908082b081908ULL, 0x081908082b190808ULL, 0x0819081908080808ULL, 0x081908190808082bULL,
    0x0819081908081919ULL, 0x0819081908082b08ULL, 0x0819081908190819ULL, 0x0819081908191908ULL,
    0x08190819082b0808ULL, 0x0819081919080819ULL, 0x0819081919081908ULL, 0x0819081919190808ULL,
    0x081908192b080808ULL, 0x081908192b191908ULL, 0x081908192b19192bULL, 0x0819082b08080819ULL,
    0x0819082b08081908ULL, 0x0819082b0808192bULL, 0x0819082b08190808ULL, 0x0819082b19080808ULL,
    0x0819082b192b0808ULL, 0x0819190808080808ULL, 0x081919080808082bULL, 0x0819190808081919ULL,
    0x0819190808082b08ULL, 0x0819190808190819ULL, 0x0819190808191908ULL, 0x08191908082b0808ULL,
    0x0819190819080819ULL, 0x0819190819081908ULL, 0x0819190819082b19ULL, 0x0819190819190808ULL,
    0x08191908192b1908ULL, 0x081919082b080808ULL, 0x0819191908080819ULL, 0x0819191908081908ULL,
    0x0819191908190808ULL, 0x0819191919080808ULL, 0x0819192b08080808ULL, 0x0819192b08191908ULL,
    0x0819192b19082b19ULL, 0x08192b0808080819ULL, 0x08192b0808081908ULL, 0x08192b0808190808ULL,
    0x08192b080819082bULL, 0x08192b0819080808ULL, 0x08192b0819191908ULL, 0x08192b082b08192bULL,
    0x08192b1908080808ULL, 0x08192b1908081919ULL, 0x08192b19192b192bULL, 0x08192b2b19190819ULL,
    0x08192b2b2b2b2b19ULL, 0x082b080808080808ULL, 0x082b08080808082bULL, 0x082b080808081919ULL,
    0x082b080808082b08ULL, 0x082b080808082b2bULL, 0x082b080808190819ULL, 0x082b080808191908ULL,
    0x082b0808082b0808ULL, 0x082b080819080819ULL, 0x082b080819081908ULL, 0x082b080819190808ULL,
    0x082b08082b080808ULL, 0x082b08082b2b0808ULL, 0x082b081908080819ULL, 0x082b081908081908ULL,
    0x082b081908190808ULL, 0x082b081919080808ULL, 0x082b081919082b08ULL, 0x082b0819192b1919ULL,
    0x082b082b08080808ULL, 0x082b082b082b082bULL, 0x082b082b2b080808ULL, 0x082b082b2b2b2b08ULL,
    0x082b190808080819ULL, 0x082b190808081908ULL, 0x082b190808190808ULL, 0x082b1908082b2b19ULL,
    0x082b190819080808ULL, 0x082b191908080808ULL, 0x082b191919080819ULL, 0x082b19191919082bULL,
    0x082b19192b192b19ULL, 0x082b192b08080819ULL, 0x082b192b08192b2bULL, 0x082b192b2b2b192bULL,
    0x082b2b0808080808ULL, 0x082b2b0808082b08ULL, 0x082b2b0808082b2bULL, 0x082b2b08082b0808ULL,
    0x082b2b0819191919ULL, 0x082b2b082b082b08ULL, 0x082b2b082b2b082bULL, 0x082b2b19192b2b08ULL,
    0x082b2b192b190808ULL, 0x082b2b2b08082b08ULL, 0x082b2b2b082b0808ULL, 0x082b2b2b2b08082bULL,
    0x082b2b2b2b082b08ULL, 0x082b2b2b2b082b2bULL, 0x1908080808080819ULL, 0x1908080808081908ULL,
    0x190808080808192bULL, 0x1908080808082b19ULL, 0x1908080808190808ULL, 0x190808080819082bULL,
    0x1908080808191919ULL, 0x1908080808192b08ULL, 0x19080808082b0819ULL, 0x19080808082b1908ULL,
    0x1908080819080808ULL, 0x190808081908082bULL, 0x1908080819081919ULL, 0x1908080819082b08ULL,
    0x1908080819082b2bULL, 0x1908080819190819ULL, 0x1908080819191908ULL, 0x19080808192b0808ULL,
    0x19080808192b1919ULL, 0x190808082b080819ULL, 0x190808082b081908ULL, 0x190808082b190808ULL,
    0x1908081908080808ULL, 0x190808190808082bULL, 0x1908081908081919ULL, 0x1908081908082b08ULL,
    0x1908081908190819ULL, 0x1908081908191908ULL, 0x19080819082b0808ULL, 0x1908081919080819ULL,
    0x1908081919081908ULL, 0x1908081919190808ULL, 0x190808192b080808ULL, 0x190808192b081919ULL,
    0x190808192b2b082bULL, 0x1908082b08080819ULL, 0x1908082b08081908ULL, 0x1908082b08190808ULL,
    0x1908082b0819082bULL, 0x1908082b082b2b19ULL, 0x1908082b19080808ULL, 0x1908190808080808ULL,
    0x190819080808082bULL, 0x1908190808081919ULL, 0x1908190808082b08ULL, 0x1908190808190819ULL,
    0x1908190808191908ULL, 0x1908190808192b19ULL, 0x19081908082b0808ULL, 0x1908190819080819ULL,
    0x1908190819081908ULL, 0x1908190819190808ULL, 0x190819082b080808ULL, 0x190819082b191908ULL,
    0x1908191908080819ULL, 0x1908191908081908ULL, 0x1908191908190808ULL, 0x19081919082b1908ULL,
    0x1908191919080808ULL, 0x190819192b192b2bULL, 0x1908192b08080808ULL, 0x1908192b08082b2bULL,
    0x1908192b19081908ULL, 0x1908192b19190808ULL, 0x19082b0808080819ULL, 0x19082b0808081908ULL,
    0x19082b0808190808ULL, 0x19082b0819080808ULL, 0x19082b0819081919ULL, 0x19082b0819191908ULL,
    0x19082b08192b082bULL, 0x19082b1908080808ULL, 0x19082b1908190819ULL, 0x19082b1919081908ULL,
    0x19082b1919190808ULL, 0x19082b19192b2b19ULL, 0x19082b2b08081908ULL, 0x1919080808080808ULL,
    0x191908080808082bULL, 0x1919080808081919ULL, 0x1919080808082b08ULL, 0x1919080808190819ULL,
    0x1919080808191908ULL, 0x19190808082b0808ULL, 0x19190808082b2b08ULL, 0x1919080819080819ULL,
    0x1919080819081908ULL, 0x1919080819190808ULL, 0x191908082b080808ULL, 0x1919081908080819ULL,
    0x1919081908081908ULL, 0x1919081908190808ULL, 0x1919081908191919ULL, 0x1919081919080808ULL,
    0x191908191908082bULL, 0x1919082b08080808ULL, 0x1919082b19081908ULL, 0x1919082b2b2b2b2bULL,
    0x1919190808080819ULL, 0x1919190808081908ULL, 0x1919190808190808ULL, 0x19191908082b0819ULL,
    0x1919190819080808ULL, 0x19191908192b0808ULL, 0x191919082b080819ULL, 0x191919082b2b0819ULL,
    0x1919191908080808ULL, 0x1919191908082b08ULL, 0x191919192b080808ULL, 0x191919192b082b08ULL,
    0x1919192b082b0819ULL, 0x1919192b192b2b08ULL, 0x1919192b2b2b0819ULL, 0x19192b0808080808ULL,
    0x19192b0808191908ULL, 0x19192b0819080819ULL, 0x19192b0819190808ULL, 0x19192b082b192b19ULL,
    0x19192b1908192b2bULL, 0x19192b1919080808ULL, 0x19192b191908082bULL, 0x19192b2b2b081919ULL,
    0x192b080808080819ULL, 0x192b080808081908ULL, 0x192b080808190808ULL, 0x192b080819080808ULL,
    0x192b080819191908ULL, 0x192b0808192b082bULL, 0x192b08082b08192bULL, 0x192b08082b2b2b19ULL,
    0x192b081908080808ULL, 0x192b082b082b1908ULL, 0x192b082b19082b2bULL, 0x192b082b2b19082bULL,
    0x192b190808080808ULL, 0x192b19080819192bULL, 0x192b191908190808ULL, 0x192b191919080808ULL,
    0x192b191919081919ULL, 0x192b19192b2b1908ULL, 0x192b2b0808080819ULL, 0x192b2b08192b2b2bULL,
    0x192b2b19082b1919ULL, 0x192b2b2b0808192bULL, 0x192b2b2b19191908ULL, 0x192b2b2b192b082bULL,
    0x2b08080808080808ULL, 0x2b0808080808082bULL, 0x2b08080808081919ULL, 0x2b08080808082b08ULL,
    0x2b08080808190819ULL, 0x2b08080808191908ULL, 0x2b080808082b0808ULL, 0x2b080808082b2b2bULL,
    0x2b08080819080819ULL, 0x2b08080819081908ULL, 0x2b08080819190808ULL, 0x2b0808082b080808ULL,
    0x2b0808082b08082bULL, 0x2b0808082b2b2b08ULL, 0x2b0808082b2b2b2bULL, 0x2b08081908080819ULL,
    0x2b08081908081908ULL, 0x2b0808190808192bULL, 0x2b08081908190808ULL, 0x2b08081919080808ULL,
    0x2b08081919190819ULL, 0x2b08081919192b19ULL, 0x2b08082b08080808ULL, 0x2b08082b082b0808ULL,
    0x2b08082b2b080808ULL, 0x2b08082b2b08082bULL, 0x2b08082b2b2b0808ULL, 0x2b08082b2b2b2b08ULL,
    0x2b08190808080819ULL, 0x2b08190808081908ULL, 0x2b08190808190808ULL, 0x2b0819080819082bULL,
    0x2b08190808191919ULL, 0x2b08190819080808ULL, 0x2b081908192b0808ULL, 0x2b0819082b082b19ULL,
    0x2b08191908080808ULL, 0x2b08191919081908ULL, 0x2b0819192b2b1919ULL, 0x2b08192b08192b08ULL,
    0x2b08192b192b2b2bULL, 0x2b082b0808080808ULL, 0x2b082b0808082b08ULL, 0x2b082b08082b1919ULL,
    0x2b082b0819192b2bULL, 0x2b082b082b080808ULL, 0x2b082b082b08082bULL, 0x2b082b082b2b2b08ULL,
    0x2b082b190808192bULL, 0x2b082b2b082b082bULL, 0x2b082b2b2b080808ULL, 0x2b082b2b2b082b08ULL,
    0x2b082b2b2b19192bULL, 0x2b082b2b2b2b2b08ULL, 0x2b19080808080819ULL, 0x2b19080808081908ULL,
    0x2b19080808190808ULL, 0x2b19080819080808ULL, 0x2b1908081919192bULL, 0x2b1908082b081908ULL,
    0x2b19081908080808ULL, 0x2b190819082b082bULL, 0x2b190819192b1908ULL, 0x2b19082b1919192bULL,
    0x2b19082b2b082b19ULL, 0x2b19190808080808ULL, 0x2b19190808081919ULL, 0x2b19190819081908ULL,
    0x2b19190819190808ULL, 0x2b19190819192b08ULL, 0x2b191919082b2b19ULL, 0x2b1919192b190808ULL,
    0x2b1919192b19082bULL, 0x2b19192b19080819ULL, 0x2b192b0819190819ULL, 0x2b192b082b2b192bULL,
    0x2b192b1919082b19ULL, 0x2b192b2b08191919ULL, 0x2b192b2b192b0808ULL, 0x2b2b080808080808ULL,
    0x2b2b08080808082bULL, 0x2b2b080808082b08ULL, 0x2b2b080808082b2bULL, 0x2b2b0808082b0808ULL,
    0x2b2b0808082b2b2bULL, 0x2b2b08082b2b0808ULL, 0x2b2b081919190819ULL, 0x2b2b081919192b19ULL,
    0x2b2b08192b2b192bULL, 0x2b2b082b08080808ULL, 0x2b2b082b0808082bULL, 0x2b2b082b08082b08ULL,
    0x2b2b082b082b2b2bULL, 0x2b2b082b2b080808ULL, 0x2b2b082b2b2b0808ULL, 0x2b2b190819080808ULL,
    0x2b2b19082b191919ULL, 0x2b2b192b192b1919ULL, 0x2b2b192b2b192b08ULL, 0x2b2b2b0808082b2bULL,
    0x2b2b2b08082b0808ULL, 0x2b2b2b08082b082bULL, 0x2b2b2b08082b2b08ULL, 0x2b2b2b082b2b0808ULL,
    0x2b2b2b082b2b2b08ULL, 0x2b2b2b1908081908ULL, 0x2b2b2b192b081908ULL, 0x2b2b2b192b08192bULL,
    0x2b2b2b2b082b2b08ULL, 0x2b2b2b2b082b2b2bULL, 0x2b2b2b2b2b190819ULL, 0x2b2b2b2b2b2b2b2bULL,
};

__device__ static const uint64_t iq2s_grid[1024] = {
    0x0808080808080808ULL, 0x080808080808082bULL, 0x0808080808081919ULL, 0x0808080808082b08ULL,
    0x0808080808082b2bULL, 0x0808080808190819ULL, 0x0808080808191908ULL, 0x080808080819192bULL,
    0x0808080808192b19ULL, 0x08080808082b0808ULL, 0x08080808082b082bULL, 0x08080808082b1919ULL,
    0x08080808082b2b08ULL, 0x0808080819080819ULL, 0x0808080819081908ULL, 0x080808081908192bULL,
    0x0808080819082b19ULL, 0x0808080819190808ULL, 0x080808081919082bULL, 0x0808080819191919ULL,
    0x0808080819192b08ULL, 0x08080808192b0819ULL, 0x08080808192b1908ULL, 0x08080808192b192bULL,
    0x08080808192b2b19ULL, 0x080808082b080808ULL, 0x080808082b08082bULL, 0x080808082b081919ULL,
    0x080808082b082b08ULL, 0x080808082b190819ULL, 0x080808082b191908ULL, 0x080808082b2b0808ULL,
    0x080808082b2b1919ULL, 0x080808082b2b2b2bULL, 0x0808081908080819ULL, 0x0808081908081908ULL,
    0x080808190808192bULL, 0x0808081908082b19ULL, 0x0808081908190808ULL, 0x080808190819082bULL,
    0x0808081908191919ULL, 0x0808081908192b08ULL, 0x08080819082b0819ULL, 0x08080819082b1908ULL,
    0x0808081919080808ULL, 0x080808191908082bULL, 0x0808081919081919ULL, 0x0808081919082b08ULL,
    0x0808081919190819ULL, 0x0808081919191908ULL, 0x080808191919192bULL, 0x0808081919192b19ULL,
    0x08080819192b0808ULL, 0x08080819192b1919ULL, 0x08080819192b2b08ULL, 0x080808192b080819ULL,
    0x080808192b081908ULL, 0x080808192b190808ULL, 0x080808192b19082bULL, 0x080808192b191919ULL,
    0x080808192b2b0819ULL, 0x080808192b2b1908ULL, 0x0808082b08080808ULL, 0x0808082b0808082bULL,
    0x0808082b08081919ULL, 0x0808082b08082b08ULL, 0x0808082b08190819ULL, 0x0808082b08191908ULL,
    0x0808082b082b0808ULL, 0x0808082b082b2b2bULL, 0x0808082b19080819ULL, 0x0808082b19081908ULL,
    0x0808082b1908192bULL, 0x0808082b19082b19ULL, 0x0808082b19190808ULL, 0x0808082b19191919ULL,
    0x0808082b2b080808ULL, 0x0808082b2b081919ULL, 0x0808082b2b082b2bULL, 0x0808082b2b191908ULL,
    0x0808082b2b2b082bULL, 0x0808190808080819ULL, 0x0808190808081908ULL, 0x080819080808192bULL,
    0x0808190808082b19ULL, 0x0808190808190808ULL, 0x080819080819082bULL, 0x0808190808191919ULL,
    0x0808190808192b08ULL, 0x08081908082b0819ULL, 0x08081908082b1908ULL, 0x08081908082b192bULL,
    0x08081908082b2b19ULL, 0x0808190819080808ULL, 0x080819081908082bULL, 0x0808190819081919ULL,
    0x0808190819082b08ULL, 0x0808190819082b2bULL, 0x0808190819190819ULL, 0x0808190819191908ULL,
    0x080819081919192bULL, 0x0808190819192b19ULL, 0x08081908192b0808ULL, 0x08081908192b082bULL,
    0x08081908192b1919ULL, 0x080819082b080819ULL, 0x080819082b081908ULL, 0x080819082b08192bULL,
    0x080819082b082b19ULL, 0x080819082b190808ULL, 0x080819082b191919ULL, 0x080819082b192b08ULL,
    0x080819082b2b0819ULL, 0x080819082b2b1908ULL, 0x0808191908080808ULL, 0x080819190808082bULL,
    0x0808191908081919ULL, 0x0808191908082b08ULL, 0x0808191908082b2bULL, 0x0808191908190819ULL,
    0x0808191908191908ULL, 0x080819190819192bULL, 0x0808191908192b19ULL, 0x08081919082b0808ULL,
    0x08081919082b1919ULL, 0x08081919082b2b08ULL, 0x0808191919080819ULL, 0x0808191919081908ULL,
    0x080819191908192bULL, 0x0808191919082b19ULL, 0x0808191919190808ULL, 0x080819191919082bULL,
    0x0808191919191919ULL, 0x0808191919192b08ULL, 0x08081919192b0819ULL, 0x08081919192b1908ULL,
    0x080819192b080808ULL, 0x080819192b08082bULL, 0x080819192b081919ULL, 0x080819192b082b08ULL,
    0x080819192b190819ULL, 0x080819192b191908ULL, 0x080819192b2b0808ULL, 0x0808192b08080819ULL,
    0x0808192b08081908ULL, 0x0808192b0808192bULL, 0x0808192b08082b19ULL, 0x0808192b08190808ULL,
    0x0808192b08191919ULL, 0x0808192b19080808ULL, 0x0808192b19081919ULL, 0x0808192b19082b08ULL,
    0x0808192b19190819ULL, 0x0808192b19191908ULL, 0x0808192b192b0808ULL, 0x0808192b2b080819ULL,
    0x0808192b2b081908ULL, 0x0808192b2b190808ULL, 0x08082b0808080808ULL, 0x08082b080808082bULL,
    0x08082b0808081919ULL, 0x08082b0808082b08ULL, 0x08082b0808190819ULL, 0x08082b0808191908ULL,
    0x08082b080819192bULL, 0x08082b0808192b19ULL, 0x08082b08082b0808ULL, 0x08082b08082b1919ULL,
    0x08082b08082b2b2bULL, 0x08082b0819080819ULL, 0x08082b0819081908ULL, 0x08082b081908192bULL,
    0x08082b0819082b19ULL, 0x08082b0819190808ULL, 0x08082b081919082bULL, 0x08082b0819191919ULL,
    0x08082b0819192b08ULL, 0x08082b08192b0819ULL, 0x08082b08192b1908ULL, 0x08082b082b080808ULL,
    0x08082b082b081919ULL, 0x08082b082b191908ULL, 0x08082b082b2b2b2bULL, 0x08082b1908080819ULL,
    0x08082b1908081908ULL, 0x08082b1908190808ULL, 0x08082b190819082bULL, 0x08082b1908191919ULL,
    0x08082b1908192b08ULL, 0x08082b19082b0819ULL, 0x08082b1919080808ULL, 0x08082b1919081919ULL,
    0x08082b1919082b08ULL, 0x08082b1919190819ULL, 0x08082b1919191908ULL, 0x08082b19192b0808ULL,
    0x08082b192b080819ULL, 0x08082b192b190808ULL, 0x08082b2b08080808ULL, 0x08082b2b08190819ULL,
    0x08082b2b08191908ULL, 0x08082b2b082b082bULL, 0x08082b2b082b2b08ULL, 0x08082b2b082b2b2bULL,
    0x08082b2b19190808ULL, 0x08082b2b2b192b19ULL, 0x0819080808080819ULL, 0x0819080808081908ULL,
    0x081908080808192bULL, 0x0819080808082b19ULL, 0x0819080808190808ULL, 0x081908080819082bULL,
    0x0819080808191919ULL, 0x0819080808192b08ULL, 0x08190808082b0819ULL, 0x08190808082b1908ULL,
    0x08190808082b192bULL, 0x0819080819080808ULL, 0x081908081908082bULL, 0x0819080819081919ULL,
    0x0819080819082b08ULL, 0x0819080819190819ULL, 0x0819080819191908ULL, 0x081908081919192bULL,
    0x0819080819192b19ULL, 0x08190808192b0808ULL, 0x08190808192b082bULL, 0x08190808192b1919ULL,
    0x08190808192b2b08ULL, 0x081908082b080819ULL, 0x081908082b081908ULL, 0x081908082b08192bULL,
    0x081908082b190808ULL, 0x081908082b191919ULL, 0x081908082b192b08ULL, 0x081908082b2b0819ULL,
    0x081908082b2b1908ULL, 0x0819081908080808ULL, 0x081908190808082bULL, 0x0819081908081919ULL,
    0x0819081908082b08ULL, 0x0819081908082b2bULL, 0x0819081908190819ULL, 0x0819081908191908ULL,
    0x081908190819192bULL, 0x0819081908192b19ULL, 0x08190819082b0808ULL, 0x08190819082b082bULL,
    0x08190819082b1919ULL, 0x08190819082b2b08ULL, 0x0819081919080819ULL, 0x0819081919081908ULL,
    0x081908191908192bULL, 0x0819081919082b19ULL, 0x0819081919190808ULL, 0x081908191919082bULL,
    0x0819081919191919ULL, 0x0819081919192b08ULL, 0x08190819192b0819ULL, 0x08190819192b1908ULL,
    0x081908192b080808ULL, 0x081908192b08082bULL, 0x081908192b081919ULL, 0x081908192b082b08ULL,
    0x081908192b190819ULL, 0x081908192b191908ULL, 0x0819082b08080819ULL, 0x0819082b08081908ULL,
    0x0819082b08082b19ULL, 0x0819082b08190808ULL, 0x0819082b08191919ULL, 0x0819082b082b0819ULL,
    0x0819082b082b1908ULL, 0x0819082b19080808ULL, 0x0819082b19081919ULL, 0x0819082b19190819ULL,
    0x0819082b19191908ULL, 0x0819082b2b080819ULL, 0x0819082b2b081908ULL, 0x0819082b2b190808ULL,
    0x0819190808080808ULL, 0x081919080808082bULL, 0x0819190808081919ULL, 0x0819190808082b08ULL,
    0x0819190808190819ULL, 0x0819190808191908ULL, 0x081919080819192bULL, 0x0819190808192b19ULL,
    0x08191908082b0808ULL, 0x08191908082b1919ULL, 0x08191908082b2b08ULL, 0x0819190819080819ULL,
    0x0819190819081908ULL, 0x081919081908192bULL, 0x0819190819082b19ULL, 0x0819190819190808ULL,
    0x081919081919082bULL, 0x0819190819191919ULL, 0x0819190819192b08ULL, 0x08191908192b0819ULL,
    0x08191908192b1908ULL, 0x081919082b080808ULL, 0x081919082b08082bULL, 0x081919082b081919ULL,
    0x081919082b082b08ULL, 0x081919082b190819ULL, 0x081919082b191908ULL, 0x081919082b2b0808ULL,
    0x0819191908080819ULL, 0x0819191908081908ULL, 0x081919190808192bULL, 0x0819191908082b19ULL,
    0x0819191908190808ULL, 0x081919190819082bULL, 0x0819191908191919ULL, 0x0819191908192b08ULL,
    0x08191919082b0819ULL, 0x08191919082b1908ULL, 0x0819191919080808ULL, 0x081919191908082bULL,
    0x0819191919081919ULL, 0x0819191919082b08ULL, 0x0819191919190819ULL, 0x0819191919191908ULL,
    0x08191919192b0808ULL, 0x081919192b080819ULL, 0x081919192b081908ULL, 0x081919192b190808ULL,
    0x0819192b08080808ULL, 0x0819192b08081919ULL, 0x0819192b08082b08ULL, 0x0819192b08190819ULL,
    0x0819192b08191908ULL, 0x0819192b082b0808ULL, 0x0819192b19080819ULL, 0x0819192b19081908ULL,
    0x0819192b19190808ULL, 0x0819192b2b080808ULL, 0x0819192b2b2b2b2bULL, 0x08192b0808080819ULL,
    0x08192b0808081908ULL, 0x08192b080808192bULL, 0x08192b0808082b19ULL, 0x08192b0808190808ULL,
    0x08192b0808191919ULL, 0x08192b0808192b08ULL, 0x08192b08082b0819ULL, 0x08192b0819080808ULL,
    0x08192b081908082bULL, 0x08192b0819081919ULL, 0x08192b0819082b08ULL, 0x08192b0819190819ULL,
    0x08192b0819191908ULL, 0x08192b08192b0808ULL, 0x08192b082b080819ULL, 0x08192b082b081908ULL,
    0x08192b1908080808ULL, 0x08192b190808082bULL, 0x08192b1908081919ULL, 0x08192b1908082b08ULL,
    0x08192b1908190819ULL, 0x08192b1908191908ULL, 0x08192b19082b0808ULL, 0x08192b1919080819ULL,
    0x08192b1919081908ULL, 0x08192b1919190808ULL, 0x08192b19192b2b19ULL, 0x08192b192b2b082bULL,
    0x08192b2b08081908ULL, 0x08192b2b08190808ULL, 0x08192b2b19080808ULL, 0x08192b2b1919192bULL,
    0x082b080808080808ULL, 0x082b08080808082bULL, 0x082b080808081919ULL, 0x082b080808082b08ULL,
    0x082b080808190819ULL, 0x082b080808191908ULL, 0x082b08080819192bULL, 0x082b080808192b19ULL,
    0x082b0808082b0808ULL, 0x082b0808082b1919ULL, 0x082b0808082b2b2bULL, 0x082b080819080819ULL,
    0x082b080819081908ULL, 0x082b080819190808ULL, 0x082b08081919082bULL, 0x082b080819191919ULL,
    0x082b0808192b1908ULL, 0x082b08082b080808ULL, 0x082b08082b082b2bULL, 0x082b08082b191908ULL,
    0x082b08082b2b2b2bULL, 0x082b081908080819ULL, 0x082b081908081908ULL, 0x082b081908190808ULL,
    0x082b08190819082bULL, 0x082b081908191919ULL, 0x082b0819082b0819ULL, 0x082b081919080808ULL,
    0x082b08191908082bULL, 0x082b081919081919ULL, 0x082b081919190819ULL, 0x082b081919191908ULL,
    0x082b0819192b0808ULL, 0x082b08192b080819ULL, 0x082b08192b081908ULL, 0x082b08192b190808ULL,
    0x082b082b08080808ULL, 0x082b082b08082b2bULL, 0x082b082b082b082bULL, 0x082b082b082b2b08ULL,
    0x082b082b082b2b2bULL, 0x082b082b19081908ULL, 0x082b082b19190808ULL, 0x082b082b2b082b08ULL,
    0x082b082b2b082b2bULL, 0x082b082b2b2b2b08ULL, 0x082b190808080819ULL, 0x082b190808081908ULL,
    0x082b19080808192bULL, 0x082b190808082b19ULL, 0x082b190808190808ULL, 0x082b190808191919ULL,
    0x082b190808192b08ULL, 0x082b1908082b0819ULL, 0x082b1908082b1908ULL, 0x082b190819080808ULL,
    0x082b19081908082bULL, 0x082b190819081919ULL, 0x082b190819082b08ULL, 0x082b190819190819ULL,
    0x082b190819191908ULL, 0x082b1908192b0808ULL, 0x082b19082b080819ULL, 0x082b19082b081908ULL,
    0x082b19082b190808ULL, 0x082b191908080808ULL, 0x082b191908081919ULL, 0x082b191908082b08ULL,
    0x082b191908190819ULL, 0x082b191908191908ULL, 0x082b1919082b0808ULL, 0x082b191919080819ULL,
    0x082b191919081908ULL, 0x082b191919190808ULL, 0x082b1919192b192bULL, 0x082b19192b080808ULL,
    0x082b192b08080819ULL, 0x082b192b08081908ULL, 0x082b192b08190808ULL, 0x082b192b19080808ULL,
    0x082b192b19192b19ULL, 0x082b2b0808080808ULL, 0x082b2b0808081919ULL, 0x082b2b0808190819ULL,
    0x082b2b0808191908ULL, 0x082b2b0819080819ULL, 0x082b2b0819081908ULL, 0x082b2b0819190808ULL,
    0x082b2b082b082b2bULL, 0x082b2b082b2b2b2bULL, 0x082b2b1908080819ULL, 0x082b2b1908081908ULL,
    0x082b2b1908190808ULL, 0x082b2b192b191919ULL, 0x082b2b2b08082b2bULL, 0x082b2b2b082b082bULL,
    0x082b2b2b192b1908ULL, 0x082b2b2b2b082b08ULL, 0x082b2b2b2b082b2bULL, 0x1908080808080819ULL,
    0x1908080808081908ULL, 0x190808080808192bULL, 0x1908080808082b19ULL, 0x1908080808190808ULL,
    0x190808080819082bULL, 0x1908080808191919ULL, 0x1908080808192b08ULL, 0x1908080808192b2bULL,
    0x19080808082b0819ULL, 0x19080808082b1908ULL, 0x19080808082b192bULL, 0x1908080819080808ULL,
    0x190808081908082bULL, 0x1908080819081919ULL, 0x1908080819082b08ULL, 0x1908080819082b2bULL,
    0x1908080819190819ULL, 0x1908080819191908ULL, 0x190808081919192bULL, 0x1908080819192b19ULL,
    0x19080808192b0808ULL, 0x19080808192b082bULL, 0x19080808192b1919ULL, 0x190808082b080819ULL,
    0x190808082b081908ULL, 0x190808082b190808ULL, 0x190808082b191919ULL, 0x190808082b192b08ULL,
    0x190808082b2b0819ULL, 0x190808082b2b1908ULL, 0x1908081908080808ULL, 0x190808190808082bULL,
    0x1908081908081919ULL, 0x1908081908082b08ULL, 0x1908081908190819ULL, 0x1908081908191908ULL,
    0x190808190819192bULL, 0x1908081908192b19ULL, 0x19080819082b0808ULL, 0x19080819082b082bULL,
    0x19080819082b1919ULL, 0x1908081919080819ULL, 0x1908081919081908ULL, 0x190808191908192bULL,
    0x1908081919082b19ULL, 0x1908081919190808ULL, 0x190808191919082bULL, 0x1908081919191919ULL,
    0x1908081919192b08ULL, 0x19080819192b0819ULL, 0x19080819192b1908ULL, 0x190808192b080808ULL,
    0x190808192b08082bULL, 0x190808192b081919ULL, 0x190808192b082b08ULL, 0x190808192b190819ULL,
    0x190808192b191908ULL, 0x190808192b2b0808ULL, 0x1908082b08080819ULL, 0x1908082b08081908ULL,
    0x1908082b08190808ULL, 0x1908082b0819082bULL, 0x1908082b08191919ULL, 0x1908082b08192b08ULL,
    0x1908082b082b1908ULL, 0x1908082b19080808ULL, 0x1908082b19081919ULL, 0x1908082b19082b08ULL,
    0x1908082b19190819ULL, 0x1908082b19191908ULL, 0x1908082b192b0808ULL, 0x1908082b2b080819ULL,
    0x1908082b2b081908ULL, 0x1908190808080808ULL, 0x190819080808082bULL, 0x1908190808081919ULL,
    0x1908190808082b08ULL, 0x1908190808082b2bULL, 0x1908190808190819ULL, 0x1908190808191908ULL,
    0x190819080819192bULL, 0x1908190808192b19ULL, 0x19081908082b0808ULL, 0x19081908082b082bULL,
    0x19081908082b1919ULL, 0x19081908082b2b08ULL, 0x1908190819080819ULL, 0x1908190819081908ULL,
    0x190819081908192bULL, 0x1908190819082b19ULL, 0x1908190819190808ULL, 0x190819081919082bULL,
    0x1908190819191919ULL, 0x1908190819192b08ULL, 0x19081908192b0819ULL, 0x19081908192b1908ULL,
    0x190819082b080808ULL, 0x190819082b08082bULL, 0x190819082b081919ULL, 0x190819082b082b08ULL,
    0x190819082b190819ULL, 0x190819082b191908ULL, 0x190819082b2b0808ULL, 0x1908191908080819ULL,
    0x1908191908081908ULL, 0x190819190808192bULL, 0x1908191908082b19ULL, 0x1908191908190808ULL,
    0x190819190819082bULL, 0x1908191908191919ULL, 0x1908191908192b08ULL, 0x19081919082b0819ULL,
    0x19081919082b1908ULL, 0x1908191919080808ULL, 0x190819191908082bULL, 0x1908191919081919ULL,
    0x1908191919082b08ULL, 0x1908191919190819ULL, 0x1908191919191908ULL, 0x19081919192b0808ULL,
    0x19081919192b2b2bULL, 0x190819192b080819ULL, 0x190819192b081908ULL, 0x190819192b190808ULL,
    0x1908192b08080808ULL, 0x1908192b0808082bULL, 0x1908192b08081919ULL, 0x1908192b08082b08ULL,
    0x1908192b08190819ULL, 0x1908192b08191908ULL, 0x1908192b082b0808ULL, 0x1908192b19080819ULL,
    0x1908192b19081908ULL, 0x1908192b19190808ULL, 0x1908192b2b080808ULL, 0x1908192b2b2b1919ULL,
    0x19082b0808080819ULL, 0x19082b0808081908ULL, 0x19082b0808082b19ULL, 0x19082b0808190808ULL,
    0x19082b080819082bULL, 0x19082b0808191919ULL, 0x19082b0808192b08ULL, 0x19082b08082b0819ULL,
    0x19082b08082b1908ULL, 0x19082b0819080808ULL, 0x19082b081908082bULL, 0x19082b0819081919ULL,
    0x19082b0819082b08ULL, 0x19082b0819190819ULL, 0x19082b0819191908ULL, 0x19082b08192b0808ULL,
    0x19082b082b081908ULL, 0x19082b082b190808ULL, 0x19082b1908080808ULL, 0x19082b190808082bULL,
    0x19082b1908081919ULL, 0x19082b1908082b08ULL, 0x19082b1908190819ULL, 0x19082b1908191908ULL,
    0x19082b19082b0808ULL, 0x19082b1919080819ULL, 0x19082b1919081908ULL, 0x19082b1919190808ULL,
    0x19082b192b080808ULL, 0x19082b192b19192bULL, 0x19082b2b08080819ULL, 0x19082b2b08081908ULL,
    0x19082b2b08190808ULL, 0x19082b2b19080808ULL, 0x1919080808080808ULL, 0x191908080808082bULL,
    0x1919080808081919ULL, 0x1919080808082b08ULL, 0x1919080808190819ULL, 0x1919080808191908ULL,
    0x191908080819192bULL, 0x1919080808192b19ULL, 0x19190808082b0808ULL, 0x19190808082b082bULL,
    0x19190808082b1919ULL, 0x19190808082b2b08ULL, 0x1919080819080819ULL, 0x1919080819081908ULL,
    0x191908081908192bULL, 0x1919080819082b19ULL, 0x1919080819190808ULL, 0x191908081919082bULL,
    0x1919080819191919ULL, 0x1919080819192b08ULL, 0x19190808192b0819ULL, 0x19190808192b1908ULL,
    0x191908082b080808ULL, 0x191908082b08082bULL, 0x191908082b081919ULL, 0x191908082b082b08ULL,
    0x191908082b190819ULL, 0x191908082b191908ULL, 0x1919081908080819ULL, 0x1919081908081908ULL,
    0x191908190808192bULL, 0x1919081908082b19ULL, 0x1919081908190808ULL, 0x191908190819082bULL,
    0x1919081908191919ULL, 0x1919081908192b08ULL, 0x19190819082b0819ULL, 0x19190819082b1908ULL,
    0x1919081919080808ULL, 0x191908191908082bULL, 0x1919081919081919ULL, 0x1919081919082b08ULL,
    0x1919081919190819ULL, 0x1919081919191908ULL, 0x19190819192b0808ULL, 0x191908192b080819ULL,
    0x191908192b081908ULL, 0x191908192b190808ULL, 0x1919082b08080808ULL, 0x1919082b08081919ULL,
    0x1919082b08082b08ULL, 0x1919082b08190819ULL, 0x1919082b08191908ULL, 0x1919082b082b0808ULL,
    0x1919082b19080819ULL, 0x1919082b19081908ULL, 0x1919082b19190808ULL, 0x1919082b192b2b19ULL,
    0x1919082b2b080808ULL, 0x1919190808080819ULL, 0x1919190808081908ULL, 0x191919080808192bULL,
    0x1919190808082b19ULL, 0x1919190808190808ULL, 0x191919080819082bULL, 0x1919190808191919ULL,
    0x1919190808192b08ULL, 0x19191908082b0819ULL, 0x19191908082b1908ULL, 0x1919190819080808ULL,
    0x191919081908082bULL, 0x1919190819081919ULL, 0x1919190819082b08ULL, 0x1919190819190819ULL,
    0x1919190819191908ULL, 0x19191908192b0808ULL, 0x191919082b080819ULL, 0x191919082b081908ULL,
    0x191919082b190808ULL, 0x1919191908080808ULL, 0x191919190808082bULL, 0x1919191908081919ULL,
    0x1919191908082b08ULL, 0x1919191908190819ULL, 0x1919191908191908ULL, 0x19191919082b0808ULL,
    0x1919191919080819ULL, 0x1919191919081908ULL, 0x1919191919190808ULL, 0x191919192b080808ULL,
    0x1919192b08080819ULL, 0x1919192b08081908ULL, 0x1919192b08190808ULL, 0x1919192b082b192bULL,
    0x1919192b19080808ULL, 0x19192b0808080808ULL, 0x19192b080808082bULL, 0x19192b0808081919ULL,
    0x19192b0808082b08ULL, 0x19192b0808190819ULL, 0x19192b0808191908ULL, 0x19192b08082b0808ULL,
    0x19192b0819080819ULL, 0x19192b0819081908ULL, 0x19192b0819190808ULL, 0x19192b0819192b2bULL,
    0x19192b082b080808ULL, 0x19192b1908080819ULL, 0x19192b1908081908ULL, 0x19192b1908190808ULL,
    0x19192b1919080808ULL, 0x19192b2b08080808ULL, 0x19192b2b08192b19ULL, 0x19192b2b2b081919ULL,
    0x19192b2b2b2b2b08ULL, 0x192b080808080819ULL, 0x192b080808081908ULL, 0x192b08080808192bULL,
    0x192b080808190808ULL, 0x192b08080819082bULL, 0x192b080808191919ULL, 0x192b080808192b08ULL,
    0x192b0808082b0819ULL, 0x192b0808082b1908ULL, 0x192b080819080808ULL, 0x192b080819081919ULL,
    0x192b080819082b08ULL, 0x192b080819190819ULL, 0x192b080819191908ULL, 0x192b0808192b0808ULL,
    0x192b08082b081908ULL, 0x192b08082b190808ULL, 0x192b081908080808ULL, 0x192b08190808082bULL,
    0x192b081908081919ULL, 0x192b081908082b08ULL, 0x192b081908190819ULL, 0x192b081908191908ULL,
    0x192b0819082b0808ULL, 0x192b081919080819ULL, 0x192b081919081908ULL, 0x192b081919190808ULL,
    0x192b08192b080808ULL, 0x192b08192b192b19ULL, 0x192b082b08081908ULL, 0x192b082b08190808ULL,
    0x192b082b19080808ULL, 0x192b082b1919192bULL, 0x192b082b2b2b0819ULL, 0x192b190808080808ULL,
    0x192b190808081919ULL, 0x192b190808082b08ULL, 0x192b190808190819ULL, 0x192b190808191908ULL,
    0x192b1908082b0808ULL, 0x192b190819080819ULL, 0x192b190819081908ULL, 0x192b190819190808ULL,
    0x192b19082b080808ULL, 0x192b191908080819ULL, 0x192b191908081908ULL, 0x192b191908190808ULL,
    0x192b191919080808ULL, 0x192b191919082b2bULL, 0x192b1919192b2b08ULL, 0x192b19192b19082bULL,
    0x192b192b08080808ULL, 0x192b192b2b191908ULL, 0x192b2b0808080819ULL, 0x192b2b0808081908ULL,
    0x192b2b0808190808ULL, 0x192b2b08192b1919ULL, 0x192b2b082b192b08ULL, 0x192b2b1908080808ULL,
    0x192b2b19082b2b2bULL, 0x192b2b2b1908082bULL, 0x192b2b2b2b2b0819ULL, 0x2b08080808080808ULL,
    0x2b0808080808082bULL, 0x2b08080808081919ULL, 0x2b08080808082b08ULL, 0x2b08080808190819ULL,
    0x2b08080808191908ULL, 0x2b08080808192b19ULL, 0x2b080808082b0808ULL, 0x2b080808082b1919ULL,
    0x2b08080819080819ULL, 0x2b08080819081908ULL, 0x2b08080819190808ULL, 0x2b0808081919082bULL,
    0x2b08080819191919ULL, 0x2b08080819192b08ULL, 0x2b080808192b0819ULL, 0x2b0808082b080808ULL,
    0x2b0808082b081919ULL, 0x2b0808082b190819ULL, 0x2b0808082b191908ULL, 0x2b08081908080819ULL,
    0x2b08081908081908ULL, 0x2b08081908082b19ULL, 0x2b08081908190808ULL, 0x2b0808190819082bULL,
    0x2b08081908191919ULL, 0x2b08081908192b08ULL, 0x2b080819082b0819ULL, 0x2b080819082b1908ULL,
    0x2b08081919080808ULL, 0x2b0808191908082bULL, 0x2b08081919081919ULL, 0x2b08081919082b08ULL,
    0x2b08081919190819ULL, 0x2b08081919191908ULL, 0x2b0808192b080819ULL, 0x2b0808192b081908ULL,
    0x2b0808192b190808ULL, 0x2b0808192b2b2b19ULL, 0x2b08082b08080808ULL, 0x2b08082b08081919ULL,
    0x2b08082b08082b2bULL, 0x2b08082b08190819ULL, 0x2b08082b08191908ULL, 0x2b08082b19080819ULL,
    0x2b08082b19081908ULL, 0x2b08082b19190808ULL, 0x2b08190808080819ULL, 0x2b08190808081908ULL,
    0x2b0819080808192bULL, 0x2b08190808082b19ULL, 0x2b08190808190808ULL, 0x2b0819080819082bULL,
    0x2b08190808191919ULL, 0x2b08190808192b08ULL, 0x2b081908082b0819ULL, 0x2b08190819080808ULL,
    0x2b0819081908082bULL, 0x2b08190819081919ULL, 0x2b08190819082b08ULL, 0x2b08190819190819ULL,
    0x2b08190819191908ULL, 0x2b081908192b0808ULL, 0x2b0819082b080819ULL, 0x2b0819082b081908ULL,
    0x2b0819082b190808ULL, 0x2b08191908080808ULL, 0x2b0819190808082bULL, 0x2b08191908081919ULL,
    0x2b08191908082b08ULL, 0x2b08191908190819ULL, 0x2b08191908191908ULL, 0x2b081919082b0808ULL,
    0x2b08191919080819ULL, 0x2b08191919081908ULL, 0x2b08191919190808ULL, 0x2b0819192b080808ULL,
    0x2b0819192b082b2bULL, 0x2b08192b08080819ULL, 0x2b08192b08081908ULL, 0x2b08192b08190808ULL,
    0x2b08192b082b2b19ULL, 0x2b08192b19080808ULL, 0x2b082b0808080808ULL, 0x2b082b0808081919ULL,
    0x2b082b0808190819ULL, 0x2b082b0808191908ULL, 0x2b082b0819080819ULL, 0x2b082b0819081908ULL,
    0x2b082b0819190808ULL, 0x2b082b082b2b082bULL, 0x2b082b1908080819ULL, 0x2b082b1908081908ULL,
    0x2b082b1919080808ULL, 0x2b082b19192b1919ULL, 0x2b082b2b082b082bULL, 0x2b082b2b19192b08ULL,
    0x2b082b2b19192b2bULL, 0x2b082b2b2b08082bULL, 0x2b082b2b2b2b082bULL, 0x2b19080808080819ULL,
    0x2b19080808081908ULL, 0x2b19080808082b19ULL, 0x2b19080808190808ULL, 0x2b1908080819082bULL,
    0x2b19080808191919ULL, 0x2b19080808192b08ULL, 0x2b190808082b1908ULL, 0x2b19080819080808ULL,
    0x2b1908081908082bULL, 0x2b19080819081919ULL, 0x2b19080819082b08ULL, 0x2b19080819190819ULL,
    0x2b19080819191908ULL, 0x2b190808192b0808ULL, 0x2b1908082b080819ULL, 0x2b1908082b081908ULL,
    0x2b1908082b190808ULL, 0x2b19081908080808ULL, 0x2b19081908081919ULL, 0x2b19081908190819ULL,
    0x2b19081908191908ULL, 0x2b19081919080819ULL, 0x2b19081919081908ULL, 0x2b19081919190808ULL,
    0x2b19081919192b2bULL, 0x2b19082b08080819ULL, 0x2b19082b08081908ULL, 0x2b19082b08190808ULL,
    0x2b19082b19080808ULL, 0x2b19082b2b2b192bULL, 0x2b19190808080808ULL, 0x2b1919080808082bULL,
    0x2b19190808081919ULL, 0x2b19190808082b08ULL, 0x2b19190808190819ULL, 0x2b19190808191908ULL,
    0x2b191908082b0808ULL, 0x2b19190819080819ULL, 0x2b19190819081908ULL, 0x2b19190819190808ULL,
    0x2b1919082b080808ULL, 0x2b1919082b19192bULL, 0x2b19191908080819ULL, 0x2b19191908081908ULL,
    0x2b19191908190808ULL, 0x2b19191919080808ULL, 0x2b1919192b192b08ULL, 0x2b1919192b2b0819ULL,
    0x2b19192b08080808ULL, 0x2b19192b1908192bULL, 0x2b19192b192b1908ULL, 0x2b192b0808080819ULL,
    0x2b192b0808081908ULL, 0x2b192b0808190808ULL, 0x2b192b08082b192bULL, 0x2b192b0819080808ULL,
    0x2b192b082b2b2b19ULL, 0x2b192b1908080808ULL, 0x2b192b1919082b19ULL, 0x2b192b191919082bULL,
    0x2b192b2b2b190808ULL, 0x2b2b080808080808ULL, 0x2b2b080808081919ULL, 0x2b2b080808082b2bULL,
    0x2b2b080808191908ULL, 0x2b2b0808082b082bULL, 0x2b2b0808082b2b2bULL, 0x2b2b080819080819ULL,
    0x2b2b080819081908ULL, 0x2b2b080819190808ULL, 0x2b2b08082b2b082bULL, 0x2b2b08082b2b2b2bULL,
    0x2b2b081919080808ULL, 0x2b2b0819192b1919ULL, 0x2b2b082b0808082bULL, 0x2b2b082b08082b2bULL,
    0x2b2b082b082b082bULL, 0x2b2b082b082b2b08ULL, 0x2b2b082b082b2b2bULL, 0x2b2b082b2b08082bULL,
    0x2b2b082b2b082b08ULL, 0x2b2b082b2b082b2bULL, 0x2b2b082b2b2b2b08ULL, 0x2b2b190808080819ULL,
    0x2b2b190808081908ULL, 0x2b2b190808190808ULL, 0x2b2b190819080808ULL, 0x2b2b19082b082b19ULL,
    0x2b2b19082b2b1908ULL, 0x2b2b191908080808ULL, 0x2b2b191908192b19ULL, 0x2b2b192b19190819ULL,
    0x2b2b2b0808082b2bULL, 0x2b2b2b08082b2b08ULL, 0x2b2b2b082b2b082bULL, 0x2b2b2b1919191908ULL,
    0x2b2b2b192b08192bULL, 0x2b2b2b2b08082b08ULL, 0x2b2b2b2b08082b2bULL, 0x2b2b2b2b082b0808ULL,
    0x2b2b2b2b082b082bULL, 0x2b2b2b2b082b2b08ULL, 0x2b2b2b2b2b082b08ULL, 0x2b2b2b2b2b2b2b2bULL,
};

__device__ static const uint iq3xxs_grid[256] = {
    0x04040404u, 0x04040414u, 0x04040424u, 0x04040c0cu, 0x04040c1cu, 0x04040c3eu, 0x04041404u, 0x04041414u,
    0x04041c0cu, 0x04042414u, 0x04043e1cu, 0x04043e2cu, 0x040c040cu, 0x040c041cu, 0x040c0c04u, 0x040c0c14u,
    0x040c140cu, 0x040c142cu, 0x040c1c04u, 0x040c1c14u, 0x040c240cu, 0x040c2c24u, 0x040c3e04u, 0x04140404u,
    0x04140414u, 0x04140424u, 0x04140c0cu, 0x04141404u, 0x04141414u, 0x04141c0cu, 0x04141c1cu, 0x04141c3eu,
    0x04142c0cu, 0x04142c3eu, 0x04143e2cu, 0x041c040cu, 0x041c043eu, 0x041c0c04u, 0x041c0c14u, 0x041c142cu,
    0x041c3e04u, 0x04240c1cu, 0x04241c3eu, 0x04242424u, 0x04242c3eu, 0x04243e1cu, 0x04243e2cu, 0x042c040cu,
    0x042c043eu, 0x042c1c14u, 0x042c2c14u, 0x04341c2cu, 0x04343424u, 0x043e0c04u, 0x043e0c24u, 0x043e0c34u,
    0x043e241cu, 0x043e340cu, 0x0c04040cu, 0x0c04041cu, 0x0c040c04u, 0x0c040c14u, 0x0c04140cu, 0x0c04141cu,
    0x0c041c04u, 0x0c041c14u, 0x0c041c24u, 0x0c04243eu, 0x0c042c04u, 0x0c0c0404u, 0x0c0c0414u, 0x0c0c0c0cu,
    0x0c0c1404u, 0x0c0c1414u, 0x0c14040cu, 0x0c14041cu, 0x0c140c04u, 0x0c140c14u, 0x0c14140cu, 0x0c141c04u,
    0x0c143e14u, 0x0c1c0404u, 0x0c1c0414u, 0x0c1c1404u, 0x0c1c1c0cu, 0x0c1c2434u, 0x0c1c3434u, 0x0c24040cu,
    0x0c24042cu, 0x0c242c04u, 0x0c2c1404u, 0x0c2c1424u, 0x0c2c2434u, 0x0c2c3e0cu, 0x0c34042cu, 0x0c3e1414u,
    0x0c3e2404u, 0x14040404u, 0x14040414u, 0x14040c0cu, 0x14040c1cu, 0x14041404u, 0x14041414u, 0x14041434u,
    0x14041c0cu, 0x14042414u, 0x140c040cu, 0x140c041cu, 0x140c042cu, 0x140c0c04u, 0x140c0c14u, 0x140c140cu,
    0x140c1c04u, 0x140c341cu, 0x140c343eu, 0x140c3e04u, 0x14140404u, 0x14140414u, 0x14140c0cu, 0x14140c3eu,
    0x14141404u, 0x14141414u, 0x14141c3eu, 0x14142404u, 0x14142c2cu, 0x141c040cu, 0x141c0c04u, 0x141c0c24u,
    0x141c3e04u, 0x141c3e24u, 0x14241c2cu, 0x14242c1cu, 0x142c041cu, 0x142c143eu, 0x142c240cu, 0x142c3e24u,
    0x143e040cu, 0x143e041cu, 0x143e0c34u, 0x143e242cu, 0x1c04040cu, 0x1c040c04u, 0x1c040c14u, 0x1c04140cu,
    0x1c04141cu, 0x1c042c04u, 0x1c04342cu, 0x1c043e14u, 0x1c0c0404u, 0x1c0c0414u, 0x1c0c1404u, 0x1c0c1c0cu,
    0x1c0c2424u, 0x1c0c2434u, 0x1c14040cu, 0x1c14041cu, 0x1c140c04u, 0x1c14142cu, 0x1c142c14u, 0x1c143e14u,
    0x1c1c0c0cu, 0x1c1c1c1cu, 0x1c241c04u, 0x1c24243eu, 0x1c243e14u, 0x1c2c0404u, 0x1c2c0434u, 0x1c2c1414u,
    0x1c2c2c2cu, 0x1c340c24u, 0x1c341c34u, 0x1c34341cu, 0x1c3e1c1cu, 0x1c3e3404u, 0x24040424u, 0x24040c3eu,
    0x24041c2cu, 0x24041c3eu, 0x24042c1cu, 0x24042c3eu, 0x240c3e24u, 0x24141404u, 0x24141c3eu, 0x24142404u,
    0x24143404u, 0x24143434u, 0x241c043eu, 0x241c242cu, 0x24240424u, 0x24242c0cu, 0x24243424u, 0x242c142cu,
    0x242c241cu, 0x242c3e04u, 0x243e042cu, 0x243e0c04u, 0x243e0c14u, 0x243e1c04u, 0x2c040c14u, 0x2c04240cu,
    0x2c043e04u, 0x2c0c0404u, 0x2c0c0434u, 0x2c0c1434u, 0x2c0c2c2cu, 0x2c140c24u, 0x2c141c14u, 0x2c143e14u,
    0x2c1c0414u, 0x2c1c2c1cu, 0x2c240c04u, 0x2c24141cu, 0x2c24143eu, 0x2c243e14u, 0x2c2c0414u, 0x2c2c1c0cu,
    0x2c342c04u, 0x2c3e1424u, 0x2c3e2414u, 0x34041424u, 0x34042424u, 0x34042434u, 0x34043424u, 0x340c140cu,
    0x340c340cu, 0x34140c3eu, 0x34143424u, 0x341c1c04u, 0x341c1c34u, 0x34242424u, 0x342c042cu, 0x342c2c14u,
    0x34341c1cu, 0x343e041cu, 0x343e140cu, 0x3e04041cu, 0x3e04042cu, 0x3e04043eu, 0x3e040c04u, 0x3e041c14u,
    0x3e042c14u, 0x3e0c1434u, 0x3e0c2404u, 0x3e140c14u, 0x3e14242cu, 0x3e142c14u, 0x3e1c0404u, 0x3e1c0c2cu,
    0x3e1c1c1cu, 0x3e1c3404u, 0x3e24140cu, 0x3e24240cu, 0x3e2c0404u, 0x3e2c0414u, 0x3e2c1424u, 0x3e341c04u,
};

template <uint kind>
constexpr uint iq_block_bytes = kind == kind_iq2xxs ? 64 : kind == kind_iq2xs ? 72 :
                                kind == kind_iq2s ? 80 : 96;

// The compressed sign formats omit bit 7: the eight signs have even parity.
__device__ uint iq_even_signs(uint code) {
    return code | ((__popc(code) & 1u) << 7);
}

// Shared by warp decode, f32 tiled prefill and dp4a tiled prefill. Consecutive
// lanes load consecutive grid codes; lanes in the same 32-value sub-block
// read the same control word. All IQ2 grids hold eight values per
// entry. IQ3_XXS uses two independent four-value indices: two cached loads
// keep its grid at 1 KiB instead of a 512 KiB table of pairs.
template <uint kind>
__device__ __forceinline__ uint64_t iq_load_grid(const unsigned char *packed, uint group,
                                                uint &signs, uint &scale_code,
                                                bool read_scale = true) {
    const uint subblock = group / 4, pair = group % 4;
    if (kind == kind_iq2xxs || kind == kind_iq3xxs) {
        constexpr uint offset = kind == kind_iq2xxs ? 32 : 64;
        const uint word = __ldg(reinterpret_cast<const uint *>(packed + offset) + subblock);
        signs = iq_even_signs((word >> (7 * pair)) & 127u);
        scale_code = word >> 28;
        if (kind == kind_iq2xxs) {
            return __ldg(iq2xxs_grid + __ldg(packed + group));
        } else {
            const uint indices = __ldg(reinterpret_cast<const uint16_t *>(packed) + group);
            const uint first = __ldg(iq3xxs_grid + (indices & 255u));
            const uint second = __ldg(iq3xxs_grid + (indices >> 8));
            return uint64_t(first) | (uint64_t(second) << 32);
        }
    } else {
        const uint codes = __ldg(reinterpret_cast<const uint16_t *>(packed) + group);
        if (kind == kind_iq2xs) {
            signs = iq_even_signs(codes >> 9);
            if (read_scale)
                scale_code = (__ldg(packed + 64 + subblock) >> (4 * (pair / 2))) & 15u;
            return __ldg(iq2xs_grid + (codes & 511u));
        } else {
            const uint control = __ldg(reinterpret_cast<const uint16_t *>(packed + 64) + subblock);
            signs = codes >> 8;
            scale_code = (control >> (8 + 4 * (pair / 2))) & 15u;
            const uint high = (control >> (2 * pair)) & 3u;
            return __ldg(iq2s_grid + ((codes & 255u) | (high << 8)));
        }
    }
}

template <uint kind>
__device__ float iq_scale(const __half *scales, size_t block, uint scale_code) {
    return __half2float(__ldg(scales + block)) * (0.5f + float(scale_code)) *
           (kind == kind_iq3xxs ? 0.5f : 0.25f);
}

template <uint kind>
__device__ void iq_unpack(const char *weights, uint width, uint stored, uint row,
                          uint chunk, float *w) {
    constexpr uint bytes = iq_block_bytes<kind>;
    const size_t block = size_t(row) * (width / 256) + chunk / 32;
    const auto *payload = reinterpret_cast<const unsigned char *>(weights) + size_t(stored) * 4;
    const auto *scales = reinterpret_cast<const __half *>(
        payload + size_t(stored) * (width / 256) * bytes);
    uint signs, scale_code;
    const uint64_t grid = iq_load_grid<kind>(payload + block * bytes, chunk % 32, signs, scale_code);
    // Match the CPU's FP32 dequantization before the dot, including signed zero.
    const float scale = iq_scale<kind>(scales, block, scale_code);
    #pragma unroll
    for (uint j = 0; j < 8; ++j) {
        const float magnitude = scale * float((grid >> (8 * j)) & 255u);
        w[j] = (signs & (1u << j)) != 0 ? -magnitude : magnitude;
    }
}

// Turn four positive grid magnitudes into signed int8 lanes. Spread the low
// sign nibble to bits 0, 8, 16, 24, then replicate the high bit of each byte.
__device__ uint iq_signed_bytes(uint grid, uint signs) {
    const uint ones = ((signs & 15u) * 0x00204081u) & 0x01010101u;
    // __byte_perm drops the high bit of each selector nibble. Use the PTX
    // instruction directly so those bits request sign replication.
    uint mask;
    asm("prmt.b32 %0, %1, 0, 0xba98;" : "=r"(mask) : "r"(ones << 7));
    // Negative bytes are at most 254 after xor, so the add cannot carry.
    return (grid ^ mask) + ones;
}

__device__ float iq_dot4(uint grid, float4 x) {
    const float w0 = static_cast<int8_t>(grid), w1 = static_cast<int8_t>(grid >> 8);
    const float w2 = static_cast<int8_t>(grid >> 16), w3 = static_cast<int8_t>(grid >> 24);
    return __fmaf_rn(w0, x.x, w1 * x.y) + __fmaf_rn(w2, x.z, w3 * x.w);
}

template <uint kind, uint tile>
__device__ void project_iq(const char *weights, const float *input, float *out,
                            uint width, uint stored, uint rows, uint batch, float cap) {
    const uint row = (blockIdx.x * blockDim.x + threadIdx.x) / warp;
    if (row >= rows) return;
    const uint lane = threadIdx.x % warp, token = blockIdx.y * tile;
    constexpr uint bytes = iq_block_bytes<kind>;
    const uint blocks = width / 256;
    const auto *payload = reinterpret_cast<const unsigned char *>(weights) + size_t(stored) * 4;
    const auto *scales = reinterpret_cast<const __half *>(payload + size_t(stored) * blocks * bytes);
    const size_t row_start = size_t(row) * blocks;
    float sums[tile] = {};
    #pragma unroll 1
    for (uint k = 0; k < blocks; ++k) {
        const size_t block = row_start + k;
        uint signs, scale_code;
        const uint64_t grid = iq_load_grid<kind>(payload + block * bytes, lane, signs, scale_code);
        const uint first = iq_signed_bytes(uint(grid), signs);
        const uint second = iq_signed_bytes(uint(grid >> 32), signs >> 4);
        const float scale = iq_scale<kind>(scales, block, scale_code);
        const uint chunk = k * warp + lane;
        // Apply the same exact weight scale once to the eight-value partial
        // dot. Scaling the partial and fusing multiply-adds moves FP32 rounding
        // within the dot. Both tile sizes use the same operations.
        #pragma unroll
        for (uint i = 0; i < tile; ++i) {
            if (token + i < batch) {
                const float4 *x = reinterpret_cast<const float4 *>(
                    input + size_t(token + i) * width) + 2 * chunk;
                const float4 a = __ldg(x), b = __ldg(x + 1);
                sums[i] = __fmaf_rn(scale, iq_dot4(first, a) + iq_dot4(second, b), sums[i]);
            }
        }
    }
    #pragma unroll
    for (uint i = 0; i < tile; ++i) {
        const float sum = warp_sum(sums[i]);
        if (lane == 0 && token + i < batch) {
            const float scaled = sum * __ldg(reinterpret_cast<const float *>(weights) + row);
            out[size_t(token + i) * rows + row] = cap == 0 ? scaled : cap * tanhf(scaled / cap);
        }
    }
}

// Native MXFP8 repacked by the host (kind 6): E4M3 values row-major, then one E8M0 scale
// byte per 32 values. Each lane reads 4 values per step. The E8M0 scale times 256 is
// 2^(s - 119), exact for every valid byte.
template <uint tile>
__device__ void project_mx8r(const char *weights, const float *input, float *out,
                             uint width, uint stored, uint rows, uint batch, float cap) {
    const uint row_id = (blockIdx.x * blockDim.x + threadIdx.x) / warp;
    if (row_id >= rows) return;
    const uint lane = threadIdx.x % warp;
    const uint token = blockIdx.y * tile;
    const uint *values = reinterpret_cast<const uint *>(weights + size_t(row_id) * width);
    const unsigned char *scales = reinterpret_cast<const unsigned char *>(weights) +
                                  size_t(stored) * width + size_t(row_id) * (width / 32);
    float sums[tile] = {};
    #pragma unroll 4
    for (uint chunk = lane; chunk < width / 4; chunk += warp) {
        const uint packed = __ldg(values + chunk);
        const float scale = __uint_as_float((uint(__ldg(scales + chunk / 8)) + 8u) << 23);
        const float w0 = e4m3_over_256(packed & 0xFFu), w1 = e4m3_over_256((packed >> 8) & 0xFFu);
        const float w2 = e4m3_over_256((packed >> 16) & 0xFFu), w3 = e4m3_over_256(packed >> 24);
        #pragma unroll
        for (uint i = 0; i < tile; ++i) {
            if (token + i < batch) {
                const float4 x =
                    __ldg(reinterpret_cast<const float4 *>(input + size_t(token + i) * width) + chunk);
                sums[i] += scale * (((w0 * x.x + w1 * x.y) + w2 * x.z) + w3 * x.w);
            }
        }
    }
    #pragma unroll
    for (uint i = 0; i < tile; ++i) {
        const float sum = warp_sum(sums[i]);
        if (lane == 0 && token + i < batch)
            out[size_t(token + i) * rows + row_id] = cap == 0 ? sum : cap * tanhf(sum / cap);
    }
}

// Q5_0 repacked at load (kind 9): row-major u32s of eight consecutive low
// nibbles, then row-major u32 masks with bit j holding the fifth bit of code j
// in each 32-value block, then row-major FP16 scales, one per block.
__device__ float q5_scale(const char *weights, uint width, uint stored, uint row, uint block) {
    const __half *scales =
        reinterpret_cast<const __half *>(weights + size_t(stored) * (width / 2 + width / 8));
    return __half2float(__ldg(scales + size_t(row) * (width / 32) + block));
}

__device__ void q5_unpack(const char *weights, uint width, uint stored, uint row,
                          uint chunk, float *w) {
    const uint *low = reinterpret_cast<const uint *>(weights + size_t(row) * (width / 2));
    const uint *high = reinterpret_cast<const uint *>(weights + size_t(stored) * (width / 2)) +
                       size_t(row) * (width / 32);
    const uint packed = __ldg(low + chunk);
    const uint bits = __ldg(high + chunk / 4) >> (8 * (chunk % 4));
    #pragma unroll
    for (uint j = 0; j < 8; ++j) {
        const uint code = ((packed >> (4 * j)) & 15u) | (((bits >> j) & 1u) << 4);
        w[j] = static_cast<int>(code) - 16;
    }
}

template <uint tile>
__device__ void project_q5r(const char *weights, const float *input, float *out,
                            uint width, uint stored, uint rows, uint batch, float cap) {
    const uint row = (blockIdx.x * blockDim.x + threadIdx.x) / warp;
    if (row >= rows) return;
    const uint lane = threadIdx.x % warp, token = blockIdx.y * tile;
    const uint chunks = width / 8;
    float sums[tile] = {};
    // Each lane scales its own eight-value partial dot. Cross-lane shuffles per
    // block cost more than the 5-bit weights saved in bandwidth on Pascal. The
    // lane order does not depend on tile.
    #pragma unroll 2
    for (uint chunk = lane; chunk < chunks; chunk += warp) {
        float w[8];
        q5_unpack(weights, width, stored, row, chunk, w);
        const float scale = q5_scale(weights, width, stored, row, chunk / 4);
        #pragma unroll
        for (uint i = 0; i < tile; ++i) {
            if (token + i < batch) {
                const float4 *x = reinterpret_cast<const float4 *>(
                    input + size_t(token + i) * width) + 2 * chunk;
                const float4 a = __ldg(x), b = __ldg(x + 1);
                sums[i] += scale * ((((w[0] * a.x + w[1] * a.y) + w[2] * a.z) + w[3] * a.w) +
                                    (((w[4] * b.x + w[5] * b.y) + w[6] * b.z) + w[7] * b.w));
            }
        }
    }
    #pragma unroll
    for (uint i = 0; i < tile; ++i) {
        const float sum = warp_sum(sums[i]);
        if (lane == 0 && token + i < batch)
            out[size_t(token + i) * rows + row] = cap == 0 ? sum : cap * tanhf(sum / cap);
    }
}

#define NATIVE_ENTRY(name, body, tile)                                                          \
    extern "C" __global__ void name(const char *weights, const float *input, float *out,     \
                                    uint width, uint stored, uint rows, uint batch,          \
                                    float cap) {                                             \
        body<tile>(weights, input, out, width, stored, rows, batch, cap);                    \
    }
NATIVE_ENTRY(matvec_nv4r, project_nv4r, 1)
NATIVE_ENTRY(matbatch_nv4r, project_nv4r, 4)
NATIVE_ENTRY(matvec_nl4r, project_nl4r, 1)
NATIVE_ENTRY(matbatch_nl4r, project_nl4r, 4)
NATIVE_ENTRY(matvec_mx8r, project_mx8r, 1)
NATIVE_ENTRY(matbatch_mx8r, project_mx8r, 4)
NATIVE_ENTRY(matvec_q5r, project_q5r, 1)
NATIVE_ENTRY(matbatch_q5r, project_q5r, 4)

#define IQ_NATIVE_ENTRIES(name, kind)                                                       \
    template <uint tile>                                                                   \
    __device__ void project_##name(const char *weights, const float *input, float *out,     \
                                    uint width, uint stored, uint rows, uint batch,        \
                                    float cap) {                                           \
        project_iq<kind, tile>(weights, input, out, width, stored, rows, batch, cap);         \
    }                                                                                      \
    NATIVE_ENTRY(matvec_##name, project_##name, 1)                                           \
    NATIVE_ENTRY(matbatch_##name, project_##name, 4)
IQ_NATIVE_ENTRIES(iq2xxs, kind_iq2xxs)
IQ_NATIVE_ENTRIES(iq2xs, kind_iq2xs)
IQ_NATIVE_ENTRIES(iq2s, kind_iq2s)
IQ_NATIVE_ENTRIES(iq3xxs, kind_iq3xxs)

#define Q5_MULTI_ENTRY(name, tile)                                                         \
    extern "C" __global__ void name(Projections projections, const float *input,            \
                                    uint width, uint batch) {                              \
        const uint z = blockIdx.z;                                                          \
        project_q5r<tile>(projections.weights[z], input, projections.out[z], width,          \
                          projections.stored[z], projections.stored[z], batch, 0.0f);      \
    }
Q5_MULTI_ENTRY(matvec_multi_q5r, 1)
Q5_MULTI_ENTRY(matbatch_multi_q5r, 4)

// Tiled projections for prefill chunks. The batched kernels above reuse each weight
// for four tokens, so a 64-token chunk reads every matrix 16 times and runs far below
// the card's FP32 rate (docs/milestone-6-report.md). Here a block dequantizes a 64-row x
// 32-column weight tile into shared memory once and multiplies it with a 64-token x
// 32-column input tile; each thread accumulates 4 rows x 4 tokens. The reduction order
// differs from the per-row kernels, so prefill rows differ from decode rows by rounding.
// Decode and speculative verification keep the per-row kernels and stay bit-identical
// to each other. Requires width % 32 == 0.
constexpr uint tile_rows = 64, tile_tokens = 64, tile_depth = 32, tile_threads = 256;
// Padding keeps float4 rows 16-byte aligned.
constexpr uint tile_pitch = 68;
enum : uint { format_q8 = 0, format_nv4 = 1, format_mx8 = 2, format_nl4 = 3, format_q5 = 4 };

// Eight dequantized weights of `row` starting at `column` (a multiple of 8).
// NVFP4 and compact IQ row factors are applied to the finished sums. IQ4_NL and
// Q5_0 leave their codes unscaled until each 32-column tile dot is complete.
template <uint format>
__device__ void tile_weights(const char *weights, uint width, uint stored, uint row,
                             uint column, float *w) {
    if (format == format_q8) {
        const int2 packed = __ldg(reinterpret_cast<const int2 *>(weights + size_t(row) * width + column));
        const __half *scales = reinterpret_cast<const __half *>(weights + size_t(stored) * width);
        const float scale = __half2float(__ldg(scales + size_t(row) * (width / 32) + column / 32));
        #pragma unroll
        for (uint j = 0; j < 4; ++j) {
            w[j] = scale * static_cast<signed char>(packed.x >> (8 * j));
            w[4 + j] = scale * static_cast<signed char>(packed.y >> (8 * j));
        }
    } else if (format == format_nv4) {
        const uint packed = __ldg(reinterpret_cast<const uint *>(weights + size_t(row) * (width / 2) + column / 2));
        const unsigned char *scales = reinterpret_cast<const unsigned char *>(weights) + size_t(stored) * (width / 2);
        const float scale = e4m3_over_256(__ldg(scales + size_t(row) * (width / 16) + column / 16)) *
                            (256.0f * 16384.0f);
        #pragma unroll
        for (uint j = 0; j < 8; ++j) {
            const uint code = packed >> (4 * j);
            w[j] = scale * __half2float(__ushort_as_half(
                               static_cast<unsigned short>(((code & 0x7u) << 9) | ((code & 0x8u) << 12))));
        }
    } else if (format == format_nl4) {
        const uint packed = __ldg(reinterpret_cast<const uint *>(
            weights + size_t(row) * (width / 2) + column / 2));
        nl4_unpack(packed, w);
    } else if (format == format_q5) {
        q5_unpack(weights, width, stored, row, column / 8, w);
    } else if (iq_expert<format>) {
        iq_unpack<format>(weights, width, stored, row, column / 8, w);
    } else {
        const uint2 packed = __ldg(reinterpret_cast<const uint2 *>(weights + size_t(row) * width + column));
        const unsigned char *scales = reinterpret_cast<const unsigned char *>(weights) + size_t(stored) * width;
        const float scale = __uint_as_float((uint(__ldg(scales + size_t(row) * (width / 32) + column / 32)) + 8u) << 23);
        #pragma unroll
        for (uint j = 0; j < 4; ++j) {
            w[j] = scale * e4m3_over_256((packed.x >> (8 * j)) & 0xFFu);
            w[4 + j] = scale * e4m3_over_256((packed.y >> (8 * j)) & 0xFFu);
        }
    }
}

template <uint format>
__device__ void project_tiled(const char *weights, const float *input, float *out, uint width,
                              uint stored, uint rows, uint batch, float cap) {
    __shared__ __align__(16) float tile_w[tile_depth][tile_pitch];
    __shared__ __align__(16) float tile_x[tile_depth][tile_pitch];
    constexpr bool scale_block = format == format_nl4 || format == format_q5;
    __shared__ float tile_scales[scale_block ? tile_rows : 1];
    const uint row_base = blockIdx.x * tile_rows, token_base = blockIdx.y * tile_tokens;
    if (row_base >= rows || token_base >= batch) return;
    const uint t = threadIdx.x;
    // Loads: thread t fills 8 depth entries of one weight row and one input token.
    const uint load_line = t / 4, load_depth = (t % 4) * 8;
    // Compute: thread t owns rows 4 * (t / 16) + i and tokens 4 * (t % 16) + j.
    const uint row_group = t / 16, token_group = t % 16;
    float sums[4][4] = {};
    for (uint depth = 0; depth < width; depth += tile_depth) {
        float w[8] = {};
        const uint row = row_base + load_line;
        if constexpr (k_quant<format>) {
            constexpr uint chunks_per_group = k_group_width<format> / 8;
            const uint column = depth + load_depth;
            KScale params = {};
            int2 codes = {};
            if (row < rows) {
                const KRow source = k_row<format>(weights, width, stored, row);
                codes = k_load_codes<format>(source, column / 8);
                if (t % chunks_per_group == 0)
                    params = k_scale<format>(source, column / k_group_width<format>);
            }
            params.scale = __shfl_sync(0xffffffff, params.scale, 0, chunks_per_group);
            if constexpr (format != kind_q6k)
                params.minimum = __shfl_sync(0xffffffff, params.minimum, 0, chunks_per_group);
            #pragma unroll
            for (uint j = 0; j < 4; ++j) {
                w[j] = k_value<format>(codes.x, j, params);
                w[4 + j] = k_value<format>(codes.y, j, params);
            }
        } else if (row < rows) {
            tile_weights<format>(weights, width, stored, row, depth + load_depth, w);
        }
        if (format == format_nl4 && load_depth == 0) {
            tile_scales[load_line] = row < rows ? nl4_scale(weights, width, stored, row, depth / 32) : 0.0f;
        }
        if (format == format_q5 && load_depth == 0) {
            tile_scales[load_line] = row < rows ? q5_scale(weights, width, stored, row, depth / 32) : 0.0f;
        }
        float x[8] = {};
        const uint token = token_base + load_line;
        if (token < batch) {
            const float4 *source = reinterpret_cast<const float4 *>(input + size_t(token) * width + depth + load_depth);
            const float4 a = __ldg(source), b = __ldg(source + 1);
            x[0] = a.x; x[1] = a.y; x[2] = a.z; x[3] = a.w;
            x[4] = b.x; x[5] = b.y; x[6] = b.z; x[7] = b.w;
        }
        #pragma unroll
        for (uint j = 0; j < 8; ++j) {
            tile_w[load_depth + j][load_line] = w[j];
            tile_x[load_depth + j][load_line] = x[j];
        }
        __syncthreads();
        float block_sums[4][4] = {};
        #pragma unroll 8
        for (uint k = 0; k < tile_depth; ++k) {
            const float4 a = reinterpret_cast<const float4 *>(tile_w[k])[row_group];
            const float4 b = reinterpret_cast<const float4 *>(tile_x[k])[token_group];
            const float wr[4] = {a.x, a.y, a.z, a.w}, xr[4] = {b.x, b.y, b.z, b.w};
            #pragma unroll
            for (uint i = 0; i < 4; ++i)
                #pragma unroll
                for (uint j = 0; j < 4; ++j) {
                    if (scale_block) block_sums[i][j] += wr[i] * xr[j];
                    else sums[i][j] += wr[i] * xr[j];
                }
        }
        if (scale_block) {
            #pragma unroll
            for (uint i = 0; i < 4; ++i) {
                const float scale = tile_scales[row_group * 4 + i];
                #pragma unroll
                for (uint j = 0; j < 4; ++j) sums[i][j] += scale * block_sums[i][j];
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for (uint i = 0; i < 4; ++i) {
        const uint row = row_base + row_group * 4 + i;
        if (row >= rows) continue;
        float factor =
            format == format_nv4
                ? __ldg(reinterpret_cast<const float *>(weights + size_t(stored) * (width / 2 + width / 16)) + row)
                : 1.0f;
        if (iq_expert<format>)
            factor = __ldg(reinterpret_cast<const float *>(weights) + row);
        #pragma unroll
        for (uint j = 0; j < 4; ++j) {
            const uint token = token_base + token_group * 4 + j;
            if (token >= batch) continue;
            const float sum = sums[i][j] * factor;
            out[size_t(token) * rows + row] = cap == 0 ? sum : cap * tanhf(sum / cap);
        }
    }
}

#define TILED_ENTRY(name, format)                                                               \
    extern "C" __global__ void name(const char *weights, const float *input, float *out,     \
                                    uint width, uint stored, uint rows, uint batch,          \
                                    float cap) {                                             \
        project_tiled<format>(weights, input, out, width, stored, rows, batch, cap);         \
    }
TILED_ENTRY(tiled_q8r, format_q8)
TILED_ENTRY(tiled_nv4r, format_nv4)
TILED_ENTRY(tiled_nl4r, format_nl4)
TILED_ENTRY(tiled_iq2xxs, kind_iq2xxs)
TILED_ENTRY(tiled_iq2xs, kind_iq2xs)
TILED_ENTRY(tiled_iq2s, kind_iq2s)
TILED_ENTRY(tiled_iq3xxs, kind_iq3xxs)
TILED_ENTRY(tiled_mx8r, format_mx8)
TILED_ENTRY(tiled_q5r, format_q5)
TILED_ENTRY(tiled_q4k, kind_q4k)
TILED_ENTRY(tiled_q5k, kind_q5k)
TILED_ENTRY(tiled_q6k, kind_q6k)

// One warp per activation block. Scales stay in FP32; unlike the K/V quantizer,
// use division by the scale itself so the codes follow round(x / scale).
extern "C" __global__ void quantize_prefill_q8(const float *input, signed char *codes,
                                               float *scales, uint blocks) {
    const uint i = blockIdx.x * blockDim.x + threadIdx.x;
    const uint block = i / warp;
    if (block >= blocks) return;
    const float x = input[i];
    float amax = fabsf(x);
    for (uint offset = warp / 2; offset; offset /= 2)
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, offset));
    const float scale = amax / 127.0f;
    codes[i] = scale == 0.0f ? 0 : static_cast<signed char>(roundf(x / scale));
    if (i % warp == 0) scales[block] = scale;
}

// Each nibble supplies a byte selector for 2 * |E2M1|. Select from a second
// table for negative nibbles to get four exact signed int8 codes.
__device__ int nv4_dp4a_codes(uint nibbles) {
    const uint mag = nibbles & 0x7777u;
    const uint sign = __byte_perm(0, 0xffffffffu, (nibbles & 0x8888u) >> 1);
    const uint pos = __byte_perm(0x03020100u, 0x0c080604u, mag);
    const uint neg = __byte_perm(0xfdfeff00u, 0xf4f8fafcu, mag);
    return static_cast<int>((pos & ~sign) | (neg & sign));
}

// Each loader decodes one eight-column grid. The first loader of each
// scale group also stages its combined FP16 block and sub-block scale.
template <uint kind>
__device__ int2 iq_dp4a_codes(const char *weights, uint width, uint stored, uint row,
                              uint depth, uint pair, float &scale) {
    constexpr uint bytes = iq_block_bytes<kind>;
    constexpr bool half_groups = kind == kind_iq2xs || kind == kind_iq2s;
    const size_t block = size_t(row) * (width / 256) + depth / 256;
    const auto *payload = reinterpret_cast<const unsigned char *>(weights) + size_t(stored) * 4;
    const auto *packed = payload + block * bytes;
    const uint subblock = (depth / 32) % 8;
    const bool read_scale = half_groups ? pair % 2 == 0 : pair == 0;
    uint signs, scale_code = 0;
    const uint64_t grid = iq_load_grid<kind>(packed, 4 * subblock + pair, signs, scale_code, read_scale);
    if (read_scale) {
        const auto *blocks = reinterpret_cast<const __half *>(
            payload + size_t(stored) * (width / 256) * bytes);
        scale = iq_scale<kind>(blocks, block, scale_code);
    }
    return make_int2(static_cast<int>(iq_signed_bytes(uint(grid), signs)),
                     static_cast<int>(iq_signed_bytes(uint(grid >> 32), signs >> 4)));
}

// 32-column tiles staged per pair of barriers: with one, each step's global loads and
// two __syncthreads were exposed for only 64 dp4a per thread.
constexpr uint dp4a_stages = 4;

template <uint format>
__device__ void project_tiled_dp4a(const char *weights, const signed char *codes,
                                  const float *scales, float *out, uint width,
                                  uint stored, uint rows, uint batch, float cap) {
    constexpr uint packed_depth = tile_depth / 4;
    constexpr uint groups = format == format_nv4 || format == kind_iq2xs || format == kind_iq2s ||
                            format == kind_q6k ? 2 : 1;
    constexpr uint group_depth = packed_depth / groups;
    constexpr bool affine = format == kind_q4k || format == kind_q5k;
    // Each int holds four consecutive columns of one row/token, so dp4a consumes
    // it directly. Adjacent rows/tokens at the same packed depth are laid out
    // together for the aligned int4 loads into each thread's 4 x 4 dot tile.
    __shared__ __align__(16) int tile_w[dp4a_stages * packed_depth][tile_pitch];
    __shared__ __align__(16) int tile_x[dp4a_stages * packed_depth][tile_pitch];
    __shared__ float tile_ws[dp4a_stages][groups][tile_rows], tile_xs[dp4a_stages][tile_tokens];
    __shared__ float tile_min[affine ? dp4a_stages : 1][affine ? tile_rows : 1];
    __shared__ int tile_xsum[affine ? dp4a_stages : 1][affine ? tile_tokens : 1];
    const uint row_base = blockIdx.x * tile_rows, token_base = blockIdx.y * tile_tokens;
    if (row_base >= rows || token_base >= batch) return;
    const uint t = threadIdx.x;
    const uint line = t / 4, pair = t % 4;
    const uint row = row_base + line, token = token_base + line;
    const uint row_group = t / 16, token_group = t % 16;
    float sums[4][4] = {};
    for (uint base = 0; base < width; base += dp4a_stages * tile_depth) {
        const uint stages = min(dp4a_stages, (width - base) / tile_depth);
        for (uint stage = 0; stage < stages; ++stage) {
            const uint depth = base + stage * tile_depth;
            const uint column = depth + pair * 8;
            int2 w = {};
            if constexpr (k_quant<format>) {
                KScale params = {};
                constexpr uint chunks_per_group = k_group_width<format> / 8;
                if (row < rows) {
                    const KRow source = k_row<format>(weights, width, stored, row);
                    w = k_load_codes<format>(source, column / 8);
                    if (pair % chunks_per_group == 0)
                        params = k_scale<format>(source, column / k_group_width<format>);
                }
                if (pair % chunks_per_group == 0) {
                    tile_ws[stage][pair / chunks_per_group][line] = params.scale;
                    if constexpr (affine) tile_min[stage][line] = params.minimum;
                }
            } else if (format == format_nv4) {
                if (row < rows) {
                    const uint nibbles = __ldg(reinterpret_cast<const uint *>(
                        weights + size_t(row) * (width / 2) + column / 2));
                    w = make_int2(nv4_dp4a_codes(nibbles), nv4_dp4a_codes(nibbles >> 16));
                }
                if (pair % 2 == 0) {
                    const auto *ws = reinterpret_cast<const unsigned char *>(weights) +
                                     size_t(stored) * (width / 2);
                    // e4m3_over_256 decodes scale / 256. Also fold in the 1/2
                    // that compensates for doubling E2M1 into integer codes.
                    tile_ws[stage][pair / 2][line] = row < rows
                        ? e4m3_over_256(__ldg(ws + size_t(row) * (width / 16) + column / 16)) *
                              128.0f
                        : 0.0f;
                }
            } else if (iq_expert<format>) {
                if (row < rows) {
                    w = iq_dp4a_codes<format>(weights, width, stored, row, depth, pair,
                                              tile_ws[stage][pair / (4 / groups)][line]);
                } else if (pair % (4 / groups) == 0) {
                    tile_ws[stage][pair / (4 / groups)][line] = 0.0f;
                }
            } else {
                if (row < rows)
                    w = __ldg(reinterpret_cast<const int2 *>(weights + size_t(row) * width + column));
                if (pair == 0) {
                    const auto *ws =
                        reinterpret_cast<const __half *>(weights + size_t(stored) * width);
                    tile_ws[stage][0][line] = row < rows
                        ? __half2float(__ldg(ws + size_t(row) * (width / 32) + depth / 32))
                        : 0.0f;
                }
            }
            int2 x = {};
            if (token < batch)
                x = __ldg(reinterpret_cast<const int2 *>(codes + size_t(token) * width + column));
            if constexpr (affine) {
                // Reuse the sum of Q8 codes for every row in the tile.
                constexpr int ones = 0x01010101;
                int sum = __dp4a(x.y, ones, __dp4a(x.x, ones, 0));
                sum += __shfl_xor_sync(0xffffffff, sum, 1);
                sum += __shfl_xor_sync(0xffffffff, sum, 2);
                if (pair == 0) tile_xsum[stage][line] = sum;
            }
            if (pair == 0)
                tile_xs[stage][line] =
                    token < batch ? __ldg(scales + size_t(token) * (width / 32) + depth / 32) : 0.0f;
            const uint d = stage * packed_depth + 2 * pair;
            tile_w[d][line] = w.x;
            tile_w[d + 1][line] = w.y;
            tile_x[d][line] = x.x;
            tile_x[d + 1][line] = x.y;
        }
        __syncthreads();
        for (uint stage = 0; stage < stages; ++stage) {
            #pragma unroll
            for (uint g = 0; g < groups; ++g) {
                int dots[4][4] = {};
                #pragma unroll
                for (uint k = 0; k < group_depth; ++k) {
                    const uint d = stage * packed_depth + g * group_depth + k;
                    const int4 a = reinterpret_cast<const int4 *>(tile_w[d])[row_group];
                    const int4 b = reinterpret_cast<const int4 *>(tile_x[d])[token_group];
                    const int wr[4] = {a.x, a.y, a.z, a.w}, xr[4] = {b.x, b.y, b.z, b.w};
                    #pragma unroll
                    for (uint i = 0; i < 4; ++i)
                        #pragma unroll
                        for (uint j = 0; j < 4; ++j)
                            dots[i][j] = __dp4a(wr[i], xr[j], dots[i][j]);
                }
                // Lossy by design: round activations to int8, then scale each exact
                // integer dot once and add it to the FP32 sum in column order.
                #pragma unroll
                for (uint i = 0; i < 4; ++i) {
                    const float ws = tile_ws[stage][g][row_group * 4 + i];
                    #pragma unroll
                    for (uint j = 0; j < 4; ++j) {
                        const uint x = token_group * 4 + j;
                        const float xs = tile_xs[stage][x];
                        if constexpr (affine) {
                            // Distribute the weight's scale and minimum over the
                            // dot instead of rounding each dequantized weight.
                            const float minimum = tile_min[stage][row_group * 4 + i];
                            sums[i][j] += (ws * dots[i][j] - minimum * tile_xsum[stage][x]) * xs;
                        } else {
                            sums[i][j] += float(dots[i][j]) * (ws * xs);
                        }
                    }
                }
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for (uint i = 0; i < 4; ++i) {
        const uint r = row_base + row_group * 4 + i;
        if (r >= rows) continue;
        float factor = 1.0f;
        if (format == format_nv4) {
            const size_t offset = size_t(stored) * (width / 2 + width / 16) + size_t(r) * 4;
            if (offset % 4 == 0) {
                factor = __ldg(reinterpret_cast<const float *>(weights + offset));
            } else {
                // An odd number of rows with only 32-column alignment can place
                // the factor plane at a two-byte boundary.
                const auto *halves = reinterpret_cast<const uint16_t *>(weights + offset);
                factor = __uint_as_float(uint(__ldg(halves)) | (uint(__ldg(halves + 1)) << 16));
            }
        } else if (iq_expert<format>) {
            factor = __ldg(reinterpret_cast<const float *>(weights) + r);
        }
        #pragma unroll
        for (uint j = 0; j < 4; ++j) {
            const uint tok = token_base + token_group * 4 + j;
            if (tok >= batch) continue;
            const float sum = sums[i][j] * factor;
            out[size_t(tok) * rows + r] = cap == 0 ? sum : cap * tanhf(sum / cap);
        }
    }
}

extern "C" __global__ void tiled_q8r_dp4a(const char *weights, const signed char *codes,
                                          const float *scales, float *out, uint width,
                                          uint stored, uint rows, uint batch, float cap) {
    project_tiled_dp4a<format_q8>(weights, codes, scales, out, width, stored, rows, batch, cap);
}

#define TILED_K_DP4A_ENTRY(name, format)                                                        \
    extern "C" __global__ void name(const char *weights, const signed char *codes,             \
                                    const float *scales, float *out, uint width,                \
                                    uint stored, uint rows, uint batch, float cap) {            \
        project_tiled_dp4a<format>(weights, codes, scales, out, width, stored, rows, batch, cap); \
    }
TILED_K_DP4A_ENTRY(tiled_q4k_dp4a, kind_q4k)
TILED_K_DP4A_ENTRY(tiled_q5k_dp4a, kind_q5k)
TILED_K_DP4A_ENTRY(tiled_q6k_dp4a, kind_q6k)

extern "C" __global__ void tiled_multi_q8r_dp4a(Projections projections, const signed char *codes,
                                                const float *scales, uint width, uint batch) {
    const uint z = blockIdx.z;
    project_tiled_dp4a<format_q8>(projections.weights[z], codes, scales, projections.out[z],
                                  width, projections.stored[z], projections.stored[z], batch, 0.0f);
}

extern "C" __global__ void tiled_multi_q8r(Projections projections, const float *input,
                                           uint width, uint batch) {
    const uint z = blockIdx.z;
    project_tiled<format_q8>(projections.weights[z], input, projections.out[z], width,
                             projections.stored[z], projections.stored[z], batch, 0.0f);
}

extern "C" __global__ void tiled_multi_q5r(Projections projections, const float *input,
                                           uint width, uint batch) {
    const uint z = blockIdx.z;
    project_tiled<format_q5>(projections.weights[z], input, projections.out[z], width,
                             projections.stored[z], projections.stored[z], batch, 0.0f);
}

// One cached expert's share of a grouped launch: its slot and its run of packed routes.
// The host writes it as two u64s, the pointer then `start | count << 32`.
struct ExpertTask {
    const char *weights;
    uint start;
    uint count;
};

constexpr uint decode_cpu = 0xffffffffu;

extern "C" __global__ void decode_plan(
    const uint *chosen, const int *table, const unsigned long long *slot_words,
    const uint *slot_device, ExpertTask *tasks, uint *sources, uint top, uint ordinal
) {
    const uint rank = threadIdx.x;
    if (rank >= top) return;
    const int slot = table[chosen[rank]];
    const uint source = slot < 0 ? decode_cpu : slot_device[slot];
    const bool local = source == ordinal;
    tasks[rank] = {
        local ? reinterpret_cast<const char *>(slot_words[size_t(slot) * 2]) : nullptr,
        rank, uint(local)
    };
    tasks[top + rank] = {
        local ? reinterpret_cast<const char *>(slot_words[size_t(slot) * 2 + 1]) : nullptr,
        rank, uint(local)
    };
    sources[rank] = source;
}

// Publishes a decode visit's sequence to the host after the route download that
// precedes it in stream order, so the miss thread polls host memory instead of
// calling into the driver while a merge may be spinning (see decode_hits.rs).
extern "C" __global__ void decode_signal(volatile unsigned long long *word,
                                         unsigned long long sequence) {
    __threadfence_system();
    *word = sequence;
    __threadfence_system();
}

extern "C" __global__ void decode_merge(
    const uint *sources, const float *scales, const float *local,
    const unsigned long long *peer_rows, const volatile float *cpu,
    const volatile unsigned long long *doorbell, float *out,
    uint width, uint top, unsigned long long sequence
) {
    __shared__ bool wait_for_cpu;
    __shared__ bool failed;
    if (threadIdx.x == 0) {
        bool miss = false;
        for (uint r = 0; r < top; ++r) miss |= sources[r] == decode_cpu;
        unsigned long long observed = 0;
        if (miss) {
            do {
                observed = *doorbell;
            } while (observed < sequence);
        }
        wait_for_cpu = miss;
        failed = observed == ~0ull;
    }
    __syncthreads();
    if (wait_for_cpu) __threadfence_system();
    const uint col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= width) return;
    float sum = 0.0f;
    if (!failed) {
        for (uint r = 0; r < top; ++r) {
            const uint source = sources[r];
            const size_t i = size_t(r) * width + col;
            const float value = source == decode_cpu ? cpu[i] :
                source == 0 ? local[i] :
                reinterpret_cast<const volatile float *>(peer_rows[source])[i];
            // Same rank order and two roundings as ExpertWork::merge_token.
            sum = __fadd_rn(sum, __fmul_rn(value, scales[r]));
        }
    }
    out[col] = sum;
}

// A chunk visit's expert merge on its primary GPU. `sources[route]` is merge_local (the
// route's row is in `local`, indexed by route), merge_skipped, or a row of `foreign` (CPU
// and peer routes, uploaded compactly). Same rank order and two roundings as
// ExpertWork::merge_token, so it matches the host merge bit for bit.
constexpr uint merge_local = 0xfffffffeu;
constexpr uint merge_skipped = 0xffffffffu;

extern "C" __global__ void chunk_merge(
    const uint *sources, const float *scales, const float *local, const float *foreign,
    const float *more_subtotals, float *out, uint width, uint top, uint peers, uint tokens
) {
    const uint col = blockIdx.x * blockDim.x + threadIdx.x;
    const uint token = blockIdx.y;
    if (col >= width) return;
    float sum = 0.0f;
    if (peers > 0) sum = __fadd_rn(sum, out[size_t(token) * width + col]);
    for (uint peer = 1; peer < peers; ++peer)
        sum = __fadd_rn(sum, more_subtotals[(size_t(peer - 1) * tokens + token) * width + col]);
    for (uint r = 0; r < top; ++r) {
        const size_t route = size_t(token) * top + r;
        const uint source = sources[route];
        if (source == merge_skipped) continue;
        const float value = source == merge_local ? local[route * width + col] :
            foreign[size_t(source) * width + col];
        sum = __fadd_rn(sum, __fmul_rn(value, scales[route]));
    }
    out[size_t(token) * width + col] = sum;
}

// All cached experts of a visit in one launch, blockIdx.z selecting the expert. Each
// expert runs the same projection body as a single-matrix launch (with its rows as
// `stored`), so outputs are bit-identical; only the launch count changes.
#define GROUPED_ENTRY(name, body, tile, shared_input)                                           \
    extern "C" __global__ void name(const ExpertTask *tasks, const float *input, float *out, \
                                    uint width, uint rows) {                                 \
        const ExpertTask task = tasks[blockIdx.z];                                           \
        if (blockIdx.y * tile >= task.count) return;                                         \
        const float *row = shared_input ? input : input + size_t(task.start) * width;        \
        body<tile>(task.weights, row,                                                       \
                   out + size_t(task.start) * rows, width, rows, rows, task.count, 0.0f);    \
    }
GROUPED_ENTRY(experts_q8r, project_q8r, 1, false)
GROUPED_ENTRY(experts_batch_q8r, project_q8r, 4, false)
GROUPED_ENTRY(experts_nv4r, project_nv4r, 1, false)
GROUPED_ENTRY(experts_batch_nv4r, project_nv4r, 4, false)
GROUPED_ENTRY(experts_nl4r, project_nl4r, 1, false)
GROUPED_ENTRY(experts_batch_nl4r, project_nl4r, 4, false)
GROUPED_ENTRY(experts_mx8r, project_mx8r, 1, false)
GROUPED_ENTRY(experts_batch_mx8r, project_mx8r, 4, false)
// A runtime stride raised NVFP4 register use from 40 to 43 on Pascal.
GROUPED_ENTRY(experts_shared_q8r, project_q8r, 1, true)
GROUPED_ENTRY(experts_shared_nv4r, project_nv4r, 1, true)
GROUPED_ENTRY(experts_shared_nl4r, project_nl4r, 1, true)
GROUPED_ENTRY(experts_shared_mx8r, project_mx8r, 1, true)

// Grouped tiled experts: blockIdx.y walks 64-token tiles of each expert's run.
#define GROUPED_TILED_ENTRY(name, format)                                                       \
    extern "C" __global__ void name(const ExpertTask *tasks, const float *input, float *out, \
                                    uint width, uint rows) {                                 \
        const ExpertTask task = tasks[blockIdx.z];                                           \
        project_tiled<format>(task.weights, input + size_t(task.start) * width,              \
                              out + size_t(task.start) * rows, width, rows, rows, task.count, \
                              0.0f);                                                         \
    }
GROUPED_TILED_ENTRY(experts_tiled_q8r, format_q8)
GROUPED_TILED_ENTRY(experts_tiled_nv4r, format_nv4)
GROUPED_TILED_ENTRY(experts_tiled_nl4r, format_nl4)
GROUPED_TILED_ENTRY(experts_tiled_mx8r, format_mx8)

#define IQ_GROUPED_ENTRIES(name, kind)                                                      \
    GROUPED_ENTRY(experts_##name, project_##name, 1, false)                                 \
    GROUPED_ENTRY(experts_batch_##name, project_##name, 4, false)                           \
    GROUPED_ENTRY(experts_shared_##name, project_##name, 1, true)                           \
    GROUPED_TILED_ENTRY(experts_tiled_##name, kind)
IQ_GROUPED_ENTRIES(iq2xxs, kind_iq2xxs)
IQ_GROUPED_ENTRIES(iq2xs, kind_iq2xs)
IQ_GROUPED_ENTRIES(iq2s, kind_iq2s)
IQ_GROUPED_ENTRIES(iq3xxs, kind_iq3xxs)

template <uint tile>
__device__ void project_q5k(const char *weights, const float *input, float *out, uint width,
                            uint stored, uint rows, uint batch, float cap) {
    project_k<kind_q5k, tile>(weights, input, out, width, stored, rows, batch, cap);
}
GROUPED_ENTRY(experts_q5k, project_q5k, 1, false)
GROUPED_ENTRY(experts_batch_q5k, project_q5k, 4, false)
GROUPED_ENTRY(experts_shared_q5k, project_q5k, 1, true)
GROUPED_TILED_ENTRY(experts_tiled_q5k, kind_q5k)

#define GROUPED_DP4A_ENTRY(name, format)                                                       \
    extern "C" __global__ void name(const ExpertTask *tasks, const signed char *codes,        \
                                    const float *scales, float *out, uint width, uint rows) { \
        const ExpertTask task = tasks[blockIdx.z];                                             \
        const size_t start = size_t(task.start) * width;                                       \
        project_tiled_dp4a<format>(task.weights, codes + start, scales + start / 32,           \
                                   out + size_t(task.start) * rows, width, rows, rows,        \
                                   task.count, 0.0f);                                          \
    }
GROUPED_DP4A_ENTRY(experts_tiled_q8r_dp4a, format_q8)
GROUPED_DP4A_ENTRY(experts_tiled_nv4r_dp4a, format_nv4)
GROUPED_DP4A_ENTRY(experts_tiled_iq2xxs_dp4a, kind_iq2xxs)
GROUPED_DP4A_ENTRY(experts_tiled_iq2xs_dp4a, kind_iq2xs)
GROUPED_DP4A_ENTRY(experts_tiled_iq2s_dp4a, kind_iq2s)
GROUPED_DP4A_ENTRY(experts_tiled_iq3xxs_dp4a, kind_iq3xxs)
GROUPED_DP4A_ENTRY(experts_tiled_q5k_dp4a, kind_q5k)

extern "C" __global__ void normalize(const float *input, const float *weight, float *out,
                                     uint width, uint heads, uint has_weight, uint clip,
                                     float epsilon, float limit, float floor, float alpha,
                                     uint position) {
    // Up to 1,024 threads: a full-width row (heads 1) runs as one block, and with 128
    // threads its 18 dependent steps per pass took about 9 us.
    __shared__ float shared[32];
    const uint token = blockIdx.y;
    const size_t offset = (size_t(token) * heads + blockIdx.x) * width;
    const size_t weight_offset = size_t(blockIdx.x) * width;
    float sum = 0;
    for (uint i = threadIdx.x; i < width; i += blockDim.x) {
        float x = input[offset + i];
        if (clip && has_weight) x *= weight[weight_offset + i];
        sum += x * x;
    }
    sum = block_sum(sum, shared);
    float factor = clip ? fminf(1.0f, limit / (sqrtf(sum) + epsilon))
                        : 1.0f / sqrtf(sum / float(width) + epsilon);
    // Apply tau separately to preserve the reference's operation order.
    const float tau = 1.0f + alpha * logf(fmaxf(1.0f, float(position + token + 1) / floor));
    for (uint i = threadIdx.x; i < width; i += blockDim.x) {
        float x = input[offset + i];
        if (clip && has_weight) x *= weight[weight_offset + i];
        x *= factor;
        if (!clip && has_weight) x *= weight[weight_offset + i];
        out[offset + i] = x * tau;
    }
}

// Sources are packed as [source][token][channel]. The host packs completed
// blocks newest first, followed by the partial block (when present).
// AttnRes mix (block attention residuals), in two launches so a decode token uses more
// than one SM. mix_scores: one 1,024-thread block per (token, source) computes that
// source's RMS factor and its score against the query. mix_blend: column blocks take
// the softmax over sources and the weighted sum. Each value is computed exactly as in
// the former single-block kernel, in the same order, so results are unchanged.
// Mix source `source` of `token`: completed blocks are stored oldest first in `stack` and
// read newest first; the last source is the current block's partial sum.
__device__ const float *mix_source(const float *stack, const float *partial, uint blocks,
                                   uint source, uint batch, uint token, uint width) {
    return source < blocks ? stack + (size_t(blocks - 1 - source) * batch + token) * width
                           : partial + size_t(token) * width;
}

extern "C" __global__ void mix_scores(const float *stack, const float *partial,
                                      const float *query, float *scores, uint width,
                                      uint batch, uint blocks, uint count) {
    __shared__ float reduce[32];
    const uint token = blockIdx.x;
    const uint source = blockIdx.y;
    const float *values = mix_source(stack, partial, blocks, source, batch, token, width);
    float squares = 0;
    for (uint i = threadIdx.x; i < width; i += blockDim.x)
        squares += values[i] * values[i];
    const float factor = 1.0f / sqrtf(block_sum(squares, reduce) / float(width) + 1e-6f);
    float dot = 0;
    for (uint i = threadIdx.x; i < width; i += blockDim.x)
        dot += query[i] * (factor * values[i]);
    const float score = block_sum(dot, reduce) * (1.0f / sqrtf(float(width)));
    if (threadIdx.x == 0) {
        scores[(size_t(token) * count + source) * 2] = factor;
        scores[(size_t(token) * count + source) * 2 + 1] = score;
    }
}

extern "C" __global__ void mix_blend(const float *stack, const float *partial,
                                     const float *scores, float *out, uint width, uint batch,
                                     uint blocks, uint count) {
    extern __shared__ float storage[];
    float *factors = storage;
    float *weights = factors + count;
    const uint token = blockIdx.y;
    if (threadIdx.x == 0) {
        const float *pairs = scores + size_t(token) * count * 2;
        float max_score = -INFINITY;
        for (uint source = 0; source < count; ++source) {
            factors[source] = pairs[2 * source];
            weights[source] = pairs[2 * source + 1];
            max_score = fmaxf(max_score, weights[source]);
        }
        float sum = 0;
        for (uint source = 0; source < count; ++source) {
            weights[source] = expf(weights[source] - max_score);
            sum += weights[source];
        }
        for (uint source = 0; source < count; ++source) weights[source] /= sum;
    }
    __syncthreads();
    const uint i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < width) {
        float result = 0;
        for (uint source = 0; source < count; ++source) {
            const float x = mix_source(stack, partial, blocks, source, batch, token, width)[i];
            result += weights[source] * (x * factors[source]);
        }
        out[size_t(token) * width + i] = result;
    }
}

extern "C" __global__ void controller_pair(const float *dest, const float *message, float *pair,
                                           uint width) {
    // Up to 1,024 threads (`MIX_THREADS`): each block normalizes one full hidden row.
    __shared__ float shared[32];
    const size_t token = blockIdx.x;
    const float *values = (blockIdx.y == 0 ? dest : message) + token * width;
    float sum = 0;
    for (uint i = threadIdx.x; i < width; i += blockDim.x) sum += values[i] * values[i];
    const float factor = 1.0f / sqrtf(block_sum(sum, shared) / float(width) + 1e-6f);
    for (uint i = threadIdx.x; i < width; i += blockDim.x)
        pair[(2 * token + blockIdx.y) * width + i] = values[i] * factor;
}

// `gain_forget` holds each token's gain row, then its forget row (`Controller`).
extern "C" __global__ void blend(const float *dest, const float *message,
                                 const float *gain_forget, float *out, uint width, size_t len) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= len) return;
    const float *gates = gain_forget + (i / width) * 2 * width + i % width;
    out[i] = (dest[i] - tanhf(gates[width]) * dest[i]) + tanhf(gates[0]) * message[i];
}

// Most past rows a convolution keeps (`kernel - 1`); the host checks the kernel size.
constexpr uint max_past = 8;

// The history ring lives in registers for the chunk and is written back at the end,
// unless `keep_history` is 0 (verifying draft tokens): then `conv_commit` later writes
// only the accepted tokens. The values and their order are the same either way.
extern "C" __global__ void convolve(const float *input, const float *weights,
                                    const float *dynamic, float *history, float *out,
                                    uint channels, uint kernel, uint head_width,
                                    uint position, uint batch, uint keep_history) {
    const uint channel = blockIdx.x * blockDim.x + threadIdx.x;
    if (channel >= channels) return;
    const uint past = kernel - 1;
    const float scale = 1.0f / sqrtf(float((head_width ? 2 : 1) * kernel + 1));
    const float *taps = weights + size_t(channel) * kernel;
    float ring[max_past];
    for (uint row = 0; row < past; ++row) ring[row] = history[size_t(row) * channels + channel];
    for (uint token = 0; token < batch; ++token) {
        const size_t index = size_t(token) * channels + channel;
        const uint oldest = (position + token) % past;
        const float current = input[index];
        float sum = 0;
        for (uint tap = 0; tap < past; ++tap) sum += taps[tap] * ring[(oldest + tap) % past];
        sum += taps[past] * current;
        if (head_width) {
            const float *dt = dynamic + (size_t(token) * (channels / head_width)
                                       + channel / head_width) * kernel;
            sum += dt[0] * current;
            for (uint lag = 1; lag < kernel; ++lag) sum += dt[lag] * ring[(oldest + past - lag) % past];
        }
        out[index] = (current + sum) * scale;
        ring[oldest] = current;
    }
    if (keep_history)
        for (uint row = 0; row < past; ++row) history[size_t(row) * channels + channel] = ring[row];
}

// Writes the first `count` rows of a verification chunk's convolution input into the
// history ring, as `convolve` would have after those tokens alone.
extern "C" __global__ void conv_commit(const float *input, float *history, uint channels,
                                       uint kernel, uint position, uint count) {
    const uint channel = blockIdx.x * blockDim.x + threadIdx.x;
    if (channel >= channels) return;
    const uint past = kernel - 1;
    for (uint token = 0; token < count; ++token)
        history[size_t((position + token) % past) * channels + channel] =
            input[size_t(token) * channels + channel];
}

// K/V storage is FP32, IEEE half or Q8_0. Loads convert to float before any arithmetic and
// stores round to nearest, so the dot products, softmax and value sums stay in FP32:
// Pascal's FP16 math is slow and would change the kernels' precision.
__device__ __forceinline__ float kv_load(const float *row, size_t index) {
    return row[index];
}
__device__ __forceinline__ float kv_load(const __half *row, size_t index) {
    return __half2float(row[index]);
}
__device__ __forceinline__ void kv_store(float *row, size_t index, float value) {
    row[index] = value;
}
__device__ __forceinline__ void kv_store(__half *row, size_t index, float value) {
    row[index] = __float2half_rn(value);
}

// Q8_0 storage: llama.cpp's block_q8_0 (32 int8 codes and one FP16 scale) with the codes
// and the scales in separate arrays, so a lane's four codes are one aligned 4-byte load.
// Scale b covers elements 32b..32b+31 of the flat cache; the host requires K/V widths
// that are multiples of 32, so a block never straddles a row.
struct q8_kv {
    signed char *codes;
    __half *scales;
};
__device__ __forceinline__ float kv_load(q8_kv kv, size_t index) {
    return float(kv.codes[index]) * __half2float(kv.scales[index / 32]);
}

struct q4_kv {
    unsigned char *codes;
    __half *scales;
};

__device__ __forceinline__ float q4_load(uint code, float scale) {
    return (int(code & 15) - 8) * scale;
}

__device__ __forceinline__ float kv_load(q4_kv kv, size_t index) {
    const uint codes = kv.codes[index / 2];
    return q4_load(codes >> (4 * (index % 2)), __half2float(kv.scales[index / 32]));
}

constexpr uint q6_head_width = 128;
__device__ static const signed char kv_levels6[32] = {
    1, 3, 6, 8, 10, 13, 15, 17, 20, 22, 25, 27, 30, 32, 35, 38,
    40, 43, 46, 50, 53, 56, 60, 64, 68, 73, 78, 84, 91, 99, 110, 127,
};

struct q6_kv {
    unsigned char *codes;
    float *scales;
};

__device__ __forceinline__ uint q6_packed(q6_kv kv, size_t group) {
    const unsigned char *codes = kv.codes + group * 3;
    return uint(codes[0]) | (uint(codes[1]) << 8) | (uint(codes[2]) << 16);
}

__device__ __forceinline__ float q6_level(uint code) {
    const int level = __ldg(kv_levels6 + (code & 31));
    return float(code & 32 ? -level : level);
}

__device__ __forceinline__ float kv_load(q6_kv kv, size_t index) {
    const uint code = q6_packed(kv, index / 4) >> (6 * (index % 4));
    return q6_level(code) * kv.scales[index / q6_head_width];
}

// Four stored K/V channels converted to float. The half version is one 8-byte load,
// the same width as the FP32 kernel's float4.
struct kv4 {
    float x, y, z, w;
};

__device__ __forceinline__ kv4 kv_load4(const float *row, size_t index) {
    const float4 value = reinterpret_cast<const float4 *>(row)[index];
    return {value.x, value.y, value.z, value.w};
}
__device__ __forceinline__ kv4 kv_load4(const __half *row, size_t index) {
    // One 8-byte load, then convert the four halves individually.
    const uint2 packed = reinterpret_cast<const uint2 *>(row)[index];
    return {
        __half2float(__ushort_as_half(static_cast<unsigned short>(packed.x))),
        __half2float(__ushort_as_half(static_cast<unsigned short>(packed.x >> 16))),
        __half2float(__ushort_as_half(static_cast<unsigned short>(packed.y))),
        __half2float(__ushort_as_half(static_cast<unsigned short>(packed.y >> 16))),
    };
}
__device__ __forceinline__ kv4 kv_load4(q8_kv kv, size_t index) {
    const char4 code = reinterpret_cast<const char4 *>(kv.codes)[index];
    const float scale = __half2float(kv.scales[index / 8]);
    return {code.x * scale, code.y * scale, code.z * scale, code.w * scale};
}

__device__ __forceinline__ kv4 kv_load4(q4_kv kv, size_t index) {
    const uint codes = reinterpret_cast<const unsigned short *>(kv.codes)[index];
    const float scale = __half2float(kv.scales[index / 8]);
    return {q4_load(codes, scale), q4_load(codes >> 4, scale),
            q4_load(codes >> 8, scale), q4_load(codes >> 12, scale)};
}

__device__ __forceinline__ kv4 kv_load4(q6_kv kv, size_t index) {
    const uint codes = q6_packed(kv, index);
    const float gain = kv.scales[index / (q6_head_width / 4)];
    return {q6_level(codes) * gain, q6_level(codes >> 6) * gain,
            q6_level(codes >> 12) * gain, q6_level(codes >> 18) * gain};
}

// The host's KvPageEntry: raw device addresses, with unused scales set to zero.
struct kv_addresses {
    unsigned long long data, scales;

    template <typename KV>
    __device__ __forceinline__ KV view() const { return reinterpret_cast<KV>(data); }
};

template <>
__device__ __forceinline__ q8_kv kv_addresses::view<q8_kv>() const {
    return {reinterpret_cast<signed char *>(data), reinterpret_cast<__half *>(scales)};
}

template <>
__device__ __forceinline__ q4_kv kv_addresses::view<q4_kv>() const {
    return {reinterpret_cast<unsigned char *>(data), reinterpret_cast<__half *>(scales)};
}

template <>
__device__ __forceinline__ q6_kv kv_addresses::view<q6_kv>() const {
    return {reinterpret_cast<unsigned char *>(data), reinterpret_cast<float *>(scales)};
}

struct kv_page {
    kv_addresses keys, values;
};

// units is the number of scalars (or four-channel vectors) per head.
__device__ __forceinline__ size_t kv_index(uint row, uint heads, uint head, uint units) {
    return (size_t(row) * heads + head) * units;
}

struct kv_slot {
    const kv_page *pages;
    uint page_rows, capacity;
    // Null for a ring or an identity-mapped full-attention slot.
    const uint *indices;

    __device__ __forceinline__ uint page_index(uint row) const {
        // A ring has just one page, even for absolute rows past capacity.
        return row < page_rows || page_rows >= capacity ? 0 : row / page_rows;
    }

    __device__ __forceinline__ uint global_page(uint local) const {
        return indices ? indices[local] : local;
    }

    __device__ __forceinline__ uint block_start(uint block, uint split, uint &local) const {
        if (!indices) {
            const uint row = block * split;
            local = page_index(row);
            return row;
        }
        const uint blocks_per_page = page_rows / split;
        local = block / blocks_per_page;
        return global_page(local) * page_rows + (block % blocks_per_page) * split;
    }
};

// Quantizes element `index` of a 32-element block held one per lane, as llama.cpp's
// quantize_row_q8_0: scale = max |x| / 127 stored as FP16, code = round(x / scale) with
// the FP32 scale.
__device__ __forceinline__ void kv_store(q8_kv kv, size_t index, float x) {
    float amax = fabsf(x);
    for (uint offset = warp / 2; offset; offset /= 2)
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, offset));
    const float scale = amax / 127.0f;
    const float inverse = scale != 0.0f ? 1.0f / scale : 0.0f;
    kv.codes[index] = static_cast<signed char>(roundf(x * inverse));
    if (index % 32 == 0) kv.scales[index / 32] = __float2half_rn(scale);
}

template <typename KV>
__device__ void append_kv_impl(const float *k, const float *v, kv_slot slot,
                              uint width, uint position, uint source_row, uint local) {
    const uint channel = blockIdx.x * blockDim.x + threadIdx.x;
    if (channel >= width) return;
    const size_t src = size_t(source_row + blockIdx.y) * width + channel;
    // The whole block writes one row and uses the same page.
    const uint row = position + blockIdx.y;
    const uint stored = row < slot.capacity ? row : row % slot.capacity;
    const uint page_index = slot.page_index(stored);
    const kv_page page = slot.pages[local == uint(-1) ? page_index : local];
    const size_t dst = size_t(stored - page_index * slot.page_rows) * width + channel;
    kv_store(page.keys.view<KV>(), dst, k[src]);
    kv_store(page.values.view<KV>(), dst, v[src]);
}

extern "C" __global__ void append_kv(const float *k, const float *v, const kv_page *pages,
                                     uint page_rows, uint capacity, const uint *,
                                     uint width, uint position, uint source_row, uint local) {
    append_kv_impl<float *>(k, v, {pages, page_rows, capacity, nullptr}, width, position, source_row, local);
}

extern "C" __global__ void append_kv_f16(const float *k, const float *v, const kv_page *pages,
                                         uint page_rows, uint capacity, const uint *,
                                         uint width, uint position, uint source_row, uint local) {
    append_kv_impl<__half *>(k, v, {pages, page_rows, capacity, nullptr}, width, position, source_row, local);
}

// One warp per 32-channel block. Width is a multiple of 32, so warps exit whole.
extern "C" __global__ void append_kv_q8(const float *k, const float *v, const kv_page *pages,
                                        uint page_rows, uint capacity, const uint *,
                                        uint width, uint position, uint source_row, uint local) {
    append_kv_impl<q8_kv>(k, v, {pages, page_rows, capacity, nullptr}, width, position, source_row, local);
}

// Rotation spreads outliers so 4-bit blocks retain accuracy. PolyStrata (MIT,
// commit d62dfac) measured KL 5.19 without it. H is orthonormal and its own
// inverse: rotating Q and K preserves their dot, and rotating the merged
// attention output returns the weighted V to the original basis.
template <uint Rows>
__device__ void hadamard(float *rows, uint width) {
    for (uint step = 1; step < width; step *= 2) {
        if (threadIdx.x < width / 2) {
            const uint lo = (threadIdx.x / step) * (2 * step) + threadIdx.x % step;
            const uint hi = lo + step;
            #pragma unroll
            for (uint row = 0; row < Rows; ++row) {
                float *head = rows + row * width;
                const float a = head[lo], b = head[hi];
                head[lo] = a + b;
                head[hi] = a - b;
            }
        }
        __syncthreads();
    }
}

extern "C" __global__ void rotate_q4(const float *in, float *out, uint width) {
    extern __shared__ float head[];
    const size_t index = (size_t(blockIdx.y) * gridDim.x + blockIdx.x) * width + threadIdx.x;
    head[threadIdx.x] = in[index];
    __syncthreads();
    hadamard<1>(head, width);
    out[index] = head[threadIdx.x] * __fdiv_rn(1.0f, __fsqrt_rn(float(width)));
}

// ggml's quantize_row_q4_0 uses the first signed maximum by magnitude. Use
// its FP32 scale for rounding the codes, but store the scale in FP16.
__device__ __forceinline__ void kv_store(q4_kv kv, size_t index, float x) {
    float amax = fabsf(x);
    for (uint offset = warp / 2; offset; offset /= 2)
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, offset));
    const int lane = __ffs(__ballot_sync(0xffffffff, fabsf(x) == amax)) - 1;
    const float m = __shfl_sync(0xffffffff, x, lane);
    const float d = (amax == 0.0f ? 0.0f : m) / -8.0f;
    const float id = d != 0.0f ? __fdiv_rn(1.0f, d) : 0.0f;
    const uint code = min(15, int(x * id + 8.5f));
    const uint other = __shfl_xor_sync(0xffffffff, code, 1);
    if (index % 2 == 0) kv.codes[index / 2] = code | (other << 4);
    if (index % 32 == 0) kv.scales[index / 32] = __float2half_rn(d);
}

extern "C" __global__ void append_kv_q4(const float *k, const float *v, const kv_page *pages,
                                        uint page_rows, uint capacity, const uint *,
                                        uint width, uint position, uint source_row, uint local,
                                        uint head_width) {
    extern __shared__ float heads[];
    const uint channel = blockIdx.x * head_width + threadIdx.x;
    const size_t src = size_t(source_row + blockIdx.y) * width + channel;
    heads[threadIdx.x] = k[src];
    heads[head_width + threadIdx.x] = v[src];
    __syncthreads();
    hadamard<2>(heads, head_width);

    const float scale = __fdiv_rn(1.0f, __fsqrt_rn(float(head_width)));
    const uint row = position + blockIdx.y;
    const uint page_index = kv_slot{pages, page_rows, capacity, nullptr}.page_index(row);
    const kv_page page = pages[local == uint(-1) ? page_index : local];
    const size_t dst = size_t(row - page_index * page_rows) * width + channel;
    kv_store(page.keys.view<q4_kv>(), dst, heads[threadIdx.x] * scale);
    kv_store(page.values.view<q4_kv>(), dst, heads[head_width + threadIdx.x] * scale);
}

__device__ __forceinline__ float q6_sum(float value, float *sums) {
    for (uint offset = warp / 2; offset; offset /= 2)
        value += __shfl_xor_sync(0xffffffff, value, offset);
    if (threadIdx.x % warp == 0) sums[threadIdx.x / warp] = value;
    __syncthreads();
    float total = 0.0f;
    for (uint w = 0; w < q6_head_width / warp; ++w) total += sums[w];
    __syncthreads();
    return total;
}

__device__ __forceinline__ void kv_store(q6_kv kv, size_t index, float x, float *sums) {
    const float rms = sqrtf(q6_sum(x * x, sums) / float(q6_head_width));
    const float t = rms > 0.0f ? fabsf(x) / rms * 127.0f / 3.7463f : 0.0f;
    uint best = 0;
    float distance = fabsf(float(kv_levels6[0]) - t);
    for (uint i = 1; i < 32; ++i) {
        const float candidate = fabsf(float(kv_levels6[i]) - t);
        if (candidate < distance) {
            best = i;
            distance = candidate;
        }
    }
    const uint code = best | (x < 0.0f ? 32 : 0);
    const float level = q6_level(code);
    const float numerator = q6_sum(x * level, sums);
    const float denominator = q6_sum(level * level, sums);
    const float gain = denominator > 0.0f ? numerator / denominator : 0.0f;
    const uint code1 = __shfl_down_sync(0xffffffff, code, 1, 4);
    const uint code2 = __shfl_down_sync(0xffffffff, code, 2, 4);
    const uint code3 = __shfl_down_sync(0xffffffff, code, 3, 4);
    if (index % 4 == 0) {
        const uint packed = code | (code1 << 6) | (code2 << 12) | (code3 << 18);
        unsigned char *dst = kv.codes + index / 4 * 3;
        dst[0] = packed;
        dst[1] = packed >> 8;
        dst[2] = packed >> 16;
    }
    if (threadIdx.x == 0) kv.scales[index / q6_head_width] = gain;
}

extern "C" __global__ void append_kv_q6(const float *k, const float *v, const kv_page *pages,
                                        uint page_rows, uint capacity, const uint *,
                                        uint width, uint position, uint source_row, uint local,
                                        uint head_width) {
    extern __shared__ float heads[];
    __shared__ float sums[q6_head_width / warp];
    const uint channel = blockIdx.x * head_width + threadIdx.x;
    const size_t src = size_t(source_row + blockIdx.y) * width + channel;
    heads[threadIdx.x] = k[src];
    heads[head_width + threadIdx.x] = v[src];
    __syncthreads();
    hadamard<2>(heads, head_width);

    const float scale = __fdiv_rn(1.0f, __fsqrt_rn(float(head_width)));
    const uint row = position + blockIdx.y;
    const uint page_index = kv_slot{pages, page_rows, capacity, nullptr}.page_index(row);
    const kv_page page = pages[local == uint(-1) ? page_index : local];
    const size_t dst = size_t(row - page_index * page_rows) * width + channel;
    kv_store(page.keys.view<q6_kv>(), dst, heads[threadIdx.x] * scale, sums);
    kv_store(page.values.view<q6_kv>(), dst, heads[head_width + threadIdx.x] * scale, sums);
}

// Directly exercise both load paths in the Q4 append test.
extern "C" __global__ void read_kv_q4(const kv_page *page, float *keys, float *values, uint len) {
    const uint index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= len / 4) return;
    const q4_kv k = page->keys.view<q4_kv>(), v = page->values.view<q4_kv>();
    for (uint i = 0; i < 4; ++i) keys[index * 4 + i] = kv_load(k, index * 4 + i);
    const kv4 val = kv_load4(v, index);
    values[index * 4] = val.x;
    values[index * 4 + 1] = val.y;
    values[index * 4 + 2] = val.z;
    values[index * 4 + 3] = val.w;
}

extern "C" __global__ void read_kv_q6(const kv_page *page, float *keys, float *values, uint len) {
    const uint index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= len / 4) return;
    const q6_kv k = page->keys.view<q6_kv>(), v = page->values.view<q6_kv>();
    for (uint i = 0; i < 4; ++i) keys[index * 4 + i] = kv_load(k, index * 4 + i);
    const kv4 val = kv_load4(v, index);
    values[index * 4] = val.x;
    values[index * 4 + 1] = val.y;
    values[index * 4 + 2] = val.z;
    values[index * 4 + 3] = val.w;
}

// Fixed absolute row ranges make a page's partial independent of the device that
// computes it (#57). This changes the reduction order once: splits no longer follow
// query-relative distances, the tiled path restarts its softmax per page, and only the
// final merge adds the sink. Every intermediate state is (maximum, sum, weighted values).
// A full-slot block starts at a multiple of split and cannot cross a page: split is
// either the whole page or ATTEND_SPLIT, which divides the page size by host assertions.
// A ring always uses page zero; only rows past capacity need the ring modulus.

template <typename KV>
__device__ void attend_impl(const float *q, const float *relative, const float *sinks,
                            const float *table, kv_slot slot,
                            float *partial, uint width, uint heads, uint kv_heads,
                            uint rel_width, uint extent, uint window,
                            uint position, uint split, uint first_block) {
    // Warps compute different logits within a tile; then channels cooperate on the
    // weighted values. Only one tile of scores is retained.
    constexpr uint tile = 32;
    __shared__ float weights[tile];
    __shared__ float carry;
    const uint head = blockIdx.x;
    const uint pos = position + blockIdx.y;
    uint local_page;
    const uint start_row = slot.block_start(first_block + blockIdx.z, split, local_page);
    const uint first = max(start_row, pos + 1 - min(pos + 1, window));
    const uint last = min(start_row + split, pos + 1);
    const uint page_start = slot.global_page(local_page) * slot.page_rows;
    const bool wrap_rows = last > slot.capacity;
    const kv_page page = slot.pages[local_page];
    const KV keys = page.keys.view<KV>(), values = page.values.view<KV>();
    const uint lane = threadIdx.x % warp;
    const uint kv_head = head / (heads / kv_heads);
    const size_t query = size_t(blockIdx.y) * heads + head;
    const float scale = 1.0f / sqrtf(float(width));
    const float sink = sinks[query];
    float maximum = -INFINITY;
    float sum = 0.0f;
    // The host limits head widths to the number of channels handled here.
    float result = 0;
    for (uint start = first; start < last; start += tile) {
        const uint count = min(tile, last - start);
        for (uint offset = threadIdx.x / warp; offset < count; offset += blockDim.x / warp) {
            const uint row = start + offset;
            const uint distance = pos - row;
            const uint stored = wrap_rows ? row % slot.capacity : row - page_start;
            const size_t kv = kv_index(stored, kv_heads, kv_head, width);
            float dot = 0;
            for (uint i = lane; i < width; i += warp)
                dot += q[query * width + i] * kv_load(keys, kv + i);
            float bias = 0;
            if (distance < extent)
                for (uint i = lane; i < rel_width; i += warp)
                    bias += relative[query * rel_width + i] * table[size_t(distance) * rel_width + i];
            dot = warp_sum(dot);
            bias = warp_sum(bias);
            if (lane == 0) weights[offset] = dot * scale + (bias - sink);
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            float next = maximum;
            for (uint i = 0; i < count; ++i) next = fmaxf(next, weights[i]);
            carry = maximum == -INFINITY ? 0.0f : expf(maximum - next);
            maximum = next;
            sum *= carry;
            for (uint i = 0; i < count; ++i) {
                weights[i] = expf(weights[i] - maximum);
                sum += weights[i];
            }
        }
        __syncthreads();
        if (threadIdx.x < width) {
            result *= carry;
            for (uint i = 0; i < count; ++i) {
                const uint row = start + i;
                const uint stored = wrap_rows ? row % slot.capacity : row - page_start;
                const size_t kv = kv_index(stored, kv_heads, kv_head, width);
                result += weights[i] * kv_load(values, kv + threadIdx.x);
            }
        }
        __syncthreads();
    }
    float *state = partial + (query * gridDim.z + blockIdx.z) * (width + 2);
    if (threadIdx.x == 0) {
        state[width] = maximum;
        state[width + 1] = sum;
    }
    if (threadIdx.x < width) state[threadIdx.x] = result;
}

extern "C" __global__ void attend(const float *q, const float *relative, const float *sinks,
                                  const float *table, const kv_page *pages, uint page_rows,
                                  uint capacity, const uint *indices,
                                  float *partial, uint width, uint heads, uint kv_heads,
                                  uint rel_width, uint extent, uint window,
                                  uint position, uint split, uint first_block) {
    attend_impl<const float *>(q, relative, sinks, table, {pages, page_rows, capacity, indices},
                              partial, width, heads, kv_heads, rel_width, extent,
                              window, position, split, first_block);
}

extern "C" __global__ void attend_f16(const float *q, const float *relative,
                                      const float *sinks, const float *table,
                                      const kv_page *pages, uint page_rows, uint capacity, const uint *indices,
                                      float *partial, uint width, uint heads, uint kv_heads,
                                      uint rel_width, uint extent, uint window,
                                      uint position, uint split, uint first_block) {
    attend_impl<const __half *>(q, relative, sinks, table, {pages, page_rows, capacity, indices},
                               partial, width, heads, kv_heads, rel_width, extent,
                               window, position, split, first_block);
}

extern "C" __global__ void attend_q8(const float *q, const float *relative,
                                      const float *sinks, const float *table,
                                      const kv_page *pages, uint page_rows, uint capacity, const uint *indices,
                                      float *partial, uint width, uint heads, uint kv_heads,
                                      uint rel_width, uint extent, uint window,
                                      uint position, uint split, uint first_block) {
    attend_impl<q8_kv>(q, relative, sinks, table, {pages, page_rows, capacity, indices},
                       partial, width, heads, kv_heads, rel_width, extent,
                       window, position, split, first_block);
}

extern "C" __global__ void attend_q4(const float *q, const float *relative,
                                     const float *sinks, const float *table,
                                     const kv_page *pages, uint page_rows, uint capacity, const uint *indices,
                                     float *partial, uint width, uint heads, uint kv_heads,
                                     uint rel_width, uint extent, uint window,
                                     uint position, uint split, uint first_block) {
    attend_impl<q4_kv>(q, relative, sinks, table, {pages, page_rows, capacity, indices},
                       partial, width, heads, kv_heads, rel_width, extent,
                       window, position, split, first_block);
}

extern "C" __global__ void attend_q6(const float *q, const float *relative,
                                     const float *sinks, const float *table,
                                     const kv_page *pages, uint page_rows, uint capacity, const uint *indices,
                                     float *partial, uint width, uint heads, uint kv_heads,
                                     uint rel_width, uint extent, uint window,
                                     uint position, uint split, uint first_block) {
    attend_impl<q6_kv>(q, relative, sinks, table, {pages, page_rows, capacity, indices},
                       partial, width, heads, kv_heads, rel_width, extent,
                       window, position, split, first_block);
}

// Split attention for decode and verification: one block per (KV head, token, split)
// serves every query head of that KV head's GQA group, so each key and value row is read
// once instead of once per query head. The block-per-head kernel took 5.3 ms of a decode
// token on the GTX 1080, 98 us per sliding-window visit for about 8 MB of K/V (floor
// about 32 us at 258 GB/s). Two rewrites that only shared K/V across the group stayed
// bit-identical and ran slower (157 and 131 us), so this one changes the arithmetic.
//
// The reduction order differs from `attend`: float4 lane partials instead of strided
// lane sums, a parallel softmax over the block's distances instead of one thread per
// tile, and per-warp value sums reduced in warp order. Results match `attend` only to
// rounding.
//
// The host launches this only when width == 128 (one float4 per lane), rel_width <= 32
// (one bias channel per lane), split <= 32, kv_heads divides heads and the group is at
// most four (one softmax warp per group head). `split_max` matches `ATTEND_SPLIT` on
// the host.
constexpr uint split_group = 4;
constexpr uint split_max = 32;

template <typename KV>
__device__ void attend_split_impl(const float *q, const float *relative,
                                  const float *sinks, const float *table,
                                  kv_slot slot,
                                  float *partial, uint width, uint heads,
                                  uint kv_heads, uint rel_width, uint extent,
                                  uint window, uint position,
                                  uint split, uint first_block) {
    __shared__ float logits[split_group * split_max];
    __shared__ float4 warp_values[split_group * 4 * warp];
    const uint kv_head = blockIdx.x;
    const uint group = heads / kv_heads;
    const uint lane = threadIdx.x % warp;
    const uint swarp = threadIdx.x / warp;
    const uint pos = position + blockIdx.y;
    uint local_page;
    const uint start_row = slot.block_start(first_block + blockIdx.z, split, local_page);
    const uint first = max(start_row, pos + 1 - min(pos + 1, window));
    const uint last = min(start_row + split, pos + 1);
    const uint count = last > first ? last - first : 0;
    const size_t base_query = size_t(blockIdx.y) * heads + kv_head * group;
    const float scale = 1.0f / sqrtf(float(width));
    const float4 *q4 = reinterpret_cast<const float4 *>(q);
    float4 query[split_group];
    float relative_q[split_group];
    float sink[split_group];
    #pragma unroll
    for (uint h = 0; h < split_group; ++h) {
        query[h] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        relative_q[h] = 0.0f;
        sink[h] = 0.0f;
        if (h < group) {
            query[h] = q4[(base_query + h) * 32 + lane];
            if (lane < rel_width) relative_q[h] = relative[(base_query + h) * rel_width + lane];
            sink[h] = sinks[base_query + h];
        }
    }
    if (count == 0) {
        // This block is outside the token's visible range.
        if (threadIdx.x == 0) {
            #pragma unroll
            for (uint h = 0; h < split_group; ++h) {
                if (h >= group) continue;
                float *state =
                    partial + ((base_query + h) * gridDim.z + blockIdx.z) * (width + 2);
                state[width] = -INFINITY;
                state[width + 1] = 0.0f;
            }
        }
        if (swarp == 0) {
            #pragma unroll
            for (uint h = 0; h < split_group; ++h) {
                if (h >= group) continue;
                float *state =
                    partial + ((base_query + h) * gridDim.z + blockIdx.z) * (width + 2);
                state[4 * lane] = 0.0f;
                state[4 * lane + 1] = 0.0f;
                state[4 * lane + 2] = 0.0f;
                state[4 * lane + 3] = 0.0f;
            }
        }
        return;
    }
    const uint page_start = slot.global_page(local_page) * slot.page_rows;
    const bool wrap_rows = last > slot.capacity;
    const kv_page page = slot.pages[local_page];
    const KV keys = page.keys.view<KV>(), values = page.values.view<KV>();
    // Logits: warps take the block's distances round robin, and every lane loads its
    // float4 of the key row once.
    for (uint offset = swarp; offset < count; offset += 4) {
        const uint row = first + offset;
        const uint distance = pos - row;
        const uint stored = wrap_rows ? row % slot.capacity : row - page_start;
        const size_t kv = kv_index(stored, kv_heads, kv_head, 32);
        const kv4 key = kv_load4(keys, kv + lane);
        const float table_value = distance < extent && lane < rel_width
                                      ? table[size_t(distance) * rel_width + lane]
                                      : 0.0f;
        #pragma unroll
        for (uint h = 0; h < split_group; ++h) {
            if (h >= group) continue;
            float dot = query[h].x * key.x + query[h].y * key.y
                      + query[h].z * key.z + query[h].w * key.w;
            dot = warp_sum(dot);
            const float bias = warp_sum(relative_q[h] * table_value);
            if (lane == 0)
                logits[h * split_max + offset] = dot * scale + (bias - sink[h]);
        }
    }
    __syncthreads();
    // One warp per group head: one distance per lane, shuffle maximum and sum.
    if (swarp < group) {
        const uint h = swarp;
        const float logit = lane < count ? logits[h * split_max + lane] : -INFINITY;
        float next = logit;
        #pragma unroll
        for (uint offset = warp / 2; offset; offset /= 2)
            next = fmaxf(next, __shfl_xor_sync(0xffffffff, next, offset));
        const float weight = lane < count ? expf(logit - next) : 0.0f;
        float total = weight;
        #pragma unroll
        for (uint offset = warp / 2; offset; offset /= 2)
            total += __shfl_xor_sync(0xffffffff, total, offset);
        if (lane < count) logits[h * split_max + lane] = weight;
        float *state = partial + ((base_query + h) * gridDim.z + blockIdx.z) * (width + 2);
        if (lane == 0) {
            state[width] = next;
            state[width + 1] = total;
        }
    }
    __syncthreads();
    // Values: distances round robin again, then sum the four warps in warp order.
    float4 result[split_group];
    #pragma unroll
    for (uint h = 0; h < split_group; ++h) result[h] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (uint offset = swarp; offset < count; offset += 4) {
        const uint row = first + offset;
        const uint stored = wrap_rows ? row % slot.capacity : row - page_start;
        const size_t kv = kv_index(stored, kv_heads, kv_head, 32);
        const kv4 value = kv_load4(values, kv + lane);
        #pragma unroll
        for (uint h = 0; h < split_group; ++h) {
            if (h >= group) continue;
            const float weight = logits[h * split_max + offset];
            result[h].x += weight * value.x;
            result[h].y += weight * value.y;
            result[h].z += weight * value.z;
            result[h].w += weight * value.w;
        }
    }
    #pragma unroll
    for (uint h = 0; h < split_group; ++h)
        if (h < group) warp_values[(h * 4 + swarp) * warp + lane] = result[h];
    __syncthreads();
    if (swarp == 0) {
        #pragma unroll
        for (uint h = 0; h < split_group; ++h) {
            if (h >= group) continue;
            float4 total = warp_values[h * 4 * warp + lane];
            #pragma unroll
            for (uint w = 1; w < 4; ++w) {
                const float4 other = warp_values[(h * 4 + w) * warp + lane];
                total.x += other.x;
                total.y += other.y;
                total.z += other.z;
                total.w += other.w;
            }
            float *state = partial + ((base_query + h) * gridDim.z + blockIdx.z) * (width + 2);
            state[4 * lane] = total.x;
            state[4 * lane + 1] = total.y;
            state[4 * lane + 2] = total.z;
            state[4 * lane + 3] = total.w;
        }
    }
}

extern "C" __global__ void attend_split(const float *q, const float *relative,
                                        const float *sinks, const float *table,
                                        const kv_page *pages, uint page_rows, uint capacity, const uint *indices,
                                        float *partial, uint width, uint heads,
                                        uint kv_heads, uint rel_width, uint extent,
                                        uint window, uint position,
                                        uint split, uint first_block) {
    attend_split_impl<const float *>(q, relative, sinks, table, {pages, page_rows, capacity, indices},
                                    partial, width, heads, kv_heads, rel_width, extent,
                                    window, position, split, first_block);
}

extern "C" __global__ void attend_split_f16(const float *q, const float *relative,
                                            const float *sinks, const float *table,
                                            const kv_page *pages, uint page_rows, uint capacity, const uint *indices,
                                            float *partial, uint width, uint heads,
                                            uint kv_heads, uint rel_width, uint extent,
                                            uint window, uint position,
                                            uint split, uint first_block) {
    attend_split_impl<const __half *>(q, relative, sinks, table, {pages, page_rows, capacity, indices},
                                     partial, width, heads, kv_heads, rel_width, extent,
                                     window, position, split, first_block);
}

extern "C" __global__ void attend_split_q8(const float *q, const float *relative,
                                            const float *sinks, const float *table,
                                            const kv_page *pages, uint page_rows, uint capacity, const uint *indices,
                                            float *partial, uint width, uint heads,
                                            uint kv_heads, uint rel_width, uint extent,
                                            uint window, uint position,
                                            uint split, uint first_block) {
    attend_split_impl<q8_kv>(q, relative, sinks, table, {pages, page_rows, capacity, indices},
                             partial, width, heads, kv_heads, rel_width, extent,
                             window, position, split, first_block);
}

extern "C" __global__ void attend_split_q4(const float *q, const float *relative,
                                           const float *sinks, const float *table,
                                           const kv_page *pages, uint page_rows, uint capacity, const uint *indices,
                                           float *partial, uint width, uint heads,
                                           uint kv_heads, uint rel_width, uint extent,
                                           uint window, uint position, uint split, uint first_block) {
    attend_split_impl<q4_kv>(q, relative, sinks, table, {pages, page_rows, capacity, indices},
                             partial, width, heads, kv_heads, rel_width, extent,
                             window, position, split, first_block);
}

extern "C" __global__ void attend_split_q6(const float *q, const float *relative,
                                           const float *sinks, const float *table,
                                           const kv_page *pages, uint page_rows, uint capacity, const uint *indices,
                                           float *partial, uint width, uint heads,
                                           uint kv_heads, uint rel_width, uint extent,
                                           uint window, uint position, uint split, uint first_block) {
    attend_split_impl<q6_kv>(q, relative, sinks, table, {pages, page_rows, capacity, indices},
                             partial, width, heads, kv_heads, rel_width, extent,
                             window, position, split, first_block);
}

// Prefill attention, flash style: one block per (KV head, `tokens` consecutive tokens)
// takes those tokens' query heads of that KV head (GQA), up to `warp_queries` rows per
// warp, and walks the keys in 32-key tiles held in shared memory. Sliding visits use
// 128 threads; full-attention visits use 256 (48 rows), which halves the key and value
// traffic per row at long context. Each
// warp owns `warp_queries` query rows and gives each lane one key of the tile, so one
// swizzled load of a key serves six queries and the queries are shared-memory
// broadcasts. The previous kernel took 12 rows (4 tokens) per block, reloaded the whole
// window for every four tokens and scored one (query, key) pair per thread from padded
// rows; sliding visits ran at about 3% of FP32 peak (issue #38).
// Each query keeps its own online softmax for this page, with no sink. Tile boundaries
// for a full slot start at the page boundary, and for a ring at the block's lowest key.
// Requires width == 128, blockDim.x of 128 or 256, rel_width == tiled_relative and
// heads / kv_heads * tokens <= blockDim.x / warp * warp_queries.
constexpr uint warp_queries = 6;
constexpr uint tiled_queries = 8 * warp_queries;
constexpr uint tiled_keys = 32;
constexpr uint tiled_relative = 16;
// One key per lane, and a 128-wide head is one float4 per lane. The host requires
// full pages to be multiples of ATTEND_SPLIT (one warp), so no full-slot tile crosses a page.
static_assert(tiled_keys == warp, "one key per lane");

template <typename KV, bool Full>
__device__ void attend_tiled_impl(const float *q, const float *relative, const float *sinks,
                                  const float *table, kv_slot slot,
                                  float *partial, uint width, uint heads,
                                  uint kv_heads, uint rel_width, uint extent,
                                  uint window, uint position, uint batch, uint tokens,
                                  uint sliding, uint first_block = 0) {
    // Keys, then the same tile's values. Key rows are swizzled by float4 (column ^ row % 8)
    // so the eight lanes of a quarter warp read eight different bank groups.
    __shared__ float4 kv_tile[tiled_keys * 32];
    __shared__ float4 q_tile[tiled_queries * 32];
    // [warp][query][key]: each lane stores one key, then the warp broadcasts four at once.
    __shared__ __align__(16) float weight_tile[tiled_queries / warp_queries][warp_queries][tiled_keys];
    __shared__ kv_page page;
    static_assert(sizeof(kv_tile) + sizeof(q_tile) + sizeof(weight_tile) + sizeof(page) <= 48 * 1024,
                  "prefill attention must fit Pascal's per-block shared memory");
    // All full-slot tiles in this block start at or within the same page. A ring
    // uses page zero (gridDim.z == 1), even if a tile wraps within it.
    if (threadIdx.x == 0) page = slot.pages[blockIdx.z];
    const uint kv_head = blockIdx.x;
    const uint group = heads / kv_heads;
    const uint first = (first_block + blockIdx.y) * tokens;
    const uint here = min(tokens, batch - first);
    const uint count = here * group;
    const float scale = 1.0f / sqrtf(float(width));
    const uint lane = threadIdx.x % warp;
    const uint warp_id = threadIdx.x / warp;
    const uint base_query = warp_id * warp_queries;
    auto &weights = weight_tile[warp_id];
    // Query n of the block: token first + n / group, head kv_head * group + n % group.
#define query_row(n) (size_t(first + (n) / group) * heads + kv_head * group + (n) % group)
    const float4 *q4 = reinterpret_cast<const float4 *>(q);
    const float4 *relative4 = reinterpret_cast<const float4 *>(relative);
    const float4 *table4 = reinterpret_cast<const float4 *>(table);
    for (uint i = threadIdx.x; i < count * 32; i += blockDim.x)
        q_tile[i] = q4[query_row(i / 32) * 32 + i % 32];
    float maximum[warp_queries], sum[warp_queries], sink[warp_queries];
    float4 result[warp_queries];
    #pragma unroll
    for (uint j = 0; j < warp_queries; ++j) {
        const uint n = base_query + j;
        maximum[j] = -INFINITY;
        sum[j] = 0.0f;
        sink[j] = n < count ? sinks[query_row(n)] : 0.0f;
        result[j] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
    const uint first_pos = position + first;
    const uint last_pos = first_pos + here - 1;
    const uint lowest = first_pos + 1 - min(first_pos + 1, window);
    const uint global_page = slot.global_page(blockIdx.z);
    const uint page_start = global_page * slot.page_rows;
    const uint first_key = sliding ? lowest : page_start;
    const uint end = sliding ? last_pos + 1 : min(last_pos + 1, page_start + slot.page_rows);
    const bool wrap_rows = end > slot.capacity;
    __syncthreads();
    for (uint start = first_key; start < end; start += tiled_keys) {
        const uint keys_here = min(tiled_keys, end - start);
        for (uint i = threadIdx.x; i < keys_here * 32; i += blockDim.x) {
            const uint k = i / 32, c = i % 32;
            const uint row = start + k;
            const uint stored = wrap_rows ? row % slot.capacity : row - page_start;
            const size_t kv = kv_index(stored, kv_heads, kv_head, 32);
            const kv4 key = kv_load4(page.keys.view<KV>(), kv + c);
            kv_tile[k * 32 + (c ^ (k % 8))] = make_float4(key.x, key.y, key.z, key.w);
        }
        __syncthreads();
        float dot[warp_queries] = {};
        const auto score_column = [&](uint c) {
            const float4 k = kv_tile[lane * 32 + (c ^ (lane % 8))];
            #pragma unroll
            for (uint j = 0; j < warp_queries; ++j) {
                const float4 query = q_tile[(base_query + j) * 32 + c];
                dot[j] += query.x * k.x;
                dot[j] += query.y * k.y;
                dot[j] += query.z * k.z;
                dot[j] += query.w * k.w;
            }
        };
        // Unroll QK by 4 and grouped PV by 2 without changing accumulation order.
        // GTX 1080, ms/launch (full 8192, full 32768, sliding 1024):
        // baseline 115.7/495.5/21.96, unrolled 77.0/333.0/25.05, other factors about
        // 129/582/24.7. Keep the original loops for sliding visits.
        if (Full) {
            #pragma unroll 4
            for (uint c = 0; c < 32; ++c)
                score_column(c);
        } else {
            for (uint c = 0; c < 32; ++c)
                score_column(c);
        }
        const uint key = start + lane;
        float carry[warp_queries];
        #pragma unroll
        for (uint j = 0; j < warp_queries; ++j) {
            const uint n = base_query + j;
            const uint token = n / group;
            const uint pos = first_pos + token;
            float logit = -INFINITY;
            if (n < count && lane < keys_here && key <= pos && pos - key < min(pos + 1, window)) {
                const uint distance = pos - key;
                float bias = 0.0f;
                if (distance < extent) {
                    const float4 *relative_row = relative4 + query_row(n) * (rel_width / 4);
                    const float4 *table_row = table4 + size_t(distance) * (tiled_relative / 4);
                    #pragma unroll
                    for (uint c = 0; c < tiled_relative / 4; ++c) {
                        const float4 r = __ldg(relative_row + c);
                        const float4 row = __ldg(table_row + c);
                        bias += r.x * row.x;
                        bias += r.y * row.y;
                        bias += r.z * row.z;
                        bias += r.w * row.w;
                    }
                }
                logit = dot[j] * scale + (bias - sink[j]);
            }
            float next = logit;
            for (uint offset = warp / 2; offset; offset /= 2)
                next = fmaxf(next, __shfl_xor_sync(0xffffffff, next, offset));
            next = fmaxf(next, maximum[j]);
            const float weight = logit == -INFINITY ? 0.0f : expf(logit - next);
            weights[j][lane] = weight;
            float total = weight;
            for (uint offset = warp / 2; offset; offset /= 2)
                total += __shfl_xor_sync(0xffffffff, total, offset);
            carry[j] = maximum[j] == -INFINITY ? 0.0f : expf(maximum[j] - next);
            sum[j] = sum[j] * carry[j] + total;
            maximum[j] = next;
        }
        __syncwarp();
        __syncthreads();
        for (uint i = threadIdx.x; i < keys_here * 32; i += blockDim.x) {
            const uint k = i / 32, c = i % 32;
            const uint row = start + k;
            const uint stored = wrap_rows ? row % slot.capacity : row - page_start;
            const size_t kv = kv_index(stored, kv_heads, kv_head, 32);
            const kv4 value = kv_load4(page.values.view<KV>(), kv + c);
            kv_tile[k * 32 + c] = make_float4(value.x, value.y, value.z, value.w);
        }
        __syncthreads();
        // Keep the per-query accumulation order byte-identical: scale by carry first,
        // then accumulate keys in ascending order and components in x, y, z, w order.
        #pragma unroll
        for (uint j = 0; j < warp_queries; ++j) {
            result[j].x *= carry[j];
            result[j].y *= carry[j];
            result[j].z *= carry[j];
            result[j].w *= carry[j];
        }
        const uint grouped_keys = keys_here / 4 * 4;
        const auto accumulate_four_keys = [&](uint k) {
            float4 values[4];
            #pragma unroll
            for (uint i = 0; i < 4; ++i)
                values[i] = kv_tile[(k + i) * 32 + lane];
            #pragma unroll
            for (uint j = 0; j < warp_queries; ++j) {
                const float4 p = *reinterpret_cast<const float4 *>(&weights[j][k]);
                const float probabilities[4] = {p.x, p.y, p.z, p.w};
                #pragma unroll
                for (uint i = 0; i < 4; ++i) {
                    const float weight = probabilities[i];
                    const float4 v = values[i];
                    result[j].x += weight * v.x;
                    result[j].y += weight * v.y;
                    result[j].z += weight * v.z;
                    result[j].w += weight * v.w;
                }
            }
        };
        if (Full) {
            #pragma unroll 2
            for (uint k = 0; k < grouped_keys; k += 4)
                accumulate_four_keys(k);
        } else {
            for (uint k = 0; k < grouped_keys; k += 4)
                accumulate_four_keys(k);
        }
        // Skip absent value rows, even though their weights are zero.
        for (uint k = grouped_keys; k < keys_here; ++k) {
            const float4 v = kv_tile[k * 32 + lane];
            #pragma unroll
            for (uint j = 0; j < warp_queries; ++j) {
                const float p = weights[j][k];
                result[j].x += p * v.x;
                result[j].y += p * v.y;
                result[j].z += p * v.z;
                result[j].w += p * v.w;
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for (uint j = 0; j < warp_queries; ++j) {
        const uint n = base_query + j;
        if (n < count) {
            float *state = partial + (size_t(global_page) * batch * heads + query_row(n))
                                     * (width + 2);
            state[4 * lane] = result[j].x;
            state[4 * lane + 1] = result[j].y;
            state[4 * lane + 2] = result[j].z;
            state[4 * lane + 3] = result[j].w;
            if (lane == 0) {
                state[width] = maximum[j];
                state[width + 1] = sum[j];
            }
        }
    }
#undef query_row
}

extern "C" __global__ void attend_tiled(const float *q, const float *relative, const float *sinks,
                                        const float *table, const kv_page *pages, uint page_rows,
                                        uint capacity, const uint *indices,
                                        float *partial, uint width, uint heads,
                                        uint kv_heads, uint rel_width, uint extent,
                                        uint window, uint position, uint batch, uint tokens,
                                        uint sliding) {
    attend_tiled_impl<const float *, false>(q, relative, sinks, table, {pages, page_rows, capacity, indices},
                                    partial, width, heads, kv_heads, rel_width, extent,
                                    window, position, batch, tokens, sliding);
}

extern "C" __global__ void attend_tiled_f16(const float *q, const float *relative,
                                            const float *sinks, const float *table,
                                            const kv_page *pages, uint page_rows, uint capacity,
                                            const uint *indices,
                                            float *partial, uint width, uint heads, uint kv_heads,
                                            uint rel_width, uint extent,
                                            uint window, uint position, uint batch,
                                            uint tokens, uint sliding) {
    attend_tiled_impl<const __half *, false>(q, relative, sinks, table, {pages, page_rows, capacity, indices},
                                     partial, width, heads, kv_heads, rel_width, extent,
                                     window, position, batch, tokens, sliding);
}

extern "C" __global__ void attend_tiled_q8(const float *q, const float *relative,
                                            const float *sinks, const float *table,
                                            const kv_page *pages, uint page_rows, uint capacity,
                                            const uint *indices,
                                            float *partial, uint width, uint heads, uint kv_heads,
                                            uint rel_width, uint extent,
                                            uint window, uint position, uint batch,
                                            uint tokens, uint sliding) {
    attend_tiled_impl<q8_kv, false>(q, relative, sinks, table, {pages, page_rows, capacity, indices},
                             partial, width, heads, kv_heads, rel_width, extent,
                             window, position, batch, tokens, sliding);
}

extern "C" __global__ void attend_tiled_q4(const float *q, const float *relative,
                                           const float *sinks, const float *table,
                                           const kv_page *pages, uint page_rows, uint capacity,
                                           const uint *indices, float *partial, uint width, uint heads,
                                           uint kv_heads, uint rel_width, uint extent,
                                           uint window, uint position, uint batch,
                                           uint tokens, uint sliding) {
    attend_tiled_impl<q4_kv, false>(q, relative, sinks, table, {pages, page_rows, capacity, indices},
                             partial, width, heads, kv_heads, rel_width, extent,
                             window, position, batch, tokens, sliding);
}

extern "C" __global__ void attend_tiled_q6(const float *q, const float *relative,
                                           const float *sinks, const float *table,
                                           const kv_page *pages, uint page_rows, uint capacity,
                                           const uint *indices, float *partial, uint width, uint heads,
                                           uint kv_heads, uint rel_width, uint extent,
                                           uint window, uint position, uint batch,
                                           uint tokens, uint sliding) {
    attend_tiled_impl<q6_kv, false>(q, relative, sinks, table, {pages, page_rows, capacity, indices},
                             partial, width, heads, kv_heads, rel_width, extent,
                             window, position, batch, tokens, sliding);
}

#define ATTEND_TILED_FULL(name, KV) \
    extern "C" __global__ void name(const float *q, const float *relative, const float *sinks, \
                                    const float *table, const kv_page *pages, uint page_rows, \
                                    uint capacity, const uint *indices, float *partial, \
                                    uint width, uint heads, uint kv_heads, uint rel_width, uint extent, \
                                    uint window, uint position, uint batch, uint tokens, uint first_block) { \
        attend_tiled_impl<KV, true>(q, relative, sinks, table, {pages, page_rows, capacity, indices}, \
                                    partial, width, heads, kv_heads, rel_width, extent, \
                                    window, position, batch, tokens, 0, first_block); \
    }
ATTEND_TILED_FULL(attend_tiled_full_f32, const float *)
ATTEND_TILED_FULL(attend_tiled_full_f16, const __half *)
ATTEND_TILED_FULL(attend_tiled_full_q8, q8_kv)
ATTEND_TILED_FULL(attend_tiled_full_q4, q4_kv)
ATTEND_TILED_FULL(attend_tiled_full_q6, q6_kv)
#undef ATTEND_TILED_FULL

// Merge the blocks of one page in absolute row order. Masked blocks have no mass.
extern "C" __global__ void attend_page(const float *partial, float *page, uint width,
                                       uint heads, uint total_blocks, uint blocks_per_page,
                                       const uint *indices) {
    const size_t query = size_t(blockIdx.y) * heads + blockIdx.x;
    const uint stride = width + 2;
    const uint first_block = blockIdx.z * blocks_per_page;
    const uint splits = min(blocks_per_page, total_blocks - first_block);
    const float *states = partial + (query * total_blocks + first_block) * stride;
    const uint global_page = indices ? indices[blockIdx.z] : blockIdx.z;
    float *out = page + (size_t(global_page) * gridDim.y * heads + query) * stride;
    __shared__ float maximum;
    extern __shared__ float factors[];
    if (threadIdx.x == 0) {
        float m = -INFINITY;
        for (uint b = 0; b < splits; ++b)
            m = fmaxf(m, states[b * stride + width]);
        maximum = m;
    }
    __syncthreads();
    for (uint b = threadIdx.x; b < splits; b += blockDim.x) {
        const float m = states[b * stride + width];
        factors[b] = m == -INFINITY ? 0.0f : expf(m - maximum);
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float sum = 0.0f;
        for (uint b = 0; b < splits; ++b)
            sum += states[b * stride + width + 1] * factors[b];
        out[width] = maximum;
        out[width + 1] = sum;
    }
    if (threadIdx.x < width) {
        float result = 0.0f;
        for (uint b = 0; b < splits; ++b)
            result += states[b * stride + threadIdx.x] * factors[b];
        out[threadIdx.x] = result;
    }
}

constexpr uint ringloop_channels = 128;
constexpr uint ringloop_state = ringloop_channels + 2;
constexpr uint ringloop_tile = 32;
constexpr uint ringloop_group = 4;
constexpr uint ringloop_queries_per_warp = 4;

extern "C" __global__ void ringloop_qkv(
    const float *fused, const float *q_weight, const float *k_weight,
    const float *frequencies, float *queries, float *keys, float *values,
    uint heads, uint kv_heads, uint rope_half, float epsilon, uint position) {
    const uint token = blockIdx.y;
    const uint head = blockIdx.x;
    const uint channel = threadIdx.x;
    const size_t offset = (size_t(token) * (heads + 2 * kv_heads) + head) * ringloop_channels;
    const float x = fused[offset + channel];
    if (head >= heads + kv_heads) {
        values[kv_index(token, kv_heads, head - heads - kv_heads, ringloop_channels) + channel] = x;
        return;
    }
    __shared__ float sums[ringloop_channels / warp];
    __shared__ float normed[ringloop_channels];
    const bool query = head < heads;
    const float sum = block_sum(x * x, sums);
    const float inv_rms = 1.0f / sqrtf(sum / float(ringloop_channels) + epsilon);
    const float norm = (x * inv_rms) * (query ? q_weight[channel] : k_weight[channel]);
    normed[channel] = norm;
    __syncthreads();
    float *row = query
        ? queries + kv_index(token, heads, head, ringloop_channels)
        : keys + kv_index(token, kv_heads, head - heads, ringloop_channels);
    if (channel < rope_half) {
        float sin, cos;
        sincosf(float(position + token) * frequencies[channel], &sin, &cos);
        const float y = normed[channel + rope_half];
        row[channel] = norm * cos - y * sin;
        row[channel + rope_half] = y * cos + norm * sin;
    } else if (channel >= 2 * rope_half) {
        row[channel] = norm;
    }
}

__device__ __forceinline__ float ringloop_dot4(float4 a, float4 b) {
    return a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
}

__device__ __forceinline__ float ringloop_warp_max(float value) {
    for (uint offset = warp / 2; offset; offset /= 2)
        value = fmaxf(value, __shfl_xor_sync(0xffffffff, value, offset));
    return value;
}

__device__ __forceinline__ void ringloop_accumulate(float4 &sum, float4 value, float weight) {
    sum.x += weight * value.x;
    sum.y += weight * value.y;
    sum.z += weight * value.z;
    sum.w += weight * value.w;
}

extern "C" __global__ void ringloop_attend_split(
    const float4 *queries, const kv_page *pages, float *partial,
    uint page_rows, uint heads, uint kv_heads, uint position) {
    __shared__ float logits[ringloop_group][ringloop_tile];
    const uint lane = threadIdx.x % warp;
    const uint warp_id = threadIdx.x / warp;
    const uint group = heads / kv_heads;
    const uint kv_head = blockIdx.x;
    const uint first = blockIdx.z * ringloop_tile;
    const uint end = position + blockIdx.y + 1;
    const uint count = first < end ? min(ringloop_tile, end - first) : 0;
    const uint stored = first % page_rows;
    const size_t query = size_t(blockIdx.y) * heads + kv_head * group;
    const kv_page page = pages[first / page_rows];
    const float4 *keys = reinterpret_cast<const float4 *>(page.keys.data);
    const float4 *values = reinterpret_cast<const float4 *>(page.values.data);
    float4 q[ringloop_group];
    for (uint h = 0; h < group; ++h)
        q[h] = queries[(query + h) * warp + lane];
    const float scale = 1.0f / sqrtf(float(ringloop_channels));
    for (uint row = warp_id; row < count; row += ringloop_group) {
        const float4 key = keys[kv_index(stored + row, kv_heads, kv_head, warp) + lane];
        for (uint h = 0; h < group; ++h) {
            const float score = warp_sum(ringloop_dot4(q[h], key));
            if (!lane) logits[h][row] = score * scale;
        }
    }
    __syncthreads();
    if (warp_id >= group) return;
    const float score = lane < count ? logits[warp_id][lane] : -INFINITY;
    const float maximum = ringloop_warp_max(score);
    const float weight = lane < count ? expf(score - maximum) : 0.0f;
    const float sum = warp_sum(weight);
    float4 result = {};
    for (uint row = 0; row < count; ++row)
        ringloop_accumulate(result, values[kv_index(stored + row, kv_heads, kv_head, warp) + lane],
                            __shfl_sync(0xffffffff, weight, row));
    float *state = partial + ((query + warp_id) * gridDim.z + blockIdx.z) * ringloop_state;
    state[4 * lane] = result.x;
    state[4 * lane + 1] = result.y;
    state[4 * lane + 2] = result.z;
    state[4 * lane + 3] = result.w;
    if (!lane) {
        state[ringloop_channels] = maximum;
        state[ringloop_channels + 1] = sum;
    }
}

extern "C" __global__ void ringloop_attend_tiled(
    const float4 *queries, const kv_page *pages, float *partial, uint page_rows,
    uint heads, uint kv_heads, uint position, uint batch, uint tokens, uint first_block) {
    constexpr uint per_warp = ringloop_queries_per_warp;
    constexpr uint query_tile = 8 * per_warp;
    __shared__ float4 kv_tile[ringloop_tile][warp];
    __shared__ float4 q_tile[query_tile][warp];
    const uint lane = threadIdx.x % warp;
    const uint warp_id = threadIdx.x / warp;
    const uint kv_head = blockIdx.x;
    const uint group = heads / kv_heads;
    const uint first = (first_block + blockIdx.y) * tokens;
    const uint count = min(tokens, batch - first) * group;
    const uint page_start = blockIdx.z * page_rows;
    const uint end = min(page_start + page_rows, position + first + count / group);
    const kv_page page = pages[blockIdx.z];
    const float4 *keys = reinterpret_cast<const float4 *>(page.keys.data);
    const float4 *values = reinterpret_cast<const float4 *>(page.values.data);
    const auto query_index = [&](uint n) {
        return size_t(first + n / group) * heads + kv_head * group + n % group;
    };
    for (uint i = threadIdx.x; i < count * warp; i += blockDim.x)
        q_tile[i / warp][i % warp] = queries[query_index(i / warp) * warp + i % warp];
    float maximum[per_warp], sum[per_warp] = {};
    float4 result[per_warp] = {};
    for (uint j = 0; j < per_warp; ++j) maximum[j] = -INFINITY;
    const float scale = 1.0f / sqrtf(float(ringloop_channels));
    __syncthreads();
    for (uint start = page_start; start < end; start += ringloop_tile) {
        const uint rows = min(ringloop_tile, end - start);
        for (uint i = threadIdx.x; i < rows * warp; i += blockDim.x) {
            const uint row = i / warp, channel = i % warp;
            const size_t base = kv_index(start - page_start + row, kv_heads, kv_head, warp);
            kv_tile[row][channel ^ (row % 8)] = keys[base + channel];
        }
        __syncthreads();
        float weights[per_warp], carry[per_warp];
        uint visible[per_warp];
        #pragma unroll
        for (uint j = 0; j < per_warp; ++j) {
            const uint n = warp_id * per_warp + j;
            const uint pos = position + first + n / group;
            visible[j] = n < count && start <= pos ? min(rows, pos - start + 1) : 0;
            float score = -INFINITY;
            if (lane < visible[j]) {
                float dot = 0.0f;
                #pragma unroll 4
                for (uint c = 0; c < warp; ++c)
                    dot += ringloop_dot4(q_tile[n][c], kv_tile[lane][c ^ (lane % 8)]);
                score = dot * scale;
            }
            const float next = fmaxf(maximum[j], ringloop_warp_max(score));
            weights[j] = lane < visible[j] ? expf(score - next) : 0.0f;
            carry[j] = maximum[j] == -INFINITY ? 0.0f : expf(maximum[j] - next);
            sum[j] = sum[j] * carry[j] + warp_sum(weights[j]);
            maximum[j] = next;
        }
        __syncthreads();
        for (uint i = threadIdx.x; i < rows * warp; i += blockDim.x) {
            const uint row = i / warp, channel = i % warp;
            const size_t base = kv_index(start - page_start + row, kv_heads, kv_head, warp);
            kv_tile[row][channel] = values[base + channel];
        }
        __syncthreads();
        #pragma unroll
        for (uint j = 0; j < per_warp; ++j) {
            result[j].x *= carry[j];
            result[j].y *= carry[j];
            result[j].z *= carry[j];
            result[j].w *= carry[j];
            for (uint row = 0; row < visible[j]; ++row)
                ringloop_accumulate(result[j], kv_tile[row][lane], __shfl_sync(0xffffffff, weights[j], row));
        }
        __syncthreads();
    }
    #pragma unroll
    for (uint j = 0; j < per_warp; ++j) {
        const uint n = warp_id * per_warp + j;
        if (n >= count) continue;
        const size_t index = size_t(blockIdx.z) * batch * heads + query_index(n);
        float *state = partial + index * ringloop_state;
        state[4 * lane] = result[j].x;
        state[4 * lane + 1] = result[j].y;
        state[4 * lane + 2] = result[j].z;
        state[4 * lane + 3] = result[j].w;
        if (!lane) {
            state[ringloop_channels] = maximum[j];
            state[ringloop_channels + 1] = sum[j];
        }
    }
}

extern "C" __global__ void ringloop_attend_merge(
    const float *partial, float *out, uint heads, uint pages) {
    const size_t query = size_t(blockIdx.y) * heads + blockIdx.x;
    const size_t stride = size_t(gridDim.y) * heads * ringloop_state;
    const float *states = partial + query * ringloop_state;
    const uint channel = threadIdx.x;
    float maximum = -INFINITY;
    for (uint page = 0; page < pages; ++page)
        maximum = fmaxf(maximum, states[page * stride + ringloop_channels]);
    float sum = 0.0f;
    float result = 0.0f;
    for (uint page = 0; page < pages; ++page) {
        const float *state = states + page * stride;
        const float m = state[ringloop_channels];
        if (m == -INFINITY) continue;
        const float weight = expf(m - maximum);
        sum += state[ringloop_channels + 1] * weight;
        result += state[channel] * weight;
    }
    out[query * ringloop_channels + channel] = sum > 0.0f ? result / sum : 0.0f;
}

extern "C" __global__ void attend_combine(const float *partial, float *out, uint width,
                                          uint heads, uint splits) {
    const size_t query = size_t(blockIdx.y) * heads + blockIdx.x;
    const float *states = partial + query * splits * (width + 2);
    // Split 0 holds the sink, so the maximum is finite. Splits past a token's context
    // hold maximum -inf and sum 0 and add exactly zero.
    float maximum = states[width];
    for (uint split = 1; split < splits; ++split)
        maximum = fmaxf(maximum, states[split * (width + 2) + width]);
    float sum = 0;
    float result = 0;
    for (uint split = 0; split < splits; ++split) {
        const float *state = states + split * (width + 2);
        const float factor = expf(state[width] - maximum);
        sum += state[width + 1] * factor;
        if (threadIdx.x < width) result += state[threadIdx.x] * factor;
    }
    if (threadIdx.x < width) out[query * width + threadIdx.x] = result * (1.0f / sum);
}

// The target's page-major partials exclude the sink. Add it once before the pages.
extern "C" __global__ void attend_merge(const float *partial, float *out, uint width,
                                        uint heads, uint pages) {
    const size_t query = size_t(blockIdx.y) * heads + blockIdx.x;
    const float *states = partial + query * (width + 2);
    const size_t stride = size_t(gridDim.y) * heads * (width + 2);
    float maximum = 0.0f;
    for (uint i = 0; i < pages; ++i)
        maximum = fmaxf(maximum, states[i * stride + width]);
    float sum = expf(-maximum);
    float result = 0;
    for (uint i = 0; i < pages; ++i) {
        const float *state = states + i * stride;
        const float factor = expf(state[width] - maximum);
        sum += state[width + 1] * factor;
        if (threadIdx.x < width) result += state[threadIdx.x] * factor;
    }
    if (threadIdx.x < width) out[query * width + threadIdx.x] = result * (1.0f / sum);
}

__device__ float sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }

extern "C" __global__ void gate(const float *value, const float *logit, float *out, size_t len) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < len) out[i] = value[i] * sigmoid(logit[i]);
}

extern "C" __global__ void loop_contrast(const float *strong, const float *weak, float *out,
                                         float weight, size_t len) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < len) out[i] = __fadd_rn(strong[i], __fmul_rn(weight, __fsub_rn(strong[i], weak[i])));
}

extern "C" __global__ void add(const float *a, const float *b, float *out, size_t len) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < len) out[i] = a[i] + b[i];
}

// Most experts a token can use; the host checks `top` against it.
constexpr uint route_top = 64;

extern "C" __global__ void route(const float *logits, const float *bias, const uint *forced,
                                 uint *chosen, float *weights, uint experts, uint top,
                                 uint has_bias, uint has_forced, float scale) {
    extern __shared__ float probabilities[];
    float *scores = probabilities + experts;
    // The picks stay in shared memory for the serial normalization below.
    __shared__ uint picked[route_top];
    const size_t base = size_t(blockIdx.x) * top;
    for (uint i = threadIdx.x; i < experts; i += blockDim.x) {
        const float prob = sigmoid(logits[size_t(blockIdx.x) * experts + i]);
        probabilities[i] = prob;
        scores[i] = has_bias ? prob + bias[i] : prob;
    }
    if (has_forced)
        for (uint rank = threadIdx.x; rank < top; rank += blockDim.x) picked[rank] = forced[base + rank];
    __syncthreads();
    // An expert's rank is the number of experts ahead of it: a higher score, or an equal
    // score at a lower index, as in a serial argmax scan. Selection involves no
    // arithmetic, so the chosen experts are exact. This replaces one block-wide argmax
    // per rank, whose barriers made routing about 13 us per visit.
    if (!has_forced)
        for (uint i = threadIdx.x; i < experts; i += blockDim.x) {
            const float score = scores[i];
            uint rank = 0;
            for (uint j = 0; j < experts; ++j) {
                const float other = scores[j];
                rank += other > score || (other == score && j < i);
            }
            if (rank < top) picked[rank] = i;
        }
    __syncthreads();
    // Thread 0 normalizes the weights in rank order.
    if (threadIdx.x == 0) {
        float sum = 0;
        for (uint rank = 0; rank < top; ++rank) sum += probabilities[picked[rank]];
        sum += 1e-20f;
        for (uint rank = 0; rank < top; ++rank) {
            chosen[base + rank] = picked[rank];
            weights[base + rank] = probabilities[picked[rank]] / sum * scale;
        }
    }
}

extern "C" __global__ void expert_gather(
    const float *input, const uint *ranks, float *out,
    uint offset, uint width, uint top
) {
    const uint column = blockIdx.x * blockDim.x + threadIdx.x;
    const uint lane = blockIdx.y;
    if (column < width) {
        const uint token = ranks[offset + lane] / top;
        out[lane * width + column] = input[size_t(token) * width + column];
    }
}

extern "C" __global__ void expert_situ(
    const float *gate_up, float *out, uint hidden, float beta, float linear_beta
) {
    const uint column = blockIdx.x * blockDim.x + threadIdx.x;
    const uint lane = blockIdx.y;
    if (column < hidden) {
        const float gate = gate_up[lane * 2 * hidden + column];
        const float up = gate_up[lane * 2 * hidden + hidden + column];
        const float gate_tanh = beta * tanhf(gate / beta);
        const float up_tanh = linear_beta * tanhf(up / linear_beta);
        out[lane * hidden + column] = gate_tanh * (1.0f / (1.0f + expf(-gate))) * up_tanh;
    }
}

extern "C" __global__ void expert_subtotal(
    const float *values, const uint *rows, const float *scales, float *out, uint width, uint top
) {
    const uint column = blockIdx.x * blockDim.x + threadIdx.x;
    const uint token = blockIdx.y;
    if (column >= width) return;
    float sum = 0.0f;
    for (uint rank = 0; rank < top; ++rank) {
        const uint route = token * top + rank;
        const uint row = rows[route];
        if (row != 0xffffffffu)
            sum = __fadd_rn(sum, __fmul_rn(values[size_t(row) * width + column], scales[route]));
    }
    out[size_t(token) * width + column] = sum;
}

__device__ __forceinline__ int total_order_key(float value) {
    const int bits = __float_as_int(value);
    return bits ^ ((bits >> 31) & 0x7fffffff);
}

extern "C" __global__ void greedy_argmax(const float *logits, uint count, uint *out) {
    __shared__ int keys[1024];
    __shared__ uint ids[1024];
    __shared__ uint nonfinite;
    const uint lane = threadIdx.x;
    if (lane == 0) nonfinite = 0;
    __syncthreads();
    int best_key = 0;
    uint best = 0xffffffffu;
    bool bad = false;
    for (uint index = lane; index < count; index += blockDim.x) {
        const float value = logits[index];
        if (!isfinite(value)) {
            bad = true;
            continue;
        }
        const int key = total_order_key(value);
        if (best == 0xffffffffu || key > best_key) {
            best_key = key;
            best = index;
        }
    }
    if (bad) atomicOr(&nonfinite, 1u);
    keys[lane] = best_key;
    ids[lane] = best;
    __syncthreads();
    for (uint stride = blockDim.x / 2; stride > 0; stride /= 2) {
        if (lane < stride) {
            const uint other = ids[lane + stride];
            const int other_key = keys[lane + stride];
            const uint mine = ids[lane];
            if (other != 0xffffffffu &&
                (mine == 0xffffffffu || other_key > keys[lane] ||
                 (other_key == keys[lane] && other < mine))) {
                keys[lane] = other_key;
                ids[lane] = other;
            }
        }
        __syncthreads();
    }
    if (lane == 0) {
        out[0] = ids[0];
        out[1] = nonfinite;
    }
}

extern "C" __global__ void expert_scatter(
    const float *input, const uint *ranks, float *out, uint offset, uint width
) {
    const uint column = blockIdx.x * blockDim.x + threadIdx.x;
    const uint lane = blockIdx.y;
    if (column < width) {
        out[size_t(ranks[offset + lane]) * width + column] = input[lane * width + column];
    }
}

// DSpark drafter (`cuda/dspark.rs`). Drafts only steer speculation; verification by the
// target decides every output token, so these kernels favor simplicity.

// out[row] = sum over taps of weights[tap] * features[tap][row]; features are stored
// tap-major with `stride` rows per tap.
extern "C" __global__ void feature_mix(const float *features, const float *weights, float *out,
                                       uint width, uint taps, uint stride) {
    const uint channel = blockIdx.x * blockDim.x + threadIdx.x;
    if (channel >= width) return;
    const uint row = blockIdx.y;
    float sum = 0;
    for (uint tap = 0; tap < taps; ++tap)
        sum += weights[tap] * features[(size_t(tap) * stride + row) * width + channel];
    out[size_t(row) * width + channel] = sum;
}

// Rotary position embedding, rotating channel i with i + width / 2 (the "NeoX" layout),
// for `rows` rows of `heads` heads at positions position + row.
extern "C" __global__ void rope(float *x, uint heads, uint width, uint position, float theta) {
    const uint half = width / 2;
    const uint i = threadIdx.x;
    if (i >= half) return;
    float *head = x + (size_t(blockIdx.y) * heads + blockIdx.x) * width;
    const float frequency = powf(theta, -2.0f * float(i) / float(width));
    float sine, cosine;
    sincosf(float(position + blockIdx.y) * frequency, &sine, &cosine);
    const float a = head[i], b = head[i + half];
    head[i] = a * cosine - b * sine;
    head[i + half] = b * cosine + a * sine;
}

// One block per (draft row, head): attends without a causal mask to context keys
// [first, last) of the drafter cache, then to the block's own `rows` keys.
extern "C" __global__ void draft_attend(const float *q, const float *cache_keys,
                                        const float *cache_values, const float *block_keys,
                                        const float *block_values, float *partial, uint width,
                                        uint heads, uint kv_heads, uint rows, uint first,
                                        uint last, uint split) {
    constexpr uint tile = 32;
    __shared__ float weights[tile];
    __shared__ float carry;
    const uint head = blockIdx.x, row = blockIdx.y;
    const uint kv_head = head / (heads / kv_heads);
    const float *query = q + (size_t(row) * heads + head) * width;
    const float scale = 1.0f / sqrtf(float(width));
    const uint context = last - first, total = context + rows;
    const uint lane = threadIdx.x % warp;
    auto key_row = [&](uint t, const float *cache, const float *block) {
        return t < context ? cache + (size_t(first + t) * kv_heads + kv_head) * width
                           : block + (size_t(t - context) * kv_heads + kv_head) * width;
    };
    // blockIdx.z takes keys [z * split, (z + 1) * split); `attend_combine` merges them.
    const uint begin = blockIdx.z * split, end = min(total, begin + split);
    float maximum = -INFINITY, sum = 0, result = 0;
    for (uint start = begin; start < end; start += tile) {
        const uint count = min(tile, end - start);
        for (uint offset = threadIdx.x / warp; offset < count; offset += blockDim.x / warp) {
            const float *key = key_row(start + offset, cache_keys, block_keys);
            float dot = 0;
            for (uint i = lane; i < width; i += warp) dot += query[i] * key[i];
            dot = warp_sum(dot);
            if (lane == 0) weights[offset] = dot * scale;
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            float next = maximum;
            for (uint i = 0; i < count; ++i) next = fmaxf(next, weights[i]);
            carry = expf(maximum - next);
            maximum = next;
            sum *= carry;
            for (uint i = 0; i < count; ++i) {
                weights[i] = expf(weights[i] - maximum);
                sum += weights[i];
            }
        }
        __syncthreads();
        if (threadIdx.x < width) {
            result *= carry;
            for (uint i = 0; i < count; ++i)
                result += weights[i] * key_row(start + i, cache_values, block_values)[threadIdx.x];
        }
        __syncthreads();
    }
    // Thread 0 tracks the softmax state.
    float *state = partial + ((size_t(row) * heads + head) * gridDim.z + blockIdx.z) * (width + 2);
    if (threadIdx.x == 0) {
        state[width] = maximum;
        state[width + 1] = sum;
    }
    if (threadIdx.x < width) state[threadIdx.x] = result;
}

extern "C" __global__ void swiglu(const float *gate, const float *up, float *out, size_t len) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < len) out[i] = gate[i] / (1.0f + expf(-gate[i])) * up[i];
}

extern "C" __global__ void ringloop_swiglu(float *gate, const float *up, uint width) {
    const uint channel = blockIdx.x * blockDim.x + threadIdx.x;
    if (channel >= width) return;
    const size_t i = size_t(blockIdx.y) * width + channel;
    const float value = gate[i];
    const float sigmoid = 1.0f / (1.0f + expf(-value));
    gate[i] = (value * sigmoid) * up[i];
}

extern "C" __global__ void ringloop_bank_scores(
    const float *bank, const float *query, float *scores, uint width
) {
    __shared__ float reduce[32];
    const uint depth = blockIdx.x, token = blockIdx.y;
    const float *values = bank + (size_t(depth) * gridDim.y + token) * width;
    float squares = 0;
    for (uint i = threadIdx.x; i < width; i += blockDim.x)
        squares += values[i] * values[i];
    const float factor = 1.0f / sqrtf(block_sum(squares, reduce) / float(width) + 1e-6f);
    float dot = 0;
    for (uint i = threadIdx.x; i < width; i += blockDim.x)
        dot += query[i] * (values[i] * factor);
    const float score = block_sum(dot, reduce) * (1.0f / sqrtf(float(width)));
    if (threadIdx.x == 0) scores[size_t(token) * gridDim.x + depth] = score;
}

extern "C" __global__ void ringloop_bank_read(
    const float *bank, const float *scores, float *message, uint width, uint depth
) {
    extern __shared__ float weights[];
    const uint token = blockIdx.y;
    if (threadIdx.x == 0) {
        const float *row = scores + size_t(token) * depth;
        float maximum = -INFINITY;
        for (uint source = 0; source < depth; ++source) maximum = fmaxf(maximum, row[source]);
        float sum = 0;
        for (uint source = 0; source < depth; ++source) {
            weights[source] = expf(row[source] - maximum);
            sum += weights[source];
        }
        for (uint source = 0; source < depth; ++source) weights[source] /= sum;
    }
    __syncthreads();
    const uint channel = blockIdx.x * blockDim.x + threadIdx.x;
    if (channel >= width) return;
    float value = 0;
    for (uint source = 0; source < depth; ++source)
        value += weights[source] * bank[(size_t(source) * gridDim.y + token) * width + channel];
    message[size_t(token) * width + channel] = value;
}

extern "C" __global__ void ringloop_controller_blend(
    const float *input, const float *message, const float *gain_forget,
    float *delta, float *norm_input, uint width
) {
    const uint channel = blockIdx.x * blockDim.x + threadIdx.x;
    if (channel >= width) return;
    const size_t token = blockIdx.y;
    const size_t index = token * width + channel;
    const float *gates = gain_forget + token * 2 * width + channel;
    const float x = input[index];
    const float change = -tanhf(gates[width]) * x + tanhf(gates[0]) * message[index];
    delta[index] = change;
    norm_input[index] = x + change;
}
