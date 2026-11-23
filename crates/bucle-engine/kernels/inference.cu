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

extern "C" __global__ void embedding(const char *weights, const uint *ids, float *out,
                                     uint kind, uint width) {
    const uint channel = blockIdx.x * blockDim.x + threadIdx.x;
    if (channel >= width) return;
    const char *row = weights + size_t(ids[blockIdx.y]) * row_bytes(kind, width);
    const char *block = row + size_t(channel / warp) * 34;
    out[size_t(blockIdx.y) * width + channel] =
        kind == 3 ? q8_scale(block) * static_cast<signed char>(block[2 + channel % warp])
                  : scalar(row, kind, channel);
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

extern "C" __global__ void matvec_wide(const char *weights, const float *input, float *out,
                                       uint kind, uint width, uint rows, uint batch, float cap) {
    project_wide<1>(weights, input, out, kind, width, rows, batch, cap);
}

extern "C" __global__ void matbatch_wide(const char *weights, const float *input, float *out,
                                         uint kind, uint width, uint rows, uint batch, float cap) {
    project_wide<4>(weights, input, out, kind, width, rows, batch, cap);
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

extern "C" __global__ void matvec_q8r(const char *weights, const float *input, float *out,
                                      uint width, uint stored, uint rows, uint batch,
                                      float cap) {
    project_q8r<1>(weights, input, out, width, stored, rows, batch, cap);
}

extern "C" __global__ void matbatch_q8r(const char *weights, const float *input, float *out,
                                        uint width, uint stored, uint rows, uint batch,
                                        float cap) {
    project_q8r<4>(weights, input, out, width, stored, rows, batch, cap);
}

// Up to eight repacked Q8_0 matrices that read the same input, in one launch:
// blockIdx.z picks the matrix. Each runs the single-matrix body, so outputs are
// bit-identical to separate launches.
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
MULTI_ENTRY(matvec_multi_q8r, 1)
MULTI_ENTRY(matbatch_multi_q8r, 4)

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

#define NATIVE_ENTRY(name, body, tile)                                                          \
    extern "C" __global__ void name(const char *weights, const float *input, float *out,     \
                                    uint width, uint stored, uint rows, uint batch,          \
                                    float cap) {                                             \
        body<tile>(weights, input, out, width, stored, rows, batch, cap);                    \
    }
NATIVE_ENTRY(matvec_nv4r, project_nv4r, 1)
NATIVE_ENTRY(matbatch_nv4r, project_nv4r, 4)
NATIVE_ENTRY(matvec_mx8r, project_mx8r, 1)
NATIVE_ENTRY(matbatch_mx8r, project_mx8r, 4)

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
enum : uint { format_q8 = 0, format_nv4 = 1, format_mx8 = 2 };

// Eight dequantized weights of `row` starting at `column` (a multiple of 8). NVFP4's
// per-row factor is applied to the finished sums instead.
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
        if (row < rows) tile_weights<format>(weights, width, stored, row, depth + load_depth, w);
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
        #pragma unroll 8
        for (uint k = 0; k < tile_depth; ++k) {
            const float4 a = reinterpret_cast<const float4 *>(tile_w[k])[row_group];
            const float4 b = reinterpret_cast<const float4 *>(tile_x[k])[token_group];
            const float wr[4] = {a.x, a.y, a.z, a.w}, xr[4] = {b.x, b.y, b.z, b.w};
            #pragma unroll
            for (uint i = 0; i < 4; ++i)
                #pragma unroll
                for (uint j = 0; j < 4; ++j) sums[i][j] += wr[i] * xr[j];
        }
        __syncthreads();
    }
    #pragma unroll
    for (uint i = 0; i < 4; ++i) {
        const uint row = row_base + row_group * 4 + i;
        if (row >= rows) continue;
        const float factor =
            format == format_nv4
                ? __ldg(reinterpret_cast<const float *>(weights + size_t(stored) * (width / 2 + width / 16)) + row)
                : 1.0f;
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
TILED_ENTRY(tiled_mx8r, format_mx8)

extern "C" __global__ void tiled_multi_q8r(Projections projections, const float *input,
                                           uint width, uint batch) {
    const uint z = blockIdx.z;
    project_tiled<format_q8>(projections.weights[z], input, projections.out[z], width,
                             projections.stored[z], projections.stored[z], batch, 0.0f);
}

// One cached expert's share of a grouped launch: its slot and its run of packed routes.
// The host writes it as two u64s, the pointer then `start | count << 32`.
struct ExpertTask {
    const char *weights;
    uint start;
    uint count;
};

// All cached experts of a visit in one launch, blockIdx.z selecting the expert. Each
// expert runs the same projection body as a single-matrix launch (with its rows as
// `stored`), so outputs are bit-identical; only the launch count changes.
#define GROUPED_ENTRY(name, body, tile)                                                         \
    extern "C" __global__ void name(const ExpertTask *tasks, const float *input, float *out, \
                                    uint width, uint rows) {                                 \
        const ExpertTask task = tasks[blockIdx.z];                                           \
        if (blockIdx.y * tile >= task.count) return;                                         \
        body<tile>(task.weights, input + size_t(task.start) * width,                         \
                   out + size_t(task.start) * rows, width, rows, rows, task.count, 0.0f);    \
    }
GROUPED_ENTRY(experts_q8r, project_q8r, 1)
GROUPED_ENTRY(experts_batch_q8r, project_q8r, 4)
GROUPED_ENTRY(experts_nv4r, project_nv4r, 1)
GROUPED_ENTRY(experts_batch_nv4r, project_nv4r, 4)
GROUPED_ENTRY(experts_mx8r, project_mx8r, 1)
GROUPED_ENTRY(experts_batch_mx8r, project_mx8r, 4)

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
GROUPED_TILED_ENTRY(experts_tiled_mx8r, format_mx8)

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

extern "C" __global__ void append_kv(const float *k, const float *v, float *keys,
                                     float *values, uint width, uint capacity, uint position) {
    const uint channel = blockIdx.x * blockDim.x + threadIdx.x;
    if (channel >= width) return;
    const size_t src = size_t(blockIdx.y) * width + channel;
    const size_t dst = size_t((position + blockIdx.y) % capacity) * width + channel;
    keys[dst] = k[src];
    values[dst] = v[src];
}

// Attention in splits (flash-decoding): blockIdx.z takes `split` consecutive distances
// of one (token, head), so a decode token runs heads x splits blocks instead of one block
// per head walking the whole window. Each split keeps the original online softmax and
// writes its state (maximum, sum, weighted values); `attend_combine` merges the splits in
// order. With one split the result is bit-identical to the former single-block kernel.
extern "C" __global__ void attend(const float *q, const float *relative, const float *sinks,
                                  const float *table, const float *keys, const float *values,
                                  float *partial, uint width, uint heads, uint kv_heads,
                                  uint rel_width, uint extent, uint capacity, uint window,
                                  uint position, uint split) {
    // Warps compute different logits within a tile; then channels cooperate on the
    // weighted values. Only one tile of scores is retained. Split 0 starts from the sink.
    constexpr uint tile = 32;
    __shared__ float weights[tile];
    __shared__ float carry;
    const uint head = blockIdx.x;
    const uint pos = position + blockIdx.y;
    const uint max_distance = min(pos + 1, window);
    const uint first = blockIdx.z * split;
    const uint last = min(first + split, max_distance);
    const uint lane = threadIdx.x % warp;
    const uint kv_head = head / (heads / kv_heads);
    const size_t query = size_t(blockIdx.y) * heads + head;
    const float scale = 1.0f / sqrtf(float(width));
    const float sink = sinks[query];
    float maximum = blockIdx.z == 0 ? 0.0f : -INFINITY;
    float sum = blockIdx.z == 0 ? 1.0f : 0.0f;
    // The host limits head widths to the number of channels handled here.
    float result = 0;
    for (uint start = first; start < last; start += tile) {
        const uint count = min(tile, last - start);
        for (uint offset = threadIdx.x / warp; offset < count; offset += blockDim.x / warp) {
            const uint distance = start + offset;
            const size_t kv = (size_t((pos - distance) % capacity) * kv_heads + kv_head) * width;
            float dot = 0;
            for (uint i = lane; i < width; i += warp) dot += q[query * width + i] * keys[kv + i];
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
            for (uint i = 0; i < count; ++i) {
                const size_t kv = (size_t((pos - start - i) % capacity) * kv_heads + kv_head) * width;
                result += weights[i] * values[kv + threadIdx.x];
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

// Prefill attention with queries tiled: one 128-thread block per (KV head, `tokens`
// consecutive tokens) handles those tokens' query heads of that KV head (GQA), and
// loads each 32-key tile of keys and values into shared memory once for all of them.
// One block per (token, head) read every key and value row 64 x 3 times per chunk.
// Each query keeps its own online softmax starting from the sink, as in `attend`, but
// visits keys in position tiles shared by the block, so sums are ordered differently.
// Requires width == blockDim.x == 128 and heads / kv_heads * tokens <= tiled_queries.
constexpr uint tiled_queries = 12;
constexpr uint tiled_keys = 32;
constexpr uint tiled_stride = 129; // pads rows so a column read spreads over banks
// The softmax step gives each key of a tile one lane of a warp.
static_assert(tiled_keys == warp, "one key per lane");
extern "C" __global__ void attend_tiled(const float *q, const float *relative, const float *sinks,
                                        const float *table, const float *keys,
                                        const float *values, float *out, uint width, uint heads,
                                        uint kv_heads, uint rel_width, uint extent, uint capacity,
                                        uint window, uint position, uint batch, uint tokens) {
    __shared__ float q_tile[tiled_queries * tiled_stride];
    __shared__ float k_tile[tiled_keys * tiled_stride];
    __shared__ float v_tile[tiled_keys * 128];
    __shared__ float weights[tiled_queries * tiled_keys];
    __shared__ float maximum[tiled_queries], sum[tiled_queries], carry[tiled_queries];
    const uint kv_head = blockIdx.x;
    const uint group = heads / kv_heads;
    const uint first = blockIdx.y * tokens;
    const uint count = min(tokens, batch - first) * group;
    const float scale = 1.0f / sqrtf(float(width));
    // Query n of the block: token first + n / group, head kv_head * group + n % group.
#define query_row(n) (size_t(first + (n) / group) * heads + kv_head * group + (n) % group)
    for (uint n = 0; n < count; ++n)
        q_tile[n * tiled_stride + threadIdx.x] = q[query_row(n) * width + threadIdx.x];
    if (threadIdx.x < count) {
        maximum[threadIdx.x] = 0.0f;
        sum[threadIdx.x] = 1.0f;
    }
    float result[tiled_queries] = {};
    const uint last_pos = position + first + count / group - 1;
    const uint first_pos = position + first;
    const uint lowest = first_pos + 1 - min(first_pos + 1, window);
    __syncthreads();
    for (uint start = lowest; start <= last_pos; start += tiled_keys) {
        const uint keys_here = min(tiled_keys, last_pos + 1 - start);
        for (uint k = 0; k < keys_here; ++k) {
            const size_t kv = (size_t((start + k) % capacity) * kv_heads + kv_head) * width;
            k_tile[k * tiled_stride + threadIdx.x] = keys[kv + threadIdx.x];
            v_tile[k * 128 + threadIdx.x] = values[kv + threadIdx.x];
        }
        __syncthreads();
        for (uint pair = threadIdx.x; pair < count * tiled_keys; pair += blockDim.x) {
            const uint n = pair / tiled_keys, k = pair % tiled_keys;
            const uint pos = position + first + n / group;
            const uint key = start + k;
            float logit = -INFINITY;
            if (k < keys_here && key <= pos && pos - key < min(pos + 1, window)) {
                const uint distance = pos - key;
                float dot = 0;
                for (uint i = 0; i < width; ++i)
                    dot += q_tile[n * tiled_stride + i] * k_tile[k * tiled_stride + i];
                float bias = 0;
                const size_t row = query_row(n);
                if (distance < extent)
                    for (uint i = 0; i < rel_width; ++i)
                        bias += relative[row * rel_width + i] * table[size_t(distance) * rel_width + i];
                logit = dot * scale + (bias - sinks[row]);
            }
            weights[n * tiled_keys + k] = logit;
        }
        __syncthreads();
        // One warp per query at a time, a lane per key.
        const uint lane = threadIdx.x % warp;
        for (uint n = threadIdx.x / warp; n < count; n += blockDim.x / warp) {
            const float logit = weights[n * tiled_keys + lane];
            float next = logit;
            for (uint offset = warp / 2; offset; offset /= 2)
                next = fmaxf(next, __shfl_xor_sync(0xffffffff, next, offset));
            next = fmaxf(next, maximum[n]);
            const float weight = expf(logit - next);
            float total = weight;
            for (uint offset = warp / 2; offset; offset /= 2)
                total += __shfl_xor_sync(0xffffffff, total, offset);
            weights[n * tiled_keys + lane] = weight;
            __syncwarp();
            if (lane == 0) {
                const float factor = expf(maximum[n] - next);
                carry[n] = factor;
                sum[n] = sum[n] * factor + total;
                maximum[n] = next;
            }
        }
        __syncthreads();
        #pragma unroll
        for (uint n = 0; n < tiled_queries; ++n) {
            if (n < count) {
                float value = result[n] * carry[n];
                for (uint k = 0; k < keys_here; ++k)
                    value += weights[n * tiled_keys + k] * v_tile[k * 128 + threadIdx.x];
                result[n] = value;
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for (uint n = 0; n < tiled_queries; ++n)
        if (n < count) out[query_row(n) * width + threadIdx.x] = result[n] * (1.0f / sum[n]);
#undef query_row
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

__device__ float sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }

extern "C" __global__ void gate(const float *value, const float *logit, float *out, size_t len) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < len) out[i] = value[i] * sigmoid(logit[i]);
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
