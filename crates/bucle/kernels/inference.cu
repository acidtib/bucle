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

extern "C" __global__ void normalize(const float *input, const float *weight, float *out,
                                     uint width, uint heads, uint has_weight, uint clip,
                                     float epsilon, float limit, float floor, float alpha,
                                     uint position) {
    __shared__ float shared[threads / warp];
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
extern "C" __global__ void mix(const float *sources, const float *query, float *out,
                               uint width, uint batch, uint count) {
    extern __shared__ float storage[];
    float *factors = storage;
    float *scores = factors + count;
    float *reduce = scores + count;
    float max_score = -INFINITY;
    for (uint source = 0; source < count; ++source) {
        const float *values = sources + (size_t(source) * batch + blockIdx.x) * width;
        float squares = 0;
        for (uint i = threadIdx.x; i < width; i += blockDim.x)
            squares += values[i] * values[i];
        const float factor = 1.0f / sqrtf(block_sum(squares, reduce) / float(width) + 1e-6f);
        float dot = 0;
        for (uint i = threadIdx.x; i < width; i += blockDim.x)
            dot += query[i] * (factor * values[i]);
        const float score = block_sum(dot, reduce) * (1.0f / sqrtf(float(width)));
        if (threadIdx.x == 0) {
            factors[source] = factor;
            scores[source] = score;
            max_score = fmaxf(max_score, score);
        }
    }
    if (threadIdx.x == 0) {
        float sum = 0;
        for (uint source = 0; source < count; ++source) {
            scores[source] = expf(scores[source] - max_score);
            sum += scores[source];
        }
        for (uint source = 0; source < count; ++source) scores[source] /= sum;
    }
    __syncthreads();
    for (uint i = threadIdx.x; i < width; i += blockDim.x) {
        float result = 0;
        for (uint source = 0; source < count; ++source) {
            const float x = sources[(size_t(source) * batch + blockIdx.x) * width + i];
            result += scores[source] * (x * factors[source]);
        }
        out[size_t(blockIdx.x) * width + i] = result;
    }
}

extern "C" __global__ void controller_pair(const float *dest, const float *message, float *pair,
                                           uint width) {
    __shared__ float shared[threads / warp];
    const size_t token = blockIdx.x;
    const float *values = (blockIdx.y == 0 ? dest : message) + token * width;
    float sum = 0;
    for (uint i = threadIdx.x; i < width; i += blockDim.x) sum += values[i] * values[i];
    const float factor = 1.0f / sqrtf(block_sum(sum, shared) / float(width) + 1e-6f);
    for (uint i = threadIdx.x; i < width; i += blockDim.x)
        pair[(2 * token + blockIdx.y) * width + i] = values[i] * factor;
}

extern "C" __global__ void blend(const float *dest, const float *message, const float *gain,
                                 const float *forget, float *out, size_t len) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < len) out[i] = (dest[i] - tanhf(forget[i]) * dest[i]) + tanhf(gain[i]) * message[i];
}

extern "C" __global__ void convolve(const float *input, const float *weights,
                                    const float *dynamic, float *history, float *out,
                                    uint channels, uint kernel, uint head_width,
                                    uint position, uint batch) {
    const uint channel = blockIdx.x * blockDim.x + threadIdx.x;
    if (channel >= channels) return;
    const uint past = kernel - 1;
    const float scale = 1.0f / sqrtf(float((head_width ? 2 : 1) * kernel + 1));
    const float *taps = weights + size_t(channel) * kernel;
    for (uint token = 0; token < batch; ++token) {
        const size_t index = size_t(token) * channels + channel;
        const uint oldest = (position + token) % past;
        const float current = input[index];
        float sum = 0;
        for (uint tap = 0; tap < past; ++tap)
            sum += taps[tap] * history[size_t((oldest + tap) % past) * channels + channel];
        sum += taps[past] * current;
        if (head_width) {
            const float *dt = dynamic + (size_t(token) * (channels / head_width)
                                       + channel / head_width) * kernel;
            sum += dt[0] * current;
            for (uint lag = 1; lag < kernel; ++lag)
                sum += dt[lag] * history[size_t((oldest + past - lag) % past) * channels + channel];
        }
        out[index] = (current + sum) * scale;
        history[size_t(oldest) * channels + channel] = current;
    }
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

extern "C" __global__ void attend(const float *q, const float *relative, const float *sinks,
                                  const float *table, const float *keys, const float *values,
                                  float *out, uint width, uint heads, uint kv_heads,
                                  uint rel_width, uint extent, uint capacity, uint window,
                                  uint position) {
    // One block per output head. Warps compute different logits within a
    // tile; then channels cooperate on the weighted values. Only one tile
    // of scores is retained. The initial online softmax state is the sink.
    constexpr uint tile = 32;
    __shared__ float weights[tile];
    __shared__ float carry;
    const uint head = blockIdx.x;
    const uint pos = position + blockIdx.y;
    const uint max_distance = min(pos + 1, window);
    const uint lane = threadIdx.x % warp;
    const uint kv_head = head / (heads / kv_heads);
    const size_t query = size_t(blockIdx.y) * heads + head;
    const float scale = 1.0f / sqrtf(float(width));
    const float sink = sinks[query];
    float maximum = 0;
    float sum = 1;
    // The host limits head widths to the number of channels handled here.
    float result = 0;
    for (uint start = 0; start < max_distance; start += tile) {
        const uint count = min(tile, max_distance - start);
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
    if (threadIdx.x == 0) carry = 1.0f / sum;
    __syncthreads();
    if (threadIdx.x < width) out[query * width + threadIdx.x] = result * carry;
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

extern "C" __global__ void route(const float *logits, const float *bias, const uint *forced,
                                 uint *chosen, float *weights, uint experts, uint top,
                                 uint has_bias, uint has_forced, float scale) {
    extern __shared__ float probabilities[];
    float *scores = probabilities + experts;
    for (uint i = threadIdx.x; i < experts; i += blockDim.x) {
        const float prob = sigmoid(logits[size_t(blockIdx.x) * experts + i]);
        probabilities[i] = prob;
        scores[i] = has_bias ? prob + bias[i] : prob;
    }
    __syncthreads();
    // Top-k is short and deterministic, including ties and accumulation order.
    if (threadIdx.x == 0) {
        const size_t base = size_t(blockIdx.x) * top;
        float sum = 0;
        for (uint rank = 0; rank < top; ++rank) {
            uint best = 0;
            if (has_forced) {
                best = forced[base + rank];
            } else {
                for (uint i = 1; i < experts; ++i)
                    if (scores[i] > scores[best]) best = i;
                scores[best] = -INFINITY;
            }
            chosen[base + rank] = best;
            const float prob = probabilities[best];
            weights[base + rank] = prob;
            sum += prob;
        }
        sum += 1e-20f;
        for (uint rank = 0; rank < top; ++rank) weights[base + rank] = weights[base + rank] / sum * scale;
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
