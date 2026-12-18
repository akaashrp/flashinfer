// Device-side INT8 selective top-k head for GB10, any physical row count and K.
//
// Successor of screen_k20.cu. Same method: INT8 screen, exact cutoff from
// rescored seeds, one sorted union list at a fixed capacity, BF16 rescoring by cuBLASLt with
// the dense head's tactic. Changes:
//
//   - every launch has a fixed grid and reads its counts from device memory, so the whole
//     call can be captured in one CUDA graph (live rows, penalty count and list limit are
//     in `ctl`, the union size and flags in `state`);
//   - activation encoding and its norms are a kernel (was about 15 Torch launches);
//   - penalties are scattered into a zero plane for the call and removed at the end, so
//     they may have any sign and any order (was: nonpositive, grouped by row);
//   - the first pass also records each tile's largest upper bound per row, and the union
//     pass reads a row of the dot plane only in tiles where that bound reaches the cutoff;
//   - the last kernel adds penalties, keeps scores at or above the row's cutoff and writes
//     the ordered top-k (score descending, smaller id first), replacing widen + CUB + sort;
//   - V, D, rows, K and the seed count are arguments;
//   - rescoring is either cuBLASLt on packed rows (BF16 scores, pitch = packed width) or the
//     B200 Triton refiner on the id list (`float_scores`: FP32 scores with penalties already
//     added, pitch V). For the refiner the seed and union lists are also written as int32.
//
// ctl:   [0] live rows, [1] penalty entries, [2] list limit (<= capacity), [3] live rows x seeds
// state: [0] union size, [1] flags, [2] largest per-row count at or above the cutoff
// flags: 1 nonfinite value, 2 union below K or above the limit, 4 more than SelectCap
//        scores reach a row's cutoff, 8 fewer than K do. Any flag: use the dense head.
// Build with --fmad=false: the bound arithmetic must not be contracted.
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math_constants.h>

#include <cfloat>
#include <cstdint>
#include <cub/block/block_scan.cuh>

// Passed by value across the C interface, so it has external linkage.
struct Shape {
  int V, D, rows, K, seeds;
  float gamma;
};

namespace {
constexpr int Tile = 256;
constexpr int SelectCap = 1024;
constexpr int MaxSeeds = 256;
constexpr int MaxRows = 128;
using Word = __nv_bfloat16;

struct Bound {
  float low, high;
};

__host__ __device__ inline int tiles(int V) { return (V + Tile - 1) / Tile; }

// q is [rows][4] and w is [4][V]: scale, norm, error norm, coded norm. The expression
// order follows bounds.materialize of the earlier Python version.
__device__ inline float center(int dot, const float* q, const float* w, int row, int col) {
  return static_cast<float>(dot) * q[4 * row] * w[col];
}

__device__ inline Bound bound(int dot, const float* q, const float* w, int row, int col, int V,
                              float gamma) {
  float qnorm = q[4 * row + 1], qerr = q[4 * row + 2], qcoded = q[4 * row + 3];
  float wnorm = w[V + col], werr = w[2 * V + col], wcoded = w[3 * V + col];
  float c = center(dot, q, w, row, col);
  float radius = fminf(qerr * wnorm + qcoded * werr, qerr * wcoded + qnorm * werr);
  radius = radius + gamma * qnorm * wnorm;
  radius = radius * 1.00001f + 0.000001f * fabsf(c) + 1.e-25f;
  float low = __bfloat162float(__float2bfloat16_rn(nextafterf(c - radius, -CUDART_INF_F)));
  float high = __bfloat162float(__float2bfloat16_rn(nextafterf(c + radius, CUDART_INF_F)));
  return {low, high};
}

// INT8 codes and the four numbers per row the bound needs, as producer.encode and
// head.metadata compute them: scale = max|x| / 127, codes = round-half-even(x / scale),
// norms of x, x - decoded and decoded in FP64, widened by 1e-6 on conversion to FP32.
__global__ void encode(const Word* hidden, int8_t* codes, float* q, const int* ctl, int* state,
                       Shape s) {
  __shared__ float peak[Tile];
  __shared__ double sums[3][Tile];
  int row = blockIdx.x, t = threadIdx.x;
  if (row >= ctl[0]) {
    for (int j = t; j < s.D; j += Tile) codes[row * s.D + j] = 0;
    if (t < 4) q[4 * row + t] = 0.0f;
    return;
  }
  float local = 0.0f;
  for (int j = t; j < s.D; j += Tile)
    local = fmaxf(local, fabsf(__bfloat162float(hidden[row * s.D + j])));
  peak[t] = local;
  __syncthreads();
  for (int step = Tile / 2; step > 0; step >>= 1) {
    if (t < step) peak[t] = fmaxf(peak[t], peak[t + step]);
    __syncthreads();
  }
  float scale = fmaxf(peak[0] / 127.0f, FLT_MIN);
  if (t == 0 && !isfinite(peak[0])) atomicOr(state + 1, 1);
  double a = 0, b = 0, c = 0;
  for (int j = t; j < s.D; j += Tile) {
    float x = __bfloat162float(hidden[row * s.D + j]);
    float code = rintf(fminf(fmaxf(x / scale, -127.0f), 127.0f));
    codes[row * s.D + j] = static_cast<int8_t>(code);
    double decoded = static_cast<double>(code) * static_cast<double>(scale);
    double exact = static_cast<double>(x);
    a += exact * exact;
    b += (exact - decoded) * (exact - decoded);
    c += decoded * decoded;
  }
  sums[0][t] = a;
  sums[1][t] = b;
  sums[2][t] = c;
  __syncthreads();
  for (int step = Tile / 2; step > 0; step >>= 1) {
    if (t < step)
      for (int i = 0; i < 3; ++i) sums[i][t] += sums[i][t + step];
    __syncthreads();
  }
  if (t == 0) q[4 * row] = scale;
  if (t >= 1 && t < 4)
    q[4 * row + t] = static_cast<float>(sqrt(sums[t - 1][0])) * 1.000001f + 1.e-30f;
}

// Penalty entries into the plane for this call (set) or out of it again (clear).
__global__ void scatter(const int64_t* rows, const int64_t* tokens, const float* offsets,
                        const int* ctl, float* plane, uint8_t* flagged, int V, int set) {
  int e = blockIdx.x * Tile + threadIdx.x;
  if (e >= ctl[1]) return;
  float* cell = plane + rows[e] * V + tokens[e];
  // A repeated coordinate must carry the total offset of that cell every time.
  *cell = set ? offsets[e] : 0.0f;
  flagged[tokens[e]] = set ? 1 : 0;
}

// Per row and 256-column tile, penalties included: the best INT8 center and its column
// (seed nominee), the largest upper bound and the largest lower bound.
__global__ void tile_best(const int* dot, const float* q, const float* w, const float* plane,
                          const uint8_t* flagged, const int* ctl, float* best_value,
                          int* best_column, float* tile_high, float* tile_low, int* state,
                          Shape s) {
  __shared__ float value[Tile];
  __shared__ int column[Tile];
  __shared__ float high[Tile];
  __shared__ float low[Tile];
  int row = blockIdx.y, t = threadIdx.x, col = blockIdx.x * Tile + t;
  if (row >= ctl[0]) return;
  if (col < s.V) {
    int d = dot[static_cast<size_t>(row) * s.V + col];
    Bound b = bound(d, q, w, row, col, s.V, s.gamma);
    if (!(isfinite(b.low) && isfinite(b.high))) atomicOr(state + 1, 1);
    float offset = flagged[col] ? plane[static_cast<size_t>(row) * s.V + col] : 0.0f;
    b.low += offset;
    b.high += offset;
    value[t] = center(d, q, w, row, col) + offset;
    high[t] = b.high;
    low[t] = b.low;
  } else {
    value[t] = high[t] = low[t] = -CUDART_INF_F;
  }
  column[t] = col;
  __syncthreads();
  for (int step = Tile / 2; step > 0; step >>= 1) {
    if (t < step) {
      if (value[t + step] > value[t]) {
        value[t] = value[t + step];
        column[t] = column[t + step];
      }
      high[t] = fmaxf(high[t], high[t + step]);
      low[t] = fmaxf(low[t], low[t + step]);
    }
    __syncthreads();
  }
  if (t == 0) {
    int at = row * tiles(s.V) + blockIdx.x;
    best_value[at] = value[0];
    best_column[at] = column[0];
    tile_high[at] = high[0];
    tile_low[at] = low[0];
  }
}

// The `seeds` best tiles of a row by rank counting. Seeds of a row come from distinct
// tiles, so they are distinct tokens and their K-th exact score is a valid cutoff.
__global__ void pick_seeds(const float* best_value, const int* best_column, const int* ctl,
                           int64_t* seeds, int* seeds32, Shape s) {
  int row = blockIdx.x, n = tiles(s.V);
  if (row >= ctl[0]) return;
  const float* value = best_value + row * n;
  for (int t = threadIdx.x; t < n; t += blockDim.x) {
    float mine = value[t];
    int rank = 0;
    for (int u = 0; u < n; ++u) rank += (value[u] > mine) || (value[u] == mine && u < t);
    if (rank < s.seeds) {
      seeds[row * s.seeds + rank] = best_column[row * n + t];
      if (seeds32) seeds32[row * s.seeds + rank] = best_column[row * n + t];
    }
  }
}

// Lower-bound rule of the B200 heads, for the ablation: the K-th largest tile witness.
__global__ void witness_cutoff(const float* tile_low, const int* ctl, float* cutoff, Shape s) {
  int row = blockIdx.x, n = tiles(s.V);
  if (row >= ctl[0]) {
    if (threadIdx.x == 0) cutoff[row] = CUDART_INF_F;
    return;
  }
  const float* value = tile_low + row * n;
  for (int t = threadIdx.x; t < n; t += blockDim.x) {
    float mine = value[t];
    int rank = 0;
    for (int u = 0; u < n; ++u) rank += (value[u] > mine) || (value[u] == mine && u < t);
    if (rank == s.K - 1) cutoff[row] = mine;
  }
}

// Copy the BF16 weight rows named by ids[0 .. count) into the packed buffer. Rows past the
// count keep their previous contents: each packed row yields its own output column, so
// stale rows cannot change a live score.
__global__ void pack_rows(const Word* bank, const int64_t* ids, Word* packed, const int* count,
                          int scale, int capacity, int D) {
  int row = blockIdx.x;
  if (row >= min(*count * scale, capacity)) return;
  auto in = reinterpret_cast<const uint4*>(bank + ids[row] * D);
  auto out = reinterpret_cast<uint4*>(packed + static_cast<size_t>(row) * D);
  for (int i = threadIdx.x; i < D / 8; i += Tile) out[i] = in[i];
}

// Row r's seeds sit in columns r * seeds .. of the seed projection. The cutoff is the K-th
// largest exact score after penalties. Rows past the live count get +inf and keep nothing.
__global__ void seed_cutoff(const void* scored, int width, int float_scores, const int64_t* seeds,
                            const float* plane, const uint8_t* flagged, const int* ctl,
                            float* cutoff, int* state, Shape s) {
  __shared__ float score[MaxSeeds];
  int row = blockIdx.x, j = threadIdx.x;
  if (row >= ctl[0]) {
    if (j == 0) cutoff[row] = CUDART_INF_F;
    return;
  }
  int64_t token = seeds[row * s.seeds + j];
  size_t at = static_cast<size_t>(row) * width + row * s.seeds + j;
  float mine;
  if (float_scores) {
    mine = static_cast<const float*>(scored)[at];
  } else {
    mine = __bfloat162float(static_cast<const Word*>(scored)[at]);
    if (flagged[token]) mine = mine + plane[static_cast<size_t>(row) * s.V + token];
  }
  if (!isfinite(mine)) atomicOr(state + 1, 1);
  score[j] = mine;
  __syncthreads();
  int rank = 0;
  for (int u = 0; u < s.seeds; ++u) rank += (score[u] > mine) || (score[u] == mine && u < j);
  if (rank == s.K - 1) cutoff[row] = mine;
}

// A column joins the union when its upper bound, with the row's penalty, reaches that
// row's cutoff. Only rows whose tile bound reaches their cutoff are read.
__global__ void union_ranks(const int* dot, const float* q, const float* w, const float* plane,
                            const uint8_t* flagged, const float* tile_high, const float* cutoff,
                            const int* ctl, uint16_t* ranks, int* tile_count, Shape s) {
  using Scan = cub::BlockScan<int, Tile>;
  __shared__ typename Scan::TempStorage temp;
  __shared__ uint8_t hit[MaxRows];
  __shared__ int any;
  int t = threadIdx.x, col = blockIdx.x * Tile + t, live = ctl[0], n = tiles(s.V);
  if (t == 0) any = 0;
  __syncthreads();
  for (int row = t; row < live; row += Tile) {
    hit[row] = tile_high[row * n + blockIdx.x] >= cutoff[row];
    if (hit[row]) any = 1;
  }
  __syncthreads();
  if (!any) {
    if (t == 0) tile_count[blockIdx.x] = 0;
    return;
  }
  int keep = 0;
  if (col < s.V) {
    bool penalized = flagged[col];
    for (int row = 0; row < live && !keep; ++row) {
      if (!hit[row]) continue;
      float high =
          bound(dot[static_cast<size_t>(row) * s.V + col], q, w, row, col, s.V, s.gamma).high;
      if (penalized) high = high + plane[static_cast<size_t>(row) * s.V + col];
      keep = high >= cutoff[row];
    }
  }
  int local, count;
  Scan(temp).InclusiveSum(keep, local, count);
  ranks[col < s.V ? col : s.V] = keep ? local : 0;
  if (t == 0) tile_count[blockIdx.x] = count;
}

__global__ void prefix(const int* tile_count, int* bases, const int* ctl, int* state, Shape s) {
  int total = 0, n = tiles(s.V);
  for (int t = 0; t < n; ++t) {
    bases[t] = total;
    total += tile_count[t];
  }
  state[0] = total;
  if (total < s.K || total > ctl[2]) atomicOr(state + 1, 2);
}

__global__ void emit_ids(const uint16_t* ranks, const int* tile_count, const int* bases,
                         int64_t* ids, int* ids32, int capacity, int V) {
  if (tile_count[blockIdx.x] == 0) return;
  int col = blockIdx.x * Tile + threadIdx.x;
  if (col >= V) return;
  int rank = ranks[col];
  int at = bases[blockIdx.x] + rank - 1;
  if (rank && at < capacity) {
    ids[at] = col;
    if (ids32) ids32[at] = col;
  }
}

// Exact FP32 scores of one row's list with penalties, restricted to those at or above the
// row's cutoff (every top-k member is, ties at the K-th score included), then ordered by
// score descending and id ascending.
__global__ void select_topk(const void* scored, int width, int float_scores, const int64_t* ids,
                            const float* plane, const uint8_t* flagged, const float* cutoff,
                            const int* ctl, int* state, float* values, int64_t* tokens, Shape s) {
  __shared__ float score[SelectCap];
  __shared__ int token[SelectCap];
  __shared__ int filled;
  int row = blockIdx.x, t = threadIdx.x;
  if (row >= ctl[0]) return;
  if (t == 0) filled = 0;
  __syncthreads();
  int count = min(state[0], width);
  float cut = cutoff[row];
  bool bad = false;
  for (int i = t; i < count; i += blockDim.x) {
    int64_t col = ids[i];
    size_t at = static_cast<size_t>(row) * width + i;
    float value;
    if (float_scores) {
      value = static_cast<const float*>(scored)[at];
    } else {
      value = __bfloat162float(static_cast<const Word*>(scored)[at]);
      if (flagged[col]) value = value + plane[static_cast<size_t>(row) * s.V + col];
    }
    if (!isfinite(value)) bad = true;
    if (value >= cut) {
      int slot = atomicAdd(&filled, 1);
      if (slot < SelectCap) {
        score[slot] = value;
        token[slot] = static_cast<int>(col);
      }
    }
  }
  if (bad) atomicOr(state + 1, 1);
  __syncthreads();
  int n = filled;
  if (t == 0) {
    atomicMax(state + 2, n);
    if (n > SelectCap) atomicOr(state + 1, 4);
    if (n < s.K) atomicOr(state + 1, 8);
  }
  n = min(n, SelectCap);
  for (int i = t; i < n; i += blockDim.x) {
    float mine = score[i];
    int id = token[i], rank = 0;
    for (int u = 0; u < n; ++u) rank += (score[u] > mine) || (score[u] == mine && token[u] < id);
    if (rank < s.K) {
      values[row * s.K + rank] = mine;
      tokens[row * s.K + rank] = id;
    }
  }
}

// Qualification only: dense BF16 words outside the interval on the live rows.
__global__ void count_outside(const int* dot, const float* q, const float* w, const Word* dense,
                              const int* ctl, int* outside, Shape s) {
  int row = blockIdx.y, col = blockIdx.x * Tile + threadIdx.x;
  if (row >= ctl[0] || col >= s.V) return;
  Bound b = bound(dot[static_cast<size_t>(row) * s.V + col], q, w, row, col, s.V, s.gamma);
  float raw = __bfloat162float(dense[static_cast<size_t>(row) * s.V + col]);
  if (!(isfinite(b.low) && isfinite(b.high) && raw >= b.low && raw <= b.high))
    atomicAdd(outside, 1);
}

bool valid(const Shape& s) {
  return s.V > 0 && s.D > 0 && s.D % 8 == 0 && s.rows > 0 && s.rows <= MaxRows && s.K > 0 &&
         s.K <= SelectCap && s.seeds <= MaxSeeds && s.seeds <= tiles(s.V);
}
}  // namespace

extern "C" {

// Before the INT8 projection: clear the state, encode the activations, set the penalties.
int head_begin(const Word* hidden, int8_t* codes, float* q, const int64_t* pen_rows,
               const int64_t* pen_tokens, const float* pen_offsets, int pen_capacity,
               const int* ctl, float* plane, uint8_t* flagged, int* state, Shape s,
               cudaStream_t stream) {
  if (!valid(s) || pen_capacity <= 0) return cudaErrorInvalidValue;
  cudaError_t status = cudaMemsetAsync(state, 0, 4 * sizeof(int), stream);
  if (status != cudaSuccess) return status;
  encode<<<s.rows, Tile, 0, stream>>>(hidden, codes, q, ctl, state, s);
  scatter<<<(pen_capacity + Tile - 1) / Tile, Tile, 0, stream>>>(pen_rows, pen_tokens, pen_offsets,
                                                                 ctl, plane, flagged, s.V, 1);
  return cudaGetLastError();
}

// After the INT8 projection: tile pass, then either seeds packed for their projection
// (seed rule) or the witness cutoff (lower-bound rule, s.seeds == 0).
int head_tiles(const int* dot, const float* q, const float* w, const float* plane,
               const uint8_t* flagged, const int* ctl, float* best_value, int* best_column,
               float* tile_high, float* tile_low, int64_t* seeds, int* seeds32, const Word* bank,
               Word* seed_packed, int seed_width, float* cutoff, int* state, Shape s,
               cudaStream_t stream) {
  if (!valid(s)) return cudaErrorInvalidValue;
  tile_best<<<dim3(tiles(s.V), s.rows), Tile, 0, stream>>>(
      dot, q, w, plane, flagged, ctl, best_value, best_column, tile_high, tile_low, state, s);
  if (s.seeds > 0) {
    if (seed_width < s.rows * s.seeds || s.seeds < s.K) return cudaErrorInvalidValue;
    pick_seeds<<<s.rows, 1024, 0, stream>>>(best_value, best_column, ctl, seeds, seeds32, s);
    if (seed_packed)
      pack_rows<<<s.rows * s.seeds, Tile, 0, stream>>>(bank, seeds, seed_packed, ctl, s.seeds,
                                                       seed_width, s.D);
  } else {
    witness_cutoff<<<s.rows, 1024, 0, stream>>>(tile_low, ctl, cutoff, s);
  }
  return cudaGetLastError();
}

// After the seed projection (seed rule): cutoff. Then the union list and its count.
int head_list(const void* seed_scores, int seed_width, int float_scores, const int64_t* seeds,
              const int* dot, const float* q, const float* w, const float* plane,
              const uint8_t* flagged, const float* tile_high, const int* ctl, float* cutoff,
              uint16_t* ranks, int* tile_count, int* bases, int64_t* ids, int* ids32, int capacity,
              int* state, Shape s, cudaStream_t stream) {
  if (!valid(s) || capacity <= 0) return cudaErrorInvalidValue;
  if (s.seeds > 0)
    seed_cutoff<<<s.rows, s.seeds, 0, stream>>>(seed_scores, seed_width, float_scores, seeds, plane,
                                                flagged, ctl, cutoff, state, s);
  union_ranks<<<tiles(s.V), Tile, 0, stream>>>(dot, q, w, plane, flagged, tile_high, cutoff, ctl,
                                               ranks, tile_count, s);
  prefix<<<1, 1, 0, stream>>>(tile_count, bases, ctl, state, s);
  emit_ids<<<tiles(s.V), Tile, 0, stream>>>(ranks, tile_count, bases, ids, ids32, capacity, s.V);
  return cudaGetLastError();
}

// Pack the first min(state[0], width) list rows for the final projection.
int head_pack(const Word* bank, const int64_t* ids, Word* packed, const int* state, int width,
              int D, cudaStream_t stream) {
  pack_rows<<<width, Tile, 0, stream>>>(bank, ids, packed, state, 1, width, D);
  return cudaGetLastError();
}

// After the list projection: ordered top-k, then the penalties leave the plane.
int head_finish(const void* scored, int width, int float_scores, const int64_t* ids,
                const float* cutoff, const int64_t* pen_rows, const int64_t* pen_tokens,
                const float* pen_offsets, int pen_capacity, const int* ctl, float* plane,
                uint8_t* flagged, int* state, float* values, int64_t* tokens, Shape s,
                cudaStream_t stream) {
  if (!valid(s)) return cudaErrorInvalidValue;
  select_topk<<<s.rows, 1024, 0, stream>>>(scored, width, float_scores, ids, plane, flagged, cutoff,
                                           ctl, state, values, tokens, s);
  scatter<<<(pen_capacity + Tile - 1) / Tile, Tile, 0, stream>>>(pen_rows, pen_tokens, pen_offsets,
                                                                 ctl, plane, flagged, s.V, 0);
  return cudaGetLastError();
}

int head_outside(const int* dot, const float* q, const float* w, const Word* dense, const int* ctl,
                 int* outside, Shape s, cudaStream_t stream) {
  cudaError_t status = cudaMemsetAsync(outside, 0, sizeof(int), stream);
  if (status != cudaSuccess) return status;
  count_outside<<<dim3(tiles(s.V), s.rows), Tile, 0, stream>>>(dot, q, w, dense, ctl, outside, s);
  return cudaGetLastError();
}
}
