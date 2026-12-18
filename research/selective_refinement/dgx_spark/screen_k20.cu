// Device-side INT8 screen for an exact top-k 20 head at 32 physical rows.
//
// Tile ranks, a prefix scan and a direct pack, with three points specific to top-k 20: the
// bounds are the INT8 ones computed on the fly from the INT32 dot, the cutoff is
// the 20th exact score among 64 seeds per row instead of a lower bound, and the survivor
// count stays on the device. The caller issues three launches groups around two packed
// BF16 projections and reads nothing back between them:
//
//   screen_seeds   best INT8 center of each 256-column tile, the 64 best tiles per row,
//                  their BF16 weight rows packed for the seed projection
//   screen_list    exact cutoff per row from the seed scores, sorted union of every column
//                  whose upper bound reaches a row's cutoff, packed for the final projection
//   screen_scores  FP32 candidate scores with penalties, padding masked to -inf
//
// state[0] is the union size, state[1] a flag word (1 invalid interval or score, 2 union
// empty, below k or above the limit). A set flag means the caller must use the dense head.
// Build with --fmad=false: the bound arithmetic must not be contracted.
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math_constants.h>

#include <cstdint>
#include <cub/block/block_scan.cuh>

namespace {
constexpr int V = 248320;
constexpr int D = 2048;
constexpr int Tile = 256;
constexpr int Tiles = V / Tile;
constexpr int Seeds = 64;
constexpr int K = 20;
constexpr double Unit = (2 * D + 4) * 0x1p-24;
constexpr float Gamma = static_cast<float>(Unit / (1 - Unit));
using Word = __nv_bfloat16;

struct Bound {
  float low, high;
};

// q is [rows][4] and w is [4][V]: scale, norm, error norm, coded norm, as head.metadata
// writes them. The expression order follows bounds.materialize.
__device__ float center(int dot, const float* q, const float* w, int row, int col) {
  return static_cast<float>(dot) * q[4 * row] * w[col];
}

__device__ Bound bound(int dot, const float* q, const float* w, int row, int col) {
  float qnorm = q[4 * row + 1], qerr = q[4 * row + 2], qcoded = q[4 * row + 3];
  float wnorm = w[V + col], werr = w[2 * V + col], wcoded = w[3 * V + col];
  float c = center(dot, q, w, row, col);
  float radius = fminf(qerr * wnorm + qcoded * werr, qerr * wcoded + qnorm * werr);
  radius = radius + Gamma * qnorm * wnorm;
  radius = radius * 1.00001f + 0.000001f * fabsf(c) + 1.e-25f;
  float low = __bfloat162float(__float2bfloat16_rn(nextafterf(c - radius, -CUDART_INF_F)));
  float high = __bfloat162float(__float2bfloat16_rn(nextafterf(c + radius, CUDART_INF_F)));
  return {low, high};
}

// Penalty of (row, token), or 0. Entries are grouped by row through `first`.
__device__ float penalty(int row, int64_t token, const int64_t* first, const int64_t* tokens,
                         const float* offsets, bool* found) {
  for (int64_t e = first[row]; e < first[row + 1]; ++e)
    if (tokens[e] == token) {
      *found = true;
      return offsets[e];
    }
  *found = false;
  return 0.0f;
}

__global__ void tile_best(const int* dot, const float* q, const float* w, float* best_value,
                          int* best_column) {
  __shared__ float value[Tile];
  __shared__ int column[Tile];
  int row = blockIdx.y, t = threadIdx.x, col = blockIdx.x * Tile + t;
  value[t] = center(dot[row * V + col], q, w, row, col);
  column[t] = col;
  __syncthreads();
  for (int step = Tile / 2; step > 0; step >>= 1) {
    if (t < step && value[t + step] > value[t]) {
      value[t] = value[t + step];
      column[t] = column[t + step];
    }
    __syncthreads();
  }
  if (t == 0) {
    best_value[row * Tiles + blockIdx.x] = value[0];
    best_column[row * Tiles + blockIdx.x] = column[0];
  }
}

// The 64 best tiles of a row, by rank counting. Seeds of a row come from distinct tiles,
// so they are distinct tokens and their 20th exact score is a valid cutoff.
__global__ void pick_seeds(const float* best_value, const int* best_column, int64_t* seeds) {
  __shared__ float value[Tiles];
  int row = blockIdx.x, t = threadIdx.x;
  if (t < Tiles) value[t] = best_value[row * Tiles + t];
  __syncthreads();
  if (t >= Tiles) return;
  float mine = value[t];
  int rank = 0;
  for (int u = 0; u < Tiles; ++u) rank += (value[u] > mine) || (value[u] == mine && u < t);
  if (rank < Seeds) seeds[row * Seeds + rank] = best_column[row * Tiles + t];
}

// Copy `count` BF16 weight rows named by ids and zero the rest of the padded buffer. The
// count is read on the device when `device_count` is given.
__global__ void pack_rows(const Word* bank, const int64_t* ids, Word* packed, int count,
                          const int* device_count, int capacity) {
  int live = device_count ? min(*device_count, capacity) : count;
  int row = blockIdx.x;
  auto out = reinterpret_cast<uint4*>(packed + static_cast<size_t>(row) * D);
  if (row < live) {
    auto in = reinterpret_cast<const uint4*>(bank + ids[row] * D);
    for (int i = threadIdx.x; i < D * sizeof(Word) / sizeof(uint4); i += Tile) out[i] = in[i];
  } else {
    for (int i = threadIdx.x; i < D * sizeof(Word) / sizeof(uint4); i += Tile)
      out[i] = make_uint4(0, 0, 0, 0);
  }
}

// Row r's seeds sit in columns r * 64 .. r * 64 + 63 of the seed projection. The cutoff is
// the 20th largest exact score after penalties. Rows past `live` get +inf and keep nothing.
__global__ void seed_cutoff(const Word* scored, int width, const int64_t* seeds,
                            const int64_t* first, const int64_t* tokens, const float* offsets,
                            float* cutoff, int* state, int live) {
  __shared__ float score[Seeds];
  int row = blockIdx.x, j = threadIdx.x;
  if (row >= live) {
    if (j == 0) cutoff[row] = CUDART_INF_F;
    return;
  }
  float mine = __bfloat162float(scored[static_cast<size_t>(row) * width + row * Seeds + j]);
  bool found;
  float offset = penalty(row, seeds[row * Seeds + j], first, tokens, offsets, &found);
  if (found) mine = mine + offset;
  if (!isfinite(mine)) atomicOr(state + 1, 1);
  score[j] = mine;
  __syncthreads();
  int rank = 0;
  for (int u = 0; u < Seeds; ++u) rank += (score[u] > mine) || (score[u] == mine && u < j);
  if (rank == K - 1) cutoff[row] = mine;
}

// A column joins the union when its upper bound, with the row's penalty where one applies,
// reaches that row's cutoff. `flagged` marks columns with a penalty in some row, so the
// penalty list is searched only there.
__global__ void union_ranks(const int* dot, const float* q, const float* w, const float* cutoff,
                            const uint8_t* flagged, const int64_t* first, const int64_t* tokens,
                            const float* offsets, uint16_t* ranks, int* counts, int* state,
                            int live) {
  using Scan = cub::BlockScan<int, Tile>;
  __shared__ typename Scan::TempStorage temp;
  int col = blockIdx.x * Tile + threadIdx.x;
  int keep = 0;
  bool invalid = false;
  for (int row = 0; row < live && !keep; ++row) {
    float high = bound(dot[row * V + col], q, w, row, col).high;
    if (!isfinite(high)) invalid = true;
    if (high >= cutoff[row]) {
      if (flagged[col]) {
        bool found;
        float offset = penalty(row, col, first, tokens, offsets, &found);
        if (found) high = high + offset;
      }
      keep = high >= cutoff[row];
    }
  }
  if (invalid) atomicOr(state + 1, 1);
  int local, count;
  Scan(temp).InclusiveSum(keep, local, count);
  ranks[col] = keep ? local : 0;
  if (threadIdx.x == 0) counts[blockIdx.x] = count;
}

__global__ void prefix(int* counts, int* state, int limit) {
  using Scan = cub::BlockScan<int, 1024>;
  __shared__ typename Scan::TempStorage temp;
  int lane = threadIdx.x;
  int count = lane < Tiles ? counts[lane] : 0;
  int before, total;
  Scan(temp).ExclusiveSum(count, before, total);
  if (lane < Tiles) counts[lane] = before;
  if (lane == 0) {
    state[0] = total;
    if (total < K || total > limit) atomicOr(state + 1, 2);
  }
}

__global__ void emit_ids(const uint16_t* ranks, const int* bases, int64_t* ids, int capacity) {
  int col = blockIdx.x * Tile + threadIdx.x;
  int rank = ranks[col];
  if (rank && bases[blockIdx.x] + rank - 1 < capacity) ids[bases[blockIdx.x] + rank - 1] = col;
}

__global__ void widen(const Word* scored, const int* state, float* candidate, int width) {
  int row = blockIdx.y, col = blockIdx.x * Tile + threadIdx.x;
  if (col >= width) return;
  int count = min(state[0], width);
  size_t at = static_cast<size_t>(row) * width + col;
  candidate[at] = col < count ? __bfloat162float(scored[at]) : -CUDART_INF_F;
}

// One thread per penalty entry. The ids are ascending, so a binary search finds the column.
// Coordinates are unique, so no two threads write the same score.
__global__ void add_penalties(const int64_t* ids, const int* state, const int64_t* rows,
                              const int64_t* tokens, const float* offsets, int entries,
                              float* candidate, int width) {
  int e = blockIdx.x * Tile + threadIdx.x;
  if (e >= entries) return;
  int lo = 0, hi = min(state[0], width);
  int64_t token = tokens[e];
  while (lo < hi) {
    int mid = (lo + hi) / 2;
    if (ids[mid] < token)
      lo = mid + 1;
    else
      hi = mid;
  }
  if (lo < min(state[0], width) && ids[lo] == token) {
    size_t at = static_cast<size_t>(rows[e]) * width + lo;
    candidate[at] = candidate[at] + offsets[e];
  }
}

// Qualification only: dense BF16 words outside the interval on the live rows.
__global__ void count_outside(const int* dot, const float* q, const float* w, const Word* dense,
                              int* outside) {
  int row = blockIdx.y, col = blockIdx.x * Tile + threadIdx.x;
  Bound b = bound(dot[row * V + col], q, w, row, col);
  float raw = __bfloat162float(dense[row * V + col]);
  if (!(isfinite(b.low) && isfinite(b.high) && raw >= b.low && raw <= b.high))
    atomicAdd(outside, 1);
}
}  // namespace

extern "C" int screen_seeds(const int* dot, const float* q, const float* w, float* best_value,
                            int* best_column, int64_t* seeds, const Word* bank, Word* packed,
                            int packed_rows, int* state, int live, cudaStream_t stream) {
  if (live <= 0 || live > 32 || packed_rows < live * Seeds) return cudaErrorInvalidValue;
  cudaError_t status = cudaMemsetAsync(state, 0, 4 * sizeof(int), stream);
  if (status != cudaSuccess) return status;
  tile_best<<<dim3(Tiles, live), Tile, 0, stream>>>(dot, q, w, best_value, best_column);
  pick_seeds<<<live, 1024, 0, stream>>>(best_value, best_column, seeds);
  pack_rows<<<packed_rows, Tile, 0, stream>>>(bank, seeds, packed, live * Seeds, nullptr,
                                              packed_rows);
  return cudaGetLastError();
}

extern "C" int screen_list(const Word* seed_scores, int seed_width, const int64_t* seeds,
                           const int64_t* first, const int64_t* tokens, const float* offsets,
                           float* cutoff, const int* dot, const float* q, const float* w,
                           const uint8_t* flagged, uint16_t* ranks, int* counts, int* state,
                           int64_t* ids, const Word* bank, Word* packed, int capacity, int limit,
                           int live, cudaStream_t stream) {
  if (capacity <= 0 || capacity > 65535 || limit > capacity) return cudaErrorInvalidValue;
  seed_cutoff<<<32, Seeds, 0, stream>>>(seed_scores, seed_width, seeds, first, tokens, offsets,
                                        cutoff, state, live);
  union_ranks<<<Tiles, Tile, 0, stream>>>(dot, q, w, cutoff, flagged, first, tokens, offsets, ranks,
                                          counts, state, live);
  prefix<<<1, 1024, 0, stream>>>(counts, state, limit);
  emit_ids<<<Tiles, Tile, 0, stream>>>(ranks, counts, ids, capacity);
  pack_rows<<<capacity, Tile, 0, stream>>>(bank, ids, packed, 0, state, capacity);
  return cudaGetLastError();
}

extern "C" int screen_scores(const Word* scored, const int64_t* ids, const int* state,
                             const int64_t* rows, const int64_t* tokens, const float* offsets,
                             int entries, float* candidate, int width, int live,
                             cudaStream_t stream) {
  widen<<<dim3((width + Tile - 1) / Tile, live), Tile, 0, stream>>>(scored, state, candidate,
                                                                    width);
  if (entries > 0)
    add_penalties<<<(entries + Tile - 1) / Tile, Tile, 0, stream>>>(
        ids, state, rows, tokens, offsets, entries, candidate, width);
  return cudaGetLastError();
}

extern "C" int screen_outside(const int* dot, const float* q, const float* w, const Word* dense,
                              int* outside, int live, cudaStream_t stream) {
  cudaError_t status = cudaMemsetAsync(outside, 0, sizeof(int), stream);
  if (status != cudaSuccess) return status;
  count_outside<<<dim3(Tiles, live), Tile, 0, stream>>>(dot, q, w, dense, outside);
  return cudaGetLastError();
}
