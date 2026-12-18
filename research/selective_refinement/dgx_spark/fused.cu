// Kernels that go with the fused CuTe DSL screen (cute_screen.FusedScreen).
//
// The fused screen writes, instead of the INT32 dot plane, the BF16 word of each
// (row, column) upper bound and the four per-(row, tile) arrays of head.cu `tile_best`.
// The list pass therefore reads the bound instead of recomputing it from the dot. Everything
// here uses head.cu's own `bound()` and kernels by including that file, so the two code
// paths cannot drift: `fused_reference` produces from a dot plane what the fused screen
// must produce, and the gate compares them word for word.
// Build with --fmad=false, as head.cu.
#include "head.cu"

namespace {
// What the fused screen must write for the bound plane: bound().high before penalties.
__global__ void high_plane(const int* dot, const float* q, const float* w, const int* ctl,
                           Word* high, Shape s) {
  int row = blockIdx.y, col = blockIdx.x * Tile + threadIdx.x;
  if (row >= ctl[0] || col >= s.V) return;
  size_t at = static_cast<size_t>(row) * s.V + col;
  high[at] = __float2bfloat16_rn(bound(dot[at], q, w, row, col, s.V, s.gamma).high);
}

// union_ranks of head.cu with the upper bound read from the plane the screen wrote.
__global__ void union_ranks_high(const Word* high_plane, const float* plane, const uint8_t* flagged,
                                 const float* tile_high, const float* cutoff, const int* ctl,
                                 uint16_t* ranks, int* tile_count, Shape s) {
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
      float high = __bfloat162float(high_plane[static_cast<size_t>(row) * s.V + col]);
      if (penalized) high = high + plane[static_cast<size_t>(row) * s.V + col];
      keep = high >= cutoff[row];
    }
  }
  int local, count;
  Scan(temp).InclusiveSum(keep, local, count);
  ranks[col < s.V ? col : s.V] = keep ? local : 0;
  if (t == 0) tile_count[blockIdx.x] = count;
}
}  // namespace

extern "C" {

// After the fused screen: seeds from the tile arrays it wrote (seed rule only).
int fused_seeds(const float* best_value, const int* best_column, const int* ctl, int64_t* seeds,
                int* seeds32, Shape s, cudaStream_t stream) {
  if (!valid(s) || s.seeds < s.K) return cudaErrorInvalidValue;
  pick_seeds<<<s.rows, 1024, 0, stream>>>(best_value, best_column, ctl, seeds, seeds32, s);
  return cudaGetLastError();
}

// head_list with the bound plane in place of the dot plane.
int fused_list(const void* seed_scores, int seed_width, int float_scores, const int64_t* seeds,
               const Word* high_plane, const float* plane, const uint8_t* flagged,
               const float* tile_high, const int* ctl, float* cutoff, uint16_t* ranks,
               int* tile_count, int* bases, int64_t* ids, int* ids32, int capacity, int* state,
               Shape s, cudaStream_t stream) {
  if (!valid(s) || capacity <= 0 || s.seeds <= 0) return cudaErrorInvalidValue;
  seed_cutoff<<<s.rows, s.seeds, 0, stream>>>(seed_scores, seed_width, float_scores, seeds, plane,
                                              flagged, ctl, cutoff, state, s);
  union_ranks_high<<<tiles(s.V), Tile, 0, stream>>>(high_plane, plane, flagged, tile_high, cutoff,
                                                    ctl, ranks, tile_count, s);
  prefix<<<1, 1, 0, stream>>>(tile_count, bases, ctl, state, s);
  emit_ids<<<tiles(s.V), Tile, 0, stream>>>(ranks, tile_count, bases, ids, ids32, capacity, s.V);
  return cudaGetLastError();
}

// Gate only: from a dot plane, the bound plane and tile arrays of the unfused path.
int fused_reference(const int* dot, const float* q, const float* w, const float* plane,
                    const uint8_t* flagged, const int* ctl, Word* high, float* best_value,
                    int* best_column, float* tile_high, float* tile_low, int* state, Shape s,
                    cudaStream_t stream) {
  if (!valid(s)) return cudaErrorInvalidValue;
  high_plane<<<dim3(tiles(s.V), s.rows), Tile, 0, stream>>>(dot, q, w, ctl, high, s);
  tile_best<<<dim3(tiles(s.V), s.rows), Tile, 0, stream>>>(
      dot, q, w, plane, flagged, ctl, best_value, best_column, tile_high, tile_low, state, s);
  return cudaGetLastError();
}
}
