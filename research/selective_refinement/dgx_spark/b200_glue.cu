// Input and output glue around the B200 Triton head modules on GB10.
//
// The B200 screen is a CuTe DSL GEMM on tcgen05 (INT8 weights by BF16 activations, BF16
// proxy plane), which SM121 cannot run. Here the screen is torch._int_mm on INT8 codes of
// both sides, and its INT32 plane is handed to the unchanged B200 bound kernel as Y. That
// kernel computes center = Y * WM[v] and error = AF[v] * HM[q] (+ its own slack), so:
//
//   - all rows of a call share one activation scale (the largest |x| over live rows / 127),
//     and WM[v] = that scale * weight scale[v], rewritten every call;
//   - HM[q] = |x_q| and AF[v] = werr[v] + gamma * wnorm[v] + rho * wcoded[v], where
//     rho >= qerr[q] / |x_q| for every live row. Then AF[v] * HM[q] >= qnorm * werr +
//     qerr * wcoded + gamma * qnorm * wnorm, the radius of bounds.materialize (second form).
//
// After the B200 selector, `order_slots` puts its KS slots in the dense head's order (score
// descending, smaller id first) and keeps K.
//
// state: [0] unused, [1] flags, [2] unused. flags: 1 nonfinite, 8 fewer than K slots filled,
// 16 a positive penalty (the B200 worklist test uses upper bounds without penalties),
// 32 the tie at the K-th score may continue past the selector's slots, 64 Triton ERR set.
// Build with --fmad=false.
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cfloat>
#include <cstdint>

struct Shape {
  int V, D, rows, K, seeds;
  float gamma;
};

namespace {
constexpr int Tile = 256;
using Word = __nv_bfloat16;

__global__ void row_peak(const Word* hidden, float* peak, const int* ctl, int* state, Shape s) {
  __shared__ float best[Tile];
  int row = blockIdx.x, t = threadIdx.x;
  float local = 0.0f;
  if (row < ctl[0])
    for (int j = t; j < s.D; j += Tile)
      local = fmaxf(local, fabsf(__bfloat162float(hidden[row * s.D + j])));
  best[t] = local;
  __syncthreads();
  for (int step = Tile / 2; step > 0; step >>= 1) {
    if (t < step) best[t] = fmaxf(best[t], best[t + step]);
    __syncthreads();
  }
  if (t == 0) {
    peak[row] = best[0];
    if (!isfinite(best[0])) atomicOr(state + 1, 1);
  }
}

// Codes at the common scale; q = [scale, |x|, |x - decoded|, |decoded|] with the norms in
// FP64 and widened on conversion; hm[4 * row] = |x|.
__global__ void encode_common(const Word* hidden, const float* peak, int8_t* codes, float* q,
                              float* hm, const int* ctl, Shape s) {
  __shared__ double sums[3][Tile];
  int row = blockIdx.x, t = threadIdx.x;
  if (row >= ctl[0]) {
    for (int j = t; j < s.D; j += Tile) codes[row * s.D + j] = 0;
    if (t < 4) q[4 * row + t] = hm[4 * row + t] = 0.0f;
    return;
  }
  float top = 0.0f;
  for (int r = 0; r < ctl[0]; ++r) top = fmaxf(top, peak[r]);
  float scale = fmaxf(top / 127.0f, FLT_MIN);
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
  if (t >= 1 && t < 4) {
    float norm = static_cast<float>(sqrt(sums[t - 1][0])) * 1.000001f + 1.e-30f;
    q[4 * row + t] = norm;
    if (t == 1) hm[4 * row] = norm;
  }
}

// w is [4][V]: scale, norm, error norm, coded norm. Writes WM[4 v] and AF[v] for this call.
__global__ void weight_terms(const float* w, const float* q, const int* ctl, float* wm, float* af,
                             Shape s) {
  int v = blockIdx.x * Tile + threadIdx.x;
  if (v >= s.V) return;
  float rho = 0.0f;
  for (int r = 0; r < ctl[0]; ++r)
    if (q[4 * r + 1] > 0.0f) rho = fmaxf(rho, q[4 * r + 2] / q[4 * r + 1]);
  rho = rho * 1.000001f;
  wm[4 * v] = q[0] * w[v];
  float radius = w[2 * s.V + v] + s.gamma * w[s.V + v];
  radius = radius + rho * w[3 * s.V + v];
  af[v] = radius * 1.00001f;
}

__global__ void scatter(const int64_t* rows, const int64_t* tokens, const float* offsets,
                        const int* ctl, float* plane, int* state, int V, int set) {
  int e = blockIdx.x * Tile + threadIdx.x;
  if (e >= ctl[1]) return;
  float* cell = plane + rows[e] * V + tokens[e];
  if (set) {
    *cell = offsets[e];  // a repeated coordinate carries the cell's total offset
    if (!(offsets[e] <= 0.0f)) atomicOr(state + 1, 16);
  } else {
    *cell = 0.0f;
  }
}

// One block per row, KS threads. Slots hold the selector's KS best (score, id) pairs at or
// above the cutoff, -inf where empty.
__global__ void order_slots(const float* slot_values, const int64_t* slot_ids, const int* error,
                            const int* ctl, int* state, float* values, int64_t* tokens, int KS,
                            Shape s) {
  __shared__ float score[256];
  __shared__ int64_t id[256];
  __shared__ float kth, last;
  int row = blockIdx.x, j = threadIdx.x;
  if (row >= ctl[0]) return;
  float mine = slot_values[row * KS + j];
  int64_t token = slot_ids[row * KS + j];
  score[j] = mine;
  id[j] = token;
  if (mine != mine || mine == INFINITY) atomicOr(state + 1, 1);
  if (row == 0 && j == 0 && error[0]) atomicOr(state + 1, 64);
  __syncthreads();
  int rank = 0, by_value = 0;
  for (int u = 0; u < KS; ++u) {
    rank += (score[u] > mine) || (score[u] == mine && id[u] < token);
    by_value += (score[u] > mine) || (score[u] == mine && u < j);
  }
  if (by_value == s.K - 1) kth = mine;
  if (by_value == KS - 1) last = mine;
  if (rank < s.K) {
    values[row * s.K + rank] = mine;
    tokens[row * s.K + rank] = token;
  }
  __syncthreads();
  if (j == 0) {
    if (kth == -INFINITY)
      atomicOr(state + 1, 8);
    else if (KS > s.K && last == kth)
      atomicOr(state + 1, 32);
  }
}

bool valid(const Shape& s) { return s.V > 0 && s.D > 0 && s.rows > 0 && s.rows <= 128 && s.K > 0; }
}  // namespace

extern "C" {

int b200_begin(const Word* hidden, float* peak, int8_t* codes, float* q, float* hm, const float* w,
               float* wm, float* af, const int64_t* pen_rows, const int64_t* pen_tokens,
               const float* pen_offsets, int pen_capacity, const int* ctl, float* plane, int* state,
               Shape s, cudaStream_t stream) {
  if (!valid(s) || pen_capacity <= 0) return cudaErrorInvalidValue;
  cudaError_t status = cudaMemsetAsync(state, 0, 4 * sizeof(int), stream);
  if (status != cudaSuccess) return status;
  row_peak<<<s.rows, Tile, 0, stream>>>(hidden, peak, ctl, state, s);
  encode_common<<<s.rows, Tile, 0, stream>>>(hidden, peak, codes, q, hm, ctl, s);
  weight_terms<<<(s.V + Tile - 1) / Tile, Tile, 0, stream>>>(w, q, ctl, wm, af, s);
  scatter<<<(pen_capacity + Tile - 1) / Tile, Tile, 0, stream>>>(pen_rows, pen_tokens, pen_offsets,
                                                                 ctl, plane, state, s.V, 1);
  return cudaGetLastError();
}

int b200_finish(const float* slot_values, const int64_t* slot_ids, const int* error, int KS,
                const int64_t* pen_rows, const int64_t* pen_tokens, const float* pen_offsets,
                int pen_capacity, const int* ctl, float* plane, int* state, float* values,
                int64_t* tokens, Shape s, cudaStream_t stream) {
  if (!valid(s) || KS < s.K || KS > 256) return cudaErrorInvalidValue;
  order_slots<<<s.rows, KS, 0, stream>>>(slot_values, slot_ids, error, ctl, state, values, tokens,
                                         KS, s);
  scatter<<<(pen_capacity + Tile - 1) / Tile, Tile, 0, stream>>>(pen_rows, pen_tokens, pen_offsets,
                                                                 ctl, plane, state, s.V, 0);
  return cudaGetLastError();
}
}
