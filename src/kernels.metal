#include <metal_stdlib>
using namespace metal;

// Quantized weights (MLX affine, group 64) are repacked at load time:
//   W  : [N][K*BITS/32] uint32, element j of a word at bits [j*BITS, (j+1)*BITS)
//   SB : [N][K/64] uint32, bf16 scale in the low half, bf16 bias in the high half
// Dequantized weight = q * scale + bias.

inline float sb_scale(uint sb) { return as_type<float>(sb << 16); }
inline float sb_bias(uint sb) { return as_type<float>(sb & 0xffff0000u); }

inline float gelu_tanh(float x) {
  const float t = clamp(x, -10.0f, 10.0f);
  return 0.5f * x * (1.0f + precise::tanh(0.7978845608028654f * (t + 0.044715f * t * t * t)));
}

// Sum over a whole threadgroup. `scratch` needs 32 floats. All threads receive the result.
inline float tg_sum(float v, threadgroup float* scratch, uint tid, uint ntg) {
  v = simd_sum(v);
  const uint sg = tid / 32, lane = tid % 32;
  if (lane == 0) scratch[sg] = v;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float r = (lane < ntg / 32) ? scratch[lane] : 0.0f;
  r = simd_sum(r);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  return r;
}

// ---------------------------------------------------------------- copy
kernel void copy_f32(device const float* src [[buffer(0)]], device float* dst [[buffer(1)]],
                     constant uint& n [[buffer(2)]], uint i [[thread_position_in_grid]]) {
  if (i < n) dst[i] = src[i];
}

// ---------------------------------------------------------------- embedding
// out[t][k] = dequant(E[tokens[t]][k]) * scale; grid (packed words, rows).
template <int BITS>
kernel void embed(device const uint* W [[buffer(0)]], device const uint* SB [[buffer(1)]],
                  device const int* tokens [[buffer(2)]], device float* out [[buffer(3)]],
                  constant uint& K [[buffer(4)]], constant float& scale [[buffer(5)]],
                  uint2 gid [[thread_position_in_grid]]) {
  constexpr uint PW = 32 / BITS;
  constexpr uint MASK = (1u << BITS) - 1u;
  const uint words = K / PW;
  const uint i = gid.x;
  if (i >= words) return;
  const uint t = uint(tokens[gid.y]);
  const uint w = W[size_t(t) * words + i];
  const uint sb = SB[size_t(t) * (K / 64) + (i * PW) / 64];
  const float s = sb_scale(sb), b = sb_bias(sb);
  device float* o = out + size_t(gid.y) * K + i * PW;
  for (uint j = 0; j < PW; ++j) o[j] = (float((w >> (j * BITS)) & MASK) * s + b) * scale;
}
template [[host_name("embed_q4")]] kernel void embed<4>(device const uint*, device const uint*, device const int*,
                                                        device float*, constant uint&, constant float&, uint2);
template [[host_name("embed_q8")]] kernel void embed<8>(device const uint*, device const uint*, device const int*,
                                                        device float*, constant uint&, constant float&, uint2);

// ---------------------------------------------------------------- norms (one threadgroup per row)
// out = rmsnorm(x) * w.  OT = float for decode, half for prefill GEMM inputs.
template <typename OT>
kernel void rmsnorm(device const float* x [[buffer(0)]], device const float* w [[buffer(1)]],
                    device OT* out [[buffer(2)]], constant uint& n [[buffer(3)]], constant float& eps [[buffer(4)]],
                    uint row [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]],
                    uint ntg [[threads_per_threadgroup]]) {
  threadgroup float scratch[32];
  x += size_t(row) * n;
  out += size_t(row) * n;
  float ss = 0.0f;
  for (uint i = tid; i < n; i += ntg) ss += x[i] * x[i];
  ss = tg_sum(ss, scratch, tid, ntg);
  const float r = rsqrt(ss / float(n) + eps);
  for (uint i = tid; i < n; i += ntg) out[i] = OT(x[i] * r * w[i]);
}
template [[host_name("rmsnorm_f32")]] kernel void rmsnorm<float>(device const float*, device const float*,
                                                                 device float*, constant uint&, constant float&,
                                                                 uint, uint, uint);
template [[host_name("rmsnorm_f16")]] kernel void rmsnorm<half>(device const float*, device const float*,
                                                                device half*, constant uint&, constant float&, uint,
                                                                uint, uint);

// x = (x + rmsnorm(d) * w_post) * scalar;  h = rmsnorm(x) * w_next
template <typename OT>
kernel void residual_norm(device float* x [[buffer(0)]], device const float* d [[buffer(1)]],
                          device const float* w_post [[buffer(2)]], device const float* w_next [[buffer(3)]],
                          device OT* h [[buffer(4)]], constant uint& n [[buffer(5)]], constant float& eps [[buffer(6)]],
                          constant float& scalar [[buffer(7)]], uint row [[threadgroup_position_in_grid]],
                          uint tid [[thread_position_in_threadgroup]], uint ntg [[threads_per_threadgroup]]) {
  threadgroup float scratch[32];
  x += size_t(row) * n;
  d += size_t(row) * n;
  h += size_t(row) * n;
  float ss = 0.0f;
  for (uint i = tid; i < n; i += ntg) ss += d[i] * d[i];
  ss = tg_sum(ss, scratch, tid, ntg);
  const float r = rsqrt(ss / float(n) + eps);
  float ss2 = 0.0f;
  for (uint i = tid; i < n; i += ntg) {
    const float v = (x[i] + d[i] * r * w_post[i]) * scalar;
    x[i] = v;
    ss2 += v * v;
  }
  ss2 = tg_sum(ss2, scratch, tid, ntg);
  const float r2 = rsqrt(ss2 / float(n) + eps);
  for (uint i = tid; i < n; i += ntg) h[i] = OT(x[i] * r2 * w_next[i]);
}
template [[host_name("residual_norm_f32")]] kernel void residual_norm<float>(
    device float*, device const float*, device const float*, device const float*, device float*, constant uint&,
    constant float&, constant float&, uint, uint, uint);
template [[host_name("residual_norm_f16")]] kernel void residual_norm<half>(
    device float*, device const float*, device const float*, device const float*, device half*, constant uint&,
    constant float&, constant float&, uint, uint, uint);

// ---------------------------------------------------------------- GEMV (decode)
// y = W x. A threadgroup has NSG simdgroups arranged as (NSG/SK) row groups x SK K-slices;
// each row group owns NR consecutive rows, so a threadgroup owns ROWS = NR*NSG/SK rows.
// GLU: rows come in interleaved blocks [gate x 16, up x 16] and the kernel writes
// gelu(gate) * up, ROWS/2 outputs per threadgroup.
//
// Dequant avoids shifts: value j of a word is read as float(w & (MASK << j*BITS)), i.e. q_j * 2^(j*BITS),
// and x_j is pre-scaled by 2^(-j*BITS) once per chunk (shared by all NR rows).
constant constexpr uint kGluBlock = 16;

template <int BITS>
inline float dot_chunk(uint4 w, thread const float4* xv);

template <>
inline float dot_chunk<4>(uint4 w, thread const float4* xv) {
  float s = 0.0f;
  for (int k = 0; k < 4; ++k) {
    const uint v = w[k];
    const float4 a = xv[2 * k], b = xv[2 * k + 1];
    s += a.x * float(v & 0x0000000fu) + a.y * float(v & 0x000000f0u) + a.z * float(v & 0x00000f00u) +
         a.w * float(v & 0x0000f000u) + b.x * float(v & 0x000f0000u) + b.y * float(v & 0x00f00000u) +
         b.z * float(v & 0x0f000000u) + b.w * float(v & 0xf0000000u);
  }
  return s;
}

template <>
inline float dot_chunk<8>(uint4 w, thread const float4* xv) {
  float s = 0.0f;
  for (int k = 0; k < 4; ++k) {
    const uint v = w[k];
    const float4 a = xv[k];
    s += a.x * float(v & 0x000000ffu) + a.y * float(v & 0x0000ff00u) + a.z * float(v & 0x00ff0000u) +
         a.w * float(v & 0xff000000u);
  }
  return s;
}

template <int BITS, int NR, int NSG, int SK, bool GLU>
kernel void gemv(device const uint4* W [[buffer(0)]], device const uint* SB [[buffer(1)]],
                 device const float* x [[buffer(2)]], device float* y [[buffer(3)]], constant uint& K [[buffer(4)]],
                 uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                 uint lane [[thread_index_in_simdgroup]]) {
  constexpr uint VPC = 128 / BITS;  // values per uint4 chunk
  constexpr uint CPG = 64 / VPC;    // chunks per quant group
  constexpr uint RG = NSG / SK;     // row groups
  constexpr uint ROWS = RG * NR;
  const float4 s4 = BITS == 4 ? float4(1.0f, 0x1p-4f, 0x1p-8f, 0x1p-12f) : float4(1.0f, 0x1p-8f, 0x1p-16f, 0x1p-24f);
  const float4 s4b = float4(0x1p-16f, 0x1p-20f, 0x1p-24f, 0x1p-28f);  // 4-bit, upper half of a word

  const uint chunks = K / VPC;
  const uint groups = K / 64;
  const uint rg = sg / SK, ks = sg % SK;
  const uint row0 = tg * ROWS + rg * NR;

  float acc[NR];
  for (int r = 0; r < NR; ++r) acc[r] = 0.0f;
  device const uint4* wr = W + size_t(row0) * chunks;
  device const uint* sr = SB + size_t(row0) * groups;

  for (uint c = ks * 32 + lane; c < chunks; c += 32 * SK) {
    device const float4* xp = (device const float4*)(x + c * VPC);
    float4 xv[VPC / 4];
    float xs = 0.0f;
    for (uint i = 0; i < VPC / 4; ++i) {
      const float4 v = xp[i];
      xs += v.x + v.y + v.z + v.w;
      xv[i] = v * (BITS == 4 && (i & 1) ? s4b : s4);
    }
    for (int r = 0; r < NR; ++r) {
      const uint4 w = wr[size_t(r) * chunks + c];
      const uint sb = sr[size_t(r) * groups + c / CPG];
      acc[r] += sb_scale(sb) * dot_chunk<BITS>(w, xv) + sb_bias(sb) * xs;
    }
  }
  for (int r = 0; r < NR; ++r) acc[r] = simd_sum(acc[r]);

  if (SK == 1 && !GLU) {
    if (lane == 0)
      for (int r = 0; r < NR; ++r) y[row0 + r] = acc[r];
    return;
  }
  threadgroup float part[NSG * NR];
  threadgroup float vals[ROWS];
  if (lane == 0)
    for (int r = 0; r < NR; ++r) part[sg * NR + r] = acc[r];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint tid = sg * 32 + lane;
  if (tid < ROWS) {
    const uint g = tid / NR, r = tid % NR;
    float v = 0.0f;
    for (uint k = 0; k < SK; ++k) v += part[(g * SK + k) * NR + r];
    if (!GLU) y[tg * ROWS + tid] = v;
    else vals[tid] = v;
  }
  if (GLU) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < ROWS / 2) {
      const uint b = tid / kGluBlock, i = tid % kGluBlock;
      const float gate = vals[b * 2 * kGluBlock + i], up = vals[b * 2 * kGluBlock + kGluBlock + i];
      y[tg * (ROWS / 2) + tid] = gelu_tanh(gate) * up;
    }
  }
}

#define GEMV_INST(BITS, NR, NSG, SK, GLU, SUFFIX)                                                                   \
  template [[host_name("gemv_q" #BITS "_r" #NR "_s" #NSG "_k" #SK SUFFIX)]] kernel void                            \
  gemv<BITS, NR, NSG, SK, GLU>(device const uint4*, device const uint*, device const float*, device float*,       \
                               constant uint&, uint, uint, uint);
#define GEMV_BOTH(NR, NSG, SK)          \
  GEMV_INST(4, NR, NSG, SK, false, "") \
  GEMV_INST(8, NR, NSG, SK, false, "")
#define GEMV_BOTH_GLU(NR, NSG, SK)          \
  GEMV_INST(4, NR, NSG, SK, true, "_glu") \
  GEMV_INST(8, NR, NSG, SK, true, "_glu")
// The tilings Model picks per matrix role (target and drafter, 4- and 8-bit), tuned on M4 Pro.
GEMV_BOTH(2, 8, 1)
GEMV_BOTH(2, 8, 2)
GEMV_BOTH(2, 8, 4)
GEMV_BOTH(4, 4, 2)
GEMV_BOTH(4, 8, 1)
GEMV_BOTH(8, 4, 1)
GEMV_BOTH(8, 8, 2)
GEMV_BOTH_GLU(4, 16, 2)
GEMV_BOTH_GLU(8, 4, 1)
GEMV_BOTH_GLU(8, 8, 2)

// ---------------------------------------------------------------- two-row GEMV (speculative verify)
// Y[m] = W X[m] for M rows: each weight is read and dequantized once and used for all M rows. Tiling as in gemv.
// Output float [M][N], or with GLU half [M][N/2]. Bandwidth-bound at M = 2; at M = 3..4 it turns ALU/L2-bound
// (~1.3-1.5x) and gemv_mma, flat up to 8 rows, wins, so only M = 2 is instantiated.
// gemvm_prep first turns half X [M][K] into XP (float, value j of every 32-bit word pre-scaled by
// 2^(-j*BITS), the gemv shift-free dequant) and XS (sum of each VPC-value chunk), once per matrix instead
// of once per threadgroup.
template <int BITS>
kernel void gemvm_prep(device const half* X [[buffer(0)]], device float* XP [[buffer(1)]],
                       device float* XS [[buffer(2)]], constant uint& K [[buffer(3)]],
                       uint2 gid [[thread_position_in_grid]]) {
  constexpr uint VPC = 128 / BITS;
  const uint c = gid.x, m = gid.y;
  if (c >= K / VPC) return;
  const float4 s4 = BITS == 4 ? float4(1.0f, 0x1p-4f, 0x1p-8f, 0x1p-12f) : float4(1.0f, 0x1p-8f, 0x1p-16f, 0x1p-24f);
  const float4 s4b = float4(0x1p-16f, 0x1p-20f, 0x1p-24f, 0x1p-28f);  // 4-bit, upper half of a word
  device const half4* x = (device const half4*)(X + size_t(m) * K + c * VPC);
  device float4* xp = (device float4*)(XP + size_t(m) * K + c * VPC);
  float s = 0.0f;
  for (uint q = 0; q < VPC / 4; ++q) {
    const float4 v = float4(x[q]);
    s += v.x + v.y + v.z + v.w;
    xp[q] = v * (BITS == 4 && (q & 1) ? s4b : s4);
  }
  XS[size_t(m) * (K / VPC) + c] = s;
}
template [[host_name("gemvm_prep_q4")]] kernel void gemvm_prep<4>(device const half*, device float*, device float*,
                                                                 constant uint&, uint2);
template [[host_name("gemvm_prep_q8")]] kernel void gemvm_prep<8>(device const half*, device float*, device float*,
                                                                 constant uint&, uint2);

template <int BITS, int NR, int NSG, int SK, bool GLU, int M, typename OT>
kernel void gemv_m(device const uint4* W [[buffer(0)]], device const uint* SB [[buffer(1)]],
                   device const float* XP [[buffer(2)]], device OT* Y [[buffer(3)]], constant uint& K [[buffer(4)]],
                   constant uint& N [[buffer(5)]], device const float* XS [[buffer(6)]],
                   uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                   uint lane [[thread_index_in_simdgroup]]) {
  constexpr uint VPC = 128 / BITS;  // values per uint4 chunk
  constexpr uint QPW = 8 / BITS;    // quads per 32-bit word: 2 (4-bit) or 1 (8-bit)
  constexpr uint CPG = 64 / VPC;
  constexpr uint RG = NSG / SK;
  constexpr uint ROWS = RG * NR;
  static_assert(!GLU || ROWS % (2 * kGluBlock) == 0, "GLU needs whole gate/up blocks per threadgroup");
  const uint chunks = K / VPC, groups = K / 64;
  const uint rg = sg / SK, ks = sg % SK;
  const uint row0 = tg * ROWS + rg * NR;

  float acc[NR][M];
  for (int r = 0; r < NR; ++r)
    for (int m = 0; m < M; ++m) acc[r][m] = 0.0f;
  device const uint4* wr = W + size_t(row0) * chunks;
  device const uint* sr = SB + size_t(row0) * groups;

  for (uint c = ks * 32 + lane; c < chunks; c += 32 * SK) {
    uint4 w[NR];
    uint sb[NR];
    for (int r = 0; r < NR; ++r) {
      w[r] = wr[size_t(r) * chunks + c];
      sb[r] = sr[size_t(r) * groups + c / CPG];
    }
    float d[NR][M];
    for (int r = 0; r < NR; ++r)
      for (int m = 0; m < M; ++m) d[r][m] = 0.0f;
    for (uint q = 0; q < VPC / 4; ++q) {
      const uint sh = (q % QPW) * 16;  // bit offset of the quad inside its word (4-bit only)
      float4 xa[M];
      for (int m = 0; m < M; ++m) xa[m] = *(device const float4*)(XP + size_t(m) * K + c * VPC + q * 4);
      for (int r = 0; r < NR; ++r) {
        const uint v = w[r][q / QPW];
        float4 wf;
        if (BITS == 4) {
          wf = float4(float(v & (0x0000000fu << sh)), float(v & (0x000000f0u << sh)),
                      float(v & (0x00000f00u << sh)), float(v & (0x0000f000u << sh)));
        } else {
          wf = float4(float(v & 0x000000ffu), float(v & 0x0000ff00u), float(v & 0x00ff0000u),
                      float(v & 0xff000000u));
        }
        for (int m = 0; m < M; ++m) d[r][m] += dot(wf, xa[m]);
      }
    }
    float xs[M];
    for (int m = 0; m < M; ++m) xs[m] = XS[size_t(m) * chunks + c];
    for (int r = 0; r < NR; ++r) {
      const float s = sb_scale(sb[r]), b = sb_bias(sb[r]);
      for (int m = 0; m < M; ++m) acc[r][m] += s * d[r][m] + b * xs[m];
    }
  }

  threadgroup float part[NSG * NR * M];
  threadgroup float vals[GLU ? ROWS * M : 1];
  for (int r = 0; r < NR; ++r)
    for (int m = 0; m < M; ++m) {
      const float v = simd_sum(acc[r][m]);
      if (lane == 0) part[(sg * NR + r) * M + m] = v;
    }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint tid = sg * 32 + lane;
  for (uint e = tid; e < ROWS * M; e += NSG * 32) {
    const uint row = e / M, m = e % M, g = row / NR, r = row % NR;
    float v = 0.0f;
    for (uint k = 0; k < SK; ++k) v += part[((g * SK + k) * NR + r) * M + m];
    if (!GLU) Y[size_t(m) * N + tg * ROWS + row] = OT(v);
    else vals[row * M + m] = v;
  }
  if (GLU) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint e = tid; e < (ROWS / 2) * M; e += NSG * 32) {
      const uint o = e / M, m = e % M, b = o / kGluBlock, i = o % kGluBlock;
      const float gate = vals[(b * 2 * kGluBlock + i) * M + m];
      const float up = vals[(b * 2 * kGluBlock + kGluBlock + i) * M + m];
      Y[size_t(m) * (N / 2) + tg * (ROWS / 2) + o] = OT(gelu_tanh(gate) * up);
    }
  }
}

// Name: gemvm{M}_q{BITS}_r{NR}_s{NSG}_k{SK}[_glu]
#define GEMVM_INST(M, BITS, NR, NSG, SK, GLU, OT, SUFFIX)                                                            \
  template [[host_name("gemvm" #M "_q" #BITS "_r" #NR "_s" #NSG "_k" #SK SUFFIX)]] kernel void                     \
  gemv_m<BITS, NR, NSG, SK, GLU, M, OT>(device const uint4*, device const uint*, device const float*, device OT*,  \
                                        constant uint&, constant uint&, device const float*, uint, uint, uint);
GEMVM_INST(2, 4, 4, 8, 2, false, float, "")
GEMVM_INST(2, 8, 4, 8, 2, false, float, "")
GEMVM_INST(2, 4, 4, 8, 1, true, half, "_glu")
GEMVM_INST(2, 8, 4, 8, 1, true, half, "_glu")

// ---------------------------------------------------------------- few-row MMA GEMV (speculative verify)
// Y[m] = W X[m] for M <= 8 rows of half X (row stride K) on 8x8 simdgroup matrices, after llama.cpp's
// mul_mv_mma: weight rows are the A operand, dequantized per lane straight into half fragments
// (q * scale + bias, the precision of the prefill GEMM), X rows are the B operand (columns >= M are zero).
// A threadgroup owns 8*NT weight rows; its NSG simdgroups take interleaved 32-wide K blocks and are summed
// through threadgroup memory at the end. Cost is flat in M: ~1.4x a single-row GEMV on M4 Pro.
// In a block, lane (fm, fn) reads the 8 values of row fm at k in [8*(fn/2), +8) (one word, two for 8-bit).
// MMA step s takes the value pair (s, s+4) (4-bit) or (4*(s/2) + s%2, +2) (8-bit), which one masked OR
// with 0x6400 turns into exact halves 1024 + q; the B rows use the same permutation of k.
// (Feeding 1024 + q unscaled and correcting per block with x block sums measured ~10% slower.)
inline uint mma_koff(uint c, uint s, int bits) {
  return 8 * (c / 2) + (bits == 4 ? s + 4 * (c % 2) : 4 * (s / 2) + (s % 2) + 2 * (c % 2));
}

template <int BITS, int NT, int NSG, bool GLU, typename OT>
kernel void gemv_mma(device const uint* W [[buffer(0)]], device const uint* SB [[buffer(1)]],
                     device const half* X [[buffer(2)]], device OT* Y [[buffer(3)]], constant uint& K [[buffer(4)]],
                     constant uint& N [[buffer(5)]], constant uint& M [[buffer(6)]],
                     uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                     uint lane [[thread_index_in_simdgroup]]) {
  static_assert(!GLU || NT == 4, "GLU needs one whole gate/up block (32 rows) per threadgroup");
  constexpr uint WPB = BITS / 4;  // words per lane per block
  const uint qid = lane / 4;
  const uint fm = (qid & 4) + ((lane / 2) % 4);
  const uint fn = (qid & 2) * 2 + (lane % 2) * 2;
  const uint row0 = tg * 8 * NT;
  const uint words = K * BITS / 32, groups = K / 64, blocks = K / 32;

  device const uint* wrow[NT];
  device const uint* srow[NT];
  for (int t = 0; t < NT; ++t) {
    wrow[t] = W + size_t(row0 + 8 * t + fm) * words + (fn / 2) * WPB;
    srow[t] = SB + size_t(row0 + 8 * t + fm) * groups;
  }
  const bool v0 = fn < M, v1 = fn + 1 < M;
  device const half* x0 = X + size_t(v0 ? fn : 0) * K;
  device const half* x1 = X + size_t(v1 ? fn + 1 : 0) * K;
  const uint kx0 = mma_koff(fm, 0, BITS);  // this lane's 4 B values per block: kx0 + {0,1,2,3} (8-bit: {0,1,4,5})

  simdgroup_float8x8 acc[NT];
  for (int t = 0; t < NT; ++t) acc[t] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  const half2 k1024 = half2(1024.0h);

  // Loads of block ib + NSG are issued before block ib is multiplied (register double buffer).
  uint wn[NT][WPB], sbn[NT];
  half xn[4][2];
  auto load = [&](uint ib) {
    for (int t = 0; t < NT; ++t) {
      for (uint j = 0; j < WPB; ++j) wn[t][j] = wrow[t][ib * BITS + j];
      sbn[t] = srow[t][ib / 2];
    }
    const uint k = ib * 32 + kx0;
    if (BITS == 4) {
      const half4 a = v0 ? *(device const half4*)(x0 + k) : half4(0.0h);
      const half4 b = v1 ? *(device const half4*)(x1 + k) : half4(0.0h);
      for (uint s = 0; s < 4; ++s) {
        xn[s][0] = a[s];
        xn[s][1] = b[s];
      }
    } else {
      const half4 a = v0 ? half4(*(device const half2*)(x0 + k), *(device const half2*)(x0 + k + 4)) : half4(0.0h);
      const half4 b = v1 ? half4(*(device const half2*)(x1 + k), *(device const half2*)(x1 + k + 4)) : half4(0.0h);
      for (uint s = 0; s < 4; ++s) {
        xn[s][0] = a[s];
        xn[s][1] = b[s];
      }
    }
  };
  if (sg < blocks) load(sg);
  for (uint ib = sg; ib < blocks; ib += NSG) {
    uint w[NT][WPB], sbv[NT];
    simdgroup_half8x8 bf[4];
    for (int t = 0; t < NT; ++t) {
      for (uint j = 0; j < WPB; ++j) w[t][j] = wn[t][j];
      sbv[t] = sbn[t];
    }
    for (uint s = 0; s < 4; ++s) {
      bf[s].thread_elements()[0] = xn[s][0];
      bf[s].thread_elements()[1] = xn[s][1];
    }
    if (ib + NSG < blocks) load(ib + NSG);
    for (int t = 0; t < NT; ++t) {
      const half2 s2 = half2(half(sb_scale(sbv[t]))), b2 = half2(half(sb_bias(sbv[t])));
      for (uint s = 0; s < 4; ++s) {
        const uint pair =
            BITS == 4 ? (w[t][0] >> (4 * s)) & 0x000F000Fu : (w[t][s / 2] >> (8 * (s % 2))) & 0x00FF00FFu;
        const half2 h = fma(as_type<half2>(pair | 0x64006400u) - k1024, s2, b2);
        simdgroup_half8x8 af;
        af.thread_elements()[0] = h.x;
        af.thread_elements()[1] = h.y;
        simdgroup_multiply_accumulate(acc[t], af, bf[s], acc[t]);
      }
    }
  }

  threadgroup float red[NSG * NT * 64];
  threadgroup float vals[GLU ? NT * 64 : 1];
  for (int t = 0; t < NT; ++t) {
    red[(sg * NT + t) * 64 + 2 * lane + 0] = acc[t].thread_elements()[0];
    red[(sg * NT + t) * 64 + 2 * lane + 1] = acc[t].thread_elements()[1];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint idx = sg * 32 + lane; idx < NT * 64; idx += NSG * 32) {
    float sum = 0.0f;
    for (uint g = 0; g < NSG; ++g) sum += red[g * NT * 64 + idx];
    const uint t = idx / 64, l = (idx % 64) / 2, e = idx % 2;
    const uint r = 8 * t + ((l / 4) & 4) + ((l / 2) % 4), m = ((l / 4) & 2) * 2 + (l % 2) * 2 + e;
    if (GLU) vals[idx] = sum;
    else if (m < M) Y[size_t(m) * N + row0 + r] = OT(sum);
  }
  if (GLU) {  // tiles 0, 1 are gate rows 0..15 of the block, tiles 2, 3 the matching up rows
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint idx = sg * 32 + lane; idx < 2 * 64; idx += NSG * 32) {
      const uint t = idx / 64, l = (idx % 64) / 2, e = idx % 2;
      const uint r = 8 * t + ((l / 4) & 4) + ((l / 2) % 4), m = ((l / 4) & 2) * 2 + (l % 2) * 2 + e;
      if (m < M) Y[size_t(m) * (N / 2) + tg * 16 + r] = OT(gelu_tanh(vals[idx]) * vals[idx + 128]);
    }
  }
}
// Name: gemvmma_q{BITS}_t{NT}_s{NSG}[_glu]. 4 tiles x 8 simdgroups beat 2/8 tiles and 4/16 simdgroups.
#define GEMVMMA_INST(BITS, NT, NSG, GLU, OT, SUFFIX)                                                               \
  template [[host_name("gemvmma_q" #BITS "_t" #NT "_s" #NSG SUFFIX)]] kernel void gemv_mma<BITS, NT, NSG, GLU, OT>( \
      device const uint*, device const uint*, device const half*, device OT*, constant uint&, constant uint&,        \
      constant uint&, uint, uint, uint);
GEMVMMA_INST(4, 4, 8, false, float, "")
GEMVMMA_INST(8, 4, 8, false, float, "")
GEMVMMA_INST(4, 4, 8, true, half, "_glu")
GEMVMMA_INST(8, 4, 8, true, half, "_glu")

// ---------------------------------------------------------------- QK norm + RoPE + KV write
struct QKParams {
  uint hd;          // head dim
  uint nh;          // query heads
  uint nkv;         // kv heads
  uint k_eq_v;      // V derived from raw K
  uint cap;         // cache rows per kv head; row for position p is p % cap
  uint rot_half;    // rotated pairs
  uint pos0;        // absolute position of row 0
  uint qkv_stride;  // floats per qkv row
  float theta;
  float eps;
};

// Grid (heads, rows); hd threads. Heads are ordered [q heads][k heads][v heads (if !k_eq_v)].
// Q goes to q[row][head][hd] (half); K, V go to the caches.
kernel void qk_norm_rope(device const float* qkv [[buffer(0)]], device half* qout [[buffer(1)]],
                         device half* kc [[buffer(2)]], device half* vc [[buffer(3)]],
                         device const float* qw [[buffer(4)]], device const float* kw [[buffer(5)]],
                         constant QKParams& p [[buffer(6)]], uint2 tgp [[threadgroup_position_in_grid]],
                         uint tid [[thread_index_in_threadgroup]], uint2 tpg [[threads_per_threadgroup]]) {
  const uint ntg = tpg.x;
  threadgroup float scratch[32];
  threadgroup float buf[512];
  const uint head = tgp.x, row = tgp.y;
  const uint hd = p.hd;
  const uint half_hd = hd / 2;
  const uint pos = p.pos0 + row;
  const uint slot = pos % p.cap;
  const float v = qkv[size_t(row) * p.qkv_stride + head * hd + tid];
  const float ss = tg_sum(v * v, scratch, tid, ntg);
  const float r = rsqrt(ss / float(hd) + p.eps);

  const bool is_q = head < p.nh;
  const bool is_k = !is_q && head < p.nh + p.nkv;
  if (!is_q && !is_k) {  // plain V head: rmsnorm without scale
    const uint vh = head - p.nh - p.nkv;
    vc[(size_t(vh) * p.cap + slot) * hd + tid] = half(v * r);
    return;
  }
  const uint kh = head - p.nh;
  if (is_k && p.k_eq_v) vc[(size_t(kh) * p.cap + slot) * hd + tid] = half(v * r);

  buf[tid] = v * r * (is_q ? qw[tid] : kw[tid]);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid < half_hd) {
    float a = buf[tid], b = buf[tid + half_hd];
    if (tid < p.rot_half) {
      const float inv_freq = precise::pow(p.theta, -2.0f * float(tid) / float(hd));
      const float ang = float(pos) * inv_freq;
      const float c = precise::cos(ang), s = precise::sin(ang);
      const float a2 = a * c - b * s;
      b = b * c + a * s;
      a = a2;
    }
    device half* dst = is_q ? qout + (size_t(row) * p.nh + head) * hd : kc + (size_t(kh) * p.cap + slot) * hd;
    dst[tid] = half(a);
    dst[tid + half_hd] = half(b);
  }
}

// ---------------------------------------------------------------- attention (decode / few-row verify)
struct AttnParams {
  uint start;    // first position of split 0
  uint end;      // position of query row 0 (row r sits at end + r and attends up to itself)
  uint cap;      // cache rows per kv head; row for position p is p % cap
  uint group;    // query heads per kv head
  float scale;
  uint span;     // positions per split
  uint nsplit;   // splits per head; 1 = write normalized output directly
  uint window;   // sliding window (0 = full causal)
  uint qstride;  // halves (q) / elements (out) per query row = heads * HD
};

// Grid (heads, splits, rows). Within a split, simdgroups stride over positions with an online softmax.
// With nsplit > 1 each threadgroup writes an unnormalized partial (m, l, o) for attn_combine.
template <int HD, int NSG, typename OT>
kernel void attn_decode(device const half* q [[buffer(0)]], device const half* kc [[buffer(1)]],
                        device const half* vc [[buffer(2)]], device OT* out [[buffer(3)]],
                        constant AttnParams& p [[buffer(4)]], device float* part [[buffer(5)]],
                        uint3 tgp [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                        uint lane [[thread_index_in_simdgroup]]) {
  constexpr int PER = HD / 32;
  const uint head = tgp.x, split = tgp.y, row = tgp.z;
  const uint kvh = head / p.group, nh = p.qstride / HD;
  const uint pos = p.end + row;
  const uint lo = p.window ? uint(max(0, int(pos) - int(p.window) + 1)) : 0u;
  const uint beg = max(p.start + split * p.span, lo);
  const uint fin = min(pos, p.start + (split + 1) * p.span - 1);
  q += size_t(row) * p.qstride;
  float qv[PER];
  for (int i = 0; i < PER; ++i) qv[i] = float(q[head * HD + lane * PER + i]);
  float m = -INFINITY, l = 0.0f;
  float o[PER];
  for (int i = 0; i < PER; ++i) o[i] = 0.0f;
  device const half* kb = kc + size_t(kvh) * p.cap * HD + lane * PER;
  device const half* vb = vc + size_t(kvh) * p.cap * HD + lane * PER;
  for (uint j = beg + sg; j <= fin; j += NSG) {
    const size_t r = size_t(j % p.cap) * HD;
    device const half* kr = kb + r;
    float s = 0.0f;
    for (int i = 0; i < PER; ++i) s += qv[i] * float(kr[i]);
    s = simd_sum(s) * p.scale;
    const float mn = max(m, s);
    const float corr = exp(m - mn);
    const float e = exp(s - mn);
    l = l * corr + e;
    device const half* vr = vb + r;
    for (int i = 0; i < PER; ++i) o[i] = o[i] * corr + e * float(vr[i]);
    m = mn;
  }
  threadgroup float sm[NSG], sl[NSG];
  threadgroup float so[NSG * HD];
  if (lane == 0) {
    sm[sg] = m;
    sl[sg] = l;
  }
  for (int i = 0; i < PER; ++i) so[sg * HD + lane * PER + i] = o[i];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg != 0) return;
  float M = -INFINITY;
  for (int s = 0; s < NSG; ++s)
    if (sl[s] > 0.0f) M = max(M, sm[s]);
  float lsum = 0.0f;
  float acc[PER];
  for (int i = 0; i < PER; ++i) acc[i] = 0.0f;
  for (int s = 0; s < NSG; ++s) {
    const float c = sl[s] > 0.0f ? exp(sm[s] - M) : 0.0f;
    lsum += sl[s] * c;
    for (int i = 0; i < PER; ++i) acc[i] += so[s * HD + lane * PER + i] * c;
  }
  if (p.nsplit == 1) {
    device OT* dst = out + size_t(row) * p.qstride + head * HD + lane * PER;
    for (int i = 0; i < PER; ++i) dst[i] = OT(acc[i] / lsum);
    return;
  }
  device float* pp = part + ((size_t(row) * nh + head) * p.nsplit + split) * (HD + 2);
  if (lane == 0) {
    pp[0] = M;
    pp[1] = lsum;
  }
  for (int i = 0; i < PER; ++i) pp[2 + lane * PER + i] = acc[i];
}
#define ATTN_DECODE_INST(HD, OT, SUFFIX)                                                                   \
  template [[host_name("attn_decode_" #HD SUFFIX)]] kernel void attn_decode<HD, 8, OT>(                    \
      device const half*, device const half*, device const half*, device OT*, constant AttnParams&,          \
      device float*, uint3, uint, uint);
ATTN_DECODE_INST(256, float, "")
ATTN_DECODE_INST(512, float, "")
ATTN_DECODE_INST(256, half, "_h")
ATTN_DECODE_INST(512, half, "_h")

// Merges attn_decode partials: grid (heads, rows), one thread per output dim.
template <typename OT>
kernel void attn_combine(device const float* part [[buffer(0)]], device OT* out [[buffer(1)]],
                         constant uint& hd [[buffer(2)]], constant uint& nsplit [[buffer(3)]],
                         constant uint& qstride [[buffer(4)]], uint2 tgp [[threadgroup_position_in_grid]],
                         uint2 tpos [[thread_position_in_threadgroup]]) {
  const uint head = tgp.x, row = tgp.y, nh = qstride / hd, d = tpos.x;
  device const float* pp = part + (size_t(row) * nh + head) * nsplit * (hd + 2);
  float M = -INFINITY;
  for (uint s = 0; s < nsplit; ++s)
    if (pp[s * (hd + 2) + 1] > 0.0f) M = max(M, pp[s * (hd + 2)]);
  float lsum = 0.0f, acc = 0.0f;
  for (uint s = 0; s < nsplit; ++s) {
    device const float* q = pp + s * (hd + 2);
    const float c = q[1] > 0.0f ? exp(q[0] - M) : 0.0f;
    lsum += q[1] * c;
    acc += q[2 + d] * c;
  }
  out[size_t(row) * qstride + head * hd + d] = OT(acc / lsum);
}
template [[host_name("attn_combine")]] kernel void attn_combine<float>(device const float*, device float*,
                                                                      constant uint&, constant uint&, constant uint&,
                                                                      uint2, uint2);
template [[host_name("attn_combine_h")]] kernel void attn_combine<half>(device const float*, device half*,
                                                                       constant uint&, constant uint&, constant uint&,
                                                                       uint2, uint2);

// ---------------------------------------------------------------- prefill: quantized GEMM
// Y[m][n] = sum_k X[m][k] * W[n][k]; X is half with rows padded to BM.
// A threadgroup computes a BM x BN tile with WM x WN simdgroups (each SM x SN of 8x8 fragments),
// stepping K by 32 through threadgroup memory. The next K tile is fetched into registers while the
// current one is multiplied. Weights are dequantized (to half) when stored to threadgroup memory.
// GLU: W rows are interleaved [gate x 16, up x 16]; with SN == 32 every simdgroup holds matching
// gate/up fragments, so gelu(gate) * up is formed in registers and Y has N/2 columns.
template <typename OT>
inline void store_frag(simdgroup_float8x8 f, device OT* dst, uint ld);
template <>
inline void store_frag<float>(simdgroup_float8x8 f, device float* dst, uint ld) {
  simdgroup_store(f, dst, ld);
}
template <>
inline void store_frag<half>(simdgroup_float8x8 f, device half* dst, uint ld) {
  simdgroup_half8x8 h;
  h.thread_elements()[0] = half(f.thread_elements()[0]);
  h.thread_elements()[1] = half(f.thread_elements()[1]);
  simdgroup_store(h, dst, ld);
}

// Dequantizes this thread's B_PER weights into threadgroup memory. Values are materialized as half
// via 0x6400|q == 1024+q (exact), so each pair costs shift/and/or/sub/fma on half2.
template <int BITS, int NT, int BK, int LD, int B_PER>
inline void store_b_tile(thread const uint* w_reg, uint sb, threadgroup half* dst) {
  constexpr uint VPW = 32 / BITS;
  const half2 s2 = half2(half(sb_scale(sb))), b2 = half2(half(sb_bias(sb)));
  const half2 k1024 = half2(1024.0h);
  for (int w = 0; w < B_PER / int(VPW); ++w) {
    const uint q = w_reg[w];
    if (BITS == 4) {  // pair j holds nibbles (j, j+4)
      half2 r[4];
      for (int j = 0; j < 4; ++j)
        r[j] = fma(as_type<half2>(((q >> (4 * j)) & 0x000F000Fu) | 0x64006400u) - k1024, s2, b2);
      *(threadgroup half4*)(dst + w * 8) = half4(r[0].x, r[1].x, r[2].x, r[3].x);
      *(threadgroup half4*)(dst + w * 8 + 4) = half4(r[0].y, r[1].y, r[2].y, r[3].y);
    } else {  // pair j holds bytes (j, j+2)
      half2 r[2];
      for (int j = 0; j < 2; ++j)
        r[j] = fma(as_type<half2>(((q >> (8 * j)) & 0x00FF00FFu) | 0x64006400u) - k1024, s2, b2);
      *(threadgroup half4*)(dst + w * 4) = half4(r[0].x, r[1].x, r[0].y, r[1].y);
    }
  }
}

template <int FM, int FN, int BK, int LD>
inline void mma_tile(thread simdgroup_float8x8 (&acc)[FM][FN], threadgroup const half* As, threadgroup const half* Bs) {
  for (int kk = 0; kk < BK; kk += 8) {
    simdgroup_half8x8 a[FM], bt[FN];
    for (int i = 0; i < FM; ++i) simdgroup_load(a[i], As + (8 * i) * LD + kk, LD);
    for (int j = 0; j < FN; ++j) simdgroup_load(bt[j], Bs + (8 * j) * LD + kk, LD, ulong2(0, 0), true);
    for (int i = 0; i < FM; ++i)
      for (int j = 0; j < FN; ++j) simdgroup_multiply_accumulate(acc[i][j], a[i], bt[j], acc[i][j]);
  }
}

template <int BITS, int BM, int BN, int WM, int WN, int BK, bool GLU, typename OT>
kernel void qgemm(device const half* X [[buffer(0)]], device const uint* W [[buffer(1)]],
                  device const uint* SB [[buffer(2)]], device OT* Y [[buffer(3)]], constant uint& N [[buffer(4)]],
                  constant uint& K [[buffer(5)]], uint2 tgp [[threadgroup_position_in_grid]],
                  uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  constexpr int NT = 32 * WM * WN;
  constexpr int SM = BM / WM, SN = BN / WN;
  constexpr int FM = SM / 8, FN = SN / 8;
  constexpr int LD = BK + 8;  // padded row (halves) against bank conflicts
  static_assert(!GLU || SN == 32, "GLU needs one gate/up block per simdgroup");
  threadgroup half As[BM * LD];
  threadgroup half Bs[BN * LD];

  const uint m0 = tgp.y * BM, n0 = tgp.x * BN;
  const uint sm0 = (sg / WN) * SM, sn0 = (sg % WN) * SN;
  simdgroup_float8x8 acc[FM][FN];
  for (int i = 0; i < FM; ++i)
    for (int j = 0; j < FN; ++j) acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

  // A: each thread moves A_PER halves (multiple of 8) per K tile.
  constexpr int A_PER = BM * BK / NT;
  constexpr int A_VEC = A_PER / 8;  // uint4 (8 halves) per thread
  const uint a_row = tid / (BK / A_PER), a_col = (tid % (BK / A_PER)) * A_PER;
  device const uint4* xa = (device const uint4*)(X + size_t(m0 + a_row) * K + a_col);
  const uint a_off = a_row * LD + a_col;

  // B: each thread dequantizes B_PER weights (within one quant group) per K tile.
  constexpr int B_PER = BN * BK / NT;
  constexpr uint VPW = 32 / BITS;
  constexpr int B_WORDS = B_PER / int(VPW);
  const uint b_row = tid / (BK / B_PER), b_col = (tid % (BK / B_PER)) * B_PER;
  device const uint* wb = W + size_t(n0 + b_row) * (K / VPW) + b_col / VPW;
  device const uint* sbb = SB + size_t(n0 + b_row) * (K / 64);
  const uint b_off = b_row * LD + b_col;

  uint4 a_reg[A_VEC];
  uint w_reg[B_WORDS];
  uint sb_reg;
  for (int v = 0; v < A_VEC; ++v) a_reg[v] = xa[v];
  for (int w = 0; w < B_WORDS; ++w) w_reg[w] = wb[w];
  sb_reg = sbb[b_col / 64];

  for (uint k0 = 0; k0 < K; k0 += BK) {
    for (int v = 0; v < A_VEC; ++v) ((threadgroup uint4*)(As + a_off))[v] = a_reg[v];
    store_b_tile<BITS, NT, BK, LD, B_PER>(w_reg, sb_reg, Bs + b_off);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint kn = k0 + BK;
    if (kn < K) {  // prefetch the next tile while this one is multiplied
      for (int v = 0; v < A_VEC; ++v) a_reg[v] = xa[kn / 8 + v];
      for (int w = 0; w < B_WORDS; ++w) w_reg[w] = wb[kn / VPW + w];
      sb_reg = sbb[(kn + b_col) / 64];
    }
    mma_tile<FM, FN, BK, LD>(acc, As + sm0 * LD, Bs + sn0 * LD);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (!GLU) {
    for (int i = 0; i < FM; ++i)
      for (int j = 0; j < FN; ++j)
        store_frag<OT>(acc[i][j], Y + size_t(m0 + sm0 + 8 * i) * N + n0 + sn0 + 8 * j, N);
  } else {
    const uint half_n = N / 2;
    for (int i = 0; i < FM; ++i)
      for (int j = 0; j < 2; ++j) {
        simdgroup_float8x8 r;
        for (int e = 0; e < 2; ++e)
          r.thread_elements()[e] = gelu_tanh(acc[i][j].thread_elements()[e]) * acc[i][j + 2].thread_elements()[e];
        store_frag<OT>(r, Y + size_t(m0 + sm0 + 8 * i) * half_n + (n0 + sn0) / 2 + 8 * j, half_n);
      }
  }
}
// Name: qgemm_q{BITS}_{BM}x{BN}_w{WM}{WN}_k{BK}[_glu]. Measured on M4 Pro: 64x64_w22 wins; per-simdgroup tiles
// with 32 accumulators spill registers, double buffering and BK=64 lose to the register prefetch, and for
// <= 8 rows 8-row tiles of this kernel lose to gemv_mma on every shape.
#define QGEMM_INST(BITS, BM, BN, WM, WN, BK, GLU, OT, SUFFIX)                                                       \
  template [[host_name("qgemm_q" #BITS "_" #BM "x" #BN "_w" #WM #WN "_k" #BK SUFFIX)]] kernel void                \
  qgemm<BITS, BM, BN, WM, WN, BK, GLU, OT>(device const half*, device const uint*, device const uint*, device OT*, \
                                           constant uint&, constant uint&, uint2, uint, uint);
QGEMM_INST(4, 64, 64, 2, 2, 32, false, float, "")
QGEMM_INST(4, 64, 64, 2, 2, 32, true, half, "_glu")
QGEMM_INST(8, 64, 64, 2, 2, 32, false, float, "")
QGEMM_INST(8, 64, 64, 2, 2, 32, true, half, "_glu")

// ---------------------------------------------------------------- prefill: flash attention
struct FAParams {
  uint T;       // query rows in this chunk
  uint pos0;    // absolute position of query row 0
  uint cap;     // cache rows per kv head (multiple of 32); row for position p is p % cap
  uint window;  // sliding window (0 = full causal)
  uint nh;      // query heads
  uint group;   // query heads per kv head
  float scale;
};

// Grid (ceil(T/32), nh, HD/DO); 4 simdgroups x 8 query rows; each threadgroup produces DO output dims.
// Key blocks of KB positions are staged in threadgroup memory once and shared by the 4 simdgroups;
// a simdgroup skips the math for blocks entirely outside its rows' causal/window range.
// Fragment layout (Apple simdgroup 8x8): lane holds row fr, columns fc and fc+1.
template <int HD, int DO, int KB>
kernel void attn_prefill(device const half* Q [[buffer(0)]], device const half* kc [[buffer(1)]],
                         device const half* vc [[buffer(2)]], device half* out [[buffer(3)]],
                         constant FAParams& p [[buffer(4)]], uint3 tgp [[threadgroup_position_in_grid]],
                         uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                         uint lane [[thread_index_in_simdgroup]]) {
  constexpr int NF = KB / 8;      // score fragments per block
  constexpr int KLD = HD + 8;     // padded K row (halves)
  threadgroup half Ks[KB * KLD];

  const uint head = tgp.y, kvh = head / p.group;
  const uint d0 = tgp.z * DO;
  const uint tq0 = tgp.x * 32;    // first local query row of this threadgroup
  const uint q0 = tq0 + sg * 8;   // first local query row of this simdgroup
  const uint qid = lane / 4;
  const uint fr = (qid & 4) + ((lane / 2) % 4);
  const uint fc = (qid & 2) * 2 + (lane % 2) * 2;
  const uint qrow = q0 + fr;
  const int qpos = int(p.pos0 + qrow);
  const uint qstride = p.nh * HD;
  device const half* qbase = Q + size_t(q0) * qstride + head * HD;

  simdgroup_float8x8 o[DO / 8];
  for (int d = 0; d < DO / 8; ++d) o[d] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  float m = -INFINITY, l = 0.0f;

  const int tg_last = min(int(p.pos0 + tq0 + 31), int(p.pos0 + p.T - 1));
  const int tg_first = p.window ? max(0, int(p.pos0 + tq0) - int(p.window) + 1) : 0;
  const int sg_last = min(int(p.pos0 + q0 + 7), int(p.pos0 + p.T - 1));
  const int sg_first = p.window ? max(0, int(p.pos0 + q0) - int(p.window) + 1) : 0;
  device const half* kh = kc + size_t(kvh) * p.cap * HD;
  device const half* vh = vc + size_t(kvh) * p.cap * HD;
  for (int kb = tg_first & ~(KB - 1); kb <= tg_last; kb += KB) {
    const uint slot0 = uint(kb) % p.cap;  // blocks never wrap: cap is a multiple of 32
    {
      device const uint4* src = (device const uint4*)(kh + size_t(slot0) * HD);
      for (uint e = tid; e < uint(KB * HD / 8); e += 128) {
        const uint r = e / (HD / 8), cidx = e % (HD / 8);
        *(threadgroup uint4*)(Ks + r * KLD + cidx * 8) = src[e];
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (kb <= sg_last && kb + KB - 1 >= sg_first) {
      simdgroup_float8x8 s[NF];
      for (int j = 0; j < NF; ++j) s[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
      for (int d = 0; d < HD / 8; ++d) {
        simdgroup_half8x8 qf;
        simdgroup_load(qf, qbase + d * 8, qstride);
        for (int j = 0; j < NF; ++j) {
          simdgroup_half8x8 kf;
          simdgroup_load(kf, Ks + (j * 8) * KLD + d * 8, KLD, ulong2(0, 0), true);
          simdgroup_multiply_accumulate(s[j], qf, kf, s[j]);
        }
      }
      float sv[2 * NF];
      float rmax = -INFINITY;
      for (int j = 0; j < NF; ++j) {
        for (int c = 0; c < 2; ++c) {
          const int kpos = kb + j * 8 + int(fc) + c;
          const bool ok = kpos <= qpos && (p.window == 0 || kpos > qpos - int(p.window)) && qrow < p.T;
          const float v = ok ? s[j].thread_elements()[c] * p.scale : -INFINITY;
          sv[j * 2 + c] = v;
          rmax = max(rmax, v);
        }
      }
      rmax = max(rmax, simd_shuffle_xor(rmax, 1));
      rmax = max(rmax, simd_shuffle_xor(rmax, 8));
      const float mn = max(m, rmax);
      const float corr = mn == -INFINITY ? 1.0f : exp(m - mn);
      float rsum = 0.0f;
      simdgroup_half8x8 pf[NF];
      for (int j = 0; j < NF; ++j) {
        for (int c = 0; c < 2; ++c) {
          const float e = sv[j * 2 + c] == -INFINITY ? 0.0f : exp(sv[j * 2 + c] - mn);
          rsum += e;
          pf[j].thread_elements()[c] = half(e);
        }
      }
      rsum += simd_shuffle_xor(rsum, 1);
      rsum += simd_shuffle_xor(rsum, 8);
      l = l * corr + rsum;
      m = mn;
      device const half* vp = vh + size_t(slot0) * HD + d0;
      for (int d = 0; d < DO / 8; ++d) {
        o[d].thread_elements()[0] *= corr;
        o[d].thread_elements()[1] *= corr;
        for (int j = 0; j < NF; ++j) {
          simdgroup_half8x8 vf;
          simdgroup_load(vf, vp + size_t(j * 8) * HD + d * 8, HD);
          simdgroup_multiply_accumulate(o[d], pf[j], vf, o[d]);
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (qrow >= p.T) return;
  const float inv = l > 0.0f ? 1.0f / l : 0.0f;
  device half* dst = out + size_t(qrow) * qstride + head * HD + d0;
  for (int d = 0; d < DO / 8; ++d) {
    dst[d * 8 + fc] = half(o[d].thread_elements()[0] * inv);
    dst[d * 8 + fc + 1] = half(o[d].thread_elements()[1] * inv);
  }
}
template [[host_name("attn_prefill_256")]] kernel void attn_prefill<256, 256, 32>(
    device const half*, device const half*, device const half*, device half*, constant FAParams&, uint3, uint,
    uint, uint);
template [[host_name("attn_prefill_512")]] kernel void attn_prefill<512, 256, 16>(
    device const half*, device const half*, device const half*, device half*, constant FAParams&, uint3, uint,
    uint, uint);

// ---------------------------------------------------------------- argmax
inline void argmax_merge(thread float& v, thread uint& i, float ov, uint oi) {
  if (ov > v || (ov == v && oi < i)) {
    v = ov;
    i = oi;
  }
}
inline void simd_argmax(thread float& v, thread uint& i) {
  for (ushort off = 16; off > 0; off /= 2) argmax_merge(v, i, simd_shuffle_down(v, off), simd_shuffle_down(i, off));
}

// Stage 1: each threadgroup reduces a span of `span` logits.
kernel void argmax_partial(device const float* x [[buffer(0)]], device float* pv [[buffer(1)]],
                           device uint* pi [[buffer(2)]], constant uint& n [[buffer(3)]], constant uint& span [[buffer(4)]],
                           uint tg [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]],
                           uint ntg [[threads_per_threadgroup]]) {
  threadgroup float sv[32];
  threadgroup uint si[32];
  float v = -INFINITY;
  uint idx = 0xffffffffu;
  const uint beg = tg * span, end = min(n, beg + span);
  for (uint k = beg + tid; k < end; k += ntg) argmax_merge(v, idx, x[k], k);
  simd_argmax(v, idx);
  if (tid % 32 == 0) {
    sv[tid / 32] = v;
    si[tid / 32] = idx;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid < 32) {
    v = tid < ntg / 32 ? sv[tid] : -INFINITY;
    idx = tid < ntg / 32 ? si[tid] : 0xffffffffu;
    simd_argmax(v, idx);
    if (tid == 0) {
      pv[tg] = v;
      pi[tg] = idx;
    }
  }
}

// Stage 2: one simdgroup reduces the partials and writes the token id.
kernel void argmax_final(device const float* pv [[buffer(0)]], device const uint* pi [[buffer(1)]],
                         device int* token [[buffer(2)]], constant uint& nparts [[buffer(3)]],
                         uint lane [[thread_index_in_simdgroup]]) {
  float v = -INFINITY;
  uint idx = 0xffffffffu;
  for (uint k = lane; k < nparts; k += 32) argmax_merge(v, idx, pv[k], pi[k]);
  simd_argmax(v, idx);
  if (lane == 0) token[0] = int(idx);
}
