#include "model.h"

#include <dispatch/dispatch.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>

#include "json.h"
#include "safetensors.h"

namespace ge {

namespace {

constexpr int kGluHalf = 16;  // gate/up interleave block; must match kGluBlock in kernels.metal
constexpr int kNormThreads = 1024;  // decode: one row (256 threads measured 3.5% slower tg)
constexpr int kRowThreads = 256;    // prefill: one threadgroup per row
constexpr int kArgmaxSpan = 1024;
constexpr int kArgmaxThreads = 256;
constexpr int kGemmBM = 64, kGemmBN = 64;  // must match QGEMM_INST
constexpr int kFaRows = 32;               // queries per attn_prefill threadgroup
constexpr int kFaDims = 256;              // output dims per attn_prefill threadgroup

struct QKParams {
  uint32_t hd, nh, nkv, k_eq_v, cap, rot_half, pos0, qkv_stride;
  float theta, eps;
};
struct AttnParams {
  uint32_t start, end, cap, group;
  float scale;
  uint32_t span, nsplit, window, qstride;
};
constexpr int kAttnMaxSplit = 32;
constexpr int kAttnMinSpan = 64;  // positions per split before splitting further
struct FAParams {
  uint32_t T, pos0, cap, window, nh, group;
  float scale;
};

float bf16_to_f32(uint16_t v) {
  uint32_t u = uint32_t(v) << 16;
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}

uint16_t f32_to_bf16(float f) {  // round to nearest even
  uint32_t u;
  std::memcpy(&u, &f, 4);
  u += 0x7fffu + ((u >> 16) & 1u);
  return uint16_t(u >> 16);
}

void check(bool ok, const std::string& msg) {
  if (!ok) throw std::runtime_error(msg);
}

}  // namespace

BufRef Model::load_vector_f32(const SafeTensorDir& st, const std::string& name, int n) {
  const TensorView& t = st.get(name);
  check(t.numel() == n, name + ": unexpected size");
  BufRef r = ctx_->alloc(size_t(n) * 4);
  float* dst = static_cast<float*>(r.host());
  if (t.dtype == "BF16") {
    for (int i = 0; i < n; ++i) {
      uint16_t v;
      std::memcpy(&v, t.data + 2 * i, 2);
      dst[i] = bf16_to_f32(v);
    }
  } else if (t.dtype == "F32") {
    std::memcpy(dst, t.data, size_t(n) * 4);
  } else {
    throw std::runtime_error(name + ": unsupported dtype " + t.dtype);
  }
  return r;
}

QLinear Model::load_linear(const SafeTensorDir& st, const std::vector<std::string>& names, int glu_block) {
  const int bits = cfg_.quant_bits;
  struct Src {
    const TensorView* w;
    const TensorView* s;
    const TensorView* b;
    int n;
  };
  std::vector<Src> srcs;
  int K = -1, N = 0;
  for (const auto& name : names) {
    const TensorView& w = st.get(name + ".weight");
    const TensorView& s = st.get(name + ".scales");
    const TensorView& b = st.get(name + ".biases");
    check(w.dtype == "U32" && w.shape.size() == 2, name + ": expected packed U32 weights");
    check(s.dtype == "BF16" && b.dtype == "BF16", name + ": expected BF16 scales/biases");
    const int n = int(w.shape[0]);
    const int k = int(w.shape[1] * 32 / bits);
    check(s.shape.size() == 2 && s.shape[0] == n && s.shape[1] == k / 64, name + ": scales shape mismatch");
    check(b.shape == s.shape, name + ": biases shape mismatch");
    check(K < 0 || K == k, name + ": K mismatch in fused linear");
    K = k;
    N += n;
    srcs.push_back({&w, &s, &b, n});
  }
  check(K % 128 == 0, "K must be a multiple of 128");

  QLinear q;
  q.N = N;
  q.K = K;
  q.glu = glu_block > 0;
  const size_t wrow = size_t(K) * bits / 8;
  const size_t grow = size_t(K) / 64;
  q.w = ctx_->alloc(size_t(N) * wrow);
  q.sb = ctx_->alloc(size_t(N) * grow * 4);
  uint8_t* wdst = static_cast<uint8_t*>(q.w.host());
  uint32_t* sbdst = static_cast<uint32_t*>(q.sb.host());
  weight_bytes_ += size_t(N) * (wrow + grow * 4);

  // Destination row for each (source, row).
  auto put_rows = [&](const Src& s, int r0, int count, int d0) {
    std::memcpy(wdst + size_t(d0) * wrow, s.w->data + size_t(r0) * wrow, size_t(count) * wrow);
    const uint8_t* sc = s.s->data + size_t(r0) * grow * 2;
    const uint8_t* bi = s.b->data + size_t(r0) * grow * 2;
    uint32_t* out = sbdst + size_t(d0) * grow;
    for (size_t g = 0; g < size_t(count) * grow; ++g) {
      uint16_t a, b;
      std::memcpy(&a, sc + 2 * g, 2);
      std::memcpy(&b, bi + 2 * g, 2);
      out[g] = uint32_t(a) | (uint32_t(b) << 16);
    }
  };

  constexpr int kRowChunk = 512;
  if (glu_block > 0) {
    check(srcs.size() == 2 && srcs[0].n == srcs[1].n && srcs[0].n % glu_block == 0, "bad GLU pair");
    const int blocks = srcs[0].n / glu_block;
    dispatch_apply(size_t(blocks), dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t blk) {
      put_rows(srcs[0], int(blk) * glu_block, glu_block, int(blk) * 2 * glu_block);
      put_rows(srcs[1], int(blk) * glu_block, glu_block, int(blk) * 2 * glu_block + glu_block);
    });
  } else {
    int d0 = 0;
    for (const Src& s : srcs) {
      const int chunks = (s.n + kRowChunk - 1) / kRowChunk;
      const Src* sp = &s;
      const int base = d0;
      dispatch_apply(size_t(chunks), dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t ci) {
        const int r0 = int(ci) * kRowChunk;
        const int cnt = std::min(kRowChunk, sp->n - r0);
        put_rows(*sp, r0, cnt, base + r0);
      });
      d0 += s.n;
    }
  }
  return q;
}

// bf16 [N][K] weights quantized to the engine layout (MLX-style affine, group 64: w = q * scale + bias).
QLinear Model::quantize_linear(const SafeTensorDir& st, const std::vector<std::string>& names, int glu_block) {
  const int bits = cfg_.quant_bits;
  const uint32_t qmax = (1u << bits) - 1u;
  std::vector<const TensorView*> srcs;
  int K = -1, N = 0;
  for (const auto& name : names) {
    const TensorView& t = st.get(name + ".weight");
    check(t.dtype == "BF16" && t.shape.size() == 2, name + ": expected 2-D BF16 weights");
    check(K < 0 || K == int(t.shape[1]), name + ": K mismatch in fused linear");
    K = int(t.shape[1]);
    N += int(t.shape[0]);
    srcs.push_back(&t);
  }
  check(K % 128 == 0, "K must be a multiple of 128");
  check(glu_block == 0 || (srcs.size() == 2 && srcs[0]->shape[0] == srcs[1]->shape[0] &&
                           srcs[0]->shape[0] % glu_block == 0),
        "bad GLU pair");

  QLinear q;
  q.N = N;
  q.K = K;
  q.glu = glu_block > 0;
  const size_t wrow = size_t(K) * bits / 8, grow = size_t(K) / 64;
  q.w = ctx_->alloc(size_t(N) * wrow);
  q.sb = ctx_->alloc(size_t(N) * grow * 4);
  uint8_t* wdst = static_cast<uint8_t*>(q.w.host());
  uint32_t* sbdst = static_cast<uint32_t*>(q.sb.host());
  weight_bytes_ += size_t(N) * (wrow + grow * 4);

  int base = 0;
  for (size_t si = 0; si < srcs.size(); ++si) {
    const TensorView* t = srcs[si];
    const int n = int(t->shape[0]), b0 = base;
    dispatch_apply(size_t(n), dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t r) {
      const int dst = glu_block ? int(r) / glu_block * 2 * glu_block + int(si) * glu_block + int(r) % glu_block
                                : b0 + int(r);
      const uint8_t* src = t->data + r * size_t(K) * 2;
      uint8_t* wd = wdst + size_t(dst) * wrow;
      std::memset(wd, 0, wrow);
      for (size_t g = 0; g < grow; ++g) {
        float v[64], mn = INFINITY, mx = -INFINITY;
        for (int j = 0; j < 64; ++j) {
          uint16_t h;
          std::memcpy(&h, src + (g * 64 + j) * 2, 2);
          v[j] = bf16_to_f32(h);
          mn = std::min(mn, v[j]);
          mx = std::max(mx, v[j]);
        }
        const uint16_t s16 = f32_to_bf16(mx > mn ? (mx - mn) / float(qmax) : 1.0f), b16 = f32_to_bf16(mn);
        const float s = bf16_to_f32(s16), b = bf16_to_f32(b16);
        sbdst[size_t(dst) * grow + g] = uint32_t(s16) | (uint32_t(b16) << 16);
        for (int j = 0; j < 64; ++j) {
          const uint32_t qv = uint32_t(std::clamp(std::lround((v[j] - b) / s), 0L, long(qmax)));
          const size_t e = g * 64 + j;  // element index; bits are packed little-endian within u32 words
          wd[e * bits / 8] |= uint8_t(qv << ((e * bits) % 8));
        }
      }
    });
    base += n;
  }
  return q;
}

void Model::load_drafter(const std::string& dir) {
  const Gemma4Config& c = cfg_;
  const Json root = parse_json_file(dir + "/config.json");
  const std::string mt = root.get_str("model_type", "");
  check(mt == "gemma4_unified_assistant" || mt == "gemma4_assistant", "drafter: unsupported model_type '" + mt + "'");
  check(!root.get_bool("use_ordered_embeddings", false), "drafter: ordered (masked) embeddings are not supported");
  check(root.get_bool("tie_word_embeddings", true), "drafter: untied LM head is not supported");
  check(root.get_int("backbone_hidden_size", 0) == c.hidden, "drafter: backbone hidden size mismatch");
  const Json& t = root.at("text_config");
  draft_hidden_ = int(t.at("hidden_size").i64());
  check(t.get_int("num_attention_heads", 0) == c.n_heads && t.get_int("head_dim", 0) == c.head_dim &&
            t.get_int("global_head_dim", 0) == c.global_head_dim && t.get_int("vocab_size", 0) == c.vocab,
        "drafter: attention/vocab shape differs from the target");
  const Json& types = t.at("layer_types");

  int last_sliding = -1, last_global = -1;
  for (int i = 0; i < c.layers; ++i) (c.is_global[i] ? last_global : last_sliding) = i;
  check(last_sliding >= 0 && last_global >= 0, "drafter: target lacks a sliding or a full-attention layer");

  SafeTensorDir st(dir);
  draft_pre_ = quantize_linear(st, {"pre_projection"}, 0);
  draft_post_ = quantize_linear(st, {"post_projection"}, 0);
  draft_head_ = quantize_linear(st, {"model.embed_tokens"}, 0);
  check(draft_pre_.N == draft_hidden_ && draft_pre_.K == 2 * c.hidden, "drafter: pre_projection shape");
  check(draft_post_.N == c.hidden && draft_post_.K == draft_hidden_, "drafter: post_projection shape");
  check(draft_head_.N == c.vocab && draft_head_.K == draft_hidden_, "drafter: embedding shape");
  draft_norm_ = load_vector_f32(st, "model.norm.weight", draft_hidden_);

  draft_layers_.resize(types.array.size());
  for (size_t i = 0; i < draft_layers_.size(); ++i) {
    DraftLayerW& D = draft_layers_[i];
    const std::string lp = "model.layers." + std::to_string(i) + ".";
    D.global = types.at(i).str() == "full_attention";
    D.hd = D.global ? c.global_head_dim : c.head_dim;
    D.src = D.global ? last_global : last_sliding;
    D.q = quantize_linear(st, {lp + "self_attn.q_proj"}, 0);
    D.o = quantize_linear(st, {lp + "self_attn.o_proj"}, 0);
    D.gu = quantize_linear(st, {lp + "mlp.gate_proj", lp + "mlp.up_proj"}, kGluHalf);
    D.down = quantize_linear(st, {lp + "mlp.down_proj"}, 0);
    check(D.q.N == c.n_heads * D.hd && D.o.K == c.n_heads * D.hd, "drafter: attention shape at layer " + lp);
    D.in_ln = load_vector_f32(st, lp + "input_layernorm.weight", draft_hidden_);
    D.post_attn_ln = load_vector_f32(st, lp + "post_attention_layernorm.weight", draft_hidden_);
    D.pre_ff_ln = load_vector_f32(st, lp + "pre_feedforward_layernorm.weight", draft_hidden_);
    D.post_ff_ln = load_vector_f32(st, lp + "post_feedforward_layernorm.weight", draft_hidden_);
    D.q_norm = load_vector_f32(st, lp + "self_attn.q_norm.weight", D.hd);
    if (const TensorView* ls = st.find(lp + "layer_scalar")) {
      uint16_t v;
      check(ls->dtype == "BF16" && ls->numel() == 1, "layer_scalar: expected one BF16 value");
      std::memcpy(&v, ls->data, 2);
      D.layer_scalar = bf16_to_f32(v);
    }
    // K = 1024 rows fit one pass of 32 lanes; N = 1024 outputs need few rows per threadgroup.
    pick_gemv(D.q, 4, 8, 1);
    pick_gemv(D.o, 2, 8, 4);
    pick_gemv(D.gu, 8, 4, 1);
    pick_gemv(D.down, 2, 8, 4);
  }
  pick_gemv(draft_pre_, 2, 8, 4);
  pick_gemv(draft_post_, 2, 8, 1);
  pick_gemv(draft_head_, 4, 8, 1);

  dx_ = ctx_->alloc(size_t(draft_hidden_) * 4);
  dh_ = ctx_->alloc(size_t(draft_hidden_) * 4);
}

void Model::load(MetalCtx& ctx, const std::string& dir, int max_ctx) {
  ctx_ = &ctx;
  cfg_ = Gemma4Config::load(dir);
  max_ctx_ = max_ctx;
  const Gemma4Config& c = cfg_;
  SafeTensorDir st(dir);
  const std::string& p = c.weight_prefix;

  embed_ = load_linear(st, {p + "embed_tokens"}, 0);
  check(embed_.N == c.vocab && embed_.K == c.hidden, "embedding shape mismatch");
  final_norm_ = load_vector_f32(st, p + "norm.weight", c.hidden);

  layers_.resize(c.layers);
  for (int i = 0; i < c.layers; ++i) {
    LayerW& L = layers_[i];
    const std::string lp = p + "layers." + std::to_string(i) + ".";
    L.global = c.is_global[i];
    L.hd = L.global ? c.global_head_dim : c.head_dim;
    L.nkv = L.global ? c.n_kv_global : c.n_kv;
    L.has_v = !(L.global && c.k_eq_v);
    std::vector<std::string> qkv = {lp + "self_attn.q_proj", lp + "self_attn.k_proj"};
    if (L.has_v) qkv.push_back(lp + "self_attn.v_proj");
    L.qkv = load_linear(st, qkv, 0);
    check(L.qkv.N == (c.n_heads + L.nkv * (L.has_v ? 2 : 1)) * L.hd, "qkv shape mismatch at layer " + std::to_string(i));
    L.o = load_linear(st, {lp + "self_attn.o_proj"}, 0);
    L.gu = load_linear(st, {lp + "mlp.gate_proj", lp + "mlp.up_proj"}, kGluHalf);
    L.down = load_linear(st, {lp + "mlp.down_proj"}, 0);
    L.in_ln = load_vector_f32(st, lp + "input_layernorm.weight", c.hidden);
    L.post_attn_ln = load_vector_f32(st, lp + "post_attention_layernorm.weight", c.hidden);
    L.pre_ff_ln = load_vector_f32(st, lp + "pre_feedforward_layernorm.weight", c.hidden);
    L.post_ff_ln = load_vector_f32(st, lp + "post_feedforward_layernorm.weight", c.hidden);
    L.q_norm = load_vector_f32(st, lp + "self_attn.q_norm.weight", L.hd);
    L.k_norm = load_vector_f32(st, lp + "self_attn.k_norm.weight", L.hd);
    if (const TensorView* ls = st.find(lp + "layer_scalar")) {
      uint16_t v;
      check(ls->dtype == "BF16" && ls->numel() == 1, "layer_scalar: expected one BF16 value");
      std::memcpy(&v, ls->data, 2);
      L.layer_scalar = bf16_to_f32(v);
    }
    // Sliding layers keep window + kChunk rows so a prefill chunk never overwrites keys that its
    // own earliest queries still attend to. Rows are multiples of 32 (attn_prefill key blocks).
    const int r32 = 32;
    L.cap = L.global ? (max_ctx + r32 - 1) / r32 * r32 : (c.sliding_window + kChunk + r32 - 1) / r32 * r32;
    const size_t kv_bytes = size_t(L.nkv) * L.cap * L.hd * 2;
    L.kc = ctx.alloc(kv_bytes);
    L.vc = ctx.alloc(kv_bytes);
  }

  const int max_hd = std::max(c.head_dim, c.global_head_dim);
  size_t qkv_n = 0, attn_n = 0;
  for (const LayerW& L : layers_) {
    qkv_n = std::max<size_t>(qkv_n, L.qkv.N);
    attn_n = std::max<size_t>(attn_n, size_t(c.n_heads) * L.hd);
  }
  auto zalloc = [&](size_t bytes) {
    BufRef r = ctx.alloc(bytes);
    std::memset(r.host(), 0, bytes);  // prefill pad rows must stay finite
    return r;
  };
  x_ = zalloc(size_t(c.hidden) * 4);
  h_ = zalloc(size_t(c.hidden) * 4);
  qkv_ = zalloc(qkv_n * 4);
  q_ = zalloc(size_t(c.n_heads) * max_hd * 2);
  attn_ = zalloc(attn_n * 4);
  o_ = zalloc(size_t(c.hidden) * 4);
  act_ = zalloc(size_t(c.inter) * 4);
  d_ = zalloc(size_t(c.hidden) * 4);
  logits_ = zalloc(size_t(c.vocab) * 4);
  const int nparts = (c.vocab + kArgmaxSpan - 1) / kArgmaxSpan;
  arg_v_ = zalloc(size_t(nparts) * 4);
  arg_i_ = zalloc(size_t(nparts) * 4);
  tokens_ = zalloc(size_t(max_ctx + 8) * 4);
  attn_part_ = zalloc(size_t(kMaxVerify) * c.n_heads * kAttnMaxSplit * (max_hd + 2) * 4);

  const size_t R = kChunk;  // rows; a multiple of the GEMM M tile
  px_ = zalloc(R * c.hidden * 4);
  ph_ = zalloc(R * c.hidden * 2);
  pqkv_ = zalloc(R * qkv_n * 4);
  pq_ = zalloc(R * attn_n * 2);
  pattn_ = zalloc(R * attn_n * 2);
  po_ = zalloc(R * c.hidden * 4);
  pact_ = zalloc(R * c.inter * 2);
  pd_ = zalloc(R * c.hidden * 4);
  vlogits_ = zalloc(size_t(kMaxVerify) * c.vocab * 4);
  vtok_ = zalloc(size_t(kMaxVerify) * 4);
  vhid_ = zalloc(size_t(kMaxVerify) * c.hidden * 4);
  dcat_ = zalloc(size_t(2) * c.hidden * 4);
  const size_t max_k = std::max<size_t>(c.inter, attn_n);
  xp_ = zalloc(2 * max_k * 4);
  xs_ = zalloc(2 * max_k * 4);

  const bool q4 = c.quant_bits == 4;
  p_embed_ = ctx.pipeline(q4 ? "embed_q4" : "embed_q8");
  // GEMV tiling per matrix role, from bandwidth sweeps over rows/simdgroups/K-splits on M4 Pro.
  for (LayerW& L : layers_) {
    if (q4) {
      L.global ? pick_gemv(L.qkv, 8, 8, 2) : pick_gemv(L.qkv, 4, 4, 2);
      L.global ? pick_gemv(L.o, 8, 8, 2) : pick_gemv(L.o, 8, 4, 1);
      pick_gemv(L.gu, 8, 8, 2);
      pick_gemv(L.down, 4, 8, 1);
    } else {
      pick_gemv(L.qkv, 2, 8, 4);
      L.global ? pick_gemv(L.o, 2, 8, 4) : pick_gemv(L.o, 2, 8, 2);
      pick_gemv(L.gu, 4, 16, 2);
      pick_gemv(L.down, 2, 8, 4);
    }
  }
  q4 ? pick_gemv(embed_, 8, 8, 2) : pick_gemv(embed_, 2, 8, 4);
  const std::string qb = q4 ? "q4" : "q8";
  p_gemm_ = ctx.pipeline("qgemm_" + qb + "_64x64_w22_k32");
  p_gemm_glu_ = ctx.pipeline("qgemm_" + qb + "_64x64_w22_k32_glu");
  p_rmsnorm32_ = ctx.pipeline("rmsnorm_f32");
  p_rmsnorm16_ = ctx.pipeline("rmsnorm_f16");
  p_resnorm32_ = ctx.pipeline("residual_norm_f32");
  p_resnorm16_ = ctx.pipeline("residual_norm_f16");
  p_qk_ = ctx.pipeline("qk_norm_rope");
  p_attn256_ = ctx.pipeline("attn_decode_256");
  p_attn512_ = ctx.pipeline("attn_decode_512");
  p_attn256h_ = ctx.pipeline("attn_decode_256_h");
  p_attn512h_ = ctx.pipeline("attn_decode_512_h");
  p_attn_combine_ = ctx.pipeline("attn_combine");
  p_attn_combine_h_ = ctx.pipeline("attn_combine_h");
  p_fa256_ = ctx.pipeline("attn_prefill_256");
  p_fa512_ = ctx.pipeline("attn_prefill_512");
  p_argmax1_ = ctx.pipeline("argmax_partial");
  p_argmax2_ = ctx.pipeline("argmax_final");
  p_copy_ = ctx.pipeline("copy_f32");
  for (const LayerW& L : layers_)
    for (const QLinear* m : {&L.qkv, &L.o, &L.gu, &L.down})
      check(m->N % kGemmBN == 0 && m->K % 32 == 0, "GEMM shape not tileable");

  // Few-row GEMMs: gemv_m stays bandwidth-bound at 2 rows; from 3 rows the MMA kernel, whose cost is flat up
  // to 8 rows, wins.
  p_gemvm_prep_ = ctx.pipeline("gemvm_prep_" + qb);
  auto small = [&](const std::string& name, int rows_per_tg, int threads, bool mma) {
    return SmallM{ctx.pipeline(name), rows_per_tg, threads, mma};
  };
  for (int m = 1; m <= kMaxVerify; ++m) {
    if (m <= 2) {
      small_[m] = small("gemvm2_" + qb + "_r4_s8_k2", 16, 256, false);
      small_glu_[m] = small("gemvm2_" + qb + "_r4_s8_k1_glu", 32, 256, false);
    } else {
      small_[m] = small("gemvmma_" + qb + "_t4_s8", 32, 256, true);
      small_glu_[m] = small("gemvmma_" + qb + "_t4_s8_glu", 32, 256, true);
    }
  }
}

void Model::pick_gemv(QLinear& m, int nr, int nsg, int sk) {
  const std::string name = "gemv_q" + std::to_string(cfg_.quant_bits) + "_r" + std::to_string(nr) + "_s" +
                           std::to_string(nsg) + "_k" + std::to_string(sk) + (m.glu ? "_glu" : "");
  m.gemv = ctx_->pipeline(name);
  m.gemv_rows = nr * nsg / sk;
  m.gemv_threads = 32 * nsg;
  check(m.N % m.gemv_rows == 0, name + ": N=" + std::to_string(m.N) + " not tileable");
  check(!m.glu || m.gemv_rows % (2 * kGluHalf) == 0, name + ": GLU rows must cover whole gate/up blocks");
}

// ------------------------------------------------------------------------------------------ helpers

void Model::gemv(id<MTLComputeCommandEncoder> enc, const QLinear& m, const BufRef& x, const BufRef& y) {
  [enc setComputePipelineState:m.gemv];
  bind(enc, m.w, 0);
  bind(enc, m.sb, 1);
  bind(enc, x, 2);
  bind(enc, y, 3);
  const uint32_t K = uint32_t(m.K);
  [enc setBytes:&K length:4 atIndex:4];
  [enc dispatchThreadgroups:MTLSizeMake(m.N / m.gemv_rows, 1, 1)
      threadsPerThreadgroup:MTLSizeMake(m.gemv_threads, 1, 1)];
}

void Model::gemm(id<MTLComputeCommandEncoder> enc, const QLinear& m, const BufRef& x, const BufRef& y, int rows) {
  const uint32_t N = uint32_t(m.N), K = uint32_t(m.K);
  if (rows <= kMaxVerify) {  // weights are read once for all rows
    const SmallM& s = m.glu ? small_glu_[rows] : small_[rows];
    const uint32_t R = uint32_t(rows);
    if (!s.mma) {  // gemv_m takes pre-scaled fp32 rows (2 rows; a missing second row is ignored)
      const uint32_t chunks = K / (128 / cfg_.quant_bits);
      [enc setComputePipelineState:p_gemvm_prep_];
      bind(enc, x, 0);
      bind(enc, xp_, 1);
      bind(enc, xs_, 2);
      [enc setBytes:&K length:4 atIndex:3];
      [enc dispatchThreads:MTLSizeMake(chunks, 2, 1) threadsPerThreadgroup:MTLSizeMake(std::min(chunks, 256u), 1, 1)];
    }
    [enc setComputePipelineState:s.ps];
    bind(enc, m.w, 0);
    bind(enc, m.sb, 1);
    bind(enc, s.mma ? x : xp_, 2);
    bind(enc, y, 3);
    [enc setBytes:&K length:4 atIndex:4];
    [enc setBytes:&N length:4 atIndex:5];
    if (s.mma) [enc setBytes:&R length:4 atIndex:6];
    else bind(enc, xs_, 6);
    [enc dispatchThreadgroups:MTLSizeMake(m.N / s.rows_per_tg, 1, 1) threadsPerThreadgroup:MTLSizeMake(s.threads, 1, 1)];
    return;
  }
  [enc setComputePipelineState:m.glu ? p_gemm_glu_ : p_gemm_];
  bind(enc, x, 0);
  bind(enc, m.w, 1);
  bind(enc, m.sb, 2);
  bind(enc, y, 3);
  [enc setBytes:&N length:4 atIndex:4];
  [enc setBytes:&K length:4 atIndex:5];
  const int mt = (rows + kGemmBM - 1) / kGemmBM;
  [enc dispatchThreadgroups:MTLSizeMake(m.N / kGemmBN, mt, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

void Model::rmsnorm(id<MTLComputeCommandEncoder> enc, const BufRef& x, const BufRef& w, const BufRef& out, int rows,
                    bool half_out, int n) {
  const uint32_t nn = uint32_t(n ? n : cfg_.hidden);
  [enc setComputePipelineState:half_out ? p_rmsnorm16_ : p_rmsnorm32_];
  bind(enc, x, 0);
  bind(enc, w, 1);
  bind(enc, out, 2);
  [enc setBytes:&nn length:4 atIndex:3];
  [enc setBytes:&cfg_.eps length:4 atIndex:4];
  [enc dispatchThreadgroups:MTLSizeMake(rows, 1, 1)
      threadsPerThreadgroup:MTLSizeMake(rows == 1 ? kNormThreads : kRowThreads, 1, 1)];
}

void Model::residual_norm(id<MTLComputeCommandEncoder> enc, const BufRef& x, const BufRef& d, const BufRef& w_post,
                          const BufRef& w_next, const BufRef& h, float scalar, int rows, bool half_out, int n) {
  const uint32_t nn = uint32_t(n ? n : cfg_.hidden);
  [enc setComputePipelineState:half_out ? p_resnorm16_ : p_resnorm32_];
  bind(enc, x, 0);
  bind(enc, d, 1);
  bind(enc, w_post, 2);
  bind(enc, w_next, 3);
  bind(enc, h, 4);
  [enc setBytes:&nn length:4 atIndex:5];
  [enc setBytes:&cfg_.eps length:4 atIndex:6];
  [enc setBytes:&scalar length:4 atIndex:7];
  [enc dispatchThreadgroups:MTLSizeMake(rows, 1, 1)
      threadsPerThreadgroup:MTLSizeMake(rows == 1 ? kNormThreads : kRowThreads, 1, 1)];
}

void Model::embed(id<MTLComputeCommandEncoder> enc, int pos0, int rows, const BufRef& out) {
  const uint32_t hidden = uint32_t(cfg_.hidden);
  const float scale = std::sqrt(float(cfg_.hidden));
  [enc setComputePipelineState:p_embed_];
  bind(enc, embed_.w, 0);
  bind(enc, embed_.sb, 1);
  bind(enc, at(tokens_, size_t(pos0) * 4), 2);
  bind(enc, out, 3);
  [enc setBytes:&hidden length:4 atIndex:4];
  [enc setBytes:&scale length:4 atIndex:5];
  const uint32_t words = hidden * cfg_.quant_bits / 32;
  [enc dispatchThreadgroups:MTLSizeMake((words + 255) / 256, rows, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void Model::qk_norm_rope(id<MTLComputeCommandEncoder> enc, const LayerW& L, const BufRef& qkv, const BufRef& q,
                         int pos0, int rows) {
  const Gemma4Config& c = cfg_;
  QKParams qp{uint32_t(L.hd),
              uint32_t(c.n_heads),
              uint32_t(L.nkv),
              L.has_v ? 0u : 1u,
              uint32_t(L.cap),
              uint32_t(L.global ? c.rot_half_global : c.rot_half_local),
              uint32_t(pos0),
              uint32_t(L.qkv.N),
              L.global ? c.rope_theta_global : c.rope_theta_local,
              c.eps};
  [enc setComputePipelineState:p_qk_];
  bind(enc, qkv, 0);
  bind(enc, q, 1);
  bind(enc, L.kc, 2);
  bind(enc, L.vc, 3);
  bind(enc, L.q_norm, 4);
  bind(enc, L.k_norm, 5);
  [enc setBytes:&qp length:sizeof(qp) atIndex:6];
  const int heads = c.n_heads + L.nkv * (L.has_v ? 2 : 1);
  [enc dispatchThreadgroups:MTLSizeMake(heads, rows, 1) threadsPerThreadgroup:MTLSizeMake(L.hd, 1, 1)];
}

// Attention of `rows` consecutive queries at positions pos.. (row-major in q) over the KV cache of layer
// `kv`, split along the key range so that even one query keeps the GPU busy. Output rows go to `out`
// (fp32, or half when `half_out`), heads * hd elements apart.
void Model::decode_attention(id<MTLComputeCommandEncoder> enc, const LayerW& kv, const BufRef& q, int pos, int rows,
                             const BufRef& out, bool half_out) {
  const Gemma4Config& c = cfg_;
  const uint32_t start = kv.global ? 0u : uint32_t(std::max(0, pos - c.sliding_window + 1));
  const uint32_t len = uint32_t(pos + rows - 1) - start + 1;
  const uint32_t nsplit = std::clamp<uint32_t>((len + kAttnMinSpan - 1) / kAttnMinSpan, 1, uint32_t(kAttnMaxSplit));
  const uint32_t span = (len + nsplit - 1) / nsplit;
  const uint32_t hd = uint32_t(kv.hd), qstride = uint32_t(c.n_heads) * hd;
  AttnParams ap{start,  uint32_t(pos), uint32_t(kv.cap), uint32_t(c.n_heads / kv.nkv),
                1.0f,   span,          nsplit,           kv.global ? 0u : uint32_t(c.sliding_window),
                qstride};
  [enc setComputePipelineState:hd == 512 ? (half_out ? p_attn512h_ : p_attn512_) : (half_out ? p_attn256h_ : p_attn256_)];
  bind(enc, q, 0);
  bind(enc, kv.kc, 1);
  bind(enc, kv.vc, 2);
  bind(enc, out, 3);
  [enc setBytes:&ap length:sizeof(ap) atIndex:4];
  bind(enc, attn_part_, 5);
  [enc dispatchThreadgroups:MTLSizeMake(c.n_heads, nsplit, rows) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
  if (nsplit > 1) {
    [enc setComputePipelineState:half_out ? p_attn_combine_h_ : p_attn_combine_];
    bind(enc, attn_part_, 0);
    bind(enc, out, 1);
    [enc setBytes:&hd length:4 atIndex:2];
    [enc setBytes:&nsplit length:4 atIndex:3];
    [enc setBytes:&qstride length:4 atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(c.n_heads, rows, 1) threadsPerThreadgroup:MTLSizeMake(hd, 1, 1)];
  }
}

// Greedy token of a vocab-sized logit row, written as int32 to `out`.
void Model::argmax(id<MTLComputeCommandEncoder> enc, const BufRef& logits, const BufRef& out) {
  const uint32_t n = uint32_t(cfg_.vocab), span = kArgmaxSpan;
  const uint32_t nparts = (n + span - 1) / span;
  [enc setComputePipelineState:p_argmax1_];
  bind(enc, logits, 0);
  bind(enc, arg_v_, 1);
  bind(enc, arg_i_, 2);
  [enc setBytes:&n length:4 atIndex:3];
  [enc setBytes:&span length:4 atIndex:4];
  [enc dispatchThreadgroups:MTLSizeMake(nparts, 1, 1) threadsPerThreadgroup:MTLSizeMake(kArgmaxThreads, 1, 1)];
  [enc setComputePipelineState:p_argmax2_];
  bind(enc, arg_v_, 0);
  bind(enc, arg_i_, 1);
  bind(enc, out, 2);
  [enc setBytes:&nparts length:4 atIndex:3];
  [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
}

void Model::lm_head(id<MTLComputeCommandEncoder> enc, const QLinear& head, const BufRef& h_row, int out_pos) {
  gemv(enc, head, h_row, logits_);
  argmax(enc, logits_, at(tokens_, size_t(out_pos) * 4));
}

void Model::copy_f32(id<MTLComputeCommandEncoder> enc, const BufRef& src, const BufRef& dst, int n) {
  const uint32_t nn = uint32_t(n);
  [enc setComputePipelineState:p_copy_];
  bind(enc, src, 0);
  bind(enc, dst, 1);
  [enc setBytes:&nn length:4 atIndex:2];
  [enc dispatchThreadgroups:MTLSizeMake((nn + 255) / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

// ------------------------------------------------------------------------------------------ decode

void Model::encode_step(id<MTLComputeCommandEncoder> enc, int pos) {
  const Gemma4Config& c = cfg_;
  embed(enc, pos, 1, x_);
  rmsnorm(enc, x_, layers_[0].in_ln, h_, 1, false);

  for (int li = 0; li < c.layers; ++li) {
    const LayerW& L = layers_[li];
    gemv(enc, L.qkv, h_, qkv_);
    qk_norm_rope(enc, L, qkv_, q_, pos, 1);
    decode_attention(enc, L, q_, pos, 1, attn_, false);
    gemv(enc, L.o, attn_, o_);
    residual_norm(enc, x_, o_, L.post_attn_ln, L.pre_ff_ln, h_, 1.0f, 1, false);
    gemv(enc, L.gu, h_, act_);
    gemv(enc, L.down, act_, d_);
    residual_norm(enc, x_, d_, L.post_ff_ln, li + 1 < c.layers ? layers_[li + 1].in_ln : final_norm_, h_,
                  L.layer_scalar, 1, false);
  }
  lm_head(enc, embed_, h_, pos + 1);
}

// ------------------------------------------------------------------------------------------ prefill

// Embedding + all layers over tokens()[pos0, pos0 + T). Leaves the residual stream in px_ and the
// final-normed rows (half) in ph_.
void Model::encode_layers(id<MTLComputeCommandEncoder> enc, int pos0, int T) {
  const Gemma4Config& c = cfg_;
  embed(enc, pos0, T, px_);
  rmsnorm(enc, px_, layers_[0].in_ln, ph_, T, true);
  for (int li = 0; li < c.layers; ++li) {
    const LayerW& L = layers_[li];
    gemm(enc, L.qkv, ph_, pqkv_, T);
    qk_norm_rope(enc, L, pqkv_, pq_, pos0, T);
    if (T <= kMaxVerify) {  // few rows: split-K over the key range keeps the GPU busy
      decode_attention(enc, L, pq_, pos0, T, pattn_, true);
    } else {
      FAParams fp{uint32_t(T),
                  uint32_t(pos0),
                  uint32_t(L.cap),
                  L.global ? 0u : uint32_t(c.sliding_window),
                  uint32_t(c.n_heads),
                  uint32_t(c.n_heads / L.nkv),
                  1.0f};
      [enc setComputePipelineState:L.hd == 512 ? p_fa512_ : p_fa256_];
      bind(enc, pq_, 0);
      bind(enc, L.kc, 1);
      bind(enc, L.vc, 2);
      bind(enc, pattn_, 3);
      [enc setBytes:&fp length:sizeof(fp) atIndex:4];
      [enc dispatchThreadgroups:MTLSizeMake((T + kFaRows - 1) / kFaRows, c.n_heads, L.hd / kFaDims)
          threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }
    gemm(enc, L.o, pattn_, po_, T);
    residual_norm(enc, px_, po_, L.post_attn_ln, L.pre_ff_ln, ph_, 1.0f, T, true);
    gemm(enc, L.gu, ph_, pact_, T);
    gemm(enc, L.down, pact_, pd_, T);
    residual_norm(enc, px_, pd_, L.post_ff_ln, li + 1 < c.layers ? layers_[li + 1].in_ln : final_norm_, ph_,
                  L.layer_scalar, T, true);
  }
}

void Model::encode_prefill(id<MTLComputeCommandEncoder> enc, int pos0, int T, bool emit) {
  const Gemma4Config& c = cfg_;
  check(T > 0 && T <= kChunk, "prefill chunk out of range");
  check(pos0 + T < max_ctx_, "context overflow");
  encode_layers(enc, pos0, T);
  if (emit) {  // the LM head runs the fp32 decode GEMV on the last row
    rmsnorm(enc, at(px_, size_t(T - 1) * c.hidden * 4), final_norm_, h_, 1, false);
    lm_head(enc, embed_, h_, pos0 + T);
    if (has_drafter()) copy_f32(enc, h_, at(dcat_, size_t(c.hidden) * 4), c.hidden);
  }
}

// ------------------------------------------------------------------------------------------ speculative

void Model::encode_verify(id<MTLComputeCommandEncoder> enc, int pos0, int T) {
  const Gemma4Config& c = cfg_;
  check(T > 0 && T <= kMaxVerify, "verify rows out of range");
  check(pos0 + T < max_ctx_, "context overflow");
  encode_layers(enc, pos0, T);
  rmsnorm(enc, px_, final_norm_, vhid_, T, false);
  gemm(enc, embed_, ph_, vlogits_, T);
  for (int r = 0; r < T; ++r) argmax(enc, at(vlogits_, size_t(r) * c.vocab * 4), at(vtok_, size_t(r) * 4));
}

void Model::select_draft_hidden(id<MTLComputeCommandEncoder> enc, int row) {
  const int h = cfg_.hidden;
  copy_f32(enc, at(vhid_, size_t(row) * h * 4), at(dcat_, size_t(h) * 4), h);
}

// Gemma 4 MTP drafting (mlx-vlm gemma4_assistant): every step feeds [embed(token) * sqrt(d) | hidden]
// through pre_projection and 4 query-only layers that attend to the target's KV at the last committed
// position pos - 1 (held fixed across steps); post_projection of the result is the next step's hidden.
void Model::encode_draft(id<MTLComputeCommandEncoder> enc, int pos, int k) {
  const Gemma4Config& c = cfg_;
  check(has_drafter(), "no drafter loaded");
  check(pos >= 1 && pos + k < max_ctx_, "draft position out of range");
  const int qpos = pos - 1;
  const BufRef hid = at(dcat_, size_t(c.hidden) * 4);
  const int nl = int(draft_layers_.size());
  for (int i = 0; i < k; ++i) {
    embed(enc, pos + i, 1, dcat_);
    gemv(enc, draft_pre_, dcat_, dx_);
    rmsnorm(enc, dx_, draft_layers_[0].in_ln, dh_, 1, false, draft_hidden_);
    for (int li = 0; li < nl; ++li) {
      const DraftLayerW& D = draft_layers_[li];
      const LayerW& S = layers_[D.src];
      gemv(enc, D.q, dh_, qkv_);
      QKParams qp{uint32_t(D.hd),
                  uint32_t(c.n_heads),
                  0u,
                  0u,
                  uint32_t(S.cap),
                  uint32_t(D.global ? c.rot_half_global : c.rot_half_local),
                  uint32_t(qpos),
                  uint32_t(D.q.N),
                  D.global ? c.rope_theta_global : c.rope_theta_local,
                  c.eps};
      [enc setComputePipelineState:p_qk_];  // query heads only: the grid stops before any K/V head
      bind(enc, qkv_, 0);
      bind(enc, q_, 1);
      bind(enc, S.kc, 2);
      bind(enc, S.vc, 3);
      bind(enc, D.q_norm, 4);
      bind(enc, D.q_norm, 5);
      [enc setBytes:&qp length:sizeof(qp) atIndex:6];
      [enc dispatchThreadgroups:MTLSizeMake(c.n_heads, 1, 1) threadsPerThreadgroup:MTLSizeMake(D.hd, 1, 1)];
      decode_attention(enc, S, q_, qpos, 1, attn_, false);
      gemv(enc, D.o, attn_, o_);
      residual_norm(enc, dx_, o_, D.post_attn_ln, D.pre_ff_ln, dh_, 1.0f, 1, false, draft_hidden_);
      gemv(enc, D.gu, dh_, act_);
      gemv(enc, D.down, act_, d_);
      residual_norm(enc, dx_, d_, D.post_ff_ln, li + 1 < nl ? draft_layers_[li + 1].in_ln : draft_norm_, dh_,
                    D.layer_scalar, 1, false, draft_hidden_);
    }
    lm_head(enc, draft_head_, dh_, pos + i + 1);
    if (i + 1 < k) gemv(enc, draft_post_, dh_, hid);
  }
}

}  // namespace ge
