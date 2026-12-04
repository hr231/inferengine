#pragma once
#import <Metal/Metal.h>

#include <string>
#include <vector>

#include "config.h"
#include "metal_ctx.h"

namespace ge {

class SafeTensorDir;
struct TensorView;

// Quantized linear layer in the engine's packed layout (see kernels.metal).
struct QLinear {
  BufRef w, sb;
  int N = 0, K = 0;
  // Decode GEMV kernel chosen for this shape.
  id<MTLComputePipelineState> gemv = nil;
  int gemv_rows = 0;     // rows per threadgroup
  int gemv_threads = 0;  // threads per threadgroup
  bool glu = false;      // rows interleaved [gate x16, up x16]; output is gelu(gate) * up
};

struct LayerW {
  bool global = false;
  int hd = 0;
  int nkv = 0;
  bool has_v = true;  // false when V is derived from the raw K projection
  QLinear qkv, o, gu, down;
  BufRef in_ln, post_attn_ln, pre_ff_ln, post_ff_ln, q_norm, k_norm;  // fp32
  float layer_scalar = 1.0f;
  BufRef kc, vc;  // [nkv][cap][hd] half; position p lives in row p % cap
  int cap = 0;
};

// MTP drafter ("assistant") layer: queries only; K/V come from the target's last layer of the same type.
struct DraftLayerW {
  bool global = false;
  int hd = 0;
  int src = 0;  // target layer whose KV cache this layer attends to
  QLinear q, o, gu, down;
  BufRef in_ln, post_attn_ln, pre_ff_ln, post_ff_ln, q_norm;  // fp32
  float layer_scalar = 1.0f;
};

// Few-row (<= kMaxVerify) matrix kernels, used when a GEMM has few rows (speculative verify, short prompts).
struct SmallM {
  id<MTLComputePipelineState> ps = nil;
  int rows_per_tg = 0;  // output rows (of N) per threadgroup
  int threads = 0;
  bool mma = false;  // gemv_mma (else gemv_m behind gemvm_prep)
};

class Model {
 public:
  static constexpr int kChunk = 512;    // max prompt tokens per prefill pass
  static constexpr int kMaxVerify = 8;  // max rows of a speculative verify pass

  void load(MetalCtx& ctx, const std::string& dir, int max_ctx);
  // Loads a Gemma 4 MTP assistant checkpoint (bf16), quantized at load to the target's bit width.
  void load_drafter(const std::string& dir);
  bool has_drafter() const { return !draft_layers_.empty(); }

  // One decode step at absolute position `pos`: consumes tokens()[pos], writes the greedy next token to
  // tokens()[pos + 1] and leaves logits() filled.
  void encode_step(id<MTLComputeCommandEncoder> enc, int pos);
  // Batched prefill of tokens()[pos0, pos0 + T), T <= kChunk. If `emit`, writes tokens()[pos0 + T]
  // and leaves the final-normed hidden of the last row in the drafter's input slot.
  void encode_prefill(id<MTLComputeCommandEncoder> enc, int pos0, int T, bool emit);
  // Drafts k tokens into tokens()[pos + 1, pos + k]. The KV cache holds [0, pos); tokens()[pos] is the
  // pending token and the drafter input slot holds the hidden that produced it (see select_draft_hidden).
  void encode_draft(id<MTLComputeCommandEncoder> enc, int pos, int k);
  // Target forward over tokens()[pos0, pos0 + T), T <= kMaxVerify: greedy token of every row goes to
  // verify_tokens()[0, T), final-normed hiddens are kept per row.
  void encode_verify(id<MTLComputeCommandEncoder> enc, int pos0, int T);
  // Copies verify row `row`'s final-normed hidden into the drafter input slot.
  void select_draft_hidden(id<MTLComputeCommandEncoder> enc, int row);

  const Gemma4Config& cfg() const { return cfg_; }
  int max_ctx() const { return max_ctx_; }
  int32_t* tokens() const { return static_cast<int32_t*>(tokens_.host()); }
  const int32_t* verify_tokens() const { return static_cast<const int32_t*>(vtok_.host()); }
  const float* logits() const { return static_cast<const float*>(logits_.host()); }
  size_t weight_bytes() const { return weight_bytes_; }

 private:
  QLinear load_linear(const SafeTensorDir& st, const std::vector<std::string>& names, int glu_block);
  QLinear quantize_linear(const SafeTensorDir& st, const std::vector<std::string>& names, int glu_block);
  BufRef load_vector_f32(const SafeTensorDir& st, const std::string& name, int n);
  void pick_gemv(QLinear& m, int nr, int nsg, int sk);
  void gemv(id<MTLComputeCommandEncoder> enc, const QLinear& m, const BufRef& x, const BufRef& y);
  void gemm(id<MTLComputeCommandEncoder> enc, const QLinear& m, const BufRef& x, const BufRef& y, int rows);
  void rmsnorm(id<MTLComputeCommandEncoder> enc, const BufRef& x, const BufRef& w, const BufRef& out, int rows,
               bool half_out, int n = 0);
  void residual_norm(id<MTLComputeCommandEncoder> enc, const BufRef& x, const BufRef& d, const BufRef& w_post,
                     const BufRef& w_next, const BufRef& h, float scalar, int rows, bool half_out, int n = 0);
  void embed(id<MTLComputeCommandEncoder> enc, int pos0, int rows, const BufRef& out);
  void qk_norm_rope(id<MTLComputeCommandEncoder> enc, const LayerW& L, const BufRef& qkv, const BufRef& q, int pos0,
                    int rows);
  void decode_attention(id<MTLComputeCommandEncoder> enc, const LayerW& kv, const BufRef& q, int pos, int rows,
                        const BufRef& out, bool half_out);
  void argmax(id<MTLComputeCommandEncoder> enc, const BufRef& logits, const BufRef& out);
  void lm_head(id<MTLComputeCommandEncoder> enc, const QLinear& head, const BufRef& h_row, int out_pos);
  void copy_f32(id<MTLComputeCommandEncoder> enc, const BufRef& src, const BufRef& dst, int n);
  void encode_layers(id<MTLComputeCommandEncoder> enc, int pos0, int T);
  static void bind(id<MTLComputeCommandEncoder> enc, const BufRef& r, int idx) {
    [enc setBuffer:r.buf offset:r.off atIndex:idx];
  }
  static BufRef at(const BufRef& r, size_t byte_off) { return BufRef{r.buf, r.off + byte_off}; }

  MetalCtx* ctx_ = nullptr;
  Gemma4Config cfg_;
  int max_ctx_ = 0;
  size_t weight_bytes_ = 0;

  QLinear embed_;
  BufRef final_norm_;
  std::vector<LayerW> layers_;

  // Drafter weights; it shares the target's input embedding and KV caches.
  int draft_hidden_ = 0;
  QLinear draft_pre_, draft_post_, draft_head_;
  BufRef draft_norm_;
  std::vector<DraftLayerW> draft_layers_;

  // Decode scratch (fp32 unless noted); q_ is half.
  BufRef x_, h_, qkv_, q_, attn_, o_, act_, d_, logits_, arg_v_, arg_i_, tokens_, attn_part_;
  // Prefill scratch, kChunk rows each. GEMM inputs (ph_, pattn_, pact_) and pq_ are half.
  BufRef px_, ph_, pqkv_, pq_, pattn_, po_, pact_, pd_;
  // Verify outputs (kMaxVerify rows): logits, greedy tokens, final-normed hiddens.
  BufRef vlogits_, vtok_, vhid_;
  // Drafter scratch: dcat_ = [embed(token) | hidden] (2 x target hidden), dx_ residual, dh_ normed.
  BufRef dcat_, dx_, dh_;
  // gemv_m inputs: pre-scaled rows and chunk sums (2 rows x max K).
  BufRef xp_, xs_;

  SmallM small_[kMaxVerify + 1], small_glu_[kMaxVerify + 1];  // by row count
  id<MTLComputePipelineState> p_embed_, p_rmsnorm32_, p_rmsnorm16_, p_resnorm32_, p_resnorm16_, p_qk_, p_attn256_,
      p_attn512_, p_attn256h_, p_attn512h_, p_attn_combine_, p_attn_combine_h_, p_argmax1_, p_argmax2_, p_copy_,
      p_gemm_, p_gemm_glu_, p_fa256_, p_fa512_, p_gemvm_prep_;
};

}  // namespace ge
