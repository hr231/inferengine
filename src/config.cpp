#include "config.h"

#include <stdexcept>

#include "json.h"

namespace ge {

// Pairs rotated by RoPE, matching mlx-vlm's ProportionalRoPE / nn.RoPE.
static int rotated_pairs(const Json* rope, int dims) {
  double factor = rope ? rope->get_num("partial_rotary_factor", 1.0) : 1.0;
  int rotated_dims = 2 * static_cast<int>(factor * dims / 2);
  return rotated_dims / 2;
}

Gemma4Config Gemma4Config::load(const std::string& dir) {
  Json root = parse_json_file(dir + "/config.json");
  const Json* tc = root.find("text_config");
  const Json& t = tc ? *tc : root;

  const std::string mt = t.get_str("model_type", "");
  if (mt != "gemma4_text" && mt != "gemma4_unified_text")
    throw std::runtime_error("unsupported model_type '" + mt + "' (want gemma4_text / gemma4_unified_text)");
  if (t.get_int("hidden_size_per_layer_input", 0) != 0)
    throw std::runtime_error("per-layer embeddings (E2B/E4B) are not supported yet");
  if (t.get_int("num_kv_shared_layers", 0) != 0) throw std::runtime_error("KV-shared layers are not supported yet");
  if (t.get_bool("enable_moe_block", false)) throw std::runtime_error("MoE Gemma 4 is not supported yet");
  if (t.find("per_layer_config") && !t.at("per_layer_config").is_null())
    throw std::runtime_error("per_layer_config overrides are not supported yet");

  Gemma4Config c;
  c.hidden = static_cast<int>(t.at("hidden_size").i64());
  c.layers = static_cast<int>(t.at("num_hidden_layers").i64());
  c.inter = static_cast<int>(t.at("intermediate_size").i64());
  c.n_heads = static_cast<int>(t.at("num_attention_heads").i64());
  c.head_dim = static_cast<int>(t.at("head_dim").i64());
  c.global_head_dim = static_cast<int>(t.get_int("global_head_dim", c.head_dim));
  c.n_kv = static_cast<int>(t.at("num_key_value_heads").i64());
  c.k_eq_v = t.get_bool("attention_k_eq_v", false);
  // mlx-vlm: full-attention layers use num_global_key_value_heads only together with k_eq_v.
  c.n_kv_global = c.k_eq_v ? static_cast<int>(t.get_int("num_global_key_value_heads", c.n_kv)) : c.n_kv;
  c.vocab = static_cast<int>(t.at("vocab_size").i64());
  c.sliding_window = static_cast<int>(t.at("sliding_window").i64());
  c.eps = static_cast<float>(t.get_num("rms_norm_eps", 1e-6));
  c.softcap = static_cast<float>(t.get_num("final_logit_softcapping", 0.0));
  if (t.get_str("hidden_activation", "gelu_pytorch_tanh") != "gelu_pytorch_tanh")
    throw std::runtime_error("unsupported hidden_activation");

  const Json* rp = t.find("rope_parameters");
  const Json* rl = rp ? rp->find("sliding_attention") : nullptr;
  const Json* rg = rp ? rp->find("full_attention") : nullptr;
  c.rope_theta_local = static_cast<float>(rl ? rl->get_num("rope_theta", 10000.0) : 10000.0);
  c.rope_theta_global = static_cast<float>(rg ? rg->get_num("rope_theta", 1000000.0) : 1000000.0);
  c.rot_half_local = rotated_pairs(rl, c.head_dim);
  c.rot_half_global = rotated_pairs(rg, c.global_head_dim);
  for (const Json* r : {rl, rg}) {
    if (!r) continue;
    const std::string type = r->get_str("rope_type", "default");
    if (type != "default" && type != "proportional") throw std::runtime_error("unsupported rope_type " + type);
    if (r->get_num("factor", 1.0) != 1.0) throw std::runtime_error("RoPE scaling factors are not supported yet");
  }

  const Json& lt = t.at("layer_types");
  if (static_cast<int>(lt.array.size()) != c.layers) throw std::runtime_error("layer_types length mismatch");
  for (const auto& s : lt.array) c.is_global.push_back(s.str() == "full_attention");

  const Json* q = root.find("quantization");
  if (!q) throw std::runtime_error("only MLX-quantized checkpoints are supported");
  c.quant_bits = static_cast<int>(q->at("bits").i64());
  c.group_size = static_cast<int>(q->at("group_size").i64());
  if (q->get_str("mode", "affine") != "affine") throw std::runtime_error("only affine quantization is supported");
  if (c.group_size != 64) throw std::runtime_error("only group_size 64 is supported");
  if (c.quant_bits != 4 && c.quant_bits != 8) throw std::runtime_error("only 4-bit and 8-bit weights are supported");
  for (const auto& kv : q->object)
    if (kv.second.is_object()) throw std::runtime_error("per-layer quantization overrides are not supported yet");

  c.bos_id = static_cast<int>(t.get_int("bos_token_id", 2));
  const Json* eos = root.find("eos_token_id");
  if (eos && eos->is_array())
    for (const auto& e : eos->array) c.eos_ids.push_back(static_cast<int>(e.i64()));
  else if (eos && eos->is_number())
    c.eos_ids.push_back(static_cast<int>(eos->i64()));
  else
    c.eos_ids.push_back(1);

  c.weight_prefix = tc ? "language_model.model." : "model.";
  return c;
}

}  // namespace ge
