#pragma once
#include <string>
#include <vector>

namespace ge {

// Text-decoder hyperparameters of a Gemma 4 checkpoint (MLX layout).
struct Gemma4Config {
  int hidden = 0;
  int layers = 0;
  int inter = 0;
  int n_heads = 0;
  int head_dim = 0;         // sliding-attention layers
  int global_head_dim = 0;  // full-attention layers
  int n_kv = 0;             // sliding-attention KV heads
  int n_kv_global = 0;      // full-attention KV heads
  bool k_eq_v = false;      // full-attention layers derive V from the raw K projection
  int vocab = 0;
  int sliding_window = 0;
  float eps = 1e-6f;
  float softcap = 0.0f;  // final logit soft-capping (0 = off)
  float rope_theta_local = 10000.0f;
  float rope_theta_global = 1000000.0f;
  int rot_half_local = 0;   // rotated pairs per head (sliding)
  int rot_half_global = 0;  // rotated pairs per head (full)
  std::vector<bool> is_global;
  int quant_bits = 0;
  int group_size = 0;
  int bos_id = 2;
  std::vector<int> eos_ids;
  std::string weight_prefix;  // e.g. "language_model.model."

  static Gemma4Config load(const std::string& dir);
};

}  // namespace ge
