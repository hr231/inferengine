#pragma once
// BPE tokenizer for Gemma-style tokenizer.json (space->U+2581 normalizer, byte fallback, no pre-split).
#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace ge {

class Tokenizer {
 public:
  void load(const std::string& tokenizer_json_path);

  // Encodes raw text; added/special tokens written literally in `text` map to their ids.
  std::vector<int> encode(std::string_view text) const;
  // Raw bytes of one token (U+2581 -> ' ', <0xNN> -> byte). Special tokens yield their literal text.
  std::string decode(int id) const;
  bool is_special(int id) const { return id >= 0 && id < static_cast<int>(special_.size()) && special_[id]; }
  int id_of(std::string_view piece) const;  // -1 if absent
  int vocab_size() const { return static_cast<int>(pieces_.size()); }

 private:
  void encode_plain(std::string_view text, std::vector<int>& out) const;

  std::vector<std::string> pieces_;
  std::vector<bool> special_;
  std::vector<int> byte_id_;  // value -> id of <0xNN> (or -1)
  std::vector<int> byte_of_;  // id -> byte value for byte-fallback ids (or -1)
  std::unordered_map<std::string, int> piece_id_;
  std::unordered_map<uint64_t, uint64_t> merges_;  // (left<<32|right) -> (rank<<32|merged)
  std::vector<std::string> added_;                 // added-token literals, longest first
  std::vector<int> added_id_;
  int unk_id_ = -1;
};

}  // namespace ge
