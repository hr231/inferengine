#pragma once
// Minimal JSON DOM: enough for config.json, safetensors headers and tokenizer.json.
#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace ge {

class Json {
 public:
  enum class Type : uint8_t { Null, Bool, Number, String, Array, Object };

  Type type = Type::Null;
  bool boolean = false;
  double number = 0.0;
  std::string string;
  std::vector<Json> array;
  std::vector<std::pair<std::string, Json>> object;  // insertion order kept

  bool is_null() const { return type == Type::Null; }
  bool is_number() const { return type == Type::Number; }
  bool is_string() const { return type == Type::String; }
  bool is_array() const { return type == Type::Array; }
  bool is_object() const { return type == Type::Object; }

  const Json* find(std::string_view key) const {
    for (const auto& kv : object)
      if (kv.first == key) return &kv.second;
    return nullptr;
  }
  const Json& at(std::string_view key) const {
    const Json* v = find(key);
    if (!v) throw std::runtime_error("json: missing key '" + std::string(key) + "'");
    return *v;
  }
  const Json& at(size_t i) const {
    if (type != Type::Array || i >= array.size()) throw std::runtime_error("json: bad array index");
    return array[i];
  }
  double num() const {
    if (type != Type::Number) throw std::runtime_error("json: value is not a number");
    return number;
  }
  int64_t i64() const { return static_cast<int64_t>(num()); }
  const std::string& str() const {
    if (type != Type::String) throw std::runtime_error("json: value is not a string");
    return string;
  }

  // Lookups with defaults; a present-but-null value yields the default.
  int64_t get_int(std::string_view key, int64_t def) const {
    const Json* v = find(key);
    return (v && v->is_number()) ? static_cast<int64_t>(v->number) : def;
  }
  double get_num(std::string_view key, double def) const {
    const Json* v = find(key);
    return (v && v->is_number()) ? v->number : def;
  }
  bool get_bool(std::string_view key, bool def) const {
    const Json* v = find(key);
    return (v && v->type == Type::Bool) ? v->boolean : def;
  }
  std::string get_str(std::string_view key, const std::string& def) const {
    const Json* v = find(key);
    return (v && v->is_string()) ? v->string : def;
  }
};

// `text` must stay NUL-terminated past its end (std::string guarantees this).
Json parse_json(const std::string& text);

// Reads and parses a JSON file; throws if it cannot be opened.
Json parse_json_file(const std::string& path);

}  // namespace ge
