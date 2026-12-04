#include "json.h"

#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>

namespace ge {
namespace {

class Parser {
 public:
  Parser(const char* begin, const char* end) : p_(begin), end_(end) {}

  Json parse_document() {
    Json v = value();
    ws();
    if (p_ != end_) fail("trailing characters");
    return v;
  }

 private:
  const char* p_;
  const char* end_;

  [[noreturn]] void fail(const char* msg) { throw std::runtime_error(std::string("json parse error: ") + msg); }

  void ws() {
    while (p_ < end_ && (*p_ == ' ' || *p_ == '\n' || *p_ == '\r' || *p_ == '\t')) ++p_;
  }

  void literal(const char* lit) {
    size_t n = std::strlen(lit);
    if (static_cast<size_t>(end_ - p_) < n || std::memcmp(p_, lit, n) != 0) fail("bad literal");
    p_ += n;
  }

  Json value() {
    ws();
    if (p_ >= end_) fail("unexpected end of input");
    Json j;
    switch (*p_) {
      case '{': return object();
      case '[': return array();
      case '"':
        j.type = Json::Type::String;
        j.string = string();
        return j;
      case 't':
        literal("true");
        j.type = Json::Type::Bool;
        j.boolean = true;
        return j;
      case 'f':
        literal("false");
        j.type = Json::Type::Bool;
        return j;
      case 'n':
        literal("null");
        return j;
      default: {
        char* e = nullptr;
        double d = std::strtod(p_, &e);
        if (e == p_) fail("bad number");
        p_ = e;
        j.type = Json::Type::Number;
        j.number = d;
        return j;
      }
    }
  }

  static void append_utf8(std::string& out, uint32_t cp) {
    if (cp < 0x80) {
      out.push_back(static_cast<char>(cp));
    } else if (cp < 0x800) {
      out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
      out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else if (cp < 0x10000) {
      out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
      out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
      out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else {
      out.push_back(static_cast<char>(0xF0 | (cp >> 18)));
      out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
      out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
      out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    }
  }

  uint32_t hex4() {
    if (end_ - p_ < 4) fail("bad \\u escape");
    uint32_t v = 0;
    for (int i = 0; i < 4; ++i) {
      char c = *p_++;
      v <<= 4;
      if (c >= '0' && c <= '9') v |= static_cast<uint32_t>(c - '0');
      else if (c >= 'a' && c <= 'f') v |= static_cast<uint32_t>(c - 'a' + 10);
      else if (c >= 'A' && c <= 'F') v |= static_cast<uint32_t>(c - 'A' + 10);
      else fail("bad hex digit");
    }
    return v;
  }

  std::string string() {
    ++p_;  // opening quote
    std::string out;
    for (;;) {
      const char* run = p_;
      while (p_ < end_ && *p_ != '"' && *p_ != '\\') ++p_;
      out.append(run, p_);
      if (p_ >= end_) fail("unterminated string");
      if (*p_ == '"') {
        ++p_;
        return out;
      }
      ++p_;  // backslash
      if (p_ >= end_) fail("bad escape");
      char c = *p_++;
      switch (c) {
        case '"': out.push_back('"'); break;
        case '\\': out.push_back('\\'); break;
        case '/': out.push_back('/'); break;
        case 'b': out.push_back('\b'); break;
        case 'f': out.push_back('\f'); break;
        case 'n': out.push_back('\n'); break;
        case 'r': out.push_back('\r'); break;
        case 't': out.push_back('\t'); break;
        case 'u': {
          uint32_t cp = hex4();
          if (cp >= 0xD800 && cp <= 0xDBFF) {
            if (end_ - p_ < 6 || p_[0] != '\\' || p_[1] != 'u') fail("lone high surrogate");
            p_ += 2;
            uint32_t lo = hex4();
            if (lo < 0xDC00 || lo > 0xDFFF) fail("bad low surrogate");
            cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
          }
          append_utf8(out, cp);
          break;
        }
        default: fail("bad escape character");
      }
    }
  }

  Json array() {
    ++p_;
    Json j;
    j.type = Json::Type::Array;
    ws();
    if (p_ < end_ && *p_ == ']') {
      ++p_;
      return j;
    }
    for (;;) {
      j.array.push_back(value());
      ws();
      if (p_ >= end_) fail("unterminated array");
      if (*p_ == ',') {
        ++p_;
        continue;
      }
      if (*p_ == ']') {
        ++p_;
        return j;
      }
      fail("expected ',' or ']'");
    }
  }

  Json object() {
    ++p_;
    Json j;
    j.type = Json::Type::Object;
    ws();
    if (p_ < end_ && *p_ == '}') {
      ++p_;
      return j;
    }
    for (;;) {
      ws();
      if (p_ >= end_ || *p_ != '"') fail("expected object key");
      std::string key = string();
      ws();
      if (p_ >= end_ || *p_ != ':') fail("expected ':'");
      ++p_;
      j.object.emplace_back(std::move(key), value());
      ws();
      if (p_ >= end_) fail("unterminated object");
      if (*p_ == ',') {
        ++p_;
        continue;
      }
      if (*p_ == '}') {
        ++p_;
        return j;
      }
      fail("expected ',' or '}'");
    }
  }
};

}  // namespace

Json parse_json(const std::string& text) {
  Parser parser(text.data(), text.data() + text.size());
  return parser.parse_document();
}

Json parse_json_file(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) throw std::runtime_error("cannot open " + path);
  std::ostringstream ss;
  ss << f.rdbuf();
  return parse_json(ss.str());
}
}  // namespace ge
