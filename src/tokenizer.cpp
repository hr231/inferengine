#include "tokenizer.h"

#include <algorithm>
#include <fstream>
#include <numeric>
#include <queue>
#include <sstream>
#include <stdexcept>

#include "json.h"

namespace ge {

static const std::string kSpaceMark = "\xE2\x96\x81";  // U+2581

static size_t utf8_len(unsigned char c) {
  if (c < 0x80) return 1;
  if ((c >> 5) == 0x6) return 2;
  if ((c >> 4) == 0xE) return 3;
  if ((c >> 3) == 0x1E) return 4;
  return 1;  // invalid lead byte: treat as a single byte
}

void Tokenizer::load(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) throw std::runtime_error("cannot open " + path);
  std::ostringstream ss;
  ss << f.rdbuf();
  Json root = parse_json(ss.str());

  const Json& model = root.at("model");
  if (model.get_str("type", "") != "BPE") throw std::runtime_error("tokenizer: only BPE models are supported");
  const Json* norm = root.find("normalizer");
  if (norm && !norm->is_null()) {
    if (norm->get_str("type", "") != "Replace" || norm->at("pattern").get_str("String", "") != " ")
      throw std::runtime_error("tokenizer: unsupported normalizer");
  }

  const Json& vocab = model.at("vocab");
  int max_id = -1;
  for (const auto& kv : vocab.object) max_id = std::max(max_id, static_cast<int>(kv.second.i64()));
  pieces_.assign(max_id + 1, std::string());
  for (const auto& kv : vocab.object) {
    int id = static_cast<int>(kv.second.i64());
    pieces_[id] = kv.first;
    piece_id_.emplace(kv.first, id);
  }
  special_.assign(pieces_.size(), false);
  byte_id_.assign(256, -1);
  byte_of_.assign(pieces_.size(), -1);
  for (int b = 0; b < 256; ++b) {
    char buf[8];
    std::snprintf(buf, sizeof(buf), "<0x%02X>", b);
    auto it = piece_id_.find(buf);
    if (it != piece_id_.end()) {
      byte_id_[b] = it->second;
      byte_of_[it->second] = b;
    }
  }
  unk_id_ = id_of(model.get_str("unk_token", "<unk>"));

  const Json& merges = model.at("merges");
  merges_.reserve(merges.array.size() * 2);
  uint64_t rank = 0;
  for (const auto& m : merges.array) {
    std::string a, b;
    if (m.is_array()) {
      a = m.at(0).str();
      b = m.at(1).str();
    } else {
      const std::string& s = m.str();
      size_t sp = s.find(' ');
      if (sp == std::string::npos) throw std::runtime_error("tokenizer: bad merge entry");
      a = s.substr(0, sp);
      b = s.substr(sp + 1);
    }
    int ia = id_of(a), ib = id_of(b), im = id_of(a + b);
    if (ia >= 0 && ib >= 0 && im >= 0) {
      uint64_t key = (static_cast<uint64_t>(ia) << 32) | static_cast<uint32_t>(ib);
      merges_.emplace(key, (rank << 32) | static_cast<uint32_t>(im));  // first (lowest rank) wins
    }
    ++rank;
  }

  for (const auto& t : root.at("added_tokens").array) {
    int id = static_cast<int>(t.at("id").i64());
    const std::string& content = t.at("content").str();
    if (id >= static_cast<int>(pieces_.size())) {
      pieces_.resize(id + 1);
      special_.resize(id + 1, false);
      byte_of_.resize(id + 1, -1);
    }
    pieces_[id] = content;
    piece_id_[content] = id;
    special_[id] = t.get_bool("special", false);
    added_.push_back(content);
    added_id_.push_back(id);
  }
  std::vector<size_t> order(added_.size());
  std::iota(order.begin(), order.end(), 0);
  std::stable_sort(order.begin(), order.end(), [&](size_t x, size_t y) { return added_[x].size() > added_[y].size(); });
  std::vector<std::string> a2;
  std::vector<int> i2;
  for (size_t i : order) {
    a2.push_back(added_[i]);
    i2.push_back(added_id_[i]);
  }
  added_ = std::move(a2);
  added_id_ = std::move(i2);
}

int Tokenizer::id_of(std::string_view piece) const {
  auto it = piece_id_.find(std::string(piece));
  return it == piece_id_.end() ? -1 : it->second;
}

std::vector<int> Tokenizer::encode(std::string_view text) const {
  std::vector<int> out;
  size_t start = 0, i = 0;
  while (i < text.size()) {
    int matched = -1;
    size_t mlen = 0;
    for (size_t a = 0; a < added_.size(); ++a) {
      const std::string& lit = added_[a];
      if (!lit.empty() && text.compare(i, lit.size(), lit) == 0) {
        matched = added_id_[a];
        mlen = lit.size();
        break;  // longest first
      }
    }
    if (matched >= 0) {
      if (i > start) encode_plain(text.substr(start, i - start), out);
      out.push_back(matched);
      i += mlen;
      start = i;
    } else {
      ++i;
    }
  }
  if (start < text.size()) encode_plain(text.substr(start), out);
  return out;
}

void Tokenizer::encode_plain(std::string_view text, std::vector<int>& out) const {
  // Normalize: ' ' -> U+2581.
  std::string norm;
  norm.reserve(text.size() + text.size() / 2);
  for (char c : text) {
    if (c == ' ') norm += kSpaceMark;
    else norm.push_back(c);
  }

  struct Sym {
    int id;
    int prev;
    int next;
  };
  std::vector<Sym> syms;
  syms.reserve(norm.size());
  for (size_t i = 0; i < norm.size();) {
    size_t n = std::min(utf8_len(static_cast<unsigned char>(norm[i])), norm.size() - i);
    auto it = piece_id_.find(norm.substr(i, n));
    if (it != piece_id_.end()) {
      syms.push_back({it->second, 0, 0});
    } else {
      for (size_t k = 0; k < n; ++k) {
        int b = byte_id_[static_cast<unsigned char>(norm[i + k])];
        syms.push_back({b >= 0 ? b : unk_id_, 0, 0});
      }
    }
    i += n;
  }
  const int n = static_cast<int>(syms.size());
  for (int i = 0; i < n; ++i) {
    syms[i].prev = i - 1;
    syms[i].next = i + 1 < n ? i + 1 : -1;
  }

  struct Cand {
    uint32_t rank;
    int left;
    int lid;
    int rid;
    bool operator>(const Cand& o) const { return rank != o.rank ? rank > o.rank : left > o.left; }
  };
  std::priority_queue<Cand, std::vector<Cand>, std::greater<Cand>> pq;
  auto push_pair = [&](int l) {
    if (l < 0) return;
    int r = syms[l].next;
    if (r < 0) return;
    uint64_t key = (static_cast<uint64_t>(syms[l].id) << 32) | static_cast<uint32_t>(syms[r].id);
    auto it = merges_.find(key);
    if (it != merges_.end()) pq.push({static_cast<uint32_t>(it->second >> 32), l, syms[l].id, syms[r].id});
  };
  for (int i = 0; i < n; ++i) push_pair(i);

  while (!pq.empty()) {
    Cand c = pq.top();
    pq.pop();
    Sym& L = syms[c.left];
    if (L.id != c.lid || L.next < 0) continue;  // stale
    Sym& R = syms[L.next];
    if (R.id != c.rid) continue;  // stale
    uint64_t key = (static_cast<uint64_t>(c.lid) << 32) | static_cast<uint32_t>(c.rid);
    L.id = static_cast<int>(merges_.at(key) & 0xffffffffu);
    R.id = -2;  // dead
    L.next = R.next;
    if (R.next >= 0) syms[R.next].prev = c.left;
    push_pair(L.prev);
    push_pair(c.left);
  }
  for (int i = n > 0 ? 0 : -1; i >= 0; i = syms[i].next) out.push_back(syms[i].id);
}

std::string Tokenizer::decode(int id) const {
  if (id < 0 || id >= static_cast<int>(pieces_.size())) return std::string();
  if (byte_of_[id] >= 0) return std::string(1, static_cast<char>(byte_of_[id]));
  const std::string& p = pieces_[id];
  if (special_[id]) return p;
  std::string out;
  out.reserve(p.size());
  for (size_t i = 0; i < p.size();) {
    if (p.compare(i, kSpaceMark.size(), kSpaceMark) == 0) {
      out.push_back(' ');
      i += kSpaceMark.size();
    } else {
      out.push_back(p[i++]);
    }
  }
  return out;
}

}  // namespace ge
