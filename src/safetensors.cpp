#include "safetensors.h"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cstring>
#include <fstream>
#include <set>
#include <sstream>
#include <stdexcept>

#include "json.h"

namespace ge {

static std::string read_file(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) throw std::runtime_error("cannot open " + path);
  std::ostringstream ss;
  ss << f.rdbuf();
  return ss.str();
}

static bool file_exists(const std::string& path) {
  struct stat st;
  return ::stat(path.c_str(), &st) == 0;
}

SafeTensorDir::SafeTensorDir(const std::string& dir) {
  const std::string index = dir + "/model.safetensors.index.json";
  if (file_exists(index)) {
    Json j = parse_json(read_file(index));
    std::set<std::string> shards;
    for (const auto& kv : j.at("weight_map").object) shards.insert(kv.second.str());
    for (const auto& s : shards) map_file(dir + "/" + s);
  } else {
    map_file(dir + "/model.safetensors");
  }
}

SafeTensorDir::~SafeTensorDir() {
  for (const auto& m : maps_) ::munmap(m.addr, m.len);
}

void SafeTensorDir::map_file(const std::string& path) {
  int fd = ::open(path.c_str(), O_RDONLY);
  if (fd < 0) throw std::runtime_error("cannot open " + path);
  struct stat st;
  if (::fstat(fd, &st) != 0) {
    ::close(fd);
    throw std::runtime_error("cannot stat " + path);
  }
  const size_t len = static_cast<size_t>(st.st_size);
  void* addr = ::mmap(nullptr, len, PROT_READ, MAP_PRIVATE, fd, 0);
  ::close(fd);
  if (addr == MAP_FAILED) throw std::runtime_error("mmap failed for " + path);
  maps_.push_back({addr, len});

  const auto* base = static_cast<const uint8_t*>(addr);
  if (len < 8) throw std::runtime_error("truncated safetensors file " + path);
  uint64_t header_len = 0;
  std::memcpy(&header_len, base, 8);
  if (8 + header_len > len) throw std::runtime_error("bad safetensors header in " + path);
  Json header = parse_json(std::string(reinterpret_cast<const char*>(base + 8), header_len));
  const uint8_t* data = base + 8 + header_len;
  const size_t data_len = len - 8 - header_len;

  for (const auto& kv : header.object) {
    if (kv.first == "__metadata__") continue;
    const Json& t = kv.second;
    TensorView v;
    v.dtype = t.at("dtype").str();
    for (const auto& d : t.at("shape").array) v.shape.push_back(d.i64());
    const auto& off = t.at("data_offsets");
    const size_t b = static_cast<size_t>(off.at(0).i64());
    const size_t e = static_cast<size_t>(off.at(1).i64());
    if (e < b || e > data_len) throw std::runtime_error("bad data_offsets for " + kv.first);
    v.data = data + b;
    v.nbytes = e - b;
    tensors_.emplace(kv.first, std::move(v));
  }
}

const TensorView* SafeTensorDir::find(const std::string& name) const {
  auto it = tensors_.find(name);
  return it == tensors_.end() ? nullptr : &it->second;
}

const TensorView& SafeTensorDir::get(const std::string& name) const {
  const TensorView* v = find(name);
  if (!v) throw std::runtime_error("missing tensor " + name);
  return *v;
}

}  // namespace ge
