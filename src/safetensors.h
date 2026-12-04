#pragma once
// Read-only mmap view over a directory of safetensors shards.
#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace ge {

struct TensorView {
  std::string dtype;  // "U32", "BF16", "F16", "F32", ...
  std::vector<int64_t> shape;
  const uint8_t* data = nullptr;
  size_t nbytes = 0;

  int64_t numel() const {
    int64_t n = 1;
    for (int64_t d : shape) n *= d;
    return n;
  }
};

class SafeTensorDir {
 public:
  explicit SafeTensorDir(const std::string& dir);
  ~SafeTensorDir();
  SafeTensorDir(const SafeTensorDir&) = delete;
  SafeTensorDir& operator=(const SafeTensorDir&) = delete;

  const TensorView* find(const std::string& name) const;
  const TensorView& get(const std::string& name) const;  // throws if missing

 private:
  struct Mapping {
    void* addr = nullptr;
    size_t len = 0;
  };
  void map_file(const std::string& path);

  std::vector<Mapping> maps_;
  std::unordered_map<std::string, TensorView> tensors_;
};

}  // namespace ge
