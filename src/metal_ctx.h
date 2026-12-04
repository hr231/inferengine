#pragma once
#import <Metal/Metal.h>

#include <string>
#include <unordered_map>
#include <vector>

namespace ge {

// A sub-range of an MTLBuffer.
struct BufRef {
  id<MTLBuffer> buf = nil;
  size_t off = 0;
  void* host() const { return static_cast<uint8_t*>([buf contents]) + off; }
};

class MetalCtx {
 public:
  void init(const std::string& kernel_source);
  id<MTLComputePipelineState> pipeline(const std::string& name);
  id<MTLBuffer> new_buffer(size_t bytes);

  // Bump allocator over large shared buffers; all allocations stay resident.
  BufRef alloc(size_t bytes, size_t align = 256);
  void make_resident();  // registers every buffer with a residency set on the queue

  id<MTLDevice> device = nil;
  id<MTLCommandQueue> queue = nil;

 private:
  id<MTLLibrary> lib_ = nil;
  std::unordered_map<std::string, id<MTLComputePipelineState>> pipes_;
  std::vector<id<MTLBuffer>> arenas_;
  std::vector<id<MTLBuffer>> loose_;
  size_t arena_used_ = 0;
  size_t arena_size_ = 0;
  id<MTLResidencySet> residency_ = nil;
};

}  // namespace ge
