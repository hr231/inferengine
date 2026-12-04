#include "metal_ctx.h"

#include <algorithm>
#include <stdexcept>

namespace ge {

static constexpr size_t kArenaBytes = size_t(2) << 30;  // 2 GiB per arena buffer

void MetalCtx::init(const std::string& kernel_source) {
  device = MTLCreateSystemDefaultDevice();
  if (!device) throw std::runtime_error("no Metal device");
  queue = [device newCommandQueue];
  MTLCompileOptions* opts = [MTLCompileOptions new];
  opts.mathMode = MTLMathModeFast;
  opts.languageVersion = MTLLanguageVersion3_2;
  NSError* err = nil;
  lib_ = [device newLibraryWithSource:[NSString stringWithUTF8String:kernel_source.c_str()] options:opts error:&err];
  if (!lib_) throw std::runtime_error(std::string("Metal compile failed: ") + [[err localizedDescription] UTF8String]);
}

id<MTLComputePipelineState> MetalCtx::pipeline(const std::string& name) {
  auto it = pipes_.find(name);
  if (it != pipes_.end()) return it->second;
  id<MTLFunction> fn = [lib_ newFunctionWithName:[NSString stringWithUTF8String:name.c_str()]];
  if (!fn) throw std::runtime_error("missing kernel " + name);
  NSError* err = nil;
  id<MTLComputePipelineState> ps = [device newComputePipelineStateWithFunction:fn error:&err];
  if (!ps) throw std::runtime_error("pipeline " + name + ": " + [[err localizedDescription] UTF8String]);
  pipes_.emplace(name, ps);
  return ps;
}

id<MTLBuffer> MetalCtx::new_buffer(size_t bytes) {
  id<MTLBuffer> b = [device newBufferWithLength:std::max<size_t>(bytes, 16)
                                        options:MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked];
  if (!b) throw std::runtime_error("buffer allocation failed");
  loose_.push_back(b);
  return b;
}

BufRef MetalCtx::alloc(size_t bytes, size_t align) {
  if (bytes > kArenaBytes) return BufRef{new_buffer(bytes), 0};
  size_t off = (arena_used_ + align - 1) / align * align;
  if (arenas_.empty() || off + bytes > arena_size_) {
    arena_size_ = std::min<size_t>(kArenaBytes, [device maxBufferLength]);
    id<MTLBuffer> b = [device newBufferWithLength:arena_size_
                                          options:MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked];
    if (!b) throw std::runtime_error("arena allocation failed");
    arenas_.push_back(b);
    off = 0;
  }
  arena_used_ = off + bytes;
  return BufRef{arenas_.back(), off};
}

void MetalCtx::make_resident() {
  MTLResidencySetDescriptor* d = [MTLResidencySetDescriptor new];
  d.initialCapacity = arenas_.size() + loose_.size();
  NSError* err = nil;
  residency_ = [device newResidencySetWithDescriptor:d error:&err];
  if (!residency_) throw std::runtime_error("residency set creation failed");
  for (id<MTLBuffer> b : arenas_) [residency_ addAllocation:b];
  for (id<MTLBuffer> b : loose_) [residency_ addAllocation:b];
  [residency_ commit];
  [residency_ requestResidency];
  [queue addResidencySet:residency_];
}

}  // namespace ge
