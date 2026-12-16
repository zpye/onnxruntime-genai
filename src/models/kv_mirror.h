// Copyright(C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// KV handoff buffer for prefill/decode disaggregation.
//
// A KvBuffer is one block of host-accessible memory (pinned DRAM mapped into the GPU's address
// space) laid out exactly like a decode generator's KV cache at `capacity` tokens, then one
// region per recurrent and conv state tensor, then the request's tokens and pending logits.
//
//  - Decode side: GeneratorParams::kv_buffer makes the generator's KV cache tensors views of the
//    buffer's regions, so the decode reads its KV from the buffer in place. The import copies the
//    state regions into the generator's own state tensors.
//  - Prefill side: State::SetKvMirror copies each attention layer's new rows into the buffer
//    during every prefill run, and the recurrent and conv state during the last run of each
//    prompt. On the AMDGPU EP the EP issues the copies right after the op that wrote the tensor
//    (provider option kv_mirror=1, run option "hipdnn_ep.kv_mirror", table layout below); on
//    host-memory devices OGA copies them after the run.

#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "models/onnxruntime_api.h"
#include "smartptrs.h"

namespace Generators {

struct Model;
struct State;
struct DeviceInterface;

struct KvBufferRegion {
  enum class Kind { Key,
                    Value,
                    State };
  std::string name;  // Decoder input name (past_key_values.N.key, past.N.recurrent, ...)
  Kind kind;
  ONNXTensorElementDataType type;
  // KV: [1, kv_heads, capacity, head_size]; state: the tensor's shape at batch 1.
  std::vector<int64_t> shape;
  size_t offset;  // From the start of the buffer, 4 KB aligned
  size_t bytes;
};

// A cache or state tensor the prefill generator writes in place, and how its rows are laid out.
// A state source is one row: the whole tensor.
struct KvMirrorSource {
  std::string name;  // Same key as KvBufferRegion::name
  OrtValue* value;   // Shared past/present tensor; its address is stable for the generator's life
  KvBufferRegion::Kind kind;
  size_t heads;      // KV heads (1 for state)
  size_t capacity;   // Rows per head in this tensor (1 for state)
  size_t row_bytes;  // Bytes per row
};

struct KvBuffer : std::enable_shared_from_this<KvBuffer>, ExternalRefCounted<KvBuffer> {
  // Bytes a buffer for `model` at `capacity` tokens needs.
  static size_t Size(const Model& model, size_t capacity);

  // Allocated from the model device's host-accessible allocator (or host memory on CPU).
  KvBuffer(std::shared_ptr<const Model> model, size_t capacity);
  // Caller memory, e.g. a shared mapping registered with the GPU in this process. `device` is the
  // GPU address of `host` (the same pointer on ROCm for hipHostMalloc memory).
  KvBuffer(std::shared_ptr<const Model> model, size_t capacity, void* host, void* device, size_t bytes);
  ~KvBuffer();

  KvBuffer(const KvBuffer&) = delete;
  KvBuffer& operator=(const KvBuffer&) = delete;

  const KvBufferRegion& Region(const std::string& name) const;
  void ValidateSources(const std::vector<KvMirrorSource>& sources) const;

  // Tensor over a region, for the decode generator.
  std::unique_ptr<OrtValue> WrapRegion(const std::string& name, std::span<const int64_t> shape,
                                       ONNXTensorElementDataType type) const;

  uint8_t* Host() const { return host_; }
  uint8_t* Device() const { return device_; }
  size_t Capacity() const { return capacity_; }
  const Model& GetModel() const { return *model_; }

  // The exported request: `capacity` tokens and the vocabulary's logits fit. The counts are 0
  // until a prefill exported into the buffer.
  int32_t* Tokens() const { return reinterpret_cast<int32_t*>(host_ + tokens_offset_); }
  float* Logits() const { return reinterpret_cast<float*>(host_ + logits_offset_); }
  size_t LogitsCapacity() const { return logits_capacity_; }
  size_t ExportedTokens() const;
  size_t ExportedLogits() const;
  void SetExported(size_t tokens, size_t logits);

 private:
  void Plan();
  void InitHeader();

  std::shared_ptr<const Model> model_;
  size_t capacity_;
  uint8_t* host_{};
  uint8_t* device_{};
  size_t bytes_{};
  Ort::Allocator* allocator_{};  // Set when this buffer owns host_
  std::vector<KvBufferRegion> regions_;
  size_t tokens_offset_{};
  size_t logits_offset_{};
  size_t logits_capacity_{};
  uint64_t fingerprint_{};
  const OrtMemoryInfo* memory_info_{};
};

// Table read by the AMDGPU EP for one run. Must match KvMirrorTable in hip-ep
// (lib/Runtime/real/kv_mirror.h); bump the version on any change.
constexpr uint32_t kKvMirrorMagic = 0x544D564Bu;  // "KVMT"
constexpr uint32_t kKvMirrorVersion = 3;
// Another chunk of the same prompt follows this run: the EP need not wait for the copies at the
// end of the run. The next run without the flag waits for every copy still in flight.
constexpr uint32_t kKvMirrorMoreChunks = 1u;

struct KvMirrorRange {
  uint64_t src_offset;
  uint64_t dst_offset;
  uint64_t width;
  uint64_t height;
  uint64_t src_pitch;
  uint64_t dst_pitch;
};

struct KvMirrorEntry {
  const void* device_base;
  void* host_base;
  KvMirrorRange range;  // Nothing to copy when width or height is 0
  uint32_t copied;      // Set by the EP when it copies the entry; reset before each run
  uint32_t reserved;
};

struct KvMirrorTableHeader {
  uint32_t magic;
  uint32_t version;
  uint32_t entry_count;
  uint32_t active;
  uint32_t flags;  // kKvMirrorMoreChunks
  uint32_t reserved;
};

// Version 3 wire layout. Only the 64-bit AMDGPU path passes this table to hip-ep.
static_assert(sizeof(void*) != 8 ||
              (offsetof(KvMirrorTableHeader, flags) == 16 && sizeof(KvMirrorTableHeader) == 24 &&
               offsetof(KvMirrorEntry, range) == 16 && offsetof(KvMirrorEntry, copied) == 64 &&
               sizeof(KvMirrorEntry) == 72));

// The range of `source` that a run writing positions [start, end) changes, for a destination
// region of `capacity` rows. A state source always gives the whole tensor.
KvMirrorRange KvMirrorRangeFor(const KvMirrorSource& source, size_t capacity, size_t start, size_t end);

// Calls fn(source_row, destination_row) for each row of `range` (one per KV head).
template <typename Fn>
void ForEachKvRow(const KvMirrorRange& range, const void* source, void* destination, Fn&& fn) {
  for (uint64_t row = 0; row < range.height; ++row)
    fn(const_cast<uint8_t*>(static_cast<const uint8_t*>(source)) + range.src_offset + row * range.src_pitch,
       static_cast<uint8_t*>(destination) + range.dst_offset + row * range.dst_pitch);
}

// Copies positions [0, length) of each source, and each state source, between
// the generator's tensors on `device` and the buffer: a whole copy at the end of prefill when no
// mirror ran, or into a generator that does not use the buffer as its cache.
void CopyKvRows(KvBuffer& buffer, const std::vector<KvMirrorSource>& sources, size_t length, DeviceInterface& device,
                bool to_buffer);

// Prefill-side mirror of one generator into one KvBuffer.
struct KvMirror {
  KvMirror(State& state, std::shared_ptr<KvBuffer> buffer, std::vector<KvMirrorSource> sources);
  ~KvMirror();

  // The tokens appended so far, set before the runs that process them: a run that ends before
  // this is a prefill chunk with another chunk to follow.
  void SetTargetLength(size_t length) { target_length_ = length; }
  // Fill the table for a run that writes rows [start, end); called right before the run. Unless
  // another chunk follows, the run also copies the state and waits for every copy before it returns.
  void BeforeRun(size_t start, size_t end);
  // After a run that completed: deactivate the table and record what was copied; on host-memory
  // devices, copy the rows now. A run that threw records nothing.
  void AfterRun();

  // Rows [0, Covered()) have been mirrored without a gap.
  size_t Covered() const { return covered_; }
  // The buffer's state regions hold the state after this many tokens; 0 when they are not current.
  size_t StateLength() const { return state_length_; }
  KvBuffer& Buffer() const { return *buffer_; }

 private:
  KvMirrorTableHeader* Header() { return reinterpret_cast<KvMirrorTableHeader*>(table_.data()); }
  KvMirrorEntry* Entries() { return reinterpret_cast<KvMirrorEntry*>(Header() + 1); }

  State& state_;
  std::shared_ptr<KvBuffer> buffer_;
  std::vector<KvMirrorSource> sources_;
  std::vector<uint64_t> table_;  // KvMirrorTableHeader, then one KvMirrorEntry per source
  bool ep_copies_{};             // True when the EP issues the copies; false for the host-copy fallback
  bool has_state_{};
  size_t covered_{};
  size_t run_start_{};
  size_t run_end_{};
  size_t target_length_{};
  size_t state_end_{};  // End of the active run when it copies the state; 0 otherwise
  size_t state_length_{};
};

}  // namespace Generators
