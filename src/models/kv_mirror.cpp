// Copyright(C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

#include "generator/generators.h"
#include "models/model.h"
#include "models/kv_mirror.h"

#include <algorithm>
#include <cstring>

namespace Generators {
namespace {

constexpr char kBufferMagic[8] = {'O', 'G', 'A', 'K', 'V', 'B', '0', '1'};
constexpr uint32_t kBufferVersion = 3;
constexpr size_t kPage = 4096;

struct BufferHeader {
  char magic[8];
  uint32_t version;
  uint32_t reserved;
  uint64_t capacity;
  uint64_t fingerprint;
  uint64_t exported_tokens;  // 0 until a prefill exported into the buffer
  uint64_t exported_logits;
};
static_assert(sizeof(BufferHeader) <= kPage);

size_t AlignPage(size_t n) { return (n + kPage - 1) / kPage * kPage; }

uint64_t Fnv(uint64_t hash, const void* data, size_t bytes) {
  const auto* p = static_cast<const uint8_t*>(data);
  for (size_t i = 0; i < bytes; ++i) hash = (hash ^ p[i]) * 1099511628211ULL;
  return hash;
}

std::vector<int> LayerIndices(const Model& model, const std::string& name_template) {
  std::vector<int> indices;
  const auto placeholder = name_template.find("%d");
  if (placeholder == std::string::npos) return indices;
  const auto prefix = name_template.substr(0, placeholder);
  const auto suffix = name_template.substr(placeholder + 2);
  for (const auto& name : model.session_info_.GetInputNames()) {
    if (name.size() > prefix.size() + suffix.size() && name.compare(0, prefix.size(), prefix) == 0 &&
        name.compare(name.size() - suffix.size(), suffix.size(), suffix) == 0)
      indices.push_back(std::stoi(name.substr(prefix.size(), name.size() - prefix.size() - suffix.size())));
  }
  std::sort(indices.begin(), indices.end());
  return indices;
}

std::string Compose(const std::string& name_template, int index) {
  char name[128];
  const int length = snprintf(name, sizeof(name), name_template.c_str(), index);
  if (length < 0 || static_cast<size_t>(length) >= sizeof(name))
    throw std::runtime_error("KvBuffer: unable to compose a name from " + name_template);
  return name;
}

size_t Elements(const std::vector<int64_t>& shape) {
  size_t n = 1;
  for (auto d : shape) n *= static_cast<size_t>(d);
  return n;
}

struct LayoutPlan {
  std::vector<KvBufferRegion> regions;
  size_t tokens_offset{};
  size_t logits_offset{};
  size_t logits_capacity{};
  size_t bytes{};
  uint64_t fingerprint{};
};

LayoutPlan MakePlan(const Model& model, size_t capacity) {
  if (capacity == 0) throw std::runtime_error("KvBuffer: capacity must be positive");
  const auto& decoder = model.config_->model.decoder;
  const auto& info = model.session_info_;
  LayoutPlan plan;
  size_t offset = kPage;  // BufferHeader
  const auto add = [&](std::string name, KvBufferRegion::Kind kind, std::vector<int64_t> shape) {
    const auto type = info.GetInputDataType(name);
    const size_t bytes = Elements(shape) * Ort::SizeOf(type);
    plan.regions.push_back({std::move(name), kind, type, std::move(shape), offset, bytes});
    offset = AlignPage(offset + bytes);
  };

  for (int layer : LayerIndices(model, decoder.inputs.past_key_names)) {
    for (int v = 0; v < 2; ++v) {
      auto name = Compose(v ? decoder.inputs.past_value_names : decoder.inputs.past_key_names, layer);
      const auto shape = info.GetInputShape(name);
      if (shape.size() != 4) throw std::runtime_error("KvBuffer: " + name + " is not a rank-4 KV tensor");
      if (shape[2] > 0 && static_cast<size_t>(shape[2]) != capacity)
        throw std::runtime_error("KvBuffer: " + name + " has a fixed length of " + std::to_string(shape[2]));
      const int64_t heads = shape[1] > 0 ? shape[1] : decoder.num_key_value_heads;
      const int64_t head_size = shape[3] > 0 ? shape[3] : decoder.head_size;
      add(std::move(name), v ? KvBufferRegion::Kind::Value : KvBufferRegion::Kind::Key,
          {1, heads, static_cast<int64_t>(capacity), head_size});
    }
  }
  if (plan.regions.empty()) throw std::runtime_error("KvBuffer: the model has no KV cache inputs");
  if (!LayerIndices(model, decoder.inputs.past_indexer_names).empty())
    throw std::runtime_error("KvBuffer: indexer caches are not supported");

  // Recurrent and conv state, in RecurrentState's order.
  if (!decoder.inputs.past_recurrent_names.empty() && !decoder.inputs.past_conv_names.empty()) {
    for (int layer : LayerIndices(model, decoder.inputs.past_recurrent_names)) {
      for (int r = 0; r < 2; ++r) {
        auto name = Compose(r ? decoder.inputs.past_recurrent_names : decoder.inputs.past_conv_names, layer);
        auto shape = info.GetInputShape(name);
        const size_t rank = r ? 4 : 3;
        if (shape.size() == rank + 1)
          throw std::runtime_error("KvBuffer: windowed state (" + name + ") is not supported");
        if (shape.size() != rank)
          throw std::runtime_error("KvBuffer: " + name + " has an unexpected rank " + std::to_string(shape.size()));
        if (shape[0] <= 0) shape[0] = 1;
        if (std::any_of(shape.begin(), shape.end(), [](int64_t d) { return d <= 0; }))
          throw std::runtime_error("KvBuffer: " + name + " has a dynamic dimension other than the batch");
        add(std::move(name), KvBufferRegion::Kind::State, std::move(shape));
      }
    }
  }

  plan.tokens_offset = offset;
  plan.logits_offset = AlignPage(offset + capacity * sizeof(int32_t));
  plan.logits_capacity = static_cast<size_t>(model.config_->model.vocab_size);
  plan.bytes = AlignPage(plan.logits_offset + plan.logits_capacity * sizeof(float));

  uint64_t hash = 1469598103934665603ULL;
  hash = Fnv(hash, model.config_->model.type.data(), model.config_->model.type.size());
  for (const auto& r : plan.regions) {
    hash = Fnv(hash, r.name.data(), r.name.size());
    hash = Fnv(hash, &r.type, sizeof(r.type));
    hash = Fnv(hash, r.shape.data(), r.shape.size() * sizeof(int64_t));
    hash = Fnv(hash, &r.offset, sizeof(r.offset));
  }
  hash = Fnv(hash, &plan.bytes, sizeof(plan.bytes));
  plan.fingerprint = hash;
  return plan;
}

DeviceInterface& KvDevice(const Model& model) { return *model.p_device_kvcache_; }

// Host memory the KV device can read and write in place.
Ort::Allocator& HostAccessibleAllocator(const Model& model) {
  auto& device = KvDevice(model);
  if (device.GetType() == DeviceType::CPU) return model.allocator_cpu_;
  auto* allocator = device.GetHostAccessibleAllocator();
  if (!allocator)
    throw std::runtime_error("KvBuffer: the " + to_string(device.GetType()) + " device has no host-accessible allocator");
  return *allocator;
}

}  // namespace

size_t KvBuffer::Size(const Model& model, size_t capacity) { return MakePlan(model, capacity).bytes; }

KvBuffer::KvBuffer(std::shared_ptr<const Model> model, size_t capacity)
    : model_{std::move(model)}, capacity_{capacity} {
  Plan();
  allocator_ = &HostAccessibleAllocator(*model_);
  host_ = static_cast<uint8_t*>(allocator_->Alloc(bytes_));
  if (!host_) throw std::runtime_error("KvBuffer: could not allocate " + std::to_string(bytes_) + " bytes");
  device_ = host_;  // hipHostMalloc'd mapped memory has the same address on the GPU
  InitHeader();
}

KvBuffer::KvBuffer(std::shared_ptr<const Model> model, size_t capacity, void* host, void* device, size_t bytes)
    : model_{std::move(model)}, capacity_{capacity} {
  Plan();
  if (!host) throw std::runtime_error("KvBuffer: memory is null");
  if (bytes < bytes_)
    throw std::runtime_error("KvBuffer: memory holds " + std::to_string(bytes) + " bytes, the layout needs " +
                             std::to_string(bytes_));
  host_ = static_cast<uint8_t*>(host);
  device_ = static_cast<uint8_t*>(device ? device : host);
  BufferHeader header;
  std::memcpy(&header, host_, sizeof(header));
  if (std::memcmp(header.magic, kBufferMagic, sizeof(kBufferMagic)) == 0) {
    if (header.version != kBufferVersion || header.fingerprint != fingerprint_ || header.capacity != capacity_)
      throw std::runtime_error("KvBuffer: the memory holds a buffer made for a different model or capacity");
  } else {
    InitHeader();
  }
}

KvBuffer::~KvBuffer() {
  if (allocator_ && host_) allocator_->Free(host_);
}

void KvBuffer::Plan() {
  auto plan = MakePlan(*model_, capacity_);
  regions_ = std::move(plan.regions);
  tokens_offset_ = plan.tokens_offset;
  logits_offset_ = plan.logits_offset;
  logits_capacity_ = plan.logits_capacity;
  bytes_ = plan.bytes;
  fingerprint_ = plan.fingerprint;
  memory_info_ = &HostAccessibleAllocator(*model_).GetInfo();
}

void KvBuffer::InitHeader() {
  BufferHeader header{};
  std::memcpy(header.magic, kBufferMagic, sizeof(kBufferMagic));
  header.version = kBufferVersion;
  header.capacity = capacity_;
  header.fingerprint = fingerprint_;
  std::memcpy(host_, &header, sizeof(header));
}

size_t KvBuffer::ExportedTokens() const { return reinterpret_cast<const BufferHeader*>(host_)->exported_tokens; }

size_t KvBuffer::ExportedLogits() const { return reinterpret_cast<const BufferHeader*>(host_)->exported_logits; }

void KvBuffer::SetExported(size_t tokens, size_t logits) {
  auto* header = reinterpret_cast<BufferHeader*>(host_);
  header->exported_tokens = tokens;
  header->exported_logits = logits;
}

const KvBufferRegion& KvBuffer::Region(const std::string& name) const {
  for (const auto& r : regions_)
    if (r.name == name) return r;
  throw std::runtime_error("KvBuffer: no region for " + name);
}

std::unique_ptr<OrtValue> KvBuffer::WrapRegion(const std::string& name, std::span<const int64_t> shape,
                                               ONNXTensorElementDataType type) const {
  const auto& region = Region(name);
  if (type != region.type || !std::equal(shape.begin(), shape.end(), region.shape.begin(), region.shape.end())) {
    std::string have, want;
    for (auto d : shape) have += std::to_string(d) + ",";
    for (auto d : region.shape) want += std::to_string(d) + ",";
    throw std::runtime_error("KvBuffer: " + name + " is [" + have + "] in this generator but [" + want +
                             "] in the buffer; the decode max_length must equal the buffer capacity (" +
                             std::to_string(capacity_) + ")");
  }
  return OrtValue::CreateTensor(*memory_info_, device_ + region.offset, region.bytes, shape, type);
}

KvMirrorRange KvMirrorRangeFor(const KvMirrorSource& source, size_t capacity, size_t start, size_t end) {
  const uint64_t rb = source.row_bytes;
  if (source.kind == KvBufferRegion::Kind::State) return {0, 0, rb, 1, rb, rb};
  if (end <= start) return {};
  // [1, heads, rows, head_size]: the window of every head, one strided copy.
  return {start * rb, start * rb, (end - start) * rb, source.heads, source.capacity * rb, capacity * rb};
}

void CopyKvRows(KvBuffer& buffer, const std::vector<KvMirrorSource>& sources, size_t length, DeviceInterface& device,
                bool to_buffer) {
  const bool host = device.GetType() == DeviceType::CPU || device.IsHostAccessible();
  for (const auto& source : sources) {
    auto* tensor = static_cast<uint8_t*>(source.value->GetTensorMutableRawData());
    const auto& region = buffer.Region(source.name);
    if (tensor == buffer.Device() + region.offset) continue;  // The generator's cache is this region
    const auto range = KvMirrorRangeFor(source, buffer.Capacity(), 0, length);
    ForEachKvRow(range, tensor, buffer.Host() + region.offset, [&](uint8_t* t, uint8_t* b) {
      if (host)
        to_buffer ? std::memcpy(b, t, range.width) : std::memcpy(t, b, range.width);
      else if (to_buffer)
        device.CopyDeviceToHost(b, t, range.width);
      else
        device.CopyHostToDevice(t, b, range.width);
    });
  }
}

void KvBuffer::ValidateSources(const std::vector<KvMirrorSource>& sources) const {
  if (sources.size() != regions_.size())
    throw std::runtime_error("KvBuffer: the generator's cache and state tensors do not match the buffer layout");
  for (const auto& source : sources) {
    const auto& region = Region(source.name);
    bool match = region.kind == source.kind;
    if (match && region.kind == KvBufferRegion::Kind::State) {
      match = region.bytes == source.row_bytes;
    } else if (match) {
      const size_t region_heads = static_cast<size_t>(region.shape[1]);
      match = region_heads != 0 && region_heads == source.heads &&
              region.bytes / static_cast<size_t>(region.shape[2]) / region_heads == source.row_bytes;
    }
    if (!match) throw std::runtime_error("KvBuffer: " + source.name + " does not match the buffer layout");
  }
}

KvMirror::KvMirror(State& state, std::shared_ptr<KvBuffer> buffer, std::vector<KvMirrorSource> sources)
    : state_{state}, buffer_{std::move(buffer)}, sources_{std::move(sources)} {
  buffer_->ValidateSources(sources_);
  table_.assign((sizeof(KvMirrorTableHeader) + sources_.size() * sizeof(KvMirrorEntry)) / sizeof(uint64_t), 0);
  auto* header = Header();
  header->magic = kKvMirrorMagic;
  header->version = kKvMirrorVersion;
  header->entry_count = static_cast<uint32_t>(sources_.size());
  for (size_t i = 0; i < sources_.size(); ++i) {
    has_state_ = has_state_ || sources_[i].kind == KvBufferRegion::Kind::State;
    Entries()[i].device_base = sources_[i].value->GetTensorMutableRawData();
    Entries()[i].host_base = buffer_->Host() + buffer_->Region(sources_[i].name).offset;
  }

  const auto type = KvDevice(state_.model_).GetType();
  if (type == DeviceType::AMDGPU) {
    ep_copies_ = true;
    char hex[32];
    snprintf(hex, sizeof(hex), "%llx", static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(table_.data())));
    state_.SetRunOption("hipdnn_ep.kv_mirror", hex);
  } else if (type != DeviceType::CPU) {
    throw std::runtime_error("SetKvMirror is supported on the AMDGPU and CPU providers, not " + to_string(type));
  }
}

KvMirror::~KvMirror() {
  if (ep_copies_) {
    try {
      state_.SetRunOption("hipdnn_ep.kv_mirror", "0");
    } catch (...) {
    }
  }
}

void KvMirror::BeforeRun(size_t start, size_t end) {
  const size_t capacity = buffer_->Capacity();
  if (start > end || end > capacity)
    throw std::runtime_error("KV mirror: positions [" + std::to_string(start) + ", " + std::to_string(end) +
                             ") do not fit the buffer capacity " + std::to_string(capacity));
  const bool more_chunks = end < target_length_;
  const bool copy_state = has_state_ && !more_chunks;
  std::vector<KvMirrorSource> current;
  if (copy_state) {
    // State tensors that swap with their past each step move between runs; take their current addresses.
    state_.GetKvHandoff().CollectSources(current);
    if (current.size() != sources_.size())
      throw std::runtime_error("KV mirror: the generator's cache and state tensors changed");
  }
  for (size_t i = 0; i < sources_.size(); ++i) {
    auto& entry = Entries()[i];
    entry.copied = 0;
    if (sources_[i].kind != KvBufferRegion::Kind::State) {
      entry.range = KvMirrorRangeFor(sources_[i], capacity, start, end);
    } else if (!copy_state) {
      entry.range = {};  // A later chunk overwrites the state
    } else {
      sources_[i].value = current[i].value;
      entry.device_base = current[i].value->GetTensorMutableRawData();
      entry.range = KvMirrorRangeFor(sources_[i], capacity, start, end);
    }
  }
  covered_ = std::min(covered_, start);  // Rows from `start` on are rewritten
  run_start_ = start;
  run_end_ = end;
  state_end_ = copy_state ? end : 0;
  state_length_ = 0;
  auto* header = Header();
  header->flags = more_chunks ? kKvMirrorMoreChunks : 0;
  header->active = 1;
}

void KvMirror::AfterRun() {
  Header()->active = 0;
  bool kv_copied = true;
  bool state_copied = state_end_ != 0;
  for (size_t i = 0; i < sources_.size(); ++i) {
    const auto& entry = Entries()[i];
    const auto& range = entry.range;
    if (!ep_copies_) {
      ForEachKvRow(range, entry.device_base, entry.host_base,
                   [&](uint8_t* src, uint8_t* dst) { std::memcpy(dst, src, range.width); });
    } else if (range.width != 0 && range.height != 0 && !entry.copied) {
      // No hooked op wrote this tensor (another op type, or another provider): the KV rows count
      // as missing, and the export copies the state itself.
      (sources_[i].kind == KvBufferRegion::Kind::State ? state_copied : kv_copied) = false;
    }
  }
  // A run without kKvMirrorMoreChunks returns after every copy has landed.
  if (kv_copied && covered_ == run_start_) covered_ = run_end_;
  state_length_ = state_copied ? state_end_ : 0;
}

}  // namespace Generators
