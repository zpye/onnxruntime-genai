// Copyright(C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// Request handoff through a KvBuffer (models/kv_mirror.h): the KV and the recurrent and conv state
// travel in the buffer's regions, the tokens and the pending logits after them.

#include "generators.h"
#include "search.h"
#include "models/model.h"
#include "decoding/standard_decoding_strategy.h"
#include "models/kv_mirror.h"

#include <cstring>

namespace Generators {

static void CheckHandoff(const Generator& g, const DecodingStrategy* strategy, const KvBuffer& buffer,
                         const char* what) {
  const auto& params = *g.state_->params_;
  if (params.search.batch_size != 1 || params.search.num_beams != 1)
    throw std::runtime_error(std::string(what) + " requires batch_size 1 and num_beams 1");
  if (g.guidance_logits_processor_)
    throw std::runtime_error(std::string(what) + " does not support guidance");
  if (!dynamic_cast<const StandardDecodingStrategy*>(strategy))
    throw std::runtime_error(std::string(what) + " supports standard decoding only");
  const auto& window = g.model_->config_->model.decoder.sliding_window;
  if (window && window->slide_inputs)
    throw std::runtime_error(std::string(what) + " does not support windowed position inputs");
  if (&buffer.GetModel() != g.model_.get())
    throw std::runtime_error(std::string(what) + ": the buffer was made for a different model");
}

static std::vector<KvMirrorSource> StateSources(const std::vector<KvMirrorSource>& sources) {
  std::vector<KvMirrorSource> state;
  for (const auto& source : sources)
    if (source.kind == KvBufferRegion::Kind::State) state.push_back(source);
  return state;
}

void Generator::SetKvMirror(std::shared_ptr<KvBuffer> buffer) {
  if (buffer) CheckHandoff(*this, strategy_.get(), *buffer, "SetKvMirror");
  state_->SetKvMirror(std::move(buffer));
}

void Generator::ExportStateToKvBuffer(KvBuffer& buffer) {
  CheckHandoff(*this, strategy_.get(), buffer, "ExportStateToKvBuffer");
  if (!computed_logits_)
    throw std::runtime_error("ExportStateToKvBuffer needs pending logits: call it after AppendTokens");
  const size_t length = static_cast<size_t>(search_->GetSequenceLength());
  if (length > buffer.Capacity())
    throw std::runtime_error("ExportStateToKvBuffer: " + std::to_string(length) + " tokens exceed the buffer capacity " +
                             std::to_string(buffer.Capacity()));
  auto logits = search_->GetLogits();
  if (logits.size() != buffer.LogitsCapacity())
    throw std::runtime_error("ExportStateToKvBuffer: the model's logits have " + std::to_string(logits.size()) +
                             " entries, the buffer holds vocab_size " + std::to_string(buffer.LogitsCapacity()));

  std::vector<KvMirrorSource> sources;
  state_->GetKvHandoff().CollectSources(sources);
  if (auto* mirror = state_->GetKvMirror()) {
    if (&mirror->Buffer() != &buffer)
      throw std::runtime_error("ExportStateToKvBuffer: the generator mirrors into a different buffer");
    if (mirror->Covered() < length)
      throw std::runtime_error("ExportStateToKvBuffer: the KV mirror covers " + std::to_string(mirror->Covered()) +
                               " of " + std::to_string(length) +
                               " tokens; turn it on before the prompt, and on the AMDGPU provider create the "
                               "model with the provider option kv_mirror=1");
    // The mirror copied the state in the last run of the prompt; copy it now if the generator
    // has run since, or the regions were never filled.
    if (mirror->StateLength() != length)
      CopyKvRows(buffer, StateSources(sources), length, *model_->p_device_kvcache_, true);
  } else {
    // No mirror: copy the KV and state now, in one pass at the end of prefill.
    buffer.ValidateSources(sources);
    CopyKvRows(buffer, sources, length, *model_->p_device_kvcache_, true);
  }

  buffer.SetExported(0, 0);
  auto tokens = search_->GetSequence(0).CopyDeviceToCpu();
  std::memcpy(buffer.Tokens(), tokens.data(), length * sizeof(int32_t));
  auto logits_cpu = logits.CopyDeviceToCpu();
  std::memcpy(buffer.Logits(), logits_cpu.data(), logits_cpu.size() * sizeof(float));
  buffer.SetExported(length, logits_cpu.size());
}

void Generator::ImportStateFromKvBuffer(KvBuffer& buffer) {
  ThrowErrorIfSessionTerminated(state_->session_terminated_);
  CheckHandoff(*this, strategy_.get(), buffer, "ImportStateFromKvBuffer");
  if (state_->GetKvMirror())
    throw std::runtime_error("ImportStateFromKvBuffer: disable the active KV mirror before replacing the request");
  const size_t length = buffer.ExportedTokens();
  if (length == 0) throw std::runtime_error("ImportStateFromKvBuffer: the buffer holds no exported state");
  const size_t vocab = buffer.ExportedLogits();
  if (length > buffer.Capacity() || vocab != buffer.LogitsCapacity())
    throw std::runtime_error("ImportStateFromKvBuffer: invalid exported token or logit count");
  if (length > static_cast<size_t>(state_->params_->search.max_length))
    throw std::runtime_error("ImportStateFromKvBuffer: " + std::to_string(length) + " tokens exceed max_length " +
                             std::to_string(state_->params_->search.max_length));
  // Check cache support and layout before priming or replacing a running request.
  const auto handoff = state_->GetKvHandoff();
  std::vector<KvMirrorSource> sources;
  handoff.CollectSources(sources);
  buffer.ValidateSources(sources);
  const int32_t* tokens = buffer.Tokens();

  // The first run allocates the state buffers and settles one-time setup (extra inputs, the
  // first-update paths of position ids and masks), so run one token on a fresh generator; the
  // import then overwrites everything that run produced.
  if (search_->GetSequenceLength() == 0) {
    // Restore position 0 even if priming throws. The caller can wrap the same
    // allocation in more than one KvBuffer.
    struct RestoreRows {
      std::vector<std::pair<uint8_t*, std::vector<uint8_t>>> rows;
      ~RestoreRows() {
        for (auto& [p, bytes] : rows) std::memcpy(p, bytes.data(), bytes.size());
      }
    } saved;
    if (state_->kv_buffer_ && state_->kv_buffer_->Host() == buffer.Host()) {
      for (const auto& source : sources) {
        if (source.kind == KvBufferRegion::Kind::State) continue;
        const auto range = KvMirrorRangeFor(source, buffer.Capacity(), 0, 1);
        uint8_t* region = buffer.Host() + buffer.Region(source.name).offset;
        for (uint64_t row = 0; row < range.height; ++row) {
          uint8_t* p = region + range.dst_offset + row * range.dst_pitch;
          saved.rows.emplace_back(p, std::vector<uint8_t>(p, p + range.width));
        }
      }
    }
    int32_t first = tokens[0];
    AppendTokens(cpu_span<const int32_t>{&first, 1});
    // Recurrent buffers can swap during a forward.
    sources.clear();
    handoff.CollectSources(sources);
  }

  search_->RewindTo(0);
  auto tokens_device = AllocateInputIdsOnDevice(cpu_span<const int32_t>{tokens, length});
  search_->AppendTokens(tokens_device);
  handoff.PrepareImport(tokens_device);

  // CopyKvRows skips the cache tensors that are the buffer's own regions; the state
  // is always copied into the generator's tensors.
  CopyKvRows(buffer, sources, length, *model_->p_device_kvcache_, false);

  auto logits = state_->params_->p_device->Allocate<float>(vocab);
  std::memcpy(logits.CpuSpan().data(), buffer.Logits(), vocab * sizeof(float));
  logits.CopyCpuToDevice();
  SetLogits(logits);
  rope_cache_length_ = static_cast<int>(length);
  strategy_->Reset();
  last_action_ = Action::standard;
}

}  // namespace Generators
