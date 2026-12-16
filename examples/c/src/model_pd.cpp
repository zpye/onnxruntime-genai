// Copyright(C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.
//
// Prefill/decode handoff through a KV buffer, in one process, on the AMDGPU provider.
//
// The decode generator's KV cache is an OgaKvBuffer (host memory mapped into the device). The
// prefill generator keeps its KV in device memory and copies each run's new KV rows into the
// buffer while it runs, so after the prompt only the small remaining state (tokens, logits,
// recurrent and conv state) is handed over before decode starts.
//
// Usage: model_pd <model_dir> [--prompt TEXT | --prompt-tokens N] [--new-tokens N] [--no-mirror] [--check]
//   --prompt-tokens N  A synthetic prompt of N tokens (default 128).
//   --new-tokens N     Tokens to generate (default 32).
//   --no-mirror        Copy the KV into the buffer once at the end of prefill instead.
//   --check            Compare the tokens with a single generator that runs without a handoff.

#include <chrono>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

#include "ort_genai.h"

namespace {

using Clock = std::chrono::steady_clock;

double Ms(Clock::time_point a, Clock::time_point b) {
  return std::chrono::duration<double, std::milli>(b - a).count();
}

struct Args {
  std::string model_path;
  std::string prompt;
  size_t prompt_tokens{128};
  size_t new_tokens{32};
  bool mirror{true};
  bool check{};
};

bool ParseArgs(int argc, char** argv, Args& args) {
  if (argc < 2) return false;
  args.model_path = argv[1];
  for (int i = 2; i < argc; ++i) {
    const std::string a = argv[i];
    const bool has_value = i + 1 < argc;
    if (a == "--prompt" && has_value) {
      args.prompt = argv[++i];
    } else if (a == "--prompt-tokens" && has_value) {
      args.prompt_tokens = std::stoul(argv[++i]);
    } else if (a == "--new-tokens" && has_value) {
      args.new_tokens = std::stoul(argv[++i]);
    } else if (a == "--no-mirror") {
      args.mirror = false;
    } else if (a == "--check") {
      args.check = true;
    } else {
      return false;
    }
  }
  return args.new_tokens > 0;
}

std::vector<int32_t> PromptTokens(const OgaTokenizer& tokenizer, const Args& args) {
  std::string text = args.prompt;
  if (text.empty()) {
    while (text.size() < args.prompt_tokens * 8)
      text +=
          "The history of the river valley is told in layers of silt, each flood leaving a band of "
          "clay and sand that farmers read like the pages of a ledger. ";
  }
  auto sequences = OgaSequences::Create();
  tokenizer.Encode(text.c_str(), *sequences);
  std::vector<int32_t> tokens(sequences->SequenceData(0), sequences->SequenceData(0) + sequences->SequenceCount(0));
  if (args.prompt.empty()) {
    if (tokens.size() < args.prompt_tokens) throw std::runtime_error("synthetic prompt is too short");
    tokens.resize(args.prompt_tokens);
  }
  return tokens;
}

std::unique_ptr<OgaGenerator> CreateGenerator(const OgaModel& model, size_t capacity, OgaKvBuffer* buffer) {
  auto params = OgaGeneratorParams::Create(model);
  params->SetSearchOption("max_length", static_cast<double>(capacity));
  params->SetSearchOptionBool("do_sample", false);
  if (buffer) params->SetKvBuffer(*buffer);
  return OgaGenerator::Create(model, *params);
}

int32_t NextToken(OgaGenerator& generator) {
  generator.GenerateNextToken();
  return generator.GetNextTokens()[0];
}

int Run(const Args& args) {
  // The EP issues the mirror copies on a copy stream it creates only with this option.
  auto config = OgaConfig::Create(args.model_path.c_str());
  if (args.mirror) config->SetProviderOption("AMDGPU", "kv_mirror", "1");
  auto model = OgaModel::Create(*config);
  auto tokenizer = OgaTokenizer::Create(*model);
  const auto prompt = PromptTokens(*tokenizer, args);
  const size_t capacity = prompt.size() + args.new_tokens;

  auto buffer = OgaKvBuffer::Create(*model, capacity);
  std::printf("KV buffer: %.1f MB for %zu tokens\n", static_cast<double>(OgaKvBuffer::Size(*model, capacity)) / 1e6,
              capacity);

  // Both generators exist and the decode generator has run once before the prefill starts,
  // because the EP sizes its caches from the device memory left at the first run.
  auto decode = CreateGenerator(*model, capacity, buffer.get());
  auto prefill = CreateGenerator(*model, capacity, nullptr);
  decode->AppendTokens(prompt.data(), 1);
  if (args.mirror) prefill->SetKvMirror(buffer.get());

  const auto t0 = Clock::now();
  prefill->AppendTokens(prompt.data(), prompt.size());
  const auto t1 = Clock::now();
  prefill->ExportStateTo(*buffer);
  const auto t2 = Clock::now();
  decode->ImportStateFrom(*buffer);
  const auto t3 = Clock::now();
  std::vector<int32_t> tokens{NextToken(*decode)};  // Sampled from the handed-off logits
  const auto t4 = Clock::now();
  tokens.push_back(NextToken(*decode));  // The first decode run
  const auto t5 = Clock::now();
  while (tokens.size() < args.new_tokens) tokens.push_back(NextToken(*decode));
  const auto t6 = Clock::now();
  tokens.resize(args.new_tokens);

  std::printf("prompt %zu tokens, %s\n", prompt.size(),
              args.mirror ? "KV mirrored during prefill" : "KV copied at export");
  std::printf("prefill %.1f ms\n", Ms(t0, t1));
  std::printf("wait after prefill %.2f ms = export %.2f + import %.2f + first token %.2f\n", Ms(t1, t4), Ms(t1, t2),
              Ms(t2, t3), Ms(t3, t4));
  std::printf("token 2 at %.2f ms after prefill\n", Ms(t1, t5));
  std::printf("decode %zu tokens %.1f ms\n", tokens.size(), Ms(t3, t6));
  std::printf("output: %s\n", static_cast<const char*>(tokenizer->Decode(tokens.data(), tokens.size())));

  if (!args.check) return 0;
  decode.reset();
  prefill.reset();
  auto reference = CreateGenerator(*model, capacity, nullptr);
  reference->AppendTokens(prompt.data(), prompt.size());
  std::vector<int32_t> expected;
  while (expected.size() < tokens.size()) expected.push_back(NextToken(*reference));
  const bool match = tokens == expected;
  std::printf("check: %s\n", match ? "tokens match the single generator" : "MISMATCH");
  return match ? 0 : 1;
}

}  // namespace

int main(int argc, char** argv) {
  Args args;
  if (!ParseArgs(argc, argv, args)) {
    std::fprintf(stderr,
                 "Usage: %s <model_dir> [--prompt TEXT | --prompt-tokens N] [--new-tokens N] [--no-mirror] [--check]\n",
                 argv[0]);
    return -1;
  }
  int rc;
  try {
    rc = Run(args);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "Error: %s\n", e.what());
    rc = -1;
  }
  OgaShutdown();
  return rc;
}
