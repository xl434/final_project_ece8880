// Host program for the spatial decode kernel (kernels/spatial): GPT-2 (124M)
// greedy decoding with one kernel call per token (built by `make -C
// src/spatial` into build/bin/spatial_main).
//
//   spatial_main [--bitstream=FILE] [--prompt=FILE.i32] [--n=32]
//                [--check] [--expect=FILE.i32]
//
// The prompt is fed one token at a time (decode path, filling the KV cache),
// then n tokens are generated greedily. Embedding lookup and tokenization run
// on the host. --check compares the generated IDs with data/output_ids.i32,
// --expect with any ID file.
#include <gflags/gflags.h>

#include <cstdio>

#include "../../data/golden_loader.h"
#include "../../kernels/spatial/host_spatial.h"
#include "../common/tokenizer.h"
#include "../common/utils.h"
#include "../cpu/ops.h"

DEFINE_string(bitstream, "", "\"\" = software simulation, .xo = TAPA cosim, .xclbin = board");
DEFINE_string(prompt, "", "int32 prompt token-ID file (default data/prompt_ids.i32)");
DEFINE_int32(n, 32, "tokens to generate");
DEFINE_bool(check, false, "compare generated IDs with data/output_ids.i32");
DEFINE_string(expect, "", "int32 file of expected output IDs");
DEFINE_bool(stream, false, "print each token as it is produced (for demo.py)");

using namespace gpt2;

// Kernel buffers (built in place: tapa::aligned_allocator does not support
// copy-assignment of vectors).
struct Device {
  std::vector<aligned_vector<float>> w, k, v;
  aligned_vector<float> io, dbg;
  explicit Device(const Weights& wt)
      : w(pack_spatial_weights(wt)), k(kKvGroups), v(kKvGroups), io(pack_spatial_params(wt)),
        dbg((size_t)kDbgWords * 16, 0.0f) {
    for (auto& b : k) b.resize(spatial_kv_floats(), 0.0f);
    for (auto& b : v) b.resize(spatial_kv_floats(), 0.0f);
  }
};

// One decode step: token at position pos. Returns the argmax next token.
static int step(const Weights& w, Device& d, int token, int pos) {
  std::vector<float> x(kC);
  encoder_forward(x.data(), &token, 1, pos, w.wte, w.wpe, kC);  // host: table lookup
  spatial_set_x(d.io, x.data());
  tapa::invoke(SpatialDecode, FLAGS_bitstream,
               tapa::read_only_mmaps<float, kSpPorts>(d.w).reinterpret<float_v16>(),
               tapa::read_write_mmap<float>(d.k[0]).reinterpret<float_v16>(),
               tapa::read_write_mmap<float>(d.k[1]).reinterpret<float_v16>(),
               tapa::read_write_mmap<float>(d.k[2]).reinterpret<float_v16>(),
               tapa::read_write_mmap<float>(d.v[0]).reinterpret<float_v16>(),
               tapa::read_write_mmap<float>(d.v[1]).reinterpret<float_v16>(),
               tapa::read_write_mmap<float>(d.v[2]).reinterpret<float_v16>(),
               tapa::read_write_mmap<float>(d.io).reinterpret<float_v16>(),
               tapa::write_only_mmap<float>(d.dbg).reinterpret<float_v16>(), pos);
  return (int)d.io[(size_t)kIoResult * 16];
}

int main(int argc, char** argv) {
  gflags::ParseCommandLineFlags(&argc, &argv, true);
  std::printf("[spatial] mode: %s; %d weight ports, K/V on %d ports each\n",
              FLAGS_bitstream.empty() ? "software simulation" : FLAGS_bitstream.c_str(),
              kSpPorts, kKvGroups);
  Weights w;
  load_gpt2_weights(w, default_model_dir() + "/gpt2_124M.bin");
  Tokenizer tok;
  tok.load(default_model_dir() + "/gpt2_tokenizer.bin");
  const std::vector<int> prompt = FLAGS_prompt.empty() ? golden::i32("prompt_ids.i32")
                                                       : read_binary<int>(FLAGS_prompt);
  if ((int)prompt.size() + FLAGS_n > kMaxT) {
    std::fprintf(stderr, "prompt + n exceeds the %d-token context\n", kMaxT);
    return 2;
  }
  Timer t;
  Device d(w);
  std::printf("[spatial] packed weights in %.0f ms\n", t.ms());

  t.reset();
  int pos = 0, next = -1;
  if (FLAGS_stream) {
    // one line per token, flushed: "@tok <id> <ms since the prompt started>"
    for (int id : prompt) next = step(w, d, id, pos++);
    std::printf("@tok %d %.3f\n", next, t.ms());
    std::fflush(stdout);
    for (int i = 1; i < FLAGS_n; ++i) {
      next = step(w, d, next, pos++);
      std::printf("@tok %d %.3f\n", next, t.ms());
      std::fflush(stdout);
    }
    std::printf("@done %s\n", FLAGS_bitstream.empty() ? "software-simulation" : "hardware");
    return 0;
  }
  for (int id : prompt) next = step(w, d, id, pos++);
  const double prompt_ms = t.ms();
  std::vector<int> out{next};
  t.reset();
  while ((int)out.size() < FLAGS_n) {
    out.push_back(step(w, d, out.back(), pos++));
    std::printf("\r[spatial] generated %zu/%d", out.size(), FLAGS_n);
    std::fflush(stdout);
  }
  const double gen_ms = t.ms();
  std::printf("\noutput ids:");
  for (int id : out) std::printf(" %d", id);
  if (tok.ok()) std::printf("\n---\n%s%s\n---\n", tok.decode(prompt).c_str(), tok.decode(out).c_str());
  std::printf("[spatial] wall time: prompt %.1f ms (%zu tokens), generation %.1f ms (%d tokens) "
              "-- simulation time, not FPGA performance\n",
              prompt_ms, prompt.size(), gen_ms, FLAGS_n - 1);

  if (FLAGS_check || !FLAGS_expect.empty()) {
    const auto ref = FLAGS_expect.empty() ? golden::i32("output_ids.i32")
                                          : read_binary<int>(FLAGS_expect);
    int match = 0;
    const int n = std::min<int>(ref.size(), out.size());
    for (int i = 0; i < n; ++i) match += out[i] == ref[i];
    const bool ok = match == n && (FLAGS_prompt.empty() || !FLAGS_expect.empty());
    std::printf("token IDs vs golden: %d/%d match -> %s\n", match, n, ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
  }
  return 0;
}
