// Host program for the spatial decode kernel (kernels/spatial): GPT-2 (124M)
// greedy decoding with one kernel call per token (built by `make -C
// src/spatial` into build/bin/spatial_main).
//
//   spatial_main [--bitstream=FILE] [--prompt=FILE.i32] [--n=32]
//                [--check] [--expect=FILE.i32]
//
// --bitstream selects the backend: none = TAPA software simulation, .xo = TAPA
// RTL co-simulation, .xclbin = the U55C board through XRT. On the board the
// weights, parameters and KV cache are copied to HBM once and stay there; per
// token only the input vector (3 KB) goes down and the result word comes back.
//
// The prompt is fed one token at a time (decode path, filling the KV cache),
// then n tokens are generated greedily. Embedding lookup and tokenization run
// on the host. --check compares the generated IDs with data/output_ids.i32,
// --expect with any ID file.
#include <gflags/gflags.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <xrt/xrt_bo.h>
#include <xrt/xrt_device.h>
#include <xrt/xrt_kernel.h>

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
DEFINE_int32(timeout_ms, 10000, "board: a kernel call longer than this is reported as hung");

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

// The kernel on the board: one buffer per kernel argument, in its HBM bank
// (src link: kernels/spatial/link.ini), filled once from the packed host copy.
struct Board {
  xrt::device dev;
  xrt::kernel krn;
  std::vector<xrt::bo> bufs;  // kernel arguments 0..31 (w_0..w_23, kc0..2, vc0..2, io, dbg)
  xrt::run run;
  double kernel_ms = 0;  // total time in kernel calls (launch to done)

  Board(const std::string& xclbin, Device& d) : dev(0) {
    krn = xrt::kernel(dev, dev.load_xclbin(xclbin), "SpatialDecode",
                      xrt::kernel::cu_access_mode::exclusive);  // allows register reads (hang report)
    std::vector<std::pair<void*, size_t>> host;  // in argument order
    for (auto& b : d.w) host.push_back({b.data(), b.size() * 4});
    for (auto& b : d.k) host.push_back({b.data(), b.size() * 4});
    for (auto& b : d.v) host.push_back({b.data(), b.size() * 4});
    host.push_back({d.io.data(), d.io.size() * 4});
    host.push_back({d.dbg.data(), d.dbg.size() * 4});
    run = xrt::run(krn);
    for (int i = 0; i < (int)host.size(); ++i) {
      bufs.emplace_back(dev, host[i].second, krn.group_id(i));
      bufs[i].write(host[i].first);
      bufs[i].sync(XCL_BO_SYNC_BO_TO_DEVICE);
      run.set_arg(i, bufs[i]);
    }
  }

  // A call that does not finish: read the debug buffer (residual stream after
  // each layer, then ln_f; zero until written) to see how far the kernel got.
  void report_hang(int pos) {
    xrt::bo& dbg = bufs[kSpPorts + 2 * kKvGroups + 1];
    std::vector<float> v((size_t)kDbgWords * 16);
    dbg.sync(XCL_BO_SYNC_BO_FROM_DEVICE);
    dbg.read(v.data());
    std::fprintf(stderr, "[spatial] board: kernel call at pos %d did not finish in %d ms\n", pos,
                 FLAGS_timeout_ms);
    const uint32_t ctrl = krn.read_register(0x00);  // ap_ctrl: start 1, done 2, idle 4, ready 8
    std::fprintf(stderr, "  ap_ctrl = 0x%x (start %d done %d idle %d ready %d)\n", ctrl, ctrl & 1,
                 (ctrl >> 1) & 1, (ctrl >> 2) & 1, (ctrl >> 3) & 1);
    // buffer addresses the kernel received (64-bit args, 12-byte stride from 0x10)
    for (int i = 0; i < (int)bufs.size(); ++i) {
      const uint32_t off = 0x10 + 12 * i;
      const uint64_t reg = krn.read_register(off) | ((uint64_t)krn.read_register(off + 4) << 32);
      if (reg != bufs[i].address())
        std::fprintf(stderr, "  arg %d: register 0x%lx != buffer 0x%lx\n", i, (unsigned long)reg,
                     (unsigned long)bufs[i].address());
    }
    std::fprintf(stderr, "  cur_pos register = %u, buffer 0 at 0x%lx\n", krn.read_register(0x10 + 12 * (int)bufs.size()),
                 (unsigned long)bufs[0].address());
    // KV cache row pos of layer 0 (written by SpAttnKv after the QKV GEMV)
    for (int g = 0; g < 2 * kKvGroups; ++g) {
      xrt::bo& b = bufs[kSpPorts + g];
      const size_t off = (size_t)pos * kGroupWords * 64;
      std::vector<float> r(kGroupWords * 16);
      b.sync(XCL_BO_SYNC_BO_FROM_DEVICE, r.size() * 4, off);
      b.read(r.data(), r.size() * 4, off);
      int nz = 0;
      for (float f : r) nz += f != 0.0f;
      std::fprintf(stderr, "  %s%d row %d (layer 0): %d / %zu nonzero\n", g < kKvGroups ? "k" : "v",
                   g % kKvGroups, pos, nz, r.size());
    }
    for (int l = 0; l <= kKL; ++l) {
      int nz = 0;
      for (int i = 0; i < kCWords * 16; ++i) nz += v[(size_t)l * kCWords * 16 + i] != 0.0f;
      std::fprintf(stderr, "  dbg %s: %d / %d nonzero\n",
                   l < kKL ? ("layer " + std::to_string(l)).c_str() : "ln_f", nz, kCWords * 16);
    }
  }

  // x (the first kCWords words of io) down, kernel call, result word back.
  int step(const aligned_vector<float>& io, int pos) {
    xrt::bo& b = bufs[kSpPorts + 2 * kKvGroups];
    b.write(io.data(), (size_t)kCWords * 64, 0);
    b.sync(XCL_BO_SYNC_BO_TO_DEVICE, (size_t)kCWords * 64, 0);
    Timer t;
    run.set_arg(kSpPorts + 2 * kKvGroups + 2, pos);
    run.start();
    if (run.wait(std::chrono::milliseconds(FLAGS_timeout_ms)) != ERT_CMD_STATE_COMPLETED) {
      report_hang(pos);
      std::exit(3);
    }
    kernel_ms += t.ms();
    float r[16];
    b.sync(XCL_BO_SYNC_BO_FROM_DEVICE, 64, (size_t)kIoResult * 64);
    b.read(r, 64, (size_t)kIoResult * 64);
    return (int)r[0];
  }
};
static Board* board = nullptr;  // set when --bitstream is an .xclbin

static bool is_xclbin(const std::string& f) {
  return f.size() > 7 && f.compare(f.size() - 7, 7, ".xclbin") == 0;
}

// One decode step: token at position pos. Returns the argmax next token.
static int step(const Weights& w, Device& d, int token, int pos) {
  std::vector<float> x(kC);
  encoder_forward(x.data(), &token, 1, pos, w.wte, w.wpe, kC);  // host: table lookup
  spatial_set_x(d.io, x.data());
  if (board) return board->step(d.io, pos);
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
  if (is_xclbin(FLAGS_bitstream)) {
    t.reset();
    board = new Board(FLAGS_bitstream, d);
    std::printf("[spatial] board: loaded %s, weights + KV cache in HBM in %.0f ms\n",
                FLAGS_bitstream.c_str(), t.ms());
  }
  const char* mode = board ? "hardware" : FLAGS_bitstream.empty() ? "software-simulation" : "rtl-cosim";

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
    std::printf("@done %s\n", mode);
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
  std::printf("[spatial] wall time (%s): prompt %.1f ms (%zu tokens), generation %.1f ms (%d tokens)\n",
              mode, prompt_ms, prompt.size(), gen_ms, FLAGS_n - 1);
  if (board) {
    const int calls = (int)prompt.size() + FLAGS_n - 1;
    std::printf("[spatial] board: %.1f tokens/s generation; kernel %.3f ms per call (%d calls)\n",
                (FLAGS_n - 1) / (gen_ms / 1000), board->kernel_ms / calls, calls);
  }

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
