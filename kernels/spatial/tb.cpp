// Testbench for SpatialDecode: one decode token through the whole model in
// one kernel call, checked against the src/cpu operator chain on the same
// input and cache. Checked: the residual stream after every layer and the
// ln_f output (debug port), the new KV-cache row of every layer, and the
// chosen token and its logit. Cases:
//   * decode0: the first decode step of "The FPGA is" (token 257 at position
//     5, cache rows 0..4 from Hugging Face); also reported against Hugging Face;
//   * pos0: first token of the prompt, empty cache;
//   * rand_pos300: 300 cached rows of random K/V (many rows over 3 K/V ports).
#include <cstring>

#include "../../data/golden_loader.h"
#include "../../src/common/config.h"
#include "../../src/cpu/ops.h"
#include "../common/tb_util.h"
#include "host_spatial.h"

DEFINE_string(bitstream, "", "path to bitstream (.xo / .xclbin); empty = software simulation");
DEFINE_bool(rtl_quick, false, "only the decode0 case (RTL co-simulation)");

using namespace gpt2;

struct CpuRef {
  std::vector<float> res[kL];  // residual stream after each layer
  std::vector<float> lnf;
  std::vector<float> krow[kL], vrow[kL];
  int token = -1;
  float logit = 0.0f;
};

// src/cpu reference of one decode step; kc/vc: (L, maxT, C), updated in place.
static CpuRef cpu_step(const Weights& w, int token, int pos, std::vector<float>& kc,
                       std::vector<float>& vc) {
  CpuRef r;
  std::vector<float> x(kC), h(kC), qkv(kC3), a(kC), t(kC), u(kC4), gl(kC4);
  encoder_forward(x.data(), &token, 1, pos, w.wte, w.wpe, kC);
  for (int l = 0; l < kSpL; ++l) {
    float* kl = kc.data() + (size_t)l * kMaxT * kC;
    float* vl = vc.data() + (size_t)l * kMaxT * kC;
    layernorm_forward(h.data(), x.data(), w.l_ln1w(l), w.l_ln1b(l), 1, kC);
    matmul_forward(qkv.data(), h.data(), w.l_qkvw(l), w.l_qkvb(l), 1, kC, kC3);
    kv_cache_write(kl, vl, qkv.data(), 1, pos, kC);
    attention_forward(a.data(), qkv.data(), kl, vl, 1, pos, kC, kNH);
    matmul_forward(t.data(), a.data(), w.l_attprojw(l), w.l_attprojb(l), 1, kC, kC);
    residual_forward(x.data(), x.data(), t.data(), kC);
    layernorm_forward(h.data(), x.data(), w.l_ln2w(l), w.l_ln2b(l), 1, kC);
    matmul_forward(u.data(), h.data(), w.l_fcw(l), w.l_fcb(l), 1, kC, kC4);
    gelu_forward(gl.data(), u.data(), kC4);
    matmul_forward(t.data(), gl.data(), w.l_fcprojw(l), w.l_fcprojb(l), 1, kC4, kC);
    residual_forward(x.data(), x.data(), t.data(), kC);
    r.res[l] = x;
    r.krow[l].assign(kl + (size_t)pos * kC, kl + (size_t)(pos + 1) * kC);
    r.vrow[l].assign(vl + (size_t)pos * kC, vl + (size_t)(pos + 1) * kC);
  }
  r.lnf.resize(kC);
  layernorm_forward(r.lnf.data(), x.data(), w.lnfw, w.lnfb, 1, kC);
  if (kSpLm) {
    std::vector<float> logits(kV);
    lm_head_forward(logits.data(), r.lnf.data(), w.wte, kC, kV);
    r.token = argmax(logits.data(), kV);
    r.logit = logits[r.token];
  }
  return r;
}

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

// Runs one case: cache rows 0..pos-1 given in CPU layout (L, maxT, C).
static void run_case(TbReport& rep, const std::string& name, const Weights& w, Device& d,
                     int token, int pos, std::vector<float> kc, std::vector<float> vc,
                     bool hf = false) {
  for (int l = 0; l < kL; ++l) {
    spatial_kv_put(d.k, l, kc.data() + (size_t)l * kMaxT * kC, 0, pos);
    spatial_kv_put(d.v, l, vc.data() + (size_t)l * kMaxT * kC, 0, pos);
  }
  std::vector<float> x(kC);
  encoder_forward(x.data(), &token, 1, pos, w.wte, w.wpe, kC);  // host: table lookup
  spatial_set_x(d.io, x.data());
  const double us =
      tapa::invoke(SpatialDecode, FLAGS_bitstream,
                   tapa::read_only_mmaps<float, kSpPorts>(d.w).reinterpret<float_v16>(),
                   tapa::read_write_mmap<float>(d.k[0]).reinterpret<float_v16>(),
                   tapa::read_write_mmap<float>(d.k[1]).reinterpret<float_v16>(),
                   tapa::read_write_mmap<float>(d.k[2]).reinterpret<float_v16>(),
                   tapa::read_write_mmap<float>(d.v[0]).reinterpret<float_v16>(),
                   tapa::read_write_mmap<float>(d.v[1]).reinterpret<float_v16>(),
                   tapa::read_write_mmap<float>(d.v[2]).reinterpret<float_v16>(),
                   tapa::read_write_mmap<float>(d.io).reinterpret<float_v16>(),
                   tapa::write_only_mmap<float>(d.dbg).reinterpret<float_v16>(), pos) *
      1e-3;
  const CpuRef r = cpu_step(w, token, pos, kc, vc);
  const float* res = d.io.data() + (size_t)kIoResult * 16;
  const int got_tok = (int)res[0];
  std::printf("%s: token %d at position %d (%.0f us): kernel -> %d (logit %.6f), cpu -> %d "
              "(logit %.6f)\n", name.c_str(), token, pos, us, got_tok, res[1], r.token, r.logit);
  for (int l = 0; l < kSpL; ++l) {
    char n[48];
    std::snprintf(n, sizeof n, "%s l%02d_res2", name.c_str(), l);
    rep.check(n, d.dbg.data() + (size_t)l * kC, r.res[l].data(), kC);
    if (hf) rep.info(n, d.dbg.data() + (size_t)l * kC, golden::act(l, "res2"));
  }
  rep.check(name + " lnf", d.dbg.data() + (size_t)kL * kC, r.lnf.data(), kC);
  std::vector<float> kr(kC * (pos + 1)), vr(kC * (pos + 1));
  for (int l = 0; l < kSpL; ++l) {
    spatial_kv_get(d.k, l, kr.data(), pos, 1);
    spatial_kv_get(d.v, l, vr.data(), pos, 1);
    char n[48];
    std::snprintf(n, sizeof n, "%s l%02d_kv", name.c_str(), l);
    std::vector<float> got(kr.begin() + (size_t)pos * kC, kr.begin() + (size_t)(pos + 1) * kC);
    got.insert(got.end(), vr.begin() + (size_t)pos * kC, vr.begin() + (size_t)(pos + 1) * kC);
    std::vector<float> ref = r.krow[l];
    ref.insert(ref.end(), r.vrow[l].begin(), r.vrow[l].end());
    rep.check(n, got.data(), ref.data(), 2 * kC);
  }
  if (kSpLm) {
    rep.expect(name + " token", got_tok == r.token);
    rep.check(name + " logit", &res[1], &r.logit, 1);
  }
}

int main(int argc, char** argv) {
  gflags::ParseCommandLineFlags(&argc, &argv, true);
  std::printf("SpatialDecode: %d weight ports / PEs, K and V on %d ports each, %d layers%s, "
              "mode: %s\n", kSpPorts, kKvGroups, kSpL, kSpLm ? " + LM head" : "", run_mode());
  TbReport rep("spatial");
  Weights w;
  load_gpt2_weights(w, default_model_dir() + "/gpt2_124M.bin");
  Device d(w);
  const size_t cache = (size_t)kL * kMaxT * kC;

  {  // first decode step of the golden run
    const int pos = (int)golden::decode0_info("position");
    const int token = (int)golden::decode0_info("input_token");
    std::vector<float> kc(cache, 0.0f), vc(cache, 0.0f);
    for (int l = 0; l < kL; ++l) {
      auto gk = golden::act(l, "k"), gv = golden::act(l, "v");
      std::memcpy(kc.data() + (size_t)l * kMaxT * kC, gk.data(), (size_t)pos * kC * 4);
      std::memcpy(vc.data() + (size_t)l * kMaxT * kC, gv.data(), (size_t)pos * kC * 4);
    }
    run_case(rep, "decode0", w, d, token, pos, kc, vc, true);
  }
  if (FLAGS_rtl_quick) return rep.finish();
  {  // first prompt token, empty cache
    std::vector<float> kc(cache, 0.0f), vc(cache, 0.0f);
    run_case(rep, "pos0", w, d, golden::i32("prompt_ids.i32")[0], 0, kc, vc);
  }
  {  // many cached rows
    const int pos = 300;
    std::vector<float> kc(cache, 0.0f), vc(cache, 0.0f);
    for (int l = 0; l < kL; ++l) {
      auto kr = random_vec((size_t)pos * kC, -2, 2, 70 + l);
      auto vr = random_vec((size_t)pos * kC, -2, 2, 90 + l);
      std::memcpy(kc.data() + (size_t)l * kMaxT * kC, kr.data(), kr.size() * 4);
      std::memcpy(vc.data() + (size_t)l * kMaxT * kC, vr.data(), vr.size() * 4);
    }
    run_case(rep, "rand_pos300", w, d, 1000, pos, kc, vc);
  }
  return rep.finish();
}
