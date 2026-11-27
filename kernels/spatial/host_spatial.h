// Host-side layout helpers for the spatial decode kernel (kernel.h), shared by
// its testbench and src/spatial. Host code only (not compiled by HLS).
#ifndef GPT2_KERNEL_SPATIAL_HOST_H_
#define GPT2_KERNEL_SPATIAL_HOST_H_

#include <cstring>
#include <vector>

#include "../../src/common/weights.h"
#include "../common/host_pack.h"
#include "kernel.h"

namespace gpt2 {

// Weight matrix m of a token (kernel.h, execution order), and its valid rows.
inline const float* spatial_mat(const Weights& w, int m, int* oc_valid) {
  *oc_valid = mat_oc(m);
  if (m == 4 * kSpL) {
    *oc_valid = kV;  // LM head: padded vocabulary rows are zero
    return w.wte;
  }
  const int l = m / 4;
  switch (m % 4) {
    case 0: return w.l_qkvw(l);
    case 1: return w.l_attprojw(l);
    case 2: return w.l_fcw(l);
    default: return w.l_fcprojw(l);
  }
}

// All 49 matrices, packed per port in execution order.
inline std::vector<aligned_vector<float>> pack_spatial_weights(const Weights& w) {
  std::vector<aligned_vector<float>> out(kSpPorts);
  for (auto& v : out) v.reserve((size_t)kSpWordsPerPort * 16);
  for (int m = 0; m < kMats; ++m) {
    int valid;
    const float* W = spatial_mat(w, m, &valid);
    auto p = pack_gemv_weights(W, mat_oc(m), mat_c(m), kSpPorts, kSpRows, valid);
    for (int i = 0; i < kSpPorts; ++i) out[i].insert(out[i].end(), p[i].begin(), p[i].end());
  }
  return out;
}

// The io blob with every per-layer parameter filled in (kernel.h); the input
// vector (words 0..47) is set per token with spatial_set_x.
inline aligned_vector<float> pack_spatial_params(const Weights& w) {
  aligned_vector<float> io((size_t)kIoWords * 16, 0.0f);
  size_t o = (size_t)kCWords * 16;
  auto put = [&](const float* p, int n) {
    std::memcpy(io.data() + o, p, (size_t)n * 4);
    o += n;
  };
  for (int l = 0; l < kL; ++l) {
    put(w.l_ln1w(l), kC);
    put(w.l_ln1b(l), kC);
    put(w.l_qkvb(l), kC3);
    put(w.l_attprojb(l), kC);
    put(w.l_ln2w(l), kC);
    put(w.l_ln2b(l), kC);
    put(w.l_fcb(l), kC4);
    put(w.l_fcprojb(l), kC);
  }
  put(w.lnfw, kC);
  put(w.lnfb, kC);
  return io;
}

inline void spatial_set_x(aligned_vector<float>& io, const float* x) {
  std::memcpy(io.data(), x, (size_t)kC * 4);
}

// KV cache of the kernel: kKvGroups buffers per K and per V, each
// (L, maxT, 16 words): group g holds words 16g..16g+15 (heads 4g..4g+3) of
// every row. These convert one layer's rows from / to the CPU layout (T, C).
inline size_t spatial_kv_floats() { return (size_t)kL * kMaxT * kGroupWords * 16; }

inline void spatial_kv_put(std::vector<aligned_vector<float>>& g, int layer, const float* rows,
                           int t0, int n) {
  for (int t = t0; t < t0 + n; ++t)
    for (int gq = 0; gq < kKvGroups; ++gq)
      std::memcpy(g[gq].data() + ((size_t)(layer * kMaxT + t) * kGroupWords) * 16,
                  rows + (size_t)t * kC + gq * kGroupWords * 16, kGroupWords * 16 * 4);
}

inline void spatial_kv_get(const std::vector<aligned_vector<float>>& g, int layer, float* rows,
                           int t0, int n) {
  for (int t = t0; t < t0 + n; ++t)
    for (int gq = 0; gq < kKvGroups; ++gq)
      std::memcpy(rows + (size_t)t * kC + gq * kGroupWords * 16,
                  g[gq].data() + ((size_t)(layer * kMaxT + t) * kGroupWords) * 16,
                  kGroupWords * 16 * 4);
}

}  // namespace gpt2

#endif
