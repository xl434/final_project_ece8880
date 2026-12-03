// Spatial decode kernel: one GPT-2 decode step (all 12 layers + LM head +
// argmax) in a single kernel call. Units run concurrently and pass vectors
// through on-chip streams; only weights, the KV cache, the token input and
// the result touch HBM.
//
// TAPA dataflow:
//   w[p] --WReader[p]--> PE[p] --> Collect --> Ctrl <--> Io (input x, per-layer params, result)
//        12 weight ports  (8K-word URAM FIFO)  row order   |  ^
//                                                v  |   LayerNorm, bias, GELU, residual and
//                                    AttnKv --> 12 x AttnHead --> AttnOut     argmax inline in Ctrl
//                     K cache (3 ports), V cache (3 ports)
//
// * GEMV engine: 12 PEs, one per weight port. It runs the 49 matrix-vector
//   products of a token in a fixed order (per layer: QKV, attention
//   projection, FC, FC projection; then the LM head), so the weight readers
//   never wait for data: an 8,192-word (512 KB) URAM FIFO per port lets them
//   keep reading HBM while the PEs wait on attention. Each PE does 16 multiply-adds per cycle on 16
//   interleaved rows (II = 1), as in the temporal GEMV kernel.
// * Ctrl holds the residual stream x on chip and applies LayerNorm, bias,
//   GELU and the residual adds as vectors flow between the GEMV engine and
//   attention: these operators need no memory ports and no kernel launches.
// * Attention: K and V caches split over 3 ports each by head groups
//   (4 heads = 16 words per row per port), so a cached row arrives every 16
//   cycles instead of 48; 12 heads in parallel with online softmax.
//
// Memory layout (packed on the host, src/spatial/spatial_model.cpp):
//   w[p]   row blocks b = g*kSpPorts + p of each matrix, in execution order,
//          each block as [word][row][16 floats] (pack_gemv_weights)
//   kcg/vcg (L, maxT, 16 words): heads 4g..4g+3 of every cached row
//   io     [x (48 words) | per layer: ln1 w,b | qkv b | proj b | ln2 w,b |
//           fc b | fcproj b | ln_f w,b | result word {token, logit}]
//   dbg    residual stream after every layer (12 x 48 words), then ln_f (48)
#ifndef GPT2_KERNEL_SPATIAL_H_
#define GPT2_KERNEL_SPATIAL_H_

#include "../common/kernel_common.h"

// Test-only switches for RTL co-simulation of a reduced model (a whole token
// takes about a day of RTL simulation): SPATIAL_LAYERS layers, LM head on/off.
// The normal build is the full model; the host blobs keep the 12-layer layout.
#ifndef SPATIAL_LAYERS
#define SPATIAL_LAYERS 12
#endif
#ifndef SPATIAL_LM_HEAD
#define SPATIAL_LM_HEAD 1
#endif
constexpr int kSpL = SPATIAL_LAYERS;     // layers computed per token
constexpr bool kSpLm = SPATIAL_LM_HEAD;  // LM head + argmax

// spatial-safe: 12 PEs (the spatial branch has 24) so the design is easier to
// place and route: 20 AXI ports instead of 32, half the GEMV logic. At the
// 225 MHz target one 64-byte port already saturates its HBM channel (14.4 GB/s).
constexpr int kSpPorts = 12;                      // weight ports = GEMV PEs
constexpr int kSpRows = 16;                       // interleaved rows per PE
constexpr int kSpRowBlock = kSpPorts * kSpRows;   // 192: every OC is a multiple
constexpr int kKvGroups = 3;                      // K (and V) cache ports
constexpr int kGroupWords = kCWords / kKvGroups;  // 16 words = 4 heads per port
constexpr int kMats = 4 * kSpL + (kSpLm ? 1 : 0);  // matrices per token (49)

// io blob offsets (in 512-bit words)
constexpr int kIoLayerWords = 2 * kCWords + 3 * kCWords + kCWords + 2 * kCWords +
                              kMaxCWords + kCWords;  // 624
constexpr int kIoLnf = kCWords + kKL * kIoLayerWords;
constexpr int kIoResult = kIoLnf + 2 * kCWords;
constexpr int kIoWords = kIoResult + 1;
constexpr int kDbgWords = (kKL + 1) * kCWords;

// Shape of matrix m of a token: C (input width) and OC (output rows).
inline int mat_c(int m) { return (m < 4 * kSpL && m % 4 == 3) ? kKC4 : kKC; }
inline int mat_oc(int m) {
  if (m == 4 * kSpL) return kKVp;  // LM head (wte, padded vocabulary)
  const int k = m % 4;
  return k == 0 ? 3 * kKC : k == 2 ? kKC4 : kKC;
}
// Weight words per port for a whole token.
constexpr long kSpWordsPerPort =
    (long)kSpL * (3L * kKC * kKC + kKC * kKC + 2L * kKC4 * kKC) / 16 / kSpPorts +
    (kSpLm ? (long)kKVp * kKC / 16 / kSpPorts : 0L);

// Weight prefetch per port: depth of the reader -> PE stream. TAPA implements
// FIFOs of >= 4,096 words of >= 36 bits in URAM (16 URAMs per port here).
constexpr int kSpPrefetch = 8192;

void SpatialDecode(tapa::mmaps<float_v16, kSpPorts> w, tapa::mmap<float_v16> kc0,
                   tapa::mmap<float_v16> kc1, tapa::mmap<float_v16> kc2,
                   tapa::mmap<float_v16> vc0, tapa::mmap<float_v16> vc1,
                   tapa::mmap<float_v16> vc2, tapa::mmap<float_v16> io,
                   tapa::mmap<float_v16> dbg, int cur_pos);

#endif
