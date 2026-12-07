#include "kernel.h"

#include <cmath>

// Trip counts for the HLS latency report: one decode token at the full
// context (cur_pos = 1023).
constexpr int kTcPos = kKMaxT - 1;
constexpr int kTcRowsMax = (kKVp / kSpRowBlock) * kCWords * kSpRows;  // LM head pass
constexpr int kTcRowsAvg = (kKC4 / kSpRowBlock) * kCWords * kSpRows;  // FC layer pass

// ---------------------------------------------------------------- io

// Streams the token input and every per-layer parameter in the order Ctrl
// consumes them, then writes the result word {token ID, logit}.
void SpIo(tapa::mmap<float_v16> io, tapa::ostream<float_v16>& in_s,
          tapa::istream<float_v16>& res_s) {
  for (int i = 0; i < kCWords + kSpL * kIoLayerWords; ++i) {
#pragma HLS PIPELINE II=1
    in_s.write(io[i]);
  }
  for (int i = 0; i < 2 * kCWords; ++i) {  // ln_f (after all 12 layers in the blob)
#pragma HLS PIPELINE II=1
    in_s.write(io[kIoLnf + i]);
  }
  io[kIoResult] = res_s.read();
}

// ---------------------------------------------------------------- GEMV engine

// Streams this port's packed weights for the whole token, one word per cycle.
// It does not depend on any data, so it runs ahead and fills its FIFO while
// the other units work.
void SpWReader(tapa::mmap<float_v16> w, tapa::ostream<float_v16>& w_s) {
  for (long i = 0; i < kSpWordsPerPort; ++i) {
#pragma HLS PIPELINE II=1
    w_s.write(w[i]);
  }
}

// One PE: for each of the 49 matrices, load the input vector, then 16 MACs per
// cycle over its row blocks (loop order: row group, word, row). acc[r] is
// reused every kSpRows cycles, longer than the fadd latency: II = 1.
void SpPE(tapa::istream<float_v16>& x_s, tapa::istream<float_v16>& w_s,
          tapa::ostream<float>& y_s) {
  float_v16 xbuf[kMaxCWords];
  float acc[kSpRows];
#pragma HLS BIND_STORAGE variable=acc type=ram_2p impl=lutram
  for (int m = 0; m < kMats; ++m) {
    const int cw = mat_c(m) / kVec;
    const int groups = mat_oc(m) / kSpRowBlock;
    for (int i = 0; i < cw; ++i) {
#pragma HLS PIPELINE II=1
#pragma HLS LOOP_TRIPCOUNT min=kCWords max=kMaxCWords avg=kCWords
      xbuf[i] = x_s.read();
    }
    const int n = groups * cw * kSpRows;
    int w = 0, r = 0;
    for (int it = 0; it < n; ++it) {
#pragma HLS PIPELINE II=1
#pragma HLS LOOP_TRIPCOUNT min=kTcRowsAvg max=kTcRowsMax avg=kTcRowsAvg
#pragma HLS DEPENDENCE variable=acc type=inter dependent=false
      const float t = dot16(w_s.read(), xbuf[w]);
      const float s = (w == 0 ? 0.0f : acc[r]) + t;
      acc[r] = s;
      if (w == cw - 1) y_s.write(s);
      if (r == kSpRows - 1) {
        r = 0;
        w = (w == cw - 1) ? 0 : w + 1;
      } else {
        ++r;
      }
    }
  }
}

// Merges the PE outputs into row order (row block b = g * kSpPorts + p).
void SpCollect(tapa::istreams<float, kSpPorts>& y_s, tapa::ostream<float>& yo_s) {
  for (int m = 0; m < kMats; ++m) {
    const int n = mat_oc(m);
    int p = 0, r = 0;
    for (int i = 0; i < n; ++i) {
#pragma HLS PIPELINE II=1
#pragma HLS LOOP_TRIPCOUNT min=kKC max=kKVp avg=kKC4
      float v = 0.0f;
      for (int c = 0; c < kSpPorts; ++c)
        if (c == p) v = y_s[c].read();
      yo_s.write(v);
      if (r == kSpRows - 1) {
        r = 0;
        p = (p == kSpPorts - 1) ? 0 : p + 1;
      } else {
        ++r;
      }
    }
  }
}

// Copies each GEMV input vector from Ctrl to all PEs. Ctrl is on another die,
// so only this one stream crosses the die boundary (not 12), and the 12-way
// fan-out happens next to the PEs. One pipelined loop per matrix (not one over
// all matrices): the next matrix's input only arrives after the PEs have
// finished this one, so a single long pipeline would stall with this matrix's
// last words still inside (same deadlock as SpAttnOut, see there).
void SpBcast(tapa::istream<float_v16>& xb_s, tapa::ostreams<float_v16, kSpPorts>& x_s) {
  for (int m = 0; m < kMats; ++m) {
    const int cw = mat_c(m) / kVec;
    for (int i = 0; i < cw; ++i) {
#pragma HLS PIPELINE II=1
#pragma HLS LOOP_FLATTEN off
#pragma HLS LOOP_TRIPCOUNT min=kCWords max=kMaxCWords avg=kCWords
      const float_v16 v = xb_s.read();
      for (int p = 0; p < kSpPorts; ++p) x_s[p].write(v);
    }
  }
}

// ---------------------------------------------------------------- Ctrl
// Each GEMV pass (broadcast the input vector, then receive the outputs) is one
// pipelined loop with a non-blocking receive. Two pitfalls, both RTL-only
// deadlocks that software simulation (strict C order) does not show:
// * As two separate loops HLS scheduled them as independent blocks (different
//   streams, no shared buffer) and started the receive before the broadcast.
// * In one loop with a blocking read, the first read (iteration nx) stalls the
//   whole pipeline while the last broadcast writes are still in later stages,
//   so the PEs never get their full input. try_read keeps the pipeline moving.

static void read_words(tapa::istream<float_v16>& in_s, float_v16* buf, int n) {
#pragma HLS INLINE
  for (int i = 0; i < n; ++i) {
#pragma HLS PIPELINE II=1
#pragma HLS LOOP_TRIPCOUNT min=kCWords max=kMaxCWords avg=kCWords
    buf[i] = in_s.read();
  }
}

static float sum8(const float a[8]) {
#pragma HLS INLINE
  return ((a[0] + a[1]) + (a[2] + a[3])) + ((a[4] + a[5]) + (a[6] + a[7]));
}

// y = (x - mean) / sqrt(var + 1e-5) * gamma + beta over one 768-wide row,
// three pipelined passes (sum, squared deviations, normalize).
static void layernorm(const float_v16 x[kCWords], const float_v16 g[kCWords],
                      const float_v16 b[kCWords], float_v16 y[kCWords]) {
#pragma HLS INLINE
  float acc[8];
#pragma HLS ARRAY_PARTITION variable=acc type=complete
  for (int k = 0; k < 8; ++k) acc[k] = 0.0f;
  for (int i = 0; i < kCWords; ++i) {
#pragma HLS PIPELINE II=1
#pragma HLS DEPENDENCE variable=acc type=inter dependent=false
    float p[16];
#pragma HLS ARRAY_PARTITION variable=p type=complete
    for (int k = 0; k < 16; ++k) p[k] = x[i][k];
    acc[i % 8] += tree_sum16(p);
  }
  const float mean = sum8(acc) * (1.0f / kKC);
  for (int k = 0; k < 8; ++k) acc[k] = 0.0f;
  for (int i = 0; i < kCWords; ++i) {
#pragma HLS PIPELINE II=1
#pragma HLS DEPENDENCE variable=acc type=inter dependent=false
    float p[16];
#pragma HLS ARRAY_PARTITION variable=p type=complete
    for (int k = 0; k < 16; ++k) {
      const float d = x[i][k] - mean;
      p[k] = d * d;
    }
    acc[i % 8] += tree_sum16(p);
  }
  const float rstd = 1.0f / std::sqrt(sum8(acc) * (1.0f / kKC) + 1e-5f);
  for (int i = 0; i < kCWords; ++i) {
#pragma HLS PIPELINE II=1
    float_v16 o;
    for (int k = 0; k < 16; ++k) o[k] = (rstd * (x[i][k] - mean)) * g[i][k] + b[i][k];
    y[i] = o;
  }
}

static void copy_words(const float_v16 src[kCWords], float_v16 dst[kCWords]) {
#pragma HLS INLINE
  for (int i = 0; i < kCWords; ++i) {
#pragma HLS PIPELINE II=1
    dst[i] = src[i];
  }
}

enum RecvMode { kBias = 0, kBiasResidual = 1, kBiasGelu = 2 };

// One GEMV pass: sends the nx-word input vector xin to the PEs (one stream to
// SpBcast, which copies it to every PE on the PEs' die), then
// receives the n outputs (row order), adds the bias and, depending on mode,
// the residual (x) or GELU, and packs them into words of out. out must not be
// x or xin: an in-place update makes HLS serialize the loop (II = 6).
static void gemv(tapa::ostream<float_v16>& xb_s, const float_v16* xin, int nx,
                 tapa::istream<float>& yo_s, const float_v16* bias, const float_v16* x,
                 float_v16* out, int n, int mode) {
#pragma HLS INLINE
  const float kS = 0.7978845608028654f;  // sqrt(2/pi)
  float_v16 tmp;
  int i = 0, j = 0;
  while (j < n) {
#pragma HLS PIPELINE II=1
#pragma HLS LOOP_TRIPCOUNT min=kCWords+kKC max=kCWords+kKC4 avg=kCWords+kKC4
    float y;
    if (i < nx) {
      xb_s.write(xin[i]);
      ++i;
    } else if (yo_s.try_read(y)) {
      const int wd = j / kVec, ln = j % kVec;
      float v = y + bias[wd][ln];
      if (mode == kBiasResidual) v += x[wd][ln];
      if (mode == kBiasGelu) {
        const float u = kS * (v + 0.044715f * v * v * v);
        v = v / (1.0f + std::exp(-2.0f * u));
      }
      tmp[ln] = v;
      if (ln == kVec - 1) out[wd] = tmp;
      ++j;
    }
  }
}

// Runs the layer sequence: LayerNorm, bias, GELU and residual adds between the
// GEMV engine and attention, then ln_f, the LM-head pass and the argmax.
void SpCtrl(tapa::istream<float_v16>& in_s, tapa::ostream<float_v16>& res_s,
            tapa::ostream<float_v16>& xb_s, tapa::istream<float>& yo_s,
            tapa::ostream<float_v16>& qkv_s, tapa::istream<float_v16>& ao_s,
            tapa::mmap<float_v16> dbg) {
  float_v16 x[kCWords], xn[kCWords], g[kCWords], b[kCWords], xin[kCWords], hid[kMaxCWords],
      bias[kMaxCWords];
  read_words(in_s, x, kCWords);
  for (int l = 0; l < kSpL; ++l) {
    // ln1 -> QKV -> attention
    read_words(in_s, g, kCWords);
    read_words(in_s, b, kCWords);
    layernorm(x, g, b, xin);
    read_words(in_s, bias, 3 * kCWords);
    gemv(xb_s, xin, kCWords, yo_s, bias, x, hid, 3 * kKC, kBias);
    for (int i = 0; i < 3 * kCWords; ++i) {
#pragma HLS PIPELINE II=1
      qkv_s.write(hid[i]);
    }
    // attention projection + residual
    read_words(in_s, bias, kCWords);
    read_words(ao_s, xin, kCWords);
    gemv(xb_s, xin, kCWords, yo_s, bias, x, xn, kKC, kBiasResidual);
    copy_words(xn, x);
    // ln2 -> FC -> GELU -> FC projection + residual
    read_words(in_s, g, kCWords);
    read_words(in_s, b, kCWords);
    layernorm(x, g, b, xin);
    read_words(in_s, bias, kMaxCWords);
    gemv(xb_s, xin, kCWords, yo_s, bias, x, hid, kKC4, kBiasGelu);
    read_words(in_s, bias, kCWords);
    gemv(xb_s, hid, kMaxCWords, yo_s, bias, x, xn, kKC, kBiasResidual);
    copy_words(xn, x);
    for (int i = 0; i < kCWords; ++i) {
#pragma HLS PIPELINE II=1
      dbg[l * kCWords + i] = x[i];
    }
  }
  // ln_f -> LM head -> argmax (padded rows >= kKV are skipped; ties keep the
  // lowest token ID, like torch.argmax)
  read_words(in_s, g, kCWords);
  read_words(in_s, b, kCWords);
  layernorm(x, g, b, xin);
  for (int i = 0; i < kCWords; ++i) {
#pragma HLS PIPELINE II=1
    dbg[kKL * kCWords + i] = xin[i];
  }
  float best = 0.0f;
  int best_i = -1;  // no LM head (test build): token -1
  if (kSpLm) {
    best = -INFINITY;
    best_i = 0;
    int i = 0, j = 0;
    while (j < kKVp) {  // broadcast, then argmax (one loop, as in gemv)
#pragma HLS PIPELINE II=1
      float v;
      if (i < kCWords) {
        xb_s.write(xin[i]);
        ++i;
      } else if (yo_s.try_read(v)) {
        if (j < kKV && v > best) {
          best = v;
          best_i = j;
        }
        ++j;
      }
    }
  }
  float_v16 r = 0.0f;
  r[0] = (float)best_i;  // exact: token IDs < 2^24
  r[1] = best;
  res_s.write(r);
}

// ---------------------------------------------------------------- attention

// Per layer: sends q to the heads' groups, appends the new k, v row to the
// cache, then streams rows 0..cur_pos, one word from each of the 3 K and 3 V
// ports per cycle (16 cycles per row). Output is per KV group (heads 4g..4g+3):
// kg_s[g] carries the group's 16 q words, then its k words; vg_s[g] its v
// words. SpKvDist fans them out to the 4 heads next to them, so 6 streams
// leave this task instead of 36.
void SpAttnKv(tapa::istream<float_v16>& qkv_s, tapa::mmap<float_v16> kc0,
              tapa::mmap<float_v16> kc1, tapa::mmap<float_v16> kc2,
              tapa::mmap<float_v16> vc0, tapa::mmap<float_v16> vc1,
              tapa::mmap<float_v16> vc2, tapa::ostreams<float_v16, kKvGroups>& kg_s,
              tapa::ostreams<float_v16, kKvGroups>& vg_s, int cur_pos) {
  float_v16 kn[kCWords], vn[kCWords];
  for (int l = 0; l < kSpL; ++l) {
    const int lb = l * kKMaxT * kGroupWords;
    for (int w = 0; w < 3 * kCWords; ++w) {
#pragma HLS PIPELINE II=1
      const float_v16 v = qkv_s.read();
      if (w < kCWords) {
        for (int gq = 0; gq < kKvGroups; ++gq)
          if (gq == w / kGroupWords) kg_s[gq].write(v);
      } else if (w < 2 * kCWords) {
        kn[w - kCWords] = v;
      } else {
        vn[w - 2 * kCWords] = v;
      }
    }
    for (int i = 0; i < kGroupWords; ++i) {
#pragma HLS PIPELINE II=1
      const int a = lb + cur_pos * kGroupWords + i;
      kc0[a] = kn[i];
      kc1[a] = kn[kGroupWords + i];
      kc2[a] = kn[2 * kGroupWords + i];
      vc0[a] = vn[i];
      vc1[a] = vn[kGroupWords + i];
      vc2[a] = vn[2 * kGroupWords + i];
    }
    int wi = 0;
    for (int i = 0; i <= cur_pos * kGroupWords + kGroupWords - 1; ++i) {
#pragma HLS PIPELINE II=1
#pragma HLS LOOP_TRIPCOUNT min=kGroupWords max=kKMaxT*kGroupWords avg=kKMaxT*kGroupWords
      float_v16 k[kKvGroups], v[kKvGroups];
      if (i < cur_pos * kGroupWords) {  // cached row
        k[0] = kc0[lb + i];
        k[1] = kc1[lb + i];
        k[2] = kc2[lb + i];
        v[0] = vc0[lb + i];
        v[1] = vc1[lb + i];
        v[2] = vc2[lb + i];
      } else {  // the new row, from on-chip buffers
        for (int gq = 0; gq < kKvGroups; ++gq) {
          k[gq] = kn[gq * kGroupWords + wi];
          v[gq] = vn[gq * kGroupWords + wi];
        }
      }
      for (int gq = 0; gq < kKvGroups; ++gq) {
        kg_s[gq].write(k[gq]);
        vg_s[gq].write(v[gq]);
      }
      wi = (wi == kGroupWords - 1) ? 0 : wi + 1;
    }
  }
}

// One KV group (4 heads): word wi of the group's q, k and v streams belongs to
// head wi / 4. Per layer one pipelined loop (16 q words, then the rows), so it
// drains before the next layer's q, which depends on this layer's outputs.
constexpr int kGroupHeads = kGroupWords / kHeadWords;  // 4
void SpKvDist(tapa::istream<float_v16>& kg_s, tapa::istream<float_v16>& vg_s,
              tapa::ostreams<float_v16, kGroupHeads>& q_s,
              tapa::ostreams<float_v16, kGroupHeads>& k_s,
              tapa::ostreams<float_v16, kGroupHeads>& v_s, int cur_pos) {
  for (int l = 0; l < kSpL; ++l) {
    const int n = kGroupWords + (cur_pos + 1) * kGroupWords;
    for (int i = 0; i < n; ++i) {
#pragma HLS PIPELINE II=1
#pragma HLS LOOP_FLATTEN off
#pragma HLS LOOP_TRIPCOUNT min=2*kGroupWords max=(kKMaxT+1)*kGroupWords avg=(kKMaxT+1)*kGroupWords
      const int hh = (i % kGroupWords) / kHeadWords;
      const float_v16 kq = kg_s.read();
      if (i < kGroupWords) {
        for (int h = 0; h < kGroupHeads; ++h)
          if (h == hh) q_s[h].write(kq);
      } else {
        const float_v16 vv = vg_s.read();
        for (int h = 0; h < kGroupHeads; ++h)
          if (h == hh) {
            k_s[h].write(kq);
            v_s[h].write(vv);
          }
      }
    }
  }
}

// One KV group: collects its 4 heads' outputs (16 words per layer) for SpAttnOut.
void SpOGather(tapa::istreams<float_v16, kGroupHeads>& o_s, tapa::ostream<float_v16>& og_s) {
  for (int l = 0; l < kSpL; ++l) {
    for (int w = 0; w < kGroupWords; ++w) {
#pragma HLS PIPELINE II=1
#pragma HLS LOOP_FLATTEN off
      float_v16 v;
      for (int h = 0; h < kGroupHeads; ++h)
        if (h == w / kHeadWords) v = o_s[h].read();
      og_s.write(v);
    }
  }
}

// One head, every layer: online softmax over rows 0..cur_pos.
//   m' = max(m, s); l' = l e^(m-m') + e^(s-m'); acc' = acc e^(m-m') + e^(s-m') v
void SpAttnHead(tapa::istream<float_v16>& q_s, tapa::istream<float_v16>& k_s,
                tapa::istream<float_v16>& v_s, tapa::ostream<float_v16>& o_s, int cur_pos) {
  for (int layer = 0; layer < kSpL; ++layer) {
    float_v16 q[kHeadWords];
    for (int w = 0; w < kHeadWords; ++w) {
#pragma HLS PIPELINE II=1
      q[w] = q_s.read() * 0.125f;  // 1/sqrt(64): exact power of two
    }
    float m = -INFINITY, l = 0.0f;
    float_v16 acc[kHeadWords];
#pragma HLS ARRAY_PARTITION variable=acc type=complete
    for (int w = 0; w < kHeadWords; ++w) acc[w] = 0.0f;
    for (int t = 0; t <= cur_pos; ++t) {
#pragma HLS PIPELINE
#pragma HLS LOOP_TRIPCOUNT min=1 max=kKMaxT avg=kKMaxT
      float_v16 kv[kHeadWords], vv[kHeadWords];
      float d[kHeadWords];
#pragma HLS ARRAY_PARTITION variable=kv type=complete
#pragma HLS ARRAY_PARTITION variable=vv type=complete
#pragma HLS ARRAY_PARTITION variable=d type=complete
      for (int w = 0; w < kHeadWords; ++w) {
        kv[w] = k_s.read();
        vv[w] = v_s.read();
        d[w] = dot16(q[w], kv[w]);
      }
      const float s = (d[0] + d[1]) + (d[2] + d[3]);
      const float m_new = s > m ? s : m;
      const float alpha = std::exp(m - m_new);
      const float p = std::exp(s - m_new);
      l = l * alpha + p;
      for (int w = 0; w < kHeadWords; ++w) acc[w] = acc[w] * alpha + vv[w] * p;
      m = m_new;
    }
    const float inv = 1.0f / l;
    for (int w = 0; w < kHeadWords; ++w) {
#pragma HLS PIPELINE II=1
      o_s.write(acc[w] * inv);
    }
  }
}

// Collects the attention output (48 words per layer, 16 per KV group) for Ctrl.
// One pipelined loop per layer, not one over all layers: in a single
// 576-iteration pipeline the first read of layer l+1 (head 0, empty until Ctrl
// has finished layer l) stalls the whole pipeline while the last words of
// layer l are still in later stages, so Ctrl never gets them (RTL-only
// deadlock; the 1-layer build has no next layer and passes). The inner loop
// drains at the end of every layer; LOOP_FLATTEN off keeps HLS from merging
// the two loops back into one.
void SpAttnOut(tapa::istreams<float_v16, kKvGroups>& og_s, tapa::ostream<float_v16>& ao_s) {
  for (int l = 0; l < kSpL; ++l) {
    for (int w = 0; w < kCWords; ++w) {
#pragma HLS PIPELINE II=1
#pragma HLS LOOP_FLATTEN off
      float_v16 v;
      for (int gq = 0; gq < kKvGroups; ++gq)
        if (gq == w / kGroupWords) v = og_s[gq].read();
      ao_s.write(v);
    }
  }
}

// ---------------------------------------------------------------- top

void SpatialDecode(tapa::mmaps<float_v16, kSpPorts> w, tapa::mmap<float_v16> kc0,
                   tapa::mmap<float_v16> kc1, tapa::mmap<float_v16> kc2,
                   tapa::mmap<float_v16> vc0, tapa::mmap<float_v16> vc1,
                   tapa::mmap<float_v16> vc2, tapa::mmap<float_v16> io,
                   tapa::mmap<float_v16> dbg, int cur_pos) {
  tapa::stream<float_v16, 8> in_s("in_s");
  tapa::stream<float_v16, 2> res_s("res_s");
  // Weight prefetch: 8,192-word streams. TAPA builds FIFOs this deep and wide
  // from URAM, so the readers keep reading HBM while the PEs wait on attention.
  tapa::streams<float_v16, kSpPorts, kSpPrefetch> w_s("w_s");
  tapa::stream<float_v16, 8> xb_s("xb_s");
  tapa::streams<float_v16, kSpPorts, 4> x_s("x_s");
  tapa::streams<float, kSpPorts, 2 * kSpRows> y_s("y_s");
  tapa::stream<float, 64> yo_s("yo_s");
  tapa::stream<float_v16, 8> qkv_s("qkv_s");
  tapa::stream<float_v16, 8> ao_s("ao_s");
  tapa::streams<float_v16, kKNH, kHeadWords> q_s("q_s");
  tapa::streams<float_v16, kKNH, 2 * kHeadWords> k_s("k_s");
  tapa::streams<float_v16, kKNH, 2 * kHeadWords> v_s("v_s");
  tapa::streams<float_v16, kKNH, kHeadWords> o_s("o_s");
  tapa::streams<float_v16, kKvGroups, 2 * kGroupWords> kg_s("kg_s");
  tapa::streams<float_v16, kKvGroups, 2 * kGroupWords> vg_s("vg_s");
  tapa::streams<float_v16, kKvGroups, kGroupWords> og_s("og_s");
  tapa::task()
      .invoke(SpIo, io, in_s, res_s)
      .invoke(SpCtrl, in_s, res_s, xb_s, yo_s, qkv_s, ao_s, dbg)
      .invoke(SpBcast, xb_s, x_s)
      .invoke<tapa::join, kSpPorts>(SpWReader, w, w_s)
      .invoke<tapa::join, kSpPorts>(SpPE, x_s, w_s, y_s)
      .invoke(SpCollect, y_s, yo_s)
      .invoke(SpAttnKv, qkv_s, kc0, kc1, kc2, vc0, vc1, vc2, kg_s, vg_s, cur_pos)
      .invoke<tapa::join, kKvGroups>(SpKvDist, kg_s, vg_s, q_s, k_s, v_s, cur_pos)
      .invoke<tapa::join, kKNH>(SpAttnHead, q_s, k_s, v_s, o_s, cur_pos)
      .invoke<tapa::join, kKvGroups>(SpOGather, o_s, og_s)
      .invoke(SpAttnOut, og_s, ao_s);
}
