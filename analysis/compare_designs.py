#!/usr/bin/env python3
"""ESTIMATE of decode speed: temporal design (one kernel per operator, 98
launches per token) vs spatial design (kernels/spatial, one launch per token).

Not a measurement. Temporal: results/fpga_estimate.csv (analysis/fpga_estimate.py).
Spatial: per token, the units run as one dependency chain per layer
  LN -> QKV GEMV -> attention -> proj GEMV -> LN -> FC GEMV -> GELU -> FC-proj GEMV
so the token time is the sum of
  * weight streaming: 18,432 words per port per layer + 100,608 for the LM head
    (24 ports, one word per cycle; HLS: SpWReader 321,803 cycles per token),
  * attention: 16 cycles per cached row per layer (3 K + 3 V ports),
  * fixed per-layer overhead of the controller and the hand-offs between units
    (LayerNorm 350 cycles, vector broadcasts and transfers, pipeline fill:
    about 2,300 cycles, from the HLS latencies of the SpCtrl functions).
Without prefetch (first version, 512-word FIFOs) these add up. With the URAM
prefetch FIFO (B = 8,192 words per port) the readers keep reading during the
gaps G = attention + overhead, so a layer takes
  max(reader: W*1.33 + max(0, G - B*1.33),  PEs: W + G),   W = 18,432 words. Same clock (300 MHz) and HBM limit
(14.4 GB/s per pseudo-channel, x1.33 on every port read) as fpga_estimate.py.
The bound is the HBM limit (460 GB/s / bytes per token, results/analysis/token_bound.csv).
Writes results/design_comparison.csv and results/figures/decode_temporal_vs_spatial.png.
"""
import csv
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fpga_estimate import F, PORT_GBS, PC_GBS  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SLOW = PORT_GBS / PC_GBS
L, LAYER_WORDS, LM_WORDS, ROW_CYC, LAYER_OVH = 12, 18_432, 100_608, 16, 2_300


def spatial_ms(ctx, hbm=True):
    s = SLOW if hbm else 1.0
    pos = ctx - 1
    cyc = L * ((LAYER_WORDS + ROW_CYC * (pos + 1)) * s + LAYER_OVH) + LM_WORDS * s + 400
    return cyc / F * 1e3


BUF_WORDS = 8_192


def spatial_prefetch_ms(ctx, hbm=True):
    s = SLOW if hbm else 1.0
    pos = ctx - 1
    gap = ROW_CYC * (pos + 1) * s + LAYER_OVH
    reader = LAYER_WORDS * s + max(0.0, gap - BUF_WORDS * s)
    pes = LAYER_WORDS + gap
    cyc = L * max(reader, pes) + LM_WORDS * s + 400
    return cyc / F * 1e3


def main():
    tmp = {int(r["context"]): r for r in csv.DictReader(open(os.path.join(ROOT, "results", "fpga_estimate.csv")))}
    cpu = {(int(r["threads"]), int(r["context"])): float(r["decode_tok_s"])
           for r in csv.DictReader(open(os.path.join(ROOT, "results", "cpu_profile_summary.csv")))}
    bound = {int(r["context"]): float(r["tok_s_hbm460"])
             for r in csv.DictReader(open(os.path.join(ROOT, "results", "analysis", "token_bound.csv")))
             if r["precision"] == "FP32"}
    rows = []
    for ctx in (128, 512, 1024):
        t_ms = float(tmp[ctx]["total_ms_hbm_pc_limited"])
        rows.append(dict(context=ctx, cpu_8threads_tok_s=cpu[(8, ctx)],
                         temporal_tok_s=1e3 / t_ms,
                         temporal_with_10us_launches_tok_s=1e3 / (t_ms + 98 * 0.010),
                         spatial_tok_s=1e3 / spatial_ms(ctx),
                         spatial_with_10us_launch_tok_s=1e3 / (spatial_ms(ctx) + 0.010),
                         spatial_prefetch_tok_s=1e3 / (spatial_prefetch_ms(ctx) + 0.010),
                         hbm_bound_tok_s=bound[ctx]))
    path = os.path.join(ROOT, "results", "design_comparison.csv")
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.1f}" if isinstance(v, float) else v) for k, v in r.items()})
    print(f"wrote {path}")
    for r in rows:
        print(f"ctx {r['context']:4d}: CPU {r['cpu_8threads_tok_s']:.0f}, temporal "
              f"{r['temporal_with_10us_launches_tok_s']:.0f} (no launch cost {r['temporal_tok_s']:.0f}), "
              f"spatial {r['spatial_with_10us_launch_tok_s']:.0f}, + prefetch "
              f"{r['spatial_prefetch_tok_s']:.0f}, HBM bound {r['hbm_bound_tok_s']:.0f} tok/s")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from analyze import INK, INK2, GRID, SLOTS, SURF
    series = [("CPU, 8 threads (measured)", "cpu_8threads_tok_s", SLOTS[1]),
              ("FPGA temporal, 98 launches/token (estimate)", "temporal_with_10us_launches_tok_s", SLOTS[3]),
              ("FPGA spatial, 1 launch/token (estimate)", "spatial_with_10us_launch_tok_s", SLOTS[2]),
              ("FPGA spatial + URAM weight prefetch (estimate)", "spatial_prefetch_tok_s", SLOTS[0]),
              ("HBM bandwidth bound", "hbm_bound_tok_s", "#b8b6b0")]
    fig, ax = plt.subplots(figsize=(8, 4.4), facecolor=SURF)
    ax.set_facecolor(SURF)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(True, axis="y", color=GRID, zorder=0)
    ax.tick_params(colors=INK2, labelsize=9)
    wd = 0.8 / len(series)
    for i, (name, key, col) in enumerate(series):
        xs = [g + (i - (len(series) - 1) / 2) * wd for g in range(len(rows))]
        vals = [float(r[key]) for r in rows]
        ax.bar(xs, vals, width=wd, color=col, edgecolor=SURF, linewidth=2, label=name, zorder=3)
        for x, v in zip(xs, vals):
            ax.text(x, v, f"{v:.0f}", ha="center", va="bottom", fontsize=8, color=INK2)
    ax.set_xticks(range(len(rows)))
    ax.set_xticklabels([f"context {r['context']}" for r in rows])
    ax.set_ylabel("generated tokens per second", color=INK, fontsize=9.5)
    ax.set_title("Decode speed: temporal vs spatial design", color=INK, fontsize=11.5, loc="left", pad=22)
    ax.text(0, 1.02, "FPGA: HLS cycle model, 300 MHz, HBM-limited, 10 us per kernel launch; not measured.",
            transform=ax.transAxes, color=INK2, fontsize=9)
    lg = ax.legend(frameon=False, fontsize=8.5, loc="upper right")
    ax.set_ylim(0, max(float(r["hbm_bound_tok_s"]) for r in rows) * 1.35)
    os.makedirs(os.path.join(ROOT, "results", "figures"), exist_ok=True)
    out = os.path.join(ROOT, "results", "figures", "decode_temporal_vs_spatial.png")
    fig.savefig(out, dpi=150, facecolor=SURF, bbox_inches="tight")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
