"""Figures for the final presentation (PRESENTATION_FINAL.md).

Charts use measured or reported numbers only; each data block says where its
numbers come from (results/board_implementation.md, HLS reports, Vivado
reports). Diagrams are drawn with matplotlib patches so everything comes from
one script. Output: results/figures/pres_*.png.

    python3 analysis/presentation_figures.py
"""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle  # noqa: E402

from analyze import GRID, INK, INK2, SLOTS, SURF, style  # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "figures")
BLUE, ORANGE, GREEN, YELLOW, PINK, DGREEN, PURPLE, RED = SLOTS
MUTED = "#a9a8a3"
LIGHT = {BLUE: "#d6e6f8", ORANGE: "#fbe0d4", GREEN: "#d2f0e4", YELLOW: "#fbecc8",
         PURPLE: "#e0dcf6", RED: "#f8d9d9", MUTED: "#ecebe7"}


def save(fig, name):
    fig.savefig(os.path.join(OUT, name), dpi=180, facecolor=SURF)
    plt.close(fig)
    print("wrote", name)


def title(fig, text, sub=None):
    fig.text(0.01, 0.97, text, ha="left", va="top", fontsize=12, color=INK, weight="bold")
    if sub:
        fig.text(0.01, 0.905, sub, ha="left", va="top", fontsize=9, color=INK2)


# --------------------------------------------------------------- charts

def resources_by_task():
    # HLS estimates per task (build/kernels/spatial/work.out/report/*_csynth.rpt), 12-PE kernel
    groups = [("12 attention heads", 12 * 18243, 12 * 205, BLUE),
              ("Ctrl (LN, bias, GELU, argmax)", 118605, 167, ORANGE),
              ("12 GEMV PEs", 12 * 5327, 12 * 81, GREEN),
              ("AttnKv (KV cache)", 37380, 12, YELLOW),
              ("12 weight readers", 12 * 2380, 0, PURPLE),
              ("other (Io, Collect, AttnOut)", 3298 + 1701 + 914, 0, MUTED)]
    fig, ax = plt.subplots(figsize=(9, 3.3), facecolor=SURF)
    style(ax)
    ax.grid(True, axis="x", color=GRID)
    ax.grid(False, axis="y")
    for yi, (metric, idx) in enumerate([("DSP", 2), ("LUT", 1)]):
        tot = sum(g[idx] for g in groups)
        left = 0.0
        for g in groups:
            w = 100.0 * g[idx] / tot
            if w <= 0:
                continue
            ax.barh(yi, w, left=left, height=0.55, color=g[3], edgecolor=SURF, linewidth=2, zorder=3)
            if w > 7:
                ax.text(left + w / 2, yi, f"{w:.0f}%", ha="center", va="center", fontsize=9,
                        color="white", weight="bold", zorder=4)
            left += w
        ax.text(101, yi, f"{tot/1000:.0f}k" if idx == 1 else f"{tot:,}", va="center", fontsize=9, color=INK2)
    ax.set_yticks([0, 1], ["DSP", "LUT"])
    ax.set_xlim(0, 108)
    ax.set_xlabel("share of the kernel's resources (%)", color=INK, fontsize=9)
    handles = [Rectangle((0, 0), 1, 1, color=g[3]) for g in groups]
    leg = ax.legend(handles, [g[0] for g in groups], loc="upper center", bbox_to_anchor=(0.5, -0.3),
                    ncol=3, fontsize=8, frameon=False)
    for t in leg.get_texts():
        t.set_color(INK)
    title(fig, "The 12 attention heads are most of the design",
          "HLS estimates per task, 12-PE kernel; totals on the right")
    fig.subplots_adjust(left=0.07, right=0.95, top=0.8, bottom=0.36)
    save(fig, "pres_resources_by_task.png")


def cpu_vs_board():
    # measured: CPU 8 threads at context 128 (PROGRESS_REPORT.md); board run, context <= 37
    fig, ax = plt.subplots(figsize=(7, 3.6), facecolor=SURF)
    style(ax)
    ax.grid(False, axis="x")
    names = ["CPU\n4 cores / 8 threads", "U55C v1\n102 MHz", "U55C v4 (floorplan)\n196.5 MHz"]
    vals = [52.7, 143.8, 275.9]
    bars = ax.bar(names, vals, width=0.55, color=[MUTED, LIGHT[BLUE], BLUE], edgecolor=[MUTED, BLUE, BLUE], zorder=3)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 5, f"{v:.1f}", ha="center", fontsize=11, color=INK, weight="bold")
    ax.text(1, 143.8 / 2, "2.7x", ha="center", va="center", fontsize=13, color=INK, weight="bold")
    ax.text(2, 275.9 / 2, "5.2x", ha="center", va="center", fontsize=14, color="white", weight="bold")
    ax.set_ylabel("tokens/s (measured)", color=INK, fontsize=9)
    ax.set_ylim(0, 320)
    title(fig, "On the board: 275.9 tokens/s, 5.2x the CPU",
          "GPT-2 124M, FP32, greedy decode; 32/32 tokens match the reference on both images")
    fig.subplots_adjust(left=0.13, right=0.97, top=0.8, bottom=0.12)
    save(fig, "pres_cpu_vs_board.png")


def expected_vs_actual():
    # plan: results/design_comparison.csv (spatial_prefetch, context 128); 12-PE values from the
    # RTL cosim cycle model (~726k cycles/token at context 128); measured: board run
    fig, ax = plt.subplots(figsize=(10, 4.0), facecolor=SURF)
    style(ax)
    ax.grid(False, axis="x")
    labels = ["plan\n24 PEs, 300 MHz\n(estimate)", "12 PEs\n300 MHz\n(estimate)", "12 PEs\n102 MHz\n(cycle model)",
              "v1 board\n102 MHz\n(measured)", "12 PEs\n196.5 MHz\n(cycle model)", "v4 board\n196.5 MHz\n(measured)"]
    vals = [692, 413, 140, 143.8, 270, 275.9]
    kinds = ["estimate", "estimate", "model", "measured", "model", "measured"]
    for i, (v, k) in enumerate(zip(vals, kinds)):
        if k == "measured":
            ax.bar(i, v, width=0.55, color=BLUE, zorder=3)
        else:
            ax.bar(i, v, width=0.55, color=LIGHT[BLUE], edgecolor=BLUE, linewidth=1.2, hatch="///", zorder=3)
        ax.text(i, v + 15, f"{v:.0f}" if k != "measured" else f"{v:.1f}", ha="center", fontsize=10,
                color=INK, weight="bold")
    for i, txt in [(0.5, "routing: half the PEs"), (1.5, "timing: 300 -> 102 MHz")]:
        ax.annotate("", xy=(i + 0.36, vals[int(i + 0.5)] + 60), xytext=(i - 0.36, vals[int(i - 0.5)] + 60),
                    arrowprops=dict(arrowstyle="->", color=RED, lw=1.5))
        ax.text(i, max(vals[int(i - 0.5)], vals[int(i + 0.5)]) + 90, txt, ha="center", fontsize=8.5, color=RED)
    ax.annotate("", xy=(3.64, 330), xytext=(3.36, 200), arrowprops=dict(arrowstyle="->", color=GREEN, lw=1.5))
    ax.text(3.5, 370, "floorplan + relays:\n102 -> 196.5 MHz", ha="center", fontsize=8.5, color=GREEN)
    ax.axvline(3.5, color=GRID, linewidth=1, zorder=1)
    ax.axhline(909, color=INK2, linestyle="--", linewidth=1, zorder=2)
    ax.text(5.35, 925, "HBM bound 909", ha="right", fontsize=8, color=INK2)
    ax.set_xticks(range(6), labels, fontsize=8.5)
    ax.set_ylim(0, 1000)
    ax.set_ylabel("tokens/s", color=INK, fontsize=9)
    title(fig, "Expected vs actual: the model holds, the losses are physical",
          "hatched = estimate or cycle model (context 128); solid = measured (contexts up to 37)")
    fig.subplots_adjust(left=0.09, right=0.98, top=0.82, bottom=0.24)
    save(fig, "pres_expected_vs_actual.png")


def slr_utilization():
    # CLB use per SLR: v1 impl_1_slr_util_routed.rpt; v2/v3 slr_util_placed.rpt
    builds = [("v1: 12 PEs, 100 MHz target (on the board)", [84.3, 94.5, 47.0], MUTED),
              ("v2: 250 MHz, no floorplan (routing failed)", [79.0, 97.9, 58.3], RED),
              ("v3: floorplan, 200 MHz (routed, ~105 MHz)", [77.8, 88.7, 85.4], YELLOW),
              ("v4: floorplan + relays, 200 MHz (196.5 MHz, on the board)", [75.2, 84.0, 87.6], GREEN)]
    fig, ax = plt.subplots(figsize=(8.5, 3.8), facecolor=SURF)
    style(ax)
    ax.grid(False, axis="x")
    w = 0.2
    for bi, (name, vals, col) in enumerate(builds):
        xs = [i + (bi - 1.5) * w for i in range(3)]
        ax.bar(xs, vals, width=w - 0.03, color=col, label=name, zorder=3)
        for x, v in zip(xs, vals):
            ax.text(x, v + 1.2, f"{v:.0f}", ha="center", fontsize=8, color=INK)
    ax.set_xticks(range(3), ["SLR0 (HBM side)", "SLR1 (middle)", "SLR2"], fontsize=9)
    ax.set_ylim(0, 112)
    ax.set_ylabel("CLB slices used (%)", color=INK, fontsize=9)
    leg = ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2, fontsize=8, frameon=False)
    for t in leg.get_texts():
        t.set_color(INK)
    title(fig, "Floorplanning spreads the load off the middle die",
          "without a floorplan the placer fills SLR1 to 98% and routing fails; v4 keeps every die at or below 88%")
    fig.subplots_adjust(left=0.09, right=0.98, top=0.82, bottom=0.33)
    save(fig, "pres_slr_utilization.png")


def critical_path():
    # worst kernel paths: v1 routed timing summary; v3 after the route fix (timing_after.rpt)
    paths = [("v1 worst path\nFIFO full flag -> 512 storage enables", 0.405, 8.796),
             ("v3 worst path\nhead pipeline enable -> 2,048 register enables", 0.117, 9.175),
             ("v4 worst path (relays + fanout opt)\nSpAttnKv AXI full flag -> enables", 0.330, 4.541)]
    fig, ax = plt.subplots(figsize=(8.5, 3.6), facecolor=SURF)
    style(ax)
    ax.grid(True, axis="x", color=GRID)
    ax.grid(False, axis="y")
    for yi, (name, lg, rt) in enumerate(paths):
        ax.barh(yi, lg, height=0.5, color=ORANGE, zorder=3)
        ax.barh(yi, rt, left=lg, height=0.5, color=BLUE, zorder=3)
        ax.text(lg + rt + 0.1, yi, f"{lg + rt:.1f} ns ({100 * rt / (lg + rt):.0f}% wire)", va="center",
                fontsize=9, color=INK)
    for p, lab in [(5.0, "200 MHz"), (3.33, "300 MHz")]:
        ax.axvline(p, color=INK2, linestyle="--", linewidth=1, zorder=4)
        ax.text(p, 2.42, lab, ha="center", fontsize=8, color=INK2,
                bbox=dict(facecolor=SURF, edgecolor="none", pad=1), zorder=5)
    ax.set_yticks(range(len(paths)), [p[0] for p in paths], fontsize=8.5)
    ax.set_xlim(0, 13.5)
    ax.set_ylim(-0.5, 2.6)
    ax.set_xlabel("path delay (ns)", color=INK, fontsize=9)
    leg = ax.legend([Rectangle((0, 0), 1, 1, color=ORANGE), Rectangle((0, 0), 1, 1, color=BLUE)],
                    ["logic", "wire"], loc="upper right", fontsize=8, frameon=False)
    for t in leg.get_texts():
        t.set_color(INK)
    title(fig, "The clock is limited by wires, not logic",
          "one control signal fanning out to thousands of registers; v4 halves the wire")
    fig.subplots_adjust(left=0.36, right=0.98, top=0.8, bottom=0.17)
    save(fig, "pres_critical_path.png")


# --------------------------------------------------------------- diagram helpers

def canvas(w, h):
    fig = plt.figure(figsize=(w, h), facecolor=SURF)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, w * 10)
    ax.set_ylim(0, h * 10)
    ax.axis("off")
    return fig, ax


def box(ax, x, y, w, h, text, col=BLUE, fs=9, bold=False, fill=None, tc=INK):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.2",
                                facecolor=fill if fill else LIGHT.get(col, "#eeeeee"),
                                edgecolor=col, linewidth=1.4, zorder=3))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=tc,
            weight="bold" if bold else "normal", zorder=4)


def arrow(ax, x0, y0, x1, y1, col=INK2, lw=1.4, text=None, tdx=0, tdy=1.2, fs=7.5, style="->"):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle=style, mutation_scale=11,
                                 color=col, linewidth=lw, zorder=2))
    if text:
        ax.text((x0 + x1) / 2 + tdx, (y0 + y1) / 2 + tdy, text, ha="center", fontsize=fs, color=col, zorder=5)


# --------------------------------------------------------------- diagrams

def architecture():
    fig, ax = canvas(11, 5.6)
    ax.text(2, 53, "Spatial decode kernel: one launch per token, every unit busy at once",
            fontsize=12, weight="bold", color=INK, va="top")
    # HBM column
    ax.add_patch(Rectangle((2, 6), 9, 38, facecolor=LIGHT[MUTED], edgecolor=MUTED, zorder=1))
    ax.text(6.5, 41.5, "HBM", ha="center", fontsize=10, weight="bold", color=INK2)
    ax.text(6.5, 26, "weights\n(12 ch.)", ha="center", fontsize=8, color=INK2)
    ax.text(6.5, 10, "KV cache\n(6 ch.)", ha="center", fontsize=8, color=INK2)
    # GEMV engine
    for i, yy in enumerate([34, 29.5, 22]):
        lab = "PE 11" if i == 2 else f"PE {i}"
        box(ax, 15, yy, 8, 3.4, "reader", GREEN, fs=8)
        box(ax, 27, yy, 7, 3.4, lab, GREEN, fs=8, bold=True)
        arrow(ax, 11, yy + 1.7, 15, yy + 1.7, col=GREEN)
        arrow(ax, 23, yy + 1.7, 27, yy + 1.7, col=GREEN)
        arrow(ax, 34, yy + 1.7, 38, 30.5, col=GREEN)
    ax.text(31, 26.5, "...", ha="center", fontsize=14, color=GREEN)
    ax.text(25, 18.5, "GEMV engine: 12 PEs x 16 MAC/cycle", ha="center", fontsize=8.5, color=GREEN, weight="bold")
    box(ax, 38, 28.5, 8, 4, "Collect", GREEN, fs=8.5)
    # Ctrl
    box(ax, 52, 24, 15, 13, "Ctrl\nLayerNorm, bias,\nGELU, residual,\nargmax", ORANGE, fs=8.5, bold=False)
    arrow(ax, 46, 30.5, 52, 30.5, col=GREEN, text="outputs", fs=7)
    ax.plot([59.5, 59.5], [37, 41.5], color=ORANGE, lw=1.4, zorder=2)
    ax.plot([59.5, 59.5, 31, 31], [41.5, 43, 43, 41], color=ORANGE, lw=1.4, zorder=2)
    arrow(ax, 31, 41.2, 31, 37.4, col=ORANGE)
    ax.text(45, 44, "input vector x to every PE", ha="center", fontsize=7.5, color=ORANGE)
    # attention
    box(ax, 52, 8, 10, 6, "AttnKv", BLUE, fs=8.5, bold=True)
    for j, yy in enumerate([15, 10.5, 6]):
        box(ax, 68, yy, 9, 3.4, "head 11" if j == 2 else f"head {j}", BLUE, fs=8)
        arrow(ax, 62, 11, 68, yy + 1.7, col=BLUE)
        arrow(ax, 77, yy + 1.7, 82, 11, col=BLUE)
    box(ax, 82, 9, 9, 4, "AttnOut", BLUE, fs=8.5)
    arrow(ax, 11, 11, 52, 11, col=BLUE, text="K, V rows", fs=7, tdy=-2.4)
    arrow(ax, 57, 24, 57, 14, col=ORANGE, text="q, k, v", fs=7, tdx=3.5, tdy=0)
    ax.plot([86.5, 86.5], [13, 30.5], color=BLUE, lw=1.4, zorder=2)
    arrow(ax, 86.5, 30.5, 67, 30.5, col=BLUE, text="attention out", fs=7)
    ax.text(72.5, 20, "12 heads, online softmax", ha="center", fontsize=8, color=BLUE, weight="bold")
    # Io
    box(ax, 95, 31, 9, 9, "Io\ntoken in,\nparams,\nresult", MUTED, fs=7.5)
    arrow(ax, 95, 35, 67, 35, col=INK2, style="<->")
    ax.text(55, 2.5, "Each weight is read once per token from HBM; all activations stay on chip in streams.",
            ha="center", fontsize=8.5, color=INK2)
    save(fig, "pres_architecture.png")


def pe_detail():
    fig, ax = canvas(10, 4.2)
    ax.text(2, 40, "One PE: 16 multiply-adds per cycle, II = 1", fontsize=12, weight="bold", color=INK, va="top")
    box(ax, 3, 22, 13, 6, "x buffer\n(48-192 words)", ORANGE, fs=8.5)
    box(ax, 3, 9, 13, 6, "weight stream\n(URAM FIFO,\n8,192 words)", GREEN, fs=8.5)
    box(ax, 24, 14, 16, 10, "16-lane\ndot product\n(512 bit x 512 bit)", BLUE, fs=9, bold=True)
    arrow(ax, 16, 25, 24, 21, col=ORANGE, text="x word", tdy=1.5)
    arrow(ax, 16, 12, 24, 17, col=GREEN, text="w word", tdy=-3)
    box(ax, 48, 14, 16, 10, "16 accumulators\n(one per row,\nLUTRAM)", PURPLE, fs=8.5)
    arrow(ax, 40, 19, 48, 19, col=BLUE)
    arrow(ax, 64, 19, 72, 19, col=PURPLE, text="row result", tdy=1.5)
    box(ax, 72, 15, 13, 8, "Collect\n(row order)", MUTED, fs=8.5)
    ax.text(56, 9.5, "rows interleaved: an accumulator is reused every 16 cycles,\nlonger than the adder latency -> II = 1",
            ha="center", fontsize=8, color=INK2)
    ax.text(50, 3, "cycles per token = 124M weights / (12 PEs x 16 lanes) = 646k   ->   throughput = PEs x clock",
            ha="center", fontsize=9, color=INK, weight="bold")
    save(fig, "pres_pe_detail.png")


def verification_ladder():
    fig, ax = canvas(10, 4.6)
    ax.text(2, 44, "Verification ladder: each rung checks what the one below cannot",
            fontsize=12, weight="bold", color=INK, va="top")
    rungs = [("software simulation", "C++ order; all 12 layers;\n81/81 checks + tokens = Hugging Face", "seconds", GREEN),
             ("RTL co-simulation (TAPA)", "HLS schedule, real FIFOs;\n1 and 2 layers (12 layers: to find the hang)", "hours", BLUE),
             ("Vitis hardware emulation", "platform, HBM model, XRT host;\n1 layer", "hours", PURPLE),
             ("board (U55C)", "real timing and clock;\n32/32 tokens, 143.8 tok/s", "seconds", ORANGE)]
    for i, (name, what, t, col) in enumerate(rungs):
        x = 3 + i * 24
        y = 6 + i * 6
        box(ax, x, y, 21, 10, name, col, fs=9, bold=True)
        ax.text(x + 10.5, y - 3.2, what, ha="center", va="top", fontsize=7.5, color=INK2)
        ax.text(x + 10.5, y + 11.5, t, ha="center", fontsize=8, color=col, style="italic")
        if i < 3:
            arrow(ax, x + 21, y + 5, x + 24, y + 11, col=INK2)
    ax.text(2, 38.5, "Both deadlocks passed the first three rungs (1-layer builds) and hung on the board.\n"
            "A 12-layer RTL co-simulation with stream counters located the second one.",
            fontsize=8.5, color=RED, va="top")
    save(fig, "pres_verification_ladder.png")


def pipeline_deadlock():
    fig, ax = canvas(10, 4.4)
    ax.text(2, 42, "SpAttnOut deadlock: one pipeline across all layers", fontsize=12, weight="bold",
            color=INK, va="top")
    ax.text(2, 37, "576 iterations (12 layers x 48 words) in one pipeline; a stall on any stage freezes all stages",
            fontsize=8.5, color=INK2, va="top")
    stages = [("stage 1\nread word 48\n(layer 1, head 0)", RED),
              ("stage 2\nword 47\n(layer 0)", BLUE), ("stage 3\nword 46\n(layer 0)", BLUE), ("stage 4\n(empty)", MUTED),
              ("stage 5\nwrite to Ctrl", MUTED)]
    for i, (t, col) in enumerate(stages):
        box(ax, 8 + i * 15, 18, 12, 10, t, col, fs=8)
        if i < 4:
            arrow(ax, 20 + i * 15, 23, 23 + i * 15, 23, col=INK2)
    ax.text(14, 31, "blocked: head 0's stream is empty", ha="center", fontsize=8, color=RED, weight="bold")
    arrow(ax, 80, 23, 90, 23, col=INK2)
    box(ax, 90, 18, 9, 10, "Ctrl", ORANGE, fs=9, bold=True)
    ax.plot([94.5, 94.5, 14, 14], [18, 9, 9, 12], color=ORANGE, lw=1.4, zorder=2, linestyle="--")
    arrow(ax, 14, 11.5, 14, 17.8, col=ORANGE)
    ax.text(54, 10.2, "layer 1 input (never comes)", ha="center", fontsize=8, color=ORANGE)
    ax.text(54, 5, "Ctrl needs words 46-47 to finish layer 0, and only then produces layer 1's input  ->  cycle",
            ha="center", fontsize=8.5, color=ORANGE)
    ax.text(52, 1.2, "fix: one pipelined loop per layer, so the pipeline drains before the next layer's first read",
            ha="center", fontsize=8.5, color=GREEN, weight="bold")
    save(fig, "pres_pipeline_deadlock.png")


def broadcast_vs_relay():
    fig, ax = canvas(11, 4.6)
    ax.text(2, 44, "Data broadcasting across dies: before and after", fontsize=12, weight="bold", color=INK, va="top")
    # before
    ax.text(25, 37, "before: 12 wide streams cross the die boundary", ha="center", fontsize=9, color=RED, weight="bold")
    ax.plot([2, 50], [22, 22], color=INK2, linestyle=":", lw=1.2)
    ax.text(3, 23, "SLR1", fontsize=8, color=INK2)
    ax.text(3, 19.5, "SLR0", fontsize=8, color=INK2)
    box(ax, 19, 26, 12, 6, "Ctrl", ORANGE, fs=9, bold=True)
    for i in range(12):
        x = 4 + i * 3.7
        box(ax, x, 8, 3, 5, "", GREEN)
        arrow(ax, 25, 26, x + 1.5, 13, col=RED, lw=0.9)
    ax.text(25, 4, "12 PEs (512 bit each)", ha="center", fontsize=8, color=GREEN)
    # after
    ax.text(80, 37, "after: one stream crosses, a relay fans out locally", ha="center", fontsize=9,
            color=GREEN, weight="bold")
    ax.plot([57, 108], [22, 22], color=INK2, linestyle=":", lw=1.2)
    box(ax, 74, 26, 12, 6, "Ctrl", ORANGE, fs=9, bold=True)
    box(ax, 73, 15, 14, 5, "SpBcast", PURPLE, fs=8.5, bold=True)
    arrow(ax, 80, 26, 80, 20, col=GREEN, lw=1.6)
    for i in range(12):
        x = 59 + i * 3.7
        box(ax, x, 6, 3, 5, "", GREEN)
        arrow(ax, 80, 15, x + 1.5, 11, col=PURPLE, lw=0.8)
    ax.text(80, 2.5, "same for attention: 36 head streams -> 6 group streams + local distributors",
            ha="center", fontsize=8, color=INK2)
    save(fig, "pres_broadcast_vs_relay.png")


def u55c_floorplan():
    fig, ax = canvas(8, 6.4)
    ax.text(2, 62, "U55C floorplan (v3/v4): which task goes on which die", fontsize=12, weight="bold",
            color=INK, va="top")
    dies = [(2, "SLR0 (HBM side)", "12 weight readers + 12 PEs\n+ URAM prefetch FIFOs, Io, Collect, SpBcast", GREEN),
            (1, "SLR1", "Ctrl, AttnKv, AttnOut\nheads 0-3 (KV group 0)", ORANGE),
            (0, "SLR2", "heads 4-11 (KV groups 1, 2)", BLUE)]
    for k, name, what, col in dies:
        y = 10 + (2 - k) * 0 + (2 - dies.index((k, name, what, col))) * 15
    for idx, (k, name, what, col) in enumerate(dies):
        y = 8 + idx * 16
        ax.add_patch(Rectangle((4, y), 46, 14, facecolor=LIGHT[col], edgecolor=col, linewidth=1.5, zorder=1))
        ax.text(6, y + 11.5, name, fontsize=9, weight="bold", color=INK)
        ax.text(27, y + 6, what, ha="center", va="center", fontsize=8.5, color=INK)
    ax.add_patch(Rectangle((4, 2), 46, 5, facecolor=LIGHT[MUTED], edgecolor=MUTED, zorder=1))
    ax.text(27, 4.5, "HBM (32 channels)", ha="center", va="center", fontsize=8.5, color=INK2)
    for y, txt in [(23, "x vector (1 stream),\nPE outputs, KV-cache ports"), (39, "q/k/v + outputs of\ngroups 1, 2 (6 streams)")]:
        ax.annotate("", xy=(52, y + 2), xytext=(52, y - 2), arrowprops=dict(arrowstyle="<->", color=RED, lw=1.4))
        ax.text(53.5, y, txt, va="center", fontsize=7.5, color=RED)
    save(fig, "pres_u55c_floorplan.png")


def main():
    os.makedirs(OUT, exist_ok=True)
    resources_by_task()
    cpu_vs_board()
    expected_vs_actual()
    slr_utilization()
    critical_path()
    architecture()
    pe_detail()
    verification_ladder()
    pipeline_deadlock()
    broadcast_vs_relay()
    u55c_floorplan()


if __name__ == "__main__":
    main()
