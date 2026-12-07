# Spatial decode kernel on the U55C board: results, debugging and timing analysis

Branch `spatial-safe` (12 PEs). Covers what runs on the board now, the two
RTL deadlocks we had to fix to get there, why the clock is 102 MHz, what a
250 MHz attempt taught us, and the floorplanning plan that follows from it.

## 1. Result on the board (v1 bitstream)

GPT-2 124M, FP32, greedy decode, measured on the Alveo U55C with
`build/bin/spatial_main --bitstream=build/kernels/spatial/spatial.xclbin --check`:

- **143.8 tokens/s** generation (31 tokens in 215.6 ms of host wall time,
  5-token prompt, so contexts up to 37 positions). That is **2.7x** the CPU
  baseline (53 tokens/s, same model and precision).
- **6.9 ms per token**: one kernel call per token; prompt tokens go through
  the same path (5 in 34.6 ms).
- **Correct**: all 32 generated token IDs match the golden output from Hugging
  Face (`--check` -> 32/32 PASS). Text: *"The FPGA is a joint venture between
  the FPGA and the National Science Foundation..."*
- Kernel clock **102 MHz** (see section 3), 12 PEs x 16 FP32 MACs per cycle.

Why 6.9 ms: each token streams all ~124M weights (~500 MB FP32) through the
PEs, so one token needs 124M / (12 PEs x 16 MACs) = 646k cycles = 6.3 ms at
102 MHz. Measured 6.9 ms means the PEs are busy ~92% of the time; the rest is
attention, LayerNorm and the hand-offs between layers. The design reads about
72 GB/s of weights from HBM and does about 36 GFLOP/s, against its own
39 GFLOP/s peak at this clock. Throughput therefore scales with
PEs x clock: the same design at 225 MHz would give ~310 tokens/s (projection).

Bitstream backup: `build/kernels/spatial/spatial_v1_144tps.xclbin` (build
outputs are not in git).

## 2. Getting the kernel to run: two RTL-only deadlocks

The first board image loaded, accepted its arguments and wrote nothing: every
kernel call hung (`ap_ctrl` = 0x0, checked by the host's `--timeout_ms` hang
report). Software simulation (81/81 checks), the 1-layer RTL co-simulation and
the 1-layer Vitis hardware emulation all passed. Both bugs were cases where
the RTL schedule HLS produced differs from the C order that software
simulation follows.

**Deadlock 1 (Ctrl GEMV, fixed earlier, commit 616e649).** Broadcasting the
input vector to the PEs and receiving their outputs were two loops; HLS
treated them as independent and started the receive first. One fused loop
with a blocking read still stalled (the first read froze the pipeline while
the last broadcast writes were in later stages). Fix: one fused loop with a
non-blocking `try_read`.

**Deadlock 2 (SpAttnOut, commit cd99f08).** Found with a 12-layer TAPA RTL
co-simulation in which we added counters on 13 streams to the generated
testbench (`tb.sv`), printed every 5,000 cycles. Between cycles 15,000 and
20,000 no counter moved: SpAttnOut had forwarded 46 of the 48 attention words
of layer 0, and head 11's last word sat unread in its FIFO.

Cause: SpAttnOut was written as one loop over all layers (12 x 48 = 576
iterations), and HLS made it a single ~5-stage pipeline. Iteration 48, the
first read of layer 1, blocks on head 0's stream, which stays empty until
layer 0 is finished. The stall freezes the whole pipeline, including layer 0's
last two words in later stages, which Ctrl needs to finish layer 0. In the
1-layer build the loop ends after 48 iterations and the pipeline drains, which
is why every 1-layer test passed.

Fix: one pipelined loop per layer (`LOOP_FLATTEN off`), so the pipeline drains
at the end of each layer. Verified by the HLS schedule (48-iteration pipeline,
outer layer loop not pipelined), software simulation 81/81, a 2-layer RTL
co-simulation (the smallest build with a layer-to-layer hand-off) 5/5, and
the board run above.

General rule we take from both: **a pipelined loop must not span a point
where its next blocking read depends on data it has not yet written out.**

## 3. Why the clock is 102 MHz

HLS estimated 349 MHz for the kernel logic, and we asked for 225 MHz
(`v++ --kernel_frequency 225`). Vitis reported "timing failed at 225 MHz,
clock scaled to 102 MHz", which suggested the design could not go faster. The
routed timing report says otherwise: the kernel clock
(`clk_kernel_00_unbuffered_net`) was constrained at **10.000 ns (100 MHz)**
during placement and routing, and the router's worst slack was -0.02 ns
against that. Vivado was never asked for more than 100 MHz, so it had no
reason to keep the long wires short; v1's worst paths are FIFO control
signals of 9.2 ns, 96% of it wire delay, with 3 logic levels.

On this shell neither `--kernel_frequency` nor `--freqhz` changes the clock
used by implementation: Vitis's generated setup marks the kernel clock
`is_user_set false` (with `--freqhz`), or its 225 MHz constraint file is
overridden later (with `--kernel_frequency`). Our fix is a small Tcl hook,
`kernels/kernel_clk.tcl.in`, passed as
`--vivado.prop run.impl_1.STEPS.PLACE_DESIGN.TCL.PRE=...`. Vitis runs it right
after its own pre-placement script, and it redefines the kernel clock (the
clock wizard MMCM output) at `1000 / KERNEL_FREQ` ns. The build log confirms
it: `clk_kernel_00_unbuffered_net was 10.000 ns ... now 4.000 ns`.

## 4. The 250 MHz attempt (v2): what it showed

Same design, rebuilt with the hook at 4.0 ns (250 MHz). Synthesis came from
the IP cache, so implementation started 12 minutes in.

| | v1 (10 ns target) | v2 (4 ns target) |
|---|---|---|
| Worst slack after placement | -0.01 ns (paths ~10 ns) | -2.1 ns (paths ~6.1 ns, ~**160-165 MHz**) |
| Routing congestion (Vivado level, 1-8) | 5 | **7** (the level at which the 24-PE build failed) |
| Worst slack during routing | -0.02 ns | -9.1 ns (router detouring around congestion) |
| CLB use per SLR (0 / 1 / 2) | 84% / 94% / 47% | 79% / **98%** / 58% |
| SLR crossings used (SLLs) | 23,224 | 22,830 |
| SLR crossings using the crossing registers | 0 | 0 |
| URAM per SLR (0 / 1 / 2) | 192 / 0 / 0 | 192 / 0 / 0 |

(Sources: `runme.log` of the implementation run for slack and congestion,
`slr_util_placed.rpt` / `impl_1_slr_util_routed.rpt` for utilization. Worst
slack after placement is Vivado's estimate before routing; the routing value
is an intermediate one.) Final v2 outcome: see section 6.

What this tells us:

1. **The logic is not the limit.** With a real target, placement alone
   reached paths of ~6.1 ns (~160 MHz), 1.6x v1's clock. Routing is what
   fails: the router has to detour around congestion and the paths get long.
2. **The middle die (SLR1) is full.** Vivado packs most PEs into SLR1 (98% of
   its CLBs, 59% of its DSPs) while SLR2 is half empty. That is where the
   congestion is.
3. **Every die crossing is a plain wire.** About 23,000 of the 46,080
   crossing wires are used, and none uses the dedicated crossing registers
   (Laguna TX_REG/RX_REG), so each crossing is a long combinational path
   inside one clock cycle. v1's worst path is exactly such a crossing.
4. **The weight FIFOs are on the wrong die.** All 12 weight prefetch FIFOs
   (8,192 x 512 bit, 192 URAMs) sit in SLR0 next to HBM, while the PEs they
   feed are mostly in SLR1 and SLR2. Each weight stream (12 x 512 bit) and
   each input broadcast (another 12 x 512 bit) therefore crosses dies,
   unregistered. SLR1 and SLR2 have free URAM.

## 5. Next step: floorplanning

What a floorplan has to do, from the findings above:

1. **Spread the PEs evenly, about 4 per die,** each with its weight reader and
   URAM FIFO on the same die, so only the HBM read stream crosses dies, and
   that stream is one-directional and easy to pipeline.
2. **Register every stream that crosses a die boundary.** TAPA can do this:
   `tapa compile --floorplan-path <task-to-region file> --run-add-pipeline`
   assigns tasks to regions and inserts relay registers on the streams
   between regions.
3. **Target about 200 MHz,** not 250: placement already reaches ~160 MHz
   without a floorplan, and a moderate target keeps the placer from packing
   SLR1. 200 MHz would give ~270 tokens/s.

Fallback if TAPA's floorplan flow needs the commercial RapidStream tools:
the same kind of Tcl hook as the clock fix, constraining each PE group to a
die with Vivado pblocks, plus deeper FIFOs on the crossing streams.

## 6. Final v2 result: routing failed

The v2 build ended after 9.5 hours with `Design is not legally routed. There
are 168057 node overlaps` (137,257 signals could not be routed because of
congestion; the last intermediate worst slack was -9.1 ns). No bitstream.

The router lists the physical nodes with the most contention and the signals
fighting over them. Almost all of them belong to the **attention block**:
SpAttnKv (11 of the listed signals), the `qkv_s` stream (4) and the attention
heads (5), at interconnect tiles in SLR1 (rows Y322-Y395). SpAttnKv fans out
36 streams of 512 bits (q, k and v to 12 heads, about 18,000 wires) from one
module, which the placer squeezed into the already full SLR1. So the
floorplan has a second job besides spreading the PEs: give the attention
block (SpAttnKv + 12 heads + SpAttnOut) room, ideally its own die region
with the heads next to SpAttnKv, so those 36 wide streams stay local.

The board keeps the v1 bitstream (143.8 tokens/s). The build defaults are set
to `KERNEL_FREQ=100`, which reproduces v1's 10 ns implementation constraint
explicitly; higher values are for floorplanned builds. Logs of the failed run:
`build/kernels/spatial/vpp_hw_v2_250mhz_failed/` and
`build/jobs/spatial_hw_v2_250mhz_failed.out`.

## 7. Floorplan (v3) and relays (v4): 196.5 MHz, 275.9 tokens/s

Branch `spatial-floorplan`. Both builds target 200 MHz (`KERNEL_FREQ=200`)
and use the same task-to-die assignment, `kernels/spatial/floorplan.tcl`
(Vivado pblocks, applied by the clock hook via `FLOORPLAN_TCL`):

- SLR0 (next to HBM): the 12 weight readers, their URAM FIFOs, the 12 PEs,
  Io, Collect (and SpBcast in v4);
- SLR1: Ctrl, SpAttnKv, SpAttnOut and heads 0-3;
- SLR2: heads 4-11.

TAPA's own floorplan flow (`--run-add-pipeline`) needs the RapidStream
optimizer/exporter, which we do not have, so pipeline registers on die
crossings were not inserted automatically.

**v3: floorplan only, no code change.** Placement reached ~180 MHz
(worst slack -0.54 ns at 5 ns), routing ended with 11 overlaps (fixed by
rerunning `route_design` on the checkpoint), and the routed clock fell to
~105 MHz (worst slack -4.2 ns). CLB use per SLR was balanced (78 / 89 / 85%).
The worst paths were inside every attention head: one pipeline enable
driving ~2,000 register enables, 9.3 ns of which 99% wire. Floorplanning fixed
where things are, but not how far one control signal has to travel.

**v4: v3 plus fewer die crossings and fanout optimization.**

1. *SpBcast*: Ctrl writes the input vector once; a relay task in SLR0 copies
   it to the 12 PEs. One 512-bit stream crosses SLR1 -> SLR0 instead of 12.
2. *SpKvDist x3 / SpOGather x3*: SpAttnKv sends one q/k and one v stream per
   KV group (4 heads) instead of 3 streams per head; a distributor next to
   each group feeds its 4 heads, and a gatherer merges their outputs. 36 + 12
   head streams become 6 + 3 group streams.
3. *Implementation options* (`PHYS_OPT=1`): `phys_opt_design
   -directive AggressiveFanoutOpt` and post-route `phys_opt_design`, which
   replicate or buffer high-fanout enables.

Each new task loops once per layer (`LOOP_FLATTEN off`), the rule from
section 2. Verified by software simulation (81/81) and a 2-layer RTL
co-simulation (5/5).

| | v1 | v3 (floorplan) | **v4 (floorplan + relays)** |
|---|---|---|---|
| Clock target during implementation | 100 MHz | 200 MHz | 200 MHz |
| Routing | clean | 11 overlaps, fixed by hand | **clean (0 overlaps)** |
| Worst kernel slack | -0.02 ns @ 10 ns | -4.2 ns @ 5 ns | **-0.089 ns @ 5 ns** |
| Final kernel clock | 102 MHz | ~105 MHz (estimate) | **196.5 MHz** |
| CLB use per SLR (0 / 1 / 2) | 84 / 94 / 47% | 78 / 89 / 85% | 75 / 84 / 88% |
| SLLs used, SLR1-0 / SLR2-1 | 41 / 60% | 64 / 52% | 64 / 36% |
| Worst path | FIFO flag, 9.2 ns, 96% wire | head enable, 9.3 ns, 99% wire | SpAttnKv AXI flag -> enables, 4.9 ns, 93% wire |

(Sources: `build/kernels/spatial/vpp_hw/reports/link/imp/` in the floorplan
worktree: `impl_1_slr_util_routed.rpt`,
`impl_1_hw_bb_locked_timing_summary_postroute_physopted.rpt`; the final clock
is Vitis's auto-scaled value in `vpp_hw/logs/link/`. v3 values from its
placed reports and the route-fix run in `build/fix_route/`.)

**On the board** (`build/bin/spatial_main --bitstream=build/kernels/spatial/spatial_v4_196mhz.xclbin --check`):

- **275.9 tokens/s** generation (31 tokens in 112.4 ms, 5-token prompt),
  **3.58 ms per kernel call**; 32/32 token IDs match the golden output.
- 200-token runs: 268-270 tokens/s (longer contexts, more attention work).
- That is **1.92x v1** (143.8) for a 1.93x clock ratio (196.5 / 102), so the
  PEs stay as busy as before (~92%): the design is still compute-bound and
  scales with the clock, as the cycle model predicts.
- Against the CPU baseline (52.7 tokens/s): **5.2x**.

The new worst path is again a control fanout, now in SpAttnKv (an AXI write
FIFO's full flag gating the pipeline enables), but 4.9 ns instead of 9.2 ns.
Next steps from here: pipeline the KV-cache write or split SpAttnKv per KV
group (toward ~250 MHz); more PEs (the 24-PE design failed on die-crossing
wires, not on logic) would need the same relay treatment for the weight and
output streams.

## Reproducing

```
FLOORPLAN_TCL=$PWD/kernels/spatial/floorplan.tcl KERNEL_FREQ=200 PHYS_OPT=1 kernels/spatial/build_hw.sh   # v4, ~10.5 h
kernels/spatial/build_hw.sh                       # HLS + hardware build (detached), ~6-9 h, 100 MHz (v1)
KERNEL_FREQ=200 SKIP_HLS=1 kernels/spatial/build_hw.sh   # relink an existing .xo at another clock target
make -C src/spatial                                # host program
build/bin/spatial_main --bitstream=build/kernels/spatial/spatial.xclbin --check
```
