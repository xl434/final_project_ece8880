# Final presentation: slide plan (results and evaluation, 20-30 min)

Style follows the progress-update deck: teal titles, 3-5 bullets per slide,
one figure per slide, block diagrams in the same purple/yellow/blue box style,
and an orange side note whenever a number is an estimate rather than a
measurement.

**Storyline (one sentence):** decode is memory-bound, and the temporal design
wasted bandwidth on serialization. So we built a spatial dataflow design that
streams every weight once per token. It is correct on the board at
**143.8 tokens/s (2.7x CPU)**, and the gap to the plan is physical design (PE
count, clock), which we measured, explained and partly fixed.

**Four parts, 17 slides, ~25 min:**
- A. Recap: 3 slides, 3 min.
- B. Spatial design: 5 slides, 8 min.
- C. Place and route: 5 slides, 9 min.
- D. Results and wrap-up: 4 slides, 5 min.

**[new]** marks a figure that still has to be made; the data for it is listed.

---

## Part A: Recap

### 1. Title
- "LLM Inference on FPGA: Spatial GPT-2 Decode on the Alveo U55C"
- Subtitle: ECE 8880 Final Project, Results and Evaluation.

### 2. Recap: goal and the decode bottleneck
- GPT-2 small (124M, FP32), greedy decode, on the U55C. Prefill stays on the
  host (feedback from the progress talk).
- Each decode token reads every weight once: ~500 MB for ~0.25 GFLOP, about
  0.5 FLOP/byte, so decode is **memory-bound**.
- Bound: tokens/s <= bandwidth / bytes per token.
  - CPU: ~34 GB/s, so ~60 tok/s at best (measured 53).
  - U55C HBM: 460 GB/s, so up to ~900 tok/s.
- **Figure:** `results/figures/roofline.png`.

### 3. Recap: the temporal design and why it is not enough
- Six verified kernels (GEMV, attention, LayerNorm, GELU, LM head + argmax),
  run one at a time through HBM. This is the reuse of slides 21-22 of the
  progress deck.
- Problems:
  - 98 kernel launches per token;
  - one kernel active at a time;
  - only a few HBM channels busy.
- Estimated 125-212 tok/s (3-4x CPU), limited by serialization, not by data
  volume.
- **Figure:** the existing "Initial End to End Implementation" timeline (left).
  Add `results/figures/decode_temporal_vs_spatial.png` (right) as the
  motivation for spatial.
- Orange note: "estimates from HLS cycle counts, not measured".

---

## Part B: The spatial design

### 4. Spatial architecture: one launch per token
- All units are built at once and connected by on-chip streams; the host
  launches once per token.
- **12 weight readers -> 12 PEs:** every weight is streamed from HBM exactly
  once per token.
- **Ctrl:** LayerNorm, bias, GELU, residual and argmax run inline on the PE
  outputs. No separate kernels.
- **Attention:** AttnKv (KV cache in HBM) -> 12 head units -> AttnOut.
- **Figure [new]:** block diagram in the deck's style:
  - Data path: `HBM -> WReader x12 -> PE x12 -> Collect -> Ctrl`.
  - Ctrl -> `AttnKv <-> KV cache (HBM)` -> `Head x12` -> `AttnOut` -> Ctrl.
  - `Io` (token in/out) -> Ctrl.
  - Draw the replicated units as stacked boxes, and mark the x broadcast
    (Ctrl -> 12 PEs).

### 5. GEMV engine: where throughput comes from
- Each PE does 16 FP32 MACs per cycle at II=1, so 12 PEs do 192 MACs/cycle.
- Rows are interleaved across PEs (the same idea as the temporal GEMV slide).
- Each reader has a URAM prefetch FIFO of 8,192 x 512 bit, so the weights keep
  streaming while attention runs.
- Model: cycles/token ~ 124M weights / 192 = **646k cycles**. Throughput
  therefore equals PEs x clock.
- **Figure [new]:** cycles per token as one stacked horizontal bar:
  - GEMV 643k;
  - attention + LayerNorm + layer hand-offs ~83k;
  - total ~726k (from the cosim cycle counts). Label "88% in GEMV".

### 6. HLS report
- All loops II=1. The attention head's update is II=12 but only needed every
  48 cycles, so it is not a bottleneck.
- Estimated Fmax 349 MHz (logic alone is fast).
- Whole chip:

  | Resource | 12-PE build |
  |---|---|
  | LUT | 36.5% |
  | DSP | 40% |
  | BRAM | 13.6% |
  | URAM | 192 blocks |

- The surprise: the 12 attention heads use more than the 12 PEs.
- **Figure [new]:** horizontal bars of LUT and DSP per task group:

  | Task group | LUT | DSP |
  |---|---|---|
  | Heads | 219k | 2,460 |
  | Ctrl | 119k | 167 |
  | PEs | 64k | 972 |
  | AttnKv | 37k | 12 |
  | Readers | 29k | 0 |

  Or one table in the style of the "Kernel HLS Report" slide.

### 7. Verification: swsim -> cosim -> board
- Each step checks the step before it, at increasing cost:

  | Step | Result | Run time |
  |---|---|---|
  | Software simulation (swsim) | 81/81 checks vs the CPU reference (every layer, KV rows, logits, token) | seconds |
  | RTL cosim, 1 layer | pass | ~1 h |
  | RTL cosim, 2 layers | 5/5 (smallest build with a layer-to-layer hand-off) | ~3 h |
  | RTL cosim, 12 layers | with stream counters (found deadlock 2) | |
  | Board | 32/32 tokens match Hugging Face | |

- **Figure [new]:** the ladder as 5 boxes left to right, with the run time
  under each and a red marker at the two rungs where deadlocks appeared.

### 8. Two deadlocks that only RTL shows
- swsim runs C order; RTL runs HLS's pipeline schedule.
- **Ctrl:** HLS started the receive loop before the broadcast loop. Fixed by
  fusing the loops and using a non-blocking `try_read`.
- **AttnOut:** one 576-iteration pipeline over all 12 layers.
  - Layer 1's first read blocked while layer 0's last two words were still in
    later stages, which Ctrl needed. A circular wait.
  - Only the 12-layer build hangs; the 1-layer build drains. Found with stream
    counters (stuck at 46/48).
- **Rule:** a pipelined loop must not span a point where its next blocking read
  depends on its own unwritten output. Fix: one pipeline per layer.
- **Figure [new]:** a pipeline drawing with stages S1..S5:
  - S1 shows "read layer 1, word 0: BLOCKED (stream empty)";
  - S3 and S5 show words 46 and 47 of layer 0 frozen;
  - an arrow back from Ctrl says "needs words 46, 47 to start layer 1".

---

## Part C: Place and route

### 9. U55C physical constraints and the utilization threshold
- 3 dies (SLRs), HBM only at the bottom (SLR0), ~23k crossing wires (SLLs) per
  die boundary.
- HLS numbers are not enough: each die must stay below ~70-80% CLB use, and
  wide streams should not cross dies. 70% is TAPA's default usage limit.
- **24-PE plan:** HLS LUT 44%, DSP 51%, which fits on paper. Routing failed
  (congestion level 7, crossing demand up to 200%).
- So we cut to **12 PEs**, which routed.
- **Figure [new]:** the U55C as 3 stacked rectangles with HBM at the bottom,
  each die annotated with the 12-PE build's CLB use (84 / 94 / 47%). Color
  >80% red. Put the 23k SLL count on each boundary.

### 10. Why the first board image runs at 102 MHz
- We asked for 225 MHz; Vitis reported "timing failed, scaled to 102 MHz".
- The routed report shows the clock was **constrained at 10 ns (100 MHz)** all
  through place and route. `--kernel_frequency` never reached implementation.
- Fix: a pre-placement Tcl hook that redefines the kernel clock.
- With no target, Vivado had no reason to keep wires short. The worst paths
  are FIFO control signals: 9.2 ns, **96% wire delay**, 3 logic levels.
- **Figure [new]:** one critical path as a single bar, logic 0.4 ns vs wire
  8.8 ns. Next to it the contrast "HLS estimate 349 MHz vs achieved 102 MHz".

### 11. Raising the clock: congestion
- **v2:** the same design at a 250 MHz target, no floorplan.
  - Placement alone reached ~160 MHz (logic is not the limit).
  - The placer packed the middle die to **98%** CLB, so routing failed
    (168k overlaps).
- The router's hot spots are mostly in **attention**: AttnKv fans out 36
  streams of 512 bits (~18k wires) inside the full SLR1.
- **Figure [new]:** grouped bars of CLB use per SLR for v1 (84/94/47),
  v2 (79/98/58) and v3 (78/89/85), with a dashed line at 80%. This one chart
  carries the congestion and floorplan story.

### 12. Floorplanning
- TAPA's automatic floorplan (AutoBridge) needs RapidStream tools we do not
  have, so we wrote our own Vivado pblocks through the same Tcl hook.
- Assignment:
  - SLR0: Io, readers, PEs, Collect (next to HBM);
  - SLR1: Ctrl, AttnKv, AttnOut, heads 0-3;
  - SLR2: heads 4-11.
- **v3 (200 MHz target):**
  - load spread to 78/89/85%;
  - routing went from 168k overlaps to **11** (fixed with an incremental
    route);
  - but only **~108 MHz**.
- The worst paths moved inside the attention heads: a stalling pipeline's
  enable signal fans out to every register of a 205-DSP head.
- **Figure [new]:** the same 3-die sketch as slide 9, with the task groups
  drawn in their pblocks, plus a small outcome table:

  | Build | Target | Floorplan | Routed? | Clock |
  |---|---|---|---|---|
  | 24 PE | 300 MHz | no | no | n/a |
  | v1 | 100 MHz | no | yes | **102 MHz (board)** |
  | v2 | 250 MHz | no | no | n/a |
  | v3 | 200 MHz | yes | 11 overlaps | ~108 MHz |
  | v4 | 200 MHz | yes | (pending) | (pending) |

### 13. Applying the frequency-tuning lecture (v4)
- **Data broadcasting:**
  - Ctrl wrote one vector to 12 PE streams. Now Ctrl writes 1 stream and a
    Bcast relay on SLR0 fans it out.
  - AttnKv wrote 36 head streams. Now it writes 6, and one distributor per
    group of 4 heads fans them out locally.
  - Die-crossing streams: 12 -> 1 and 36 -> 6.
- **Control fanout:** Vivado `AggressiveFanoutOpt` plus post-route phys_opt.
- Verified: swsim 81/81; 2-layer cosim (running at the time of writing).
- **Figure [new]:** before/after drawing:
  - left: Ctrl -> 12 arrows crossing a dashed die boundary;
  - right: Ctrl -> 1 arrow across the boundary -> Bcast -> 12 short arrows.
  - Same pair for AttnKv (36 -> 6 + distributors).
- If v4 finishes before Tuesday, add its clock and tok/s to slide 12's table;
  otherwise present it as in progress.

---

## Part D: Results and wrap-up

### 14. Board result: 143.8 tokens/s
- Measured on the U55C:
  - **143.8 tok/s**, 6.9 ms/token;
  - 32/32 tokens identical to Hugging Face;
  - **2.7x the CPU** (52.7 tok/s, same model and precision).
- The PEs are busy 92% of the time: 646k ideal cycles vs 6.9 ms x 102 MHz.
- At 102 MHz the kernel reads ~72 GB/s of weights and does 36 GFLOP/s, against
  its own peak of 39 GFLOP/s.
- **Figure:** a terminal screenshot of `spatial_main --check` (the tok/s line
  plus "32/32 PASS") and the generated text. Optional live demo.

### 15. Expected vs actual tokens/s
- The cycle model predicts **140 tok/s** at 102 MHz; we measured **143.8**. The
  model is right.
- The gap to the plan is two physical losses:
  - half the PEs (routing);
  - a third of the clock (timing).
- **Figure [new]:** one horizontal bar chart, in tok/s, with the hatched or
  light bars labeled "estimate":

  | Bar | tok/s | Kind |
  |---|---|---|
  | CPU | 52.7 | measured |
  | Temporal | 125-212 | estimate |
  | Spatial cycle model, 12 PE @ 102 MHz | 140 | estimate |
  | Spatial on board | **143.8** | measured |
  | 12 PE @ 200 MHz | ~275 | projection |
  | Original plan, 24 PE @ 300 MHz | ~690 | estimate |

  Draw the HBM bound (~900) as a reference line.

### 16. Lessons learned
- **Architecture vs physics:** the throughput model held; what limited us was
  die capacity, crossing wires and fanout. Those should shape the architecture
  from the start, not only II and resource counts.
- **Check what the tool actually constrained:** "timing failed at 225 MHz" was
  really "never asked for more than 100 MHz".
- **Verify the full configuration in RTL:** both deadlocks passed swsim and
  the smaller RTL tests.

### 17. Next steps, then Questions
- Finish v4: smaller attention heads (split score from softmax/accumulate) and
  non-blocking head loops to cut the enable fanout. Then 200+ MHz gives ~275
  tok/s with the same 12 PEs.
- Registered die crossings (AutoBridge-style pipelining), then more PEs.
- Lower precision (FP16/INT8): fewer bytes per token, more MACs per DSP.
- Keep the reference slide from the progress deck, and add the
  frequency-tuning lecture and the TAPA docs to it.

---

## Leave out (time)
- The udev crash workaround, the container memory limits and build times.
- Temporal per-kernel details: they were in the progress talk.
- Hardware-emulation internals.

## Say clearly
- Measured: 143.8 tok/s, 32/32, 52.7 CPU.
- Estimates and projections: temporal, 275, 690.
- Board throughput was measured at short context (up to 37 positions).
  Attention cost grows with context; at context 128 the model gives ~140.
