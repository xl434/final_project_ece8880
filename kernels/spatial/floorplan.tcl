# Die (SLR) assignment for the 12-PE spatial kernel, applied before placement
# (sourced by the kernel clock hook, kernels/kernel_clk.tcl.in). Each task
# instance goes into the shell's region for one die (pblock_dynamic_SLR0/1/2).
# Streams with both ends on one die go with them; streams that cross dies are
# left to the placer. Why this split: results/board_implementation.md.
#
#   SLR0 (HBM side): weight readers, PEs and their FIFOs, SpBcast, Io, Collect
#   SLR1: Ctrl, SpAttnKv, SpAttnOut, KV group 0 (heads 0-3 + SpKvDist_0 + SpOGather_0)
#   SLR2: KV groups 1 and 2 (heads 4-11 + their SpKvDist / SpOGather)
# Only one stream per direction crosses for the GEMV input (xb_s) and two per
# group for attention (kg_s, vg_s; og_s back), instead of 12 and 36.
set k level0_i/ulp/SpatialDecode_1/inst

proc fp_assign {slr names} {
  set cells {}
  foreach n $names {
    set c [get_cells -quiet $::k/$n]
    if {[llength $c] == 0} { puts "floorplan.tcl: WARNING no cell $::k/$n" } else { lappend cells {*}$c }
  }
  add_cells_to_pblock [get_pblocks pblock_dynamic_SLR$slr] $cells
  puts "floorplan.tcl: [llength $cells] cells -> pblock_dynamic_SLR$slr"
}

set s0 {SpIo_0 SpCollect_0 SpBcast_0}
for {set i 0} {$i < 12} {incr i} { lappend s0 SpWReader_$i SpPE_$i w_s_$i x_s_$i y_s_$i }
set s1 {SpCtrl_0 SpAttnKv_0 SpAttnOut_0 qkv_s ao_s}
set s2 {}
for {set g 0} {$g < 3} {incr g} {
  set grp [list SpKvDist_$g SpOGather_$g]
  if {$g == 0} { lappend grp kg_s_$g vg_s_$g og_s_$g }
  for {set hh 0} {$hh < 4} {incr hh} {
    set h [expr {4 * $g + $hh}]
    lappend grp SpAttnHead_$h q_s_$h k_s_$h v_s_$h o_s_$h
  }
  if {$g == 0} { lappend s1 {*}$grp } else { lappend s2 {*}$grp }
}
fp_assign 0 $s0
fp_assign 1 $s1
fp_assign 2 $s2
