#!/bin/bash
# Hardware build of the spatial kernel for the U55C board, detached from the
# terminal: HLS (.xo), then v++ link (synthesis, place and route, bitstream)
# -> build/kernels/spatial/spatial.xclbin. Takes many hours.
#
#   kernels/spatial/build_hw.sh            # start (returns immediately)
#   tail -f build/jobs/spatial_hw.out      # progress; ends with "== xclbin exit <code>"
#   tail -1 build/jobs/mem.log             # workspace memory use (cgroup limit, not the host's)
#   PROFILE=1 kernels/spatial/build_hw.sh  # debug build: AXI monitors on all memory ports
#   FLOORPLAN_TCL=$PWD/kernels/spatial/floorplan.tcl KERNEL_FREQ=200 kernels/spatial/build_hw.sh
#                                          # die assignment + 200 MHz implementation target
#   SKIP_HLS=1 kernels/spatial/build_hw.sh # reuse build/kernels/spatial/spatial.xo (copied from
#                                          # another machine; no TAPA needed), link only
#
# Workarounds for this server (Vivado 2024.2 on Ubuntu 24.04):
# * Vivado segfaults inside the system libudev and v++ then hangs forever:
#   a stand-in libudev (tools/fakeudev) is put first on LD_LIBRARY_PATH, and a
#   watchdog stops the build if a Vivado crash log (hs_err_pid*.log) appears.
# * The workspace memory limit (not the host's) kills the whole workspace if
#   exceeded: keep SYNTH_JOBS small (default 2; needs ~32 GB, 64 GB to be safe).
set -e
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
cd "$ROOT"
mkdir -p build/jobs build/fakeudev
gcc -shared -fPIC -O2 -Wl,-soname,libudev.so.1 tools/fakeudev/udev_shim.c -o build/fakeudev/libudev.so.1
touch build/jobs/.hw_start
TARGETS="tb hls xclbin"
XO=build/kernels/spatial/spatial.xo
if [ "${SKIP_HLS:-0}" = 1 ]; then
  [ -f "$XO" ] || { echo "SKIP_HLS=1 but $XO is missing"; exit 1; }
  TARGETS="xclbin -o $ROOT/$XO"   # make: treat the .xo as up to date
fi

setsid nohup bash -c "
  export LD_LIBRARY_PATH=$ROOT/build/fakeudev\${LD_LIBRARY_PATH:+:\$LD_LIBRARY_PATH}
  make -C kernels/spatial $TARGETS SYNTH_JOBS=${SYNTH_JOBS:-2} KERNEL_FREQ=${KERNEL_FREQ:-100} PROFILE=${PROFILE:-0} FLOORPLAN_TCL=${FLOORPLAN_TCL:-} PHYS_OPT=${PHYS_OPT:-0}
  echo \"== xclbin exit \$? \$(date '+%F %T')\"
" > build/jobs/spatial_hw.out 2>&1 < /dev/null &

# memory log + crash watchdog (until the build ends)
setsid nohup bash -c "
  while ! grep -q 'xclbin exit' build/jobs/spatial_hw.out 2>/dev/null; do
    echo \"\$(date +%F_%T) cur_GB=\$(( \$(cat /sys/fs/cgroup/memory.current)/1073741824 )) anon_GB=\$(( \$(grep '^anon ' /sys/fs/cgroup/memory.stat | cut -d' ' -f2)/1073741824 )) limit_GB=\$(( \$(cat /sys/fs/cgroup/memory.max)/1073741824 )) \$(grep oom_kill /sys/fs/cgroup/memory.events | tr '\n' ' ')\" >> build/jobs/mem.log
    if [ -n \"\$(find build/kernels/spatial/vpp_hw -name 'hs_err*' -newer build/jobs/.hw_start 2>/dev/null | head -1)\" ]; then
      echo '== watchdog: Vivado crashed (hs_err log in build/kernels/spatial/vpp_hw), stopping v++' >> build/jobs/spatial_hw.out
      pkill -f 'unwrapped/lnx64.o/v[+][+] -l -t hw'
    fi
    sleep 60
  done
" > /dev/null 2>&1 < /dev/null &
echo "started: tail -f $ROOT/build/jobs/spatial_hw.out"
