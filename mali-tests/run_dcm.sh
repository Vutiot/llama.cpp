#!/system/bin/sh
# usage: sh run_dcm.sh test|ops|short|stats|list|pp, or all, detached: setsid nohup sh run_dcm.sh all > chain_dcm.txt 2>&1 < /dev/null &
# int8 cooperative matrix without shared memory (mul_mmq_cm1_direct.comp), Q8_0, Q4_0, Q4_K and Q6_K.
# GGML_VK_CM1_DIRECT=bm,bn is the tile. GGML_VK_CM1_NFIRST=1 changes the order of the workgroups. GGML_VK_CM1_MIX=1 uses it as the
# small tile only, up to GGML_VK_TILE_N columns, with the integer dot product tile D2 above.
# A name is rows x columns; a trailing n sets NFIRST, a leading M sets MIX. "off" = no cooperative matrix, "D2" = our best tile without it.
# short: 2 to 8 columns, matrix-vector shader (base) against this one (GGML_VK_MMV_MAX_COLS=1).
# list (complete MUL_MAT list) and pp take their variants from $PPV: PPV="off D2 M16x16" sh run_dcm.sh pp
# A leading A sets GGML_VK_CM1_AUTO: like M, with switch points for each type, also against the matrix-vector shader.
# Finished steps are skipped on a restart. Do not run next to another run_*.sh.
MIN_KB=3500000
cd "$(dirname "$0")" || exit 1; mkdir -p out; bad=0
unset GGML_VK_WT_L GGML_VK_WT_M GGML_VK_WT_S GGML_VK_TILE_N GGML_VK_DISABLE_COOPMAT
export GGML_VK_MMV_MAX_COLS=8   # keep our 16-column change off
step() { # name, timeout in s, then VAR=x ... args
  name=$1; to=$(($2*5)); shift 2
  grep -qs '^step_rc=0' out/$name.log && { echo "DONE earlier: $name"; return; }
  [ $bad -ge 2 ] && { echo "STOP: two steps in a row ended badly, skip $name"; return; }
  avail=$(awk '/MemAvailable/{print $2}' /proc/meminfo)
  [ "$avail" -lt $((MIN_KB + 1000000)) ] && { echo "SKIP $name: only $avail kB free"; return; }
  echo "== $name temp=$(dumpsys battery | awk '/temperature/{print $2}') free=$avail"
  # adbd children start at oom_score_adj -1000: raise it so that this process is the first one killed
  ( echo 900 > /proc/self/oom_score_adj 2>/dev/null; exec env "$@" ) > out/$name.log 2>&1 &
  pid=$!; t=0; low=$avail
  while kill -0 $pid 2>/dev/null; do
    sleep 0.2; t=$((t+1))
    a=$(awk '/MemAvailable/{print $2}' /proc/meminfo)
    [ "$a" -lt "$low" ] && low=$a
    if [ "$a" -lt $MIN_KB ]; then kill -9 $pid; echo "KILLED $name: memory $a kB"; fi
    if [ $t -ge $to ]; then kill -9 $pid; echo "KILLED $name: timeout"; fi
  done
  wait $pid; rc=$?
  if [ $rc -ge 128 ]; then bad=$((bad+1)); else bad=0; fi
  echo "step_rc=$rc" >> out/$name.log
  echo "exit $rc $((t/5))s low=$low fail_lines=$(grep -c FAIL out/$name.log)"
}
export PIXEL_SHAPES=1; unset GGML_VK_MALI_CM1_INT GGML_VK_CM1_L
D=/data/local/tmp/qwen3_20261228
cool() { # wait until the battery is at 36.0 C or less, 2 minutes at most
  c=0; while [ $(dumpsys battery | awk '/temperature/{print $2}') -gt 360 ] && [ $c -lt 12 ]; do sleep 10; c=$((c+1)); done
  [ "$(dumpsys battery | awk '/temperature/{print $2}')" -ge 420 ] && { echo "STOP: 42 C"; exit 1; }
  sleep 5; }
s_() { # name, args. Skips finished steps.
  grep -qs '^step_rc=0' out/$1.log && return
  n_=$1; shift; cool; step $n_ 300 "$@"; }
T="./cm/test-backend-ops"; G="-o MUL_MAT -b Vulkan0 -p"
OFF=GGML_VK_DISABLE_COOPMAT=1
A=256,64,128,32,16,1,4,4,16
D2="GGML_VK_WT_L=256,64,128,32,16,1,2,4,16 GGML_VK_BK_STEP=2"; [ -n "$TN" ] || TN=48,48
V() { case $1 in
  off) echo $OFF;; D2) echo $OFF $D2;;
  *) t=${1#[MA]}; t=${t%n}; echo GGML_VK_MALI_CM1_INT=4 GGML_VK_CM1_DIRECT=${t%x*},${t#*x}
     case $1 in *n) echo GGML_VK_CM1_NFIRST=1;; esac
     case $1 in M*) echo GGML_VK_CM1_MIX=1 GGML_VK_TILE_N=$TN $D2;; A*) echo GGML_VK_CM1_AUTO=1 $D2;; esac;; esac; }
ALL="off D2 4x16 8x16 12x16 16x16 16x16n 4x32 8x32 8x32n 16x32 4x64 8x64n"; QS="q8_0 q4_K q6_K q4_0"
L="-ngl 99 -r 3"; Q3=$D/Qwen3-0.6B
case $1 in
test) for q in $QS; do for v in 4x16 12x16 16x16n 8x32 8x32n 4x64 8x64n M16x16; do
    s_ e_test_${q}_$v $(V $v) $T test $G "type_a=$q,.*m=(1536|256),n=(9|13|16|32|64|512),k"
  done; done; grep -c FAIL out/e_test_*.log; true;;
ops) for q in $QS; do for v in $ALL; do
    s_ e_ops_${q}_$v $(V $v) $T perf $G "type_a=$q,.*m=1536,n=(9|16|32|48|64|512),k"
  done; done;;
short) for q in $QS; do
    s_ e_short_${q}_base $OFF $T perf $G "type_a=$q,.*m=1536,n=(1|2|4|8|9),k"
    for v in 8x16 16x16; do
      s_ e_shortt_${q}_$v $(V $v) GGML_VK_MMV_MAX_COLS=1 $T test $G "type_a=$q,.*m=(1536|256),n=(1|2|4|8),k"
      s_ e_short_${q}_$v $(V $v) GGML_VK_MMV_MAX_COLS=1 $T perf $G "type_a=$q,.*m=1536,n=(1|2|4|8|9),k"
    done
  done;;
stats) for q in $QS; do for v in 4x16 8x16 16x16 8x32 4x64; do
    s_ e_stats_${q}_$v GGML_VK_PIPELINE_STATS=matmul_$(echo $q | tr K k)_q8_1 $(V $v) $T test $G "type_a=$q,.*m=256,n=64,k"
  done; done;;
list) for q in $QS; do for v in $PPV; do
    s_ e_list_${q}_$v $(V $v) env -u PIXEL_SHAPES $T test $G "type_a=$q,"
  done; done; grep -c FAIL out/e_list_*.log; true;;
pp) for r in 1 2; do for f in Q4_K_M Q8_0 Q4_0; do for v in ${PPV:-off D2 M16x16}; do
    s_ e_pp_${f}_${v}_$r $(V $v) ./cm/llama-bench -m $Q3-$f.gguf $L -p 9,16,32,48,64,128,512 -n 0
  done; done; done;;
all) for p in test ops short stats; do echo "#### $p"; sh ./run_dcm.sh $p || exit 1; done; echo "#### END";;
esac
