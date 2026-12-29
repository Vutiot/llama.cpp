#!/system/bin/sh
# usage: sh run_mmvec.sh test|ops|stats|pp, or all, detached: setsid nohup sh run_mmvec.sh all > chain_mmvec.txt 2>&1 < /dev/null &
# GGML_VK_MMQ_VEC=1: prompt shader for Q4_0, Q8_0 and Q4_K with ivec4 instead of int in shared memory and registers.
# Finished steps are skipped on a restart. Do not run next to another run_*.sh.
# A name is v (vectors) or s (as before), the tile letter, then BK_STEP; a trailing x reads the activations without shared memory.
# pp takes the variants to run from $PPV, for example: PPV="off sD2 vD2" sh run_mmvec.sh pp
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
V() { [ "$1" = off ] && { echo Z=0; return; }
  case $1 in v*) echo GGML_VK_MMQ_VEC=1;; esac
  case $1 in *x) echo GGML_VK_B_DIRECT=1;; esac
  case $1 in ?A*) t=256,64,128,32,16,1,4,4,16;; ?D*) t=256,64,128,32,16,1,2,4,16;; ?E*) t=512,128,128,32,16,1,4,4,16;;
    ?F*) t=256,64,128,32,16,1,2,8,16;; ?G*) t=256,64,128,32,16,1,4,8,16;; ?H*) t=128,64,64,32,16,1,4,4,16;; ?J*) t=256,64,64,32,8,1,4,4,16;; esac
  echo GGML_VK_WT_L=$t
  case $1 in ??1*) echo GGML_VK_BK_STEP=1;; ??2*) echo GGML_VK_BK_STEP=2;; esac; }
ALL="off sA2 sD2 vA4 vA2 vA1 vD4 vD2 vD1 vE2 vF2 vG2 vH2 vJ2 vA2x vD2x"
L="-ngl 99 -r 3"; Q3=$D/Qwen3-0.6B
case $1 in
test) for q in q4_K q8_0 q4_0; do for v in $ALL; do
    s_ v_test_${q}_$v $OFF $(V $v) $T test $G "type_a=$q,.*m=(1536|256),n=(64|128|512),k"
  done; done; grep -c FAIL out/v_test_*.log; true;;
ops) for q in q4_K q8_0 q4_0; do for v in $ALL; do
    s_ v_ops_${q}_$v $OFF $(V $v) $T perf $G "type_a=$q,.*m=1536,n=(128|512),k"
  done; done;;
stats) for q in q4_K q8_0 q4_0; do for v in $ALL; do
    s_ v_stats_${q}_$v GGML_VK_PIPELINE_STATS=matmul_$(echo $q | tr K k)_q8_1 $OFF $(V $v) $T test $G "type_a=$q,.*m=256,n=512,k"
  done; done;;
pp) for r in 1 2; do for f in Q4_K_M Q8_0 Q4_0; do for v in ${PPV:-off sD2 vD2}; do
    s_ v_pp_${f}_${v}_$r $OFF $(V $v) ./cm/llama-bench -m $Q3-$f.gguf $L -p 128,512 -n 0
  done; done; done;;
all) for p in test ops stats; do echo "#### $p"; sh ./run_mmvec.sh $p || exit 1; done; echo "#### END";;
esac
