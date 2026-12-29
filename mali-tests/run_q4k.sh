#!/system/bin/sh
# usage: sh run_q4k.sh all, detached: setsid nohup sh run_q4k.sh all > chain_q4k.txt 2>&1 < /dev/null &
# Answer speed for Q4_K_M. GGML_VK_Q4K_MODE=3: 8 threads for a block, each loads 16 bytes of weights and all scales at once.
# r1, r2, r4, r8 = rows for each workgroup (GGML_VK_RM_K, which also changes the other K types). Finished steps are skipped.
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
V() { case $1 in base) echo Z=0;; r*) echo GGML_VK_RM_K=${1#r};; m*) echo GGML_VK_Q4K_MODE=3 GGML_VK_RM_K=${1#m};; esac; }
ALL="base m1 m2 m4 m8"; L="-ngl 99 -r 3"; Q3=$D/Qwen3-0.6B
case $1 in
all) for v in m1 m2 m4 m8; do s_ k_test_$v $OFF $(V $v) $T test $G "type_a=q4_K,.*m=(1536|6144|256),n=(1|2|4|8),k"; done; grep -c FAIL out/k_test_*.log
  for v in $ALL; do s_ k_ops_$v $OFF $(V $v) $T perf $G "type_a=q4_K,.*n=(1|2),k"; done
  for v in $ALL; do s_ k_stats_$v GGML_VK_PIPELINE_STATS=mul_mat_vec_q4_k $OFF $(V $v) $T test $G "type_a=q4_K,.*m=256,n=1,k"; done
  for r in 1 2; do for v in $ALL; do s_ k_gen_${v}_$r $OFF $(V $v) ./cm/llama-bench -m $Q3-Q4_K_M.gguf $L -p 0 -n 128; done; done
  echo "#### END";;
esac
