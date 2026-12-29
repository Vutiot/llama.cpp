#!/system/bin/sh
# usage: sh run_vec.sh test|ops|bench|tiles, or all, detached: setsid nohup sh run_vec.sh all > chain_vec.txt 2>&1 < /dev/null &
# Finished steps are skipped on a restart. Do not start two copies, and not at the same time as run_cm.sh.
# Generation (matrix times vector) variants for quantized types. cm/ = master fd36a77c + local switches, all off by default:
# GGML_VK_RM_STD / GGML_VK_RM_K = rows per workgroup (defaults on Mali 1 and 2; Q4_0 uses twice RM_STD)
# GGML_VK_MV_K = weights per invocation and iteration for Q8_0 and Q4_0 (default 8, or 16, 32), GGML_VK_MV_LARGE=1 = 64 invocations
# GGML_VK_BK_STEP = 1|2|4 blocks loaded at once in the prompt shader (default 4), GGML_VK_N_FIRST=1 = other tile order
MIN_KB=3500000
cd "$(dirname "$0")" || exit 1; mkdir -p out; bad=0
unset GGML_VK_WT_L GGML_VK_DISABLE_COOPMAT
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
V() { case $1 in # variant to switches
  base) echo A=0;; r2) echo GGML_VK_RM_STD=2;; r4) echo GGML_VK_RM_STD=4;; k16) echo GGML_VK_MV_K=16;; k32) echo GGML_VK_MV_K=32;;
  k32r2) echo GGML_VK_MV_K=32 GGML_VK_RM_STD=2;; k32r4) echo GGML_VK_MV_K=32 GGML_VK_RM_STD=4;;
  kr1) echo GGML_VK_RM_K=1;; kr4) echo GGML_VK_RM_K=4;; large) echo GGML_VK_MV_LARGE=1;;
  bk2) echo GGML_VK_BK_STEP=2;; bk1) echo GGML_VK_BK_STEP=1;; nf) echo GGML_VK_N_FIRST=1;; bk2nf) echo GGML_VK_BK_STEP=2 GGML_VK_N_FIRST=1;; esac; }
STD="base r2 r4 k16 k32 k32r2 k32r4 large"; K="base kr1 kr4 large"
vars() { case $1 in q4_K|Q4_K_M) echo $K;; *) echo $STD;; esac; }
case $1 in
test) for q in q8_0 q4_0 q4_K; do
    for v in $(vars $q); do s_ v_test_${q}_$v $OFF $(V $v) $T test $G "type_a=$q,.*m=(1536|6144|256),n=(1|8),k"; done
    for v in bk2 bk1 nf; do s_ v_test_${q}_$v $OFF $(V $v) $T test $G "type_a=$q,.*m=(1536|256),n=(16|64|128|512),k"; done
  done
  grep -c FAIL out/v_test_*.log; true;;
ops) for r in 1 2; do for q in q8_0 q4_0 q4_K; do for v in $(vars $q); do
    s_ v_ops_${q}_${v}_$r $OFF $(V $v) $T perf $G "type_a=$q,.*m=(1536|6144|2048),n=(1|8),k"
  done; done; done;;
bench) for r in 1 2; do for f in Q8_0 Q4_0 Q4_K_M; do for v in $(vars $f); do
    s_ v_bench_${f}_${v}_$r $OFF $(V $v) ./cm/llama-bench -m $D/Qwen3-0.6B-$f.gguf -ngl 99 -r 3 -p 0 -n 128
  done; done; done;;
tiles) for r in 1 2; do for f in Q8_0 Q4_0 Q4_K_M; do for v in base bk2 bk1 nf bk2nf; do
    s_ v_tiles_${f}_${v}_$r $OFF $(V $v) ./cm/llama-bench -m $D/Qwen3-0.6B-$f.gguf -ngl 99 -r 3 -p 512 -n 0
  done; done; done;;
all) for p in test ops bench tiles; do echo "#### $p"; sh ./run_vec.sh $p || exit 1; done; echo "#### END";;
esac
