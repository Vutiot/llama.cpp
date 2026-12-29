#!/system/bin/sh
# usage: sh run_cm.sh shapes|order|test|ops|bench, or all, detached: setsid nohup sh run_cm.sh all > chain.txt 2>&1 < /dev/null &
# Finished steps are skipped on a restart. Do not start two copies.
# int8 cooperative matrix for quantized types on Mali. cm/ = master fd36a77c + local switches:
# GGML_VK_LOG_CM=1 prints the shapes, GGML_VK_MALI_CM1_INT=1..4 turns the int8 path on (the value is the element order),
# GGML_VK_CM1_STRIDE=1 counts the load strides in int8 elements instead of array elements (Dawn and ncnn do this on Mali),
# GGML_VK_CM1_L=bm,bn,wm,wn sets its large tile. "off" = GGML_VK_DISABLE_COOPMAT=1, the fastest path so far for these types.
cd "$(dirname "$0")" || exit 1; mkdir -p out; bad=0
MIN_KB=3500000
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
export PIXEL_SHAPES=1; unset GGML_VK_MALI_CM1_INT GGML_VK_CM1_L GGML_VK_CM1_STRIDE
D=/data/local/tmp/qwen3_20261228
cool() { # wait until the battery is at 36.0 C or less, 2 minutes at most
  c=0; while [ $(dumpsys battery | awk '/temperature/{print $2}') -gt 360 ] && [ $c -lt 12 ]; do sleep 10; c=$((c+1)); done
  [ "$(dumpsys battery | awk '/temperature/{print $2}')" -ge 420 ] && { echo "STOP: 42 C"; exit 1; }
  sleep 5; }
O=$(cat out/order2 2>/dev/null); X="GGML_VK_CM1_STRIDE=${O#* } GGML_VK_MALI_CM1_INT=${O% *}"
s_() { # name, args. Skips finished steps.
  grep -qs '^step_rc=0' out/$1.log && return
  n_=$1; shift; cool; step $n_ 300 "$@"; }
T="./cm/test-backend-ops"; G="-o MUL_MAT -b Vulkan0 -p"
OFF=GGML_VK_DISABLE_COOPMAT=1
case $1 in
shapes) s_ cm_shapes GGML_VK_LOG_CM=1 $T test $G 'type_a=q8_0,.*m=256,n=1,k'; grep '^coopmat' out/cm_shapes.log | sort -u; true;;
order) # find the element order that gives correct results
  for o in "4 1" "2 1" "3 1" "1 1" "4 0"; do
    n=cm_order_${o% *}_stride_${o#* }
    s_ $n GGML_VK_MALI_CM1_INT=${o% *} GGML_VK_CM1_STRIDE=${o#* } GGML_VK_CM1_L=64,64,16,32 $T test $G 'type_a=(q8_0|q4_0),.*m=256,n=(9|32|64),k'
    f=out/$n.log; ok=$(grep -c 'MUL_MAT.*OK' $f); bad_=$(grep -c 'FAIL' $f); echo "order and stride $o: $ok ok, $bad_ fail"
    if grep -qs "^step_rc=0" $f && [ "$ok" -gt 0 ] && [ "$bad_" = 0 ]; then echo "$o" > out/order2; exit 0; fi
  done
  echo "STOP: no element order gives correct results"; exit 1;;
test) [ -n "$O" ] || { echo "STOP: run order first"; exit 1; }
  for q in q8_0 q4_0 q4_K q6_K; do
    s_ cm_test_$q $X GGML_VK_CM1_L=64,64,16,32 $T test $G "type_a=$q,.*m=(1536|6144|256),n=(9|13|16|17|24|32|64|128),k"
  done
  unset PIXEL_SHAPES; s_ cm_test_list $X GGML_VK_CM1_L=64,64,16,32 $T test $G 'type_a=(q8_0|q4_0|q4_K|q6_K)'
  grep -c FAIL out/cm_test_*.log; true;;
ops) [ -n "$O" ] || { echo "STOP: run order first"; exit 1; }
  for r in 1 2; do for q in q8_0 q4_0 q4_K q6_K; do
    P="type_a=$q,.*m=1536,n=(9|16|32|64|512),k"
    s_ cm_ops_off_${q}_$r $OFF $T perf $G "$P"
    s_ cm_ops_a_${q}_$r $X GGML_VK_CM1_L=64,64,16,32 $T perf $G "$P"
    s_ cm_ops_b_${q}_$r $X GGML_VK_CM1_L=64,128,32,32 $T perf $G "$P"
    s_ cm_ops_c_${q}_$r $X GGML_VK_CM1_L=128,64,32,16 $T perf $G "$P"
  done; done;;
bench) [ -n "$O" ] || { echo "STOP: run order first"; exit 1; }
  for r in 1 2; do for f in Q8_0 Q4_0 Q4_K_M; do
    A="-m $D/Qwen3-0.6B-$f.gguf -ngl 99 -r 3 -p 512 -n 0"
    s_ cm_bench_off_${f}_$r $OFF ./cm/llama-bench $A
    s_ cm_bench_a_${f}_$r $X GGML_VK_CM1_L=64,64,16,32 ./cm/llama-bench $A
    s_ cm_bench_b_${f}_$r $X GGML_VK_CM1_L=64,128,32,32 ./cm/llama-bench $A
    s_ cm_bench_c_${f}_$r $X GGML_VK_CM1_L=128,64,32,16 ./cm/llama-bench $A
  done; done;;
all) for p in shapes order test ops bench; do echo "#### $p"; sh ./run_cm.sh $p || exit 1; done; echo "#### END";;
esac
