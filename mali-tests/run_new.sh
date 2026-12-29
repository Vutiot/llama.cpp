#!/system/bin/sh
# usage: sh run_new.sh test|stats|gen|prompt|par|full, or all, detached: setsid nohup sh run_new.sh all > chain_new.txt 2>&1 < /dev/null &
# Finished steps are skipped on a restart. Do not start two copies, and not at the same time as another run_*.sh.
# cm/ = master fd36a77c + local switches, all off by default (see source/). New ones:
# GGML_VK_MV_FLAGS: Q8_0 and Q4_0 generation, 1 = 16-bit float dot products, 2 = vector loads of the weights, 3 = both
# GGML_VK_Q4K_MODE: Q4_K generation, 1 = activation sums computed once, 2 = the same with 16-bit float dot products
# GGML_VK_RM_STD_INT, GGML_VK_MVQ_VL: rows and vector loads for GGML_VK_FORCE_MMVQ (Q8_0 now takes a whole block per step)
# GGML_VK_B_DIRECT=1: prompt shader reads activations without shared memory
# GGML_VK_MV_COLS=n: apply the generation switches to at most n columns only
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
A=256,64,128,32,16,1,4,4,16
V() { F=GGML_VK_MV_FLAGS; K=GGML_VK_MV_K; R=GGML_VK_RM_STD; M="GGML_VK_FORCE_MMVQ=1 GGML_VK_RM_STD_INT"; Q=GGML_VK_Q4K_MODE; S=GGML_VK_RM_K
  case $1 in
  base) echo Z=0;; r2) echo $R=2;; k32r4) echo $K=32 $R=4;;
  f1r2) echo $F=1 $R=2;; f2r2) echo $F=2 $R=2;; f3r2) echo $F=3 $R=2;; f1r4) echo $F=1 $R=4;; f2r4) echo $F=2 $R=4;; f3r4) echo $F=3 $R=4;;
  f3k16r2) echo $F=3 $K=16 $R=2;; f3k32r2) echo $F=3 $K=32 $R=2;; f1k32r4) echo $F=1 $K=32 $R=4;; f2k32r4) echo $F=2 $K=32 $R=4;;
  f3k32r4) echo $F=3 $K=32 $R=4;; f3k32r8) echo $F=3 $K=32 $R=8;;
  q1) echo $M=1;; q4) echo $M=4;; q4v) echo $M=4 GGML_VK_MVQ_VL=1;; q8v) echo $M=8 GGML_VK_MVQ_VL=1;;
  m1) echo $Q=1;; m2) echo $Q=2;; m1r4) echo $Q=1 $S=4;; m2r4) echo $Q=2 $S=4;; m2r1) echo $Q=2 $S=1;;
  p4) echo GGML_VK_WT_L=$A;; p2) echo GGML_VK_WT_L=$A GGML_VK_BK_STEP=2;; p1) echo GGML_VK_WT_L=$A GGML_VK_BK_STEP=1;;
  d4) echo GGML_VK_WT_L=$A GGML_VK_B_DIRECT=1;; d2) echo GGML_VK_WT_L=$A GGML_VK_B_DIRECT=1 GGML_VK_BK_STEP=2;; d1) echo GGML_VK_WT_L=$A GGML_VK_B_DIRECT=1 GGML_VK_BK_STEP=1;;
  dd) echo GGML_VK_B_DIRECT=1;; esac; }
gen() { case $1 in q8_0|Q8_0) echo base k32r4 f1r4 f2r4 f3r4 f1k32r4 f2k32r4 f3k32r4 f3k32r8 q1 q4 q4v q8v;;
  q4_0|Q4_0) echo base r2 f1r2 f2r2 f3r2 f3k16r2 f3k32r2 f3r4;; *) echo base m1 m2 m1r4 m2r4 m2r1;; esac; }
PR="p4 p2 p1 d4 d2 d1 dd"
L="-ngl 99 -r 3"; Q3=$D/Qwen3-0.6B
case $1 in
test) for q in q8_0 q4_0 q4_K; do
    for v in $(gen $q); do s_ n_test_${q}_$v $OFF $(V $v) $T test $G "type_a=$q,.*m=(1536|6144|256),n=(1|8),k"; done
    for v in $PR; do s_ n_test_${q}_$v $OFF $(V $v) $T test $G "type_a=$q,.*m=(1536|256),n=(16|64|128|512),k"; done
  done; grep -c FAIL out/n_test_*.log; true;;
gen) for r in 1 2; do for f in Q8_0 Q4_0 Q4_K_M; do for v in $(gen $f); do
    s_ n_gen_${f}_${v}_$r $OFF $(V $v) ./cm/llama-bench -m $Q3-$f.gguf $L -p 0 -n 128
  done; done; done;;
prompt) for r in 1 2; do for f in Q8_0 Q4_0 Q4_K_M; do for v in base $PR; do
    s_ n_pp_${f}_${v}_$r $OFF $(V $v) ./cm/llama-bench -m $Q3-$f.gguf $L -p 512 -n 0
  done; done; done;;
par) # 1 to 8 parallel sequences, for the variants with a chance
  p_() { f=$1; shift; for v in "$@"; do s_ n_par_${f}_$v $OFF $(V $v) ./cm/llama-batched-bench -m $Q3-$f.gguf -ngl 99 -c 2048 -npp 16 -ntg 32 -npl 1,2,3,4,5,6,7,8; done; }
  p_ Q8_0 base k32r4 f3k32r4 f3r4 q4v; p_ Q4_0 base r2 f3r2; p_ Q4_K_M base m1 m2;;
stats) # compiler statistics of the driver, if it gives any
  for q in q8_0 q4_0 q4_K; do for v in $(gen $q); do for n in 1 8; do
    s_ n_stats_${q}_${v}_$n GGML_VK_PIPELINE_STATS=mul_mat_vec_$(echo $q | tr K k) $OFF $(V $v) $T test $G "type_a=$q,.*m=256,n=$n,k"
  done; done; done
  for q in q8_0 q4_0 q4_K; do for v in base $PR; do
    s_ n_stats_${q}_pp_$v GGML_VK_PIPELINE_STATS=matmul_$(echo $q | tr K k)_q8_1 $OFF $(V $v) $T test $G "type_a=$q,.*m=256,n=512,k"
  done; done;;
full) # complete MUL_MAT list: sh run_new.sh full q8_0 f3k32r4
  s_ n_full_$2_$3 PIXEL_SHAPES= $OFF $(V $3) env -u PIXEL_SHAPES $T test $G "type_a=$2,"; grep -c FAIL out/n_full_$2_$3.log; true;;
all) for p in test stats gen prompt par; do echo "#### $p"; sh ./run_new.sh $p || exit 1; done; echo "#### END";;
esac
