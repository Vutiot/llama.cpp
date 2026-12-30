#!/system/bin/sh
# usage: sh run_best.sh list|split|pp|gen|fa1|pool|fresh|log, or all, detached: setsid nohup sh run_best.sh all > chain_best.txt 2>&1 < /dev/null &
# The best settings found so far, prompt and answer together, against upstream without cooperative matrices ("off").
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
L="-ngl 99 -r 3"; Q3=$D/Qwen3-0.6B
W() { # settings for one model: prompt for all, answer by type
  [ $1 = off ] && { echo $OFF; return; }
  echo GGML_VK_POOL=${POOL:-1} ${FA1:+GGML_VK_FA1=$FA1} $(V ${TILE:-A16x16n}) GGML_VK_FA=${FA:-8,8,4,8,4,0,1}; case $2 in Q8_0|q8_0) echo GGML_VK_MV_FLAGS=2 GGML_VK_RM_STD=4 GGML_VK_MV_COLS=1;; Q4_0|q4_0) echo GGML_VK_MV_FLAGS=2 GGML_VK_RM_STD=2 GGML_VK_MV_COLS=1;; Q4_K_M|q4_K|q6_K) echo GGML_VK_Q6K_MODE=${Q6:-1} GGML_VK_RM_Q6K=1 GGML_VK_MV_COLS=1;; esac; }
case $1 in
list) for q in q8_0 q4_K q6_K q4_0; do s_ b_list_$q $(W best $q) env -u PIXEL_SHAPES $T test $G "type_a=$q,"; done; grep -c FAIL out/b_list_*.log; true;;
pp) for r in 1 2; do for f in Q4_K_M Q8_0 Q4_0; do for v in off best; do
    s_ b_pp_${f}_${v}_$r $(W $v $f) ./cm/llama-bench -m $Q3-$f.gguf $L -p 1,2,4,8,9,12,16,24,32,48,64,96,128,256,512,1024,2048 -n 0
  done; done; done;;
split) # full large tiles plus a direct remainder, against rounding up to the next large tile
  for r in 1 2; do for f in Q4_K_M Q8_0; do for v in best nosplit; do
    x=GGML_VK_CM1_NOSPLIT=0; [ $v = nosplit ] && x=GGML_VK_CM1_NOSPLIT=1
    s_ b_split_${f}_${v}_$r $x $(W best $f) ./cm/llama-bench -m $Q3-$f.gguf $L -p 112,120,128,136,144,160,192,256,300,400,500,600 -n 0
  done; done; done;;
gen) for r in 1 2; do for f in Q4_K_M Q8_0 Q4_0; do for v in off best; do
    s_ b_gen_${f}_${v}_$r $(W $v $f) ./cm/llama-bench -m $Q3-$f.gguf $L -p 0 -n 128
  done; done; done;;
fresh) # answer speed after a prompt computed just before, one prompt per process
  for r in 1 2; do for f in Q4_K_M Q8_0 Q4_0; do for v in off best; do for n in 128 512 1024 2048; do
    s_ b_fresh_${f}_${v}_${n}_$r $(W $v $f) ./cm/llama-batched-bench -m $Q3-$f.gguf -ngl 99 -c $((n+256)) -b 512 -ub 512 -npp $n -ntg 128 -npl 1
  done; done; done; done;;
pool) # what to do with the command pool after a prompt: 1 skip, 3 skip + release, 4 skip + recreate
  for r in 1 2; do for p in 1 3 4; do for n in 512 1024; do
    POOL=$p; s_ b_pool${p}_${n}_$r $(W best Q4_K_M) ./cm/llama-batched-bench -m $Q3-Q4_K_M.gguf -ngl 99 -c $((n+256)) -b 512 -ub 512 -npp $n -ntg 32 -npl 1
  done; done; done;;
fa1) # attention tile for answers: default against the only candidate left
  for r in 1 2 3; do for tile in 2,32,1,8,4,0,0 2,64,1,8,4,0,0; do for n in 128 1024 2048; do
    FA1=$tile; s_ b_fa1_$(echo $tile | tr , _)_${n}_$r $(W best Q4_K_M) ./cm/llama-batched-bench -m $Q3-Q4_K_M.gguf -ngl 99 -c $((n+256)) -b 512 -ub 512 -npp $n -ntg 128 -npl 1
  done; done; done;;
log) for f in Q4_K_M Q8_0; do for v in off best; do for a in "-p 16 -n 0" "-p 512 -n 0" "-p 0 -n 32"; do
    s_ b_log_${f}_${v}_$(echo $a | tr -d ' -') GGML_VK_PERF_LOGGER=1 $(W $v $f) ./cm/llama-bench -m $Q3-$f.gguf -ngl 99 -r 1 --no-warmup $a
  done; done; done;;
all) for p in list pool fa1 pp gen fresh split log; do echo "#### $p"; sh ./run_best.sh $p || exit 1; done; echo "#### END";;
esac
