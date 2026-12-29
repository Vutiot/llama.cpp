#!/system/bin/sh
# usage: sh run_small.sh ops|test|pp, or all, detached: setsid nohup sh run_small.sh all > chain_small.txt 2>&1 < /dev/null &
# Tiles for short prompts (9 to 64 tokens). Finished steps are skipped on a restart. Do not run next to another run_*.sh.
# GGML_VK_WT_S / GGML_VK_WT_M: small and medium tile, same format as GGML_VK_WT_L
# GGML_VK_TILE_N=a,b: small tile up to a tokens, medium tile up to b, large tile above
# pp takes the variants to run from $PPV, for example: PPV="off base d32 d64" sh run_small.sh pp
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
D4=256,64,128,32,16,1,2,4,16
X="GGML_VK_WT_L=$D4 GGML_VK_BK_STEP=2"; S=GGML_VK_WT_S; M=GGML_VK_WT_M; N=GGML_VK_TILE_N
V() { case $1 in
  off) echo Z=0;;                  # upstream tiles
  base) echo $X;;                  # only the large tile replaced
  # one replaced tile for every n from 9 to 64
  d32) echo $X $S=64,64,32,32,16,1,2,4,16 $N=64,64;;
  a32) echo $X $S=64,64,32,32,16,1,4,4,16 $N=64,64;;
  d32w) echo $X $S=128,128,32,32,16,1,2,4,16 $N=64,64;;
  d32n) echo $X $S=32,32,32,32,16,1,2,4,16 $N=64,64;;
  d16) echo $X $S=32,64,16,32,16,1,2,4,16 $N=64,64;;
  d16w) echo $X $S=64,128,16,32,16,1,2,4,16 $N=64,64;;
  d64) echo $X $S=128,64,64,32,16,1,2,4,16 $N=64,64;;
  a64) echo $X $S=128,64,64,32,16,1,4,4,16 $N=64,64;;
  d64w) echo $X $S=256,128,64,32,16,1,2,4,16 $N=64,64;;
  t2) echo $X $S=64,64,32,32,16,1,2,2,16 $N=64,64;;
  large) echo $X $N=0,0;;          # large tile for every n
  esac; }
ALL="off base d32 a32 d32w d32n d16 d16w d64 a64 d64w t2 large"
L="-ngl 99 -r 5"; Q3=$D/Qwen3-0.6B
case $1 in
ops) for q in q4_K q8_0 q4_0; do for v in $ALL; do
    s_ s_ops_${q}_$v $OFF $(V $v) $T perf $G "type_a=$q,.*m=1536,n=(9|13|16|32|64),k"
  done; done;;
test) for q in q4_K q8_0 q4_0; do for v in $ALL; do
    s_ s_test_${q}_$v $OFF $(V $v) $T test $G "type_a=$q,.*m=(1536|256),n=(9|13|16|32|64),k"
  done; done; grep -c FAIL out/s_test_*.log; true;;
pp) for r in 1 2; do for f in Q4_K_M Q8_0 Q4_0; do for v in ${PPV:-off base}; do
    s_ s_pp_${f}_${v}_$r $OFF $(V $v) ./cm/llama-bench -m $Q3-$f.gguf $L -p 9,12,16,24,32,48,64 -n 0
  done; done; done;;
all) for p in test ops; do echo "#### $p"; sh ./run_small.sh $p || exit 1; done; echo "#### END";;
esac
