#!/system/bin/sh
# usage: sh run_fa.sh all, detached: setsid nohup sh run_fa.sh all > chain_fa.txt 2>&1 < /dev/null &
# Attention (FLASH_ATTN_EXT, scalar shader, f16 cache), prompts. Finished steps are skipped.
# A variant is GGML_VK_FA=block_rows,block_cols,row_split,d_split,subgroups (without row split),staging,q_in_regs, written with _ instead of commas.
# Today, for head size 128: 8_32_4_8_4_0_0 below 1024 cached tokens, 16_32_4_8_4_0_0 from 1024.
# One thread holds (block_rows/row_split) x (block_cols*d_split/16) scores and (block_rows/row_split) x (128/d_split) sums.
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
V() { [ $1 = base ] && { echo Z=0; return; }; echo GGML_VK_FA=$(echo $1 | tr _ ,); }
V1() { [ $1 = base ] && { echo Z=0; return; }; echo GGML_VK_FA1=$(echo $1 | tr _ ,); }
# answers: today 2_32_1_8_4_0_0 for two query heads for each KV head
ALL1="base 2_32_1_8_4_0_0 2_32_1_8_2_0_0 2_32_1_8_1_0_0 2_32_1_8_8_0_0 2_16_1_8_4_0_0 2_16_1_8_2_0_0 2_8_1_8_2_0_0 2_8_1_8_1_0_0 2_64_1_8_4_0_0 2_64_1_8_8_0_0 2_32_1_16_4_0_0 2_32_1_16_2_0_0 2_32_2_8_0_0_0 2_16_2_8_0_0_0 2_8_2_8_0_0_0"
MORE="8_4_4_8_4_0_0 16_4_8_8_4_0_0 4_8_2_8_4_0_0 8_8_8_8_4_0_0 8_8_2_8_4_0_0 4_8_4_8_4_0_0 8_8_4_8_4_0_1"
ALL="base 8_32_4_8_4_0_0 16_32_4_8_4_0_0 8_16_4_8_4_0_0 16_16_4_8_4_0_0 8_8_4_8_4_0_0 16_8_4_8_4_0_0 32_8_4_8_4_0_0 8_16_8_8_4_0_0 16_16_8_8_4_0_0 16_8_8_8_4_0_0 32_8_8_8_4_0_0 16_16_16_8_4_0_0 32_8_16_8_4_0_0 16_8_16_8_4_0_0 8_16_4_16_4_0_0 16_16_4_16_4_0_0 16_8_4_16_4_0_0 32_8_8_16_4_0_0 16_16_8_8_4_1_0 32_16_16_8_4_1_0 16_16_8_8_4_0_1"
BESTP="GGML_VK_MALI_CM1_INT=4 GGML_VK_CM1_DIRECT=16,16 GGML_VK_CM1_NFIRST=1 GGML_VK_CM1_AUTO=1 GGML_VK_WT_L=256,64,128,32,16,1,2,4,16 GGML_VK_BK_STEP=2"
F="-o FLASH_ATTN_EXT -b Vulkan0 -p"; S="hsk=128,hsv=128,nh=8,nr23=.2,1."
L="-ngl 99 -r 3"; Q3=$D/Qwen3-0.6B
case $1 in
ops) for v in ${LIST:-$ALL}; do s_ fa_ops_$v $OFF $(V $v) $T perf $F "$S,kv=(512|1024|2048),nb=512"; done;;
more) for v in ${LIST:-$MORE}; do s_ fa_ops_$v $OFF $(V $v) $T perf $F "$S,kv=(512|1024|2048),nb=512"; done;;
heads) for v in base $LIST; do s_ fa_heads_$v $OFF $(V $v) $T perf $F "hsk=(64|256),hsv=(64|256),nh=4,nr23=.2,1.,kv=(512|2048),nb=512"
    s_ fa_n16_$v $OFF $(V $v) $T perf $F "$S,kv=(512|2048),nb=16"; done;;
one) for v in ${LIST:-$ALL1}; do s_ fa1_ops_$v $OFF $(V1 $v) $T perf $F "$S,kv=(512|1024|2048),nb=1,"
    s_ fa1_heads_$v $OFF $(V1 $v) $T perf $F "hsk=(64|256),hsv=(64|256),nh=4,nr23=.2,1.,kv=(512|2048),nb=1,"; done;;
one_test) for v in $LIST; do s_ fa1_test_$v $OFF $(V1 $v) $T test $F "$S,.*nb=(1|3),"; done; grep -c FAIL out/fa1_test*.log; true;;
one_gen) for r in 1 2; do for v in base $LIST; do s_ fa1_gen_${v}_$r $OFF $(V1 $v) ./cm/llama-bench -m $Q3-Q4_K_M.gguf $L -p 0 -n 128 -d 0,1024; done; done;;
test) for v in $LIST; do s_ fa_test_$v $OFF $(V $v) $T test $F "$S"; s_ fa_test2_$v $OFF $(V $v) $T test $F "hsk=(64|128|256),hsv=(64|128|256),nh=8,nr23=.4,1..*type_K=f16"; done; grep -c FAIL out/fa_test*.log; true;;
stats) for v in base $LIST; do s_ fa_stats_$v GGML_VK_PIPELINE_STATS=flash_attn $OFF $(V $v) $T test $F "$S,kv=2048,nb=250"; done;;
pp) for r in 1 2; do for v in base $LIST; do s_ fa_pp_${v}_$r $BESTP $(V $v) ./cm/llama-bench -m $Q3-Q4_K_M.gguf $L -p 128,512,1024,2048 -n 0; done; done;;
esac
