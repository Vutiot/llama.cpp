# Test app

Chat with Qwen3 0.6B inside an Android app, with three builds of llama.cpp 627e27c6 side by side:
`master` (unchanged), `pr1` (pool-reset-skip), `all` (the four patches of `../patches/base-627e27c6` except submit-budget, cooperative matrices off).
It shows the time to the first token, tokens/s (sampling and display included), battery temperature and the Android thermal headroom.

- `jni/`: native engine, one static library per version (options in `jni/CMakeLists.txt`). Strip the libraries.
- `build.sh`: compiles the Java part with aapt2, r8, apksig and the AOSP framework jar, all from Maven.
- `pack.sh LIBS OUT.apk`: adds the native libraries to `dist/base.apk` and signs it.
- Models are read from the external files folder of the app, else from `/data/local/tmp/qwen3_20261228`.
- Results: `/sdcard/Android/data/local.banc/files/essais.csv`, and logcat tag `banc`.
- From adb: `am start -n local.banc/.MainActivity --es do compare --es prompt p1000 --ei version 1 --ei model 0`
  (`do`: send, run, compare, heat, new; `prompt`: p100, p500, p1000, p2000; `version`: 0 master, 1 reads (cached-reads alone, default settings), 2 all, 3 off (master, cooperative matrices off), 4 reads_budget (cached-reads and submit-budget, in libllama_pr1.so); `model`: 0 Q4_K_M, 1 Q8_0, 2 Q4_0).
