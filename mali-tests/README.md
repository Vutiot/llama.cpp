# Local experiments for Mali GPUs

Test switches for the Vulkan backend, on top of upstream fd36a77c. Not meant to be merged: everything marked
`LOCAL TEST ONLY` is off unless its environment variable is set, except one change: the Q8_0 `mul_mat_vecq`
shader always handles 32 weights per step.

- `run_vec.sh`, `run_cm.sh`, `run_new.sh`, `run_small.sh`, `run_mmvec.sh`, `run_dcm.sh`, `run_best.sh`, `run_q4k.sh`, `run_q6k.sh`, `run_fa.sh`: phone scripts, run from a folder that holds the programs in `cm/`.
  Usage is at the top of each file.
- `cmprobe/`: prints which bytes each thread gets from an int8 cooperative matrix. `a.h` and `b.h` are the
  SPIR-V of `probe.comp`, without and with `-DNOCM`, as `uint32_t` arrays.

Build: Android NDK r27c, arm64-v8a, Release, `GGML_VULKAN=ON`, targets `test-backend-ops llama-bench llama-batched-bench`.
