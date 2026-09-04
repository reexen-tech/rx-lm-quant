# Legacy Q64 scale dot-product experiment

This is an isolated experiment. It does not change the Q64 production format.

Build and run the C software model:

```bash
gcc -O3 -std=c11 ../src/q64_scale_dot_experiment.c -lm -o /tmp/q64_scale_dot_experiment
/tmp/q64_scale_dot_experiment
```

Build and run the CUDA model on the RTX 6000D/SM120 target:

```bash
nvcc -O3 -std=c++17 -arch=sm_120 ../src/q64_scale_dot_experiment.cu \
  -o /tmp/q64_scale_dot_experiment_cuda
/tmp/q64_scale_dot_experiment_cuda
```

The comparison is based on the Legacy Q64 formula:

```text
dot = sum(qw[i] * qa[i]) * dw * da
```

`q` and the integer Psum are identical across all paths. The variants are:

- original FP32 scales with FP32 multiplication;
- FP16/BF16 stored scales decoded into FP32 carriers, then multiplied in FP32;
- native CUDA BF16 operands with a BF16 product;
- BF16 accumulation, reported only as a diagnostic upper-error case.

The C implementation emulates BF16 arithmetic using exact BF16 bit conversion.
The CUDA implementation uses `__nv_bfloat16`, `__hmul`, and `__hadd` in the
device kernel.
