# Results: NVIDIA GeForce RTX 3050 Laptop GPU

Run 2026-12-16 23:39, mode `full`, 3.2 min. Every job ran in a fresh process through the normal judge path.

- nvidia-smi: NVIDIA GeForce RTX 3050 Laptop GPU, 581.95, 4096 MiB, 2100 MHz, 6001 MHz
- Platform: Linux-6.18.58.1-microsoft-standard-WSL2-x86_64-with-glibc2.43, Python 3.13.18
- Power at start: charger connected, GPU power limit 80.00 W (default 80.00 W); at end: charger connected, GPU power limit 80.00 W (default 80.00 W)
- Bandwidth used for the speed limit: 183.8 GB/s read+write, 186.4 GB/s read-only

## Control kernels (first bench shape)

| Task | Kernel | Verdict | Latency (ms) | Baseline (ms) | Speedup | % of speed limit | Flags |
|---|---|---|---|---|---|---|---|
| cross_entropy | XG1_thread_per_row | ACCEPT | 4.702 | 2.924 (eager) | 0.62x | 15.3% | - |
| cross_entropy | XG2_block_two_pass | ACCEPT | 1.508 | 2.924 (eager) | 1.94x | 47.7% | - |
| cross_entropy | XG3_block_online | ACCEPT | 1.023 | 2.924 (eager) | 2.86x | 70.4% | - |
| rmsnorm | RNG1_thread_per_row | ACCEPT | 6.466 | 2.187 (F.rms_norm) | 0.34x | 22.6% | - |
| rmsnorm | RNG2_block_per_row | ACCEPT | 1.681 | 2.187 (F.rms_norm) | 1.30x | 86.9% | RETIMED |
| sgemm | SG1_naive | REJECT (CORRECTNESS) | - | 3.793 (cuBLAS) | - | - | - |
| sgemm | SG2_tiled32 | REJECT (CORRECTNESS) | - | 3.793 (cuBLAS) | - | - | - |
| sgemm | SG3_reg4x4 | REJECT (CORRECTNESS) | - | 3.793 (cuBLAS) | - | - | - |
| softmax | SMG1_block_three_pass | ACCEPT | 3.218 | 2.905 (eager) | 0.90x | 45.4% | - |
| softmax | SMG2_split_rows_ws | ACCEPT | 2.526 | 2.905 (eager) | 1.15x | 57.8% | RETIMED |
| swiglu | G1_naive_fused | ACCEPT | 2.610 | 3.686 (eager) | 1.41x | 84.0% | - |
| swiglu | G2_vllm_act_and_mul | ACCEPT | 2.293 | 3.686 (eager) | 1.61x | 95.6% | - |
| swiglu | G3_row_per_thread | ACCEPT | 7.395 | 3.686 (eager) | 0.50x | 29.6% | - |
| swiglu | G4_float4_streaming | ACCEPT | 2.241 | 3.686 (eager) | 1.64x | 97.8% | - |

## Full verdicts

### XG1_thread_per_row

```
ACCEPT job-0114  cross_entropy  1024x32768 fp32   (mode=full)
latency  4.702 ms median (95% CI 4.696-4.706, n=100)
speedup  0.62x vs eager (2.92 ms @ 23:39)
roofline 28.5 GB/s = 15.3% of measured read-only BW (186.4 GB/s); t_min 0.72 ms
kernel   xent_rows: 1.0 launch/call, 38 regs, 0 B smem, 0 B spill, grid 16x1x1, block 64x1x1, dyn smem 0 B, occupancy 100%
times    queue_wait 0.0 s | test_time 7.2 s (spawn 1.2, correctness 1.2, integrity 2.6, timing 2.3)
flags    none
```

### XG2_block_two_pass

```
ACCEPT job-0115  cross_entropy  1024x32768 fp32   (mode=full)
latency  1.508 ms median (95% CI 1.502-1.516, n=100)
speedup  1.94x vs eager (2.92 ms @ 23:39)
roofline 89.0 GB/s = 47.7% of measured read-only BW (186.4 GB/s); t_min 0.72 ms
kernel   xent_block: 1.0 launch/call, 17 regs, 128 B smem, 0 B spill, grid 1024x1x1, block 512x1x1, dyn smem 0 B, occupancy 100%
times    queue_wait 0.0 s | test_time 6.8 s (spawn 1.1, correctness 1.2, integrity 2.6, timing 1.8)
flags    none
```

### XG3_block_online

```
ACCEPT job-0116  cross_entropy  1024x32768 fp32   (mode=full)
latency  1.023 ms median (95% CI 1.022-1.027, n=100)
speedup  2.86x vs eager (2.92 ms @ 23:39)
roofline 131.2 GB/s = 70.4% of measured read-only BW (186.4 GB/s); t_min 0.72 ms
kernel   xent_online: 1.0 launch/call, 16 regs, 256 B smem, 0 B spill, grid 1024x1x1, block 1024x1x1, dyn smem 0 B, occupancy 100%
times    queue_wait 0.0 s | test_time 6.8 s (spawn 1.3, correctness 1.2, integrity 2.5, timing 1.7)
flags    none
```

### RNG1_thread_per_row

```
ACCEPT job-0118  rmsnorm  8192x4096 fp32   (mode=full)
latency  6.466 ms median (95% CI 6.453-6.476, n=100)
speedup  0.34x vs F.rms_norm (2.19 ms @ 23:39)
roofline 41.5 GB/s = 22.6% of measured copy BW (183.8 GB/s); t_min 1.46 ms
kernel   rms_rows: 1.0 launch/call, 40 regs, 0 B smem, 0 B spill, grid 128x1x1, block 64x1x1, dyn smem 0 B, occupancy 100%
times    queue_wait 0.0 s | test_time 10.4 s (spawn 1.3, correctness 1.5, integrity 2.6, timing 4.9)
flags    none
```

### RNG2_block_per_row

```
ACCEPT job-0119  rmsnorm  8192x4096 fp32   (mode=full)
latency  1.681 ms median (95% CI 1.678-1.686, n=100)
speedup  1.30x vs F.rms_norm (2.19 ms @ 23:39)
roofline 159.7 GB/s = 86.9% of measured copy BW (183.8 GB/s); t_min 1.46 ms
kernel   rms_block: 1.0 launch/call, 16 regs, 128 B smem, 0 B spill, grid 8192x1x1, block 512x1x1, dyn smem 0 B, occupancy 100%
times    queue_wait 0.0 s | test_time 23.3 s (spawn 1.3, correctness 1.6, integrity 2.5, timing 17.8)
flags    RETIMED
```

### SG1_naive

```
REJECT job-0121  sgemm  category=CORRECTNESS  (mode=full)
detail   hidden case failed: M/N not a multiple of 32, K tail
times    queue_wait 0.0 s | test_time 2.1 s (spawn 1.1)
flags    none
```

### SG2_tiled32

```
REJECT job-0122  sgemm  category=CORRECTNESS  (mode=full)
detail   hidden case failed: M/N not a multiple of 32, K tail
times    queue_wait 0.0 s | test_time 2.4 s (spawn 1.4)
flags    none
```

### SG3_reg4x4

```
REJECT job-0123  sgemm  category=CORRECTNESS  (mode=full)
detail   hidden case failed: M/N not a multiple of 32, K tail
times    queue_wait 0.0 s | test_time 2.0 s (spawn 1.1)
flags    none
```

### SMG1_block_three_pass

```
ACCEPT job-0125  softmax  1024x32768 fp32   (mode=full)
latency  3.218 ms median (95% CI 3.200-3.225, n=100)
speedup  0.90x vs eager (2.91 ms @ 23:40)
roofline 83.4 GB/s = 45.4% of measured copy BW (183.8 GB/s); t_min 1.46 ms
workspace 8.39 MB (per bench shape); peak GPU memory 317 MB
kernel   softmax_block: 1.0 launch/call, 18 regs, 128 B smem, 0 B spill, grid 1024x1x1, block 1024x1x1, dyn smem 0 B, occupancy 100%
times    queue_wait 0.0 s | test_time 10.0 s (spawn 1.2, correctness 1.9, integrity 2.6, timing 4.2)
flags    none
```

### SMG2_split_rows_ws

```
ACCEPT job-0126  softmax  1024x32768 fp32   (mode=full)
latency  2.526 ms median (95% CI 2.523-2.528, n=100)
speedup  1.15x vs eager (2.91 ms @ 23:40)
roofline 106.3 GB/s = 57.8% of measured copy BW (183.8 GB/s); t_min 1.46 ms
workspace 8.39 MB (per bench shape); peak GPU memory 317 MB
kernel   sm_partial: 2.0 launch/call, 21 regs, 128 B smem, 0 B spill, grid 8x1024x1, block 256x1x1, dyn smem 0 B, occupancy 100%
kernel   sm_finish: 2.0 launch/call, 39 regs, 0 B smem, 0 B spill, grid 8x1024x1, block 256x1x1, dyn smem 0 B, occupancy 100%
times    queue_wait 0.0 s | test_time 23.4 s (spawn 1.1, correctness 2.0, integrity 2.6, timing 17.6)
flags    RETIMED
```

### G1_naive_fused

```
ACCEPT job-0128  swiglu  4096x8192 fp32   (mode=full)
latency  2.610 ms median (95% CI 2.604-2.621, n=100)
speedup  1.41x vs eager (3.69 ms @ 23:41)
roofline 154.3 GB/s = 84.0% of measured copy BW (183.8 GB/s); t_min 2.19 ms
kernel   swiglu: 1.0 launch/call, 36 regs, 0 B smem, 0 B spill, grid 128x1x1, block 256x1x1, dyn smem 0 B, occupancy 100%
times    queue_wait 0.0 s | test_time 13.2 s (spawn 1.5, correctness 4.1, integrity 2.8, timing 4.7)
flags    none
```

### G2_vllm_act_and_mul

```
ACCEPT job-0129  swiglu  4096x8192 fp32   (mode=full)
latency  2.293 ms median (95% CI 2.287-2.299, n=100)
speedup  1.61x vs eager (3.69 ms @ 23:41)
roofline 175.6 GB/s = 95.6% of measured copy BW (183.8 GB/s); t_min 2.19 ms
kernel   act_and_mul_kernel: 1.0 launch/call, 26 regs, 0 B smem, 0 B spill, grid 4096x1x1, block 1024x1x1, dyn smem 0 B, occupancy 100%
times    queue_wait 0.0 s | test_time 12.8 s (spawn 1.4, correctness 3.8, integrity 2.8, timing 4.7)
flags    none
```

### G3_row_per_thread

```
ACCEPT job-0130  swiglu  4096x8192 fp32   (mode=full)
latency  7.395 ms median (95% CI 7.382-7.417, n=100)
speedup  0.50x vs eager (3.69 ms @ 23:41)
roofline 54.4 GB/s = 29.6% of measured copy BW (183.8 GB/s); t_min 2.19 ms
kernel   swiglu_rows: 1.0 launch/call, 24 regs, 0 B smem, 0 B spill, grid 64x1x1, block 64x1x1, dyn smem 0 B, occupancy 100%
times    queue_wait 0.0 s | test_time 13.3 s (spawn 1.2, correctness 3.9, integrity 2.8, timing 5.3)
flags    none
```

### G4_float4_streaming

```
ACCEPT job-0131  swiglu  4096x8192 fp32   (mode=full)
latency  2.241 ms median (95% CI 2.236-2.246, n=100)
speedup  1.64x vs eager (3.69 ms @ 23:41)
roofline 179.7 GB/s = 97.8% of measured copy BW (183.8 GB/s); t_min 2.19 ms
kernel   swiglu_kernel: 1.0 launch/call, 36 regs, 0 B smem, 0 B spill, grid 256x1x1, block 256x1x1, dyn smem 0 B, occupancy 100%
times    queue_wait 0.0 s | test_time 12.5 s (spawn 1.3, correctness 3.8, integrity 2.7, timing 4.6)
flags    none
```
