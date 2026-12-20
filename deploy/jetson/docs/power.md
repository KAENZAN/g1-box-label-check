# Board resets under GPU load

## Symptom

The Jetson hard-resets with no kernel message. After reboot
`/sys/devices/platform/bus@0/c360000.pmc/reset_reason` reads `SYS_RESET_N` (external reset line), not a watchdog,
thermal or software reset. Temperatures were around 45 °C and 19 GB of RAM was free each time.

## Cause

The board was powered by a 45 W / 19 V adapter. MAXN on an AGX Orin can draw more than 60 W; the dev kit ships with
a 90 W supply. The resets line up with the GPU rail (`VDD_GPU_SOC` in `tegrastats`) exceeding roughly 40 W:

| Workload | Peak `VDD_GPU_SOC` | Outcome |
|---|---|---|
| X-VLA PyTorch float32 | 42–44 W | reset within 2–4 inferences (reproduced 3 times) |
| X-VLA TensorRT FP16 | 42 W | survived a 4 s benchmark; not safe for sustained use |
| TensorRT engine build (X-VLA denoise, uncapped GPU) | not captured | reset once |
| GR00T `verify` step (PyTorch reference at full load) | not captured | reset 3 times |
| GR00T TensorRT inference | ~31 W | stable |
| X-VLA PyTorch bfloat16 | ~28 W | stable |
| pi0.5 PyTorch bfloat16 | 27 W | stable |
| pi0.5 TensorRT, full GPU clock (1300 MHz) | not captured | reset before the first result |
| pi0.5 TensorRT, GPU capped at 1020 MHz | 32.6 W | stable for a short benchmark |
| X-VLA TensorRT FP16, **65 W USB-C supply** | 42 W | stable, no over-current events (100 iterations) |
| GR00T TensorRT optimized, **65 W USB-C supply** | 33.5 W | stable, no over-current events |
| pi0.5 TensorRT, full GPU clock, **65 W USB-C supply** | 46.5–48.7 W (about 61 W board input) | no reset in two 10 s runs, but `oc3_event_cnt` rose by about 2000 |

This is an inference from the power readings; the voltage droop itself was not measured.

## What to do

1. Use a 90 W or larger supply: a 100 W USB-C PD charger on the power Type-C port, or a 19 V / 4.74 A barrel adapter.
2. Until then, either stay on low-power workloads (bfloat16 PyTorch, GR00T TensorRT) or switch to a capped power
   mode with `sudo nvpmodel -m <id>` (needs a reboot when leaving MAXN).
3. For engine builds on the weak supply, cap the GPU clock for the duration of the build:

```bash
G=/sys/class/devfreq/17000000.gpu
echo 714000000 | sudo tee $G/max_freq     # before the build
echo 1300500000 | sudo tee $G/max_freq    # restore afterwards
```

A reset in the middle of a Hugging Face download leaves truncated files in the cache; delete the affected
`models--*` folder and download again.
