# Guarded fingertip turns in Isaac Sim

These runs use the measured setup in d7f23d3a. The pelvis is at 0.768 m with ±3 cm variation, and the table edge is 8 ±3 cm forward. The right hand is a closed Dex1-1 and the left is rubber. The box starts at the original randomized position. The controller uses simulated box pose, default action noise and the existing joint speed limit.

## Reproduce

Run inside an allocated GPU job from the repository root. Pick a fresh tag on each run. Each invocation runs up to three seeds at once with a 35 s stagger. Reduce MAX_PARALLEL to fit available GPU memory.

```bash
AUDIT_ALL=1 SEEDS="31 32 33 34 35 36" scripts/motion_sweep.sh comparison --guard_m 0.022
AUDIT_ALL=1 SEEDS="31 32 33 34 35 36" scripts/motion_sweep.sh centered --guard_m 0.022 --recenter --home_x 0.32 --read_x 0.32
AUDIT_ALL=1 SEEDS="61 62 63 64 65 66" scripts/motion_sweep.sh repeat --guard_m 0.022 --recenter --home_x 0.32 --read_x 0.32
```

## What changed

- The original flat show recenters in the short tilt and lower phases. With `--recenter` the finger targets move smoothly from the measured center to the home position during turn-in. The read is at home. Keep home and read distances equal. The hands return to ready between faces.
- With `--guard_m 0.022` the show expert checks the next rate-limited, noisy command before applying it. A command below 22 mm freezes that environment at the previous command. The expert also refuses a new grasp beyond x = 0.38 m. Other boxes continue. Stops are recorded in truth.json and count as failures even if the last read had already succeeded.
- The collision check follows the same arm-to-body and arm-to-arm pairs as BodyCollision with table=False. Axis-aligned bounds and convex hulls rule out distant pairs before mesh queries. The ordinary clearance summary samples every sixth command on the first seed. `AUDIT_ALL=1` additionally checks every stored command, verifies holds after stops, and requires ≥90% success over ≥96 boxes with no command below 2 cm.

## Results

| Motion | Seeds | Passed | Stopped | Fell | Minimum over all commands | Median / p90 read error |
|---|---|---:|---:|---:|---:|---:|
| Guard, original 33 cm path | 31–36 | 90/96 | 6 | 0 | 2.237 cm | 3.0° / 7.7° |
| Guard, smooth 32 cm path | 31–36 | 92/96 | 4 | 0 | 2.324 cm | 2.8° / 6.8° |
| Guard, smooth 32 cm path, independent repeat | 61–66 | 89/96 | 4 | 2 | 2.659 cm | 2.6° / 6.8° |

All three runs took 21.6 simulated seconds per box. The four clearance stops in the second row were seed/environment 31/0, 31/15, 33/6 and 35/11. The comparison also stopped at 33/15 and 34/15 for workspace exits. The two-box difference combines a path change with a 1 cm change in target distance. These runs do not isolate their individual effects.

Across both smooth batches, 181/192 boxes passed (94.3%). Seven stopped at the clearance check and one stopped outside the workspace. Two boxes fell, and one repeated a face and drifted without a stop. The 2 cm height bins centered at −8, −6, −4 and −2 cm passed 22/24, 65/69, 51/56 and 43/43 respectively. The three table-edge distance bins centered at 6, 8 and 10 cm passed 66/71, 61/65 and 54/56.

The guard checks sampled joint commands. It does not establish continuous clearance between samples, physical tracking, table clearance or safe recovery on hardware. A frozen grasp may still be holding the box. This evaluation covers motion only. It does not measure OCR accuracy or certify the real robot.
