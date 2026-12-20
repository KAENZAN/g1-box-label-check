# System design: what runs on the Jetson and when

How the pieces of the box label-check task fit together on the Jetson AGX Orin, in time order, and what is
finished. The task logic comes from [KAENZAN/g1-box-flip-vla](https://github.com/KAENZAN/g1-box-flip-vla)
(`robot/routine.py`, `scripts/robot_run.py`); the TensorRT policy server is `xvla/policy_server_trt.py` in this
repository. Status as of 2026-12-18, the evening before the event.

Legend used in every diagram:

| Mark | Meaning |
|---|---|
| ✅ | runs on the Jetson and was checked there |
| 🟡 | code exists (g1-box-flip-vla), sim-tested only: never run on the robot or with the real camera |
| ❌ | does not exist yet |

## 1. Processes and data paths

Three processes on the Jetson. `robot_run.py` is the only one that talks to the robot; it calls the other two.

```mermaid
flowchart LR
    subgraph G1["Unitree G1"]
        MOT["29 joint motors<br/>+ Dex1-1 gripper"]
        CAM["Head camera D435i<br/>colour + depth"]
    end

    subgraph JET["Jetson AGX Orin"]
        subgraph RR["Process 1: robot_run.py faces (CPU)"]
            ROUT["Routine<br/>rule-based sequencer<br/>4 faces x primitives"]
            BOX["Box pose from depth<br/>perception/box_pose"]
            EXP["Scripted experts + IK<br/>rule-based executor"]
            ACE["AsyncChunkExecutor<br/>30 Hz, runs VLA chunks"]
            GUARD["Depth guard<br/>every 10 steps"]
            ARMS["G1Arms thread<br/>250 Hz, speed limit,<br/>gravity feed-forward"]
            DEC["decide()<br/>accept+tag / reject /<br/>no_tag / unsure"]
            POST["Tag attach / reject motion<br/>keyframes"]
        end
        subgraph PS["Process 2: policy_server_trt.py (GPU)"]
            PRE["Pre-process<br/>resize, tokenizer"]
            TRT["X-VLA TensorRT<br/>vlm_ctx + denoise x5"]
        end
        subgraph OCRP["Process 3: read_label.py (CPU, one run per face)"]
            OCR["RapidOCR + PP-OCRv5<br/>name / part no / quantity"]
        end
    end

    CAM -- "USB: RGB 30 Hz + depth" --> BOX
    CAM -- "RGB 640x480" --> ACE
    CAM -- "hi-res face crop (PNG)" --> OCR
    MOT -- "DDS rt/lowstate" --> ARMS
    ARMS -- "DDS rt/lowcmd or rt/arm_sdk, 250 Hz" --> MOT
    ARMS -- "DDS rt/dex1/side/cmd (held closed)" --> MOT

    ROUT --> BOX
    ROUT -- "expert / auto fallback" --> EXP
    ROUT -- "vla / auto" --> ACE
    ACE <-- "ZeroMQ tcp 5555<br/>image + 14 joints + text -> 30 x 14 targets" --> PRE
    PRE --> TRT
    ACE --> GUARD
    EXP -- "14 joint targets, 30 Hz" --> ARMS
    ACE -- "14 joint targets, 30 Hz" --> ARMS
    ROUT -- "subprocess, JSON back" --> OCR
    OCR --> DEC
    ROUT --> DEC
    DEC -- "tag id + destination" --> POST
    POST -.-> ARMS

    classDef done fill:#d4edda,stroke:#28a745,color:#000
    classDef sim fill:#fff3cd,stroke:#d39e00,color:#000
    classDef todo fill:#f8d7da,stroke:#dc3545,color:#000
    class PRE,TRT,OCR done
    class ROUT,BOX,EXP,ACE,GUARD,ARMS,DEC sim
    class POST todo
```

Green: checked on the Jetson. Yellow: written and sim-tested, not yet on hardware. Red: missing.

Open point on the camera path: the routine needs **depth** (`RealSenseCamera.read_rgbd`) and the hi-res colour
frame for OCR, which today means the D435i plugged into the machine that runs `robot_run.py`. The network camera
client in g1-box-flip-vla (`teleimager`) delivers colour only. If the head camera stays on the robot's own PC,
depth streaming to the Jetson has to be added.

## 2. One box, in time order

`Routine` is the loop in `LabelCheckRoutine.run()`. Every primitive is followed by a depth estimate that checks
whether it did its job.

```mermaid
sequenceDiagram
    autonumber
    participant R as Routine 🟡
    participant P as Box pose (depth) 🟡
    participant V as VLA server (TensorRT) ✅
    participant E as Expert + IK 🟡
    participant A as G1Arms 250 Hz 🟡
    participant G as G1
    participant O as OCR ✅
    participant D as decide() 🟡
    participant K as Tag / reject motion ❌

    R->>A: start, close gripper, move to ready pose (3 s)
    A->>G: rt/lowcmd

    loop 4 side faces
        R->>P: estimate box (centre, yaw, size)
        opt box out of the rotation zone
            R->>V: pull the box back
        end
        opt yaw more than 3 deg
            R->>V: straighten the box
        end
        R->>V: push the box away (up to 2 tries)
        V-->>A: joint targets, 30 Hz
        A->>G: rt/lowcmd, 250 Hz
        R->>P: estimate again, check the push
        alt check failed and executor = auto
            R->>E: redo the primitive rule-based
            E-->>A: planned trajectory, 30 Hz
        end
        R->>O: near-face crop of the hi-res frame
        O-->>R: name / part no / quantity, or no label
        R->>V: pull the box back
        R->>P: estimate, check the pull
        opt not the last face
            R->>V: rotate to the next 45 deg landmark
            R->>P: estimate, add the turn
            R->>V: rotate again
            R->>P: estimate, add the turn
            opt total turn below 55 deg
                R->>V: rotate a third time
            end
        end
    end

    R->>D: reads of the 4 faces + catalog
    D-->>R: accept + tag id / reject / no_tag / unsure
    R->>K: decision (routine.json)
    Note over K: accept: press the matching tag on the box top<br/>reject: put the box aside<br/>unsure / no_tag: look again or hand to a person
```

What the check after each primitive requires (`routine.py`):

| Primitive | Counts as done when |
|---|---|
| rotate | box within 12 deg of a 45 deg landmark, turned at least 5 deg the commanded way, moved less than 6 cm |
| straighten | yaw below 6 deg, sideways slide below 5 cm |
| push | near face in the view zone, yaw below 10 deg, sideways slide below 5 cm |
| pull | box back in the rotation zone, yaw below 10 deg, sideways slide below 5 cm |

## 3. Inside one VLA primitive (30 Hz loop)

The arms never wait for inference after the first chunk: the next chunk is requested 4 control steps (133 ms)
before the current one runs out, and the steps that passed while it was computed are skipped.

```mermaid
sequenceDiagram
    participant C as Camera
    participant X as AsyncChunkExecutor (30 Hz)
    participant S as policy_server_trt (GPU)
    participant A as G1Arms (250 Hz)
    participant G as G1

    Note over X: step 0
    C->>X: RGB 640x480
    A->>X: 14 joint angles
    X->>S: request (blocking, first chunk only)
    S-->>X: chunk 1: 30 targets, about 97 ms
    loop steps 0..25, every 33 ms
        C->>X: RGB
        X->>A: target[k]
        A->>G: rate-limited command, 250 Hz (3 rad/s max)
    end
    Note over X: step 26 = 30 - lead(4)
    X-)S: request chunk 2 (background thread)
    loop steps 26..29
        X->>A: target[k] of chunk 1
    end
    S--)X: chunk 2 arrives about 3 steps later
    Note over X: switch to chunk 2 at index = steps elapsed since its observation
    loop until the arms are back at the ready pose and still, or the horizon ends
        X->>A: target[k]
        opt every 10 steps
            X->>X: depth guard: stop if the box slid over 6 cm sideways or left the reach
        end
    end
```

Numbers behind it:

| Item | Value | Source |
|---|---|---|
| Control step | 33 ms (30 Hz) | `routine.FPS` |
| Chunk | 30 steps = 1 s; push switches every 10 steps | `configs/sim.yaml` `policy.exec_steps` |
| Lead | 4 steps = 133 ms | `AsyncChunkExecutor(lead=4)` |
| Inference on the Jetson | 97 ms per request, TensorRT FP16, 5 denoising steps | measured, [results](../results/benchmarks.md) |
| Low-level command rate | 250 Hz, joint speed capped at 3 rad/s | `G1Arms`, `robot.max_joint_speed` |
| Primitive time limit | rotate 10 s, straighten 9.5 s, push 8.5 s, pull 10 s | `policy_io.HORIZON_S` |

97 ms is under the 133 ms lead, so a chunk normally arrives before the old one ends. PyTorch bf16 (181 ms) would not.

## 4. Time budget for one box

Not measured on the robot. The motion lengths are what the rule-based planner produces on the Jetson for a
12.5 cm box at the nominal place (`robot_run.py --dry_run`): push 6.8 s, pull 8.3 s, one 45 deg rotation 8.2 s.
The VLA was trained on these trajectories and moves at the same pace. Added to each: 1 s back to the ready pose
and about 1 s for the depth check. OCR is about 3 s per face on the Jetson (most of it loading the model in a new
process). The tag / reject motion does not exist yet; its bar is a placeholder.

### 4.1 The whole box (four faces, no retries)

```mermaid
gantt
    title One box: turn, read 4 side faces, decide (estimate, no retries)
    dateFormat X
    axisFormat %M:%S
    tickInterval 15second
    section Face 1
    Locate box           :f1a, 0, 1s
    Push away            :f1b, after f1a, 9s
    Read label (OCR)     :active, f1c, after f1b, 4s
    Pull back            :f1d, after f1c, 10s
    Rotate 45            :f1e, after f1d, 10s
    Rotate 45 again      :f1f, after f1e, 10s
    section Face 2
    Locate box           :f2a, after f1f, 1s
    Push away            :f2b, after f2a, 9s
    Read label (OCR)     :active, f2c, after f2b, 4s
    Pull back            :f2d, after f2c, 10s
    Rotate 45            :f2e, after f2d, 10s
    Rotate 45 again      :f2f, after f2e, 10s
    section Face 3
    Locate box           :f3a, after f2f, 1s
    Push away            :f3b, after f3a, 9s
    Read label (OCR)     :active, f3c, after f3b, 4s
    Pull back            :f3d, after f3c, 10s
    Rotate 45            :f3e, after f3d, 10s
    Rotate 45 again      :f3f, after f3e, 10s
    section Face 4
    Locate box           :f4a, after f3f, 1s
    Push away            :f4b, after f4a, 9s
    Read label (OCR)     :active, f4c, after f4b, 4s
    Pull back            :f4d, after f4c, 10s
    section Result
    Decide (accept + tag / reject)  :milestone, dec, after f4d, 0s
    Tag or reject motion, not written :crit, post, after f4d, 15s
```

Dark bars: arm motions (VLA, or the rule-based expert as fallback) and the depth estimate. Light bars: OCR. Red: missing.
About 44 s per face and **2 min 36 s for the four faces**, before the tag or reject motion.

| Per face | Seconds | Made of |
|---|---|---|
| Locate box | 1 | depth estimate |
| Push away | 9 | 6.8 motion + 1 back to ready + 1 depth check |
| Read label | 4 | 1 estimate and save the face crop + 3 OCR |
| Pull back | 10 | 8.3 motion + 1 + 1 |
| Rotate 45 deg, twice | 2 x 10 | 8.2 motion + 1 + 1, each |
| **Total** | **44** | the last face has no rotations: 24 |

What makes it longer: each straighten, repeated push, third rotation or rule-based redo adds 8 to 10 s. A box
that needs one extra motion per face ends near 3 min 15 s.

### 4.2 One face in detail

```mermaid
gantt
    title One side face: who is busy when (estimate)
    dateFormat X
    axisFormat %S s
    tickInterval 5second
    section Depth camera
    Locate box              :d1, 0, 1s
    Check push              :d2, 9, 1s
    Estimate, save face     :d3, 10, 1s
    Check pull              :d4, 23, 1s
    Check rotation 1        :d5, 33, 1s
    Check rotation 2        :d6, 43, 1s
    section OCR (CPU)
    Read label              :active, o1, 11, 3s
    section Arms (VLA on GPU, or expert)
    Push away               :p1, 1, 7s
    Back to ready           :h1, 8, 1s
    Pull back               :p2, 14, 8s
    Back to ready           :h2, 22, 1s
    Rotate 45               :r1, 24, 8s
    Back to ready           :h3, 32, 1s
    Rotate 45 again         :r2, 34, 8s
    Back to ready           :h4, 42, 1s
```

### 4.3 Inside one 45 deg rotation (8.2 s)

Only 2.25 s of it turns the box; the rest is reaching, touching, letting go and coming back. The four phases
marked x1.6 are slowed by `primitives.timing_scale` in g1-box-flip-vla's `configs/sim.yaml`.

```mermaid
gantt
    title One rotation primitive, rule-based plan (measured from the planner)
    dateFormat x
    axisFormat %S.%L s
    section Arms
    Reach beside the box x1.6   :a1, 0, 1920ms
    Touch x1.6                  :a2, after a1, 960ms
    Squeeze x1.6                :a3, after a2, 640ms
    Turn 45 deg at 20 deg/s     :active, a4, after a3, 2250ms
    Release x1.6                :a5, after a4, 800ms
    Retreat x1.6                :a6, after a5, 1600ms
```

Peak joint speed of this plan on the Jetson, box at the nominal place: 1.43 rad/s with the 1.6 slow-down and
2.29 rad/s without it (6.0 s instead of 8.2 s), both under the 3 rad/s limit. Only one box pose was checked, and
the VLA's pace is fixed by its training data, so this only matters for the rule-based executor.

## 5. Status

| Part | Where | Status |
|---|---|---|
| X-VLA engines for the team checkpoint (`xvla-v1-30k`) | `/mnt/ssd/jetson-groot/xvla_g1_trt` | ✅ matches the workstation (min cos_delta 0.998), 97 ms per request |
| TensorRT policy server, same ZeroMQ interface | `xvla/policy_server_trt.py` | ✅ answered g1-box-flip-vla's own `PolicyClient` on the Jetson |
| OCR | `scripts/read_label.py`, `.venv-ocr` | ✅ 4 of 4 rendered labels read on the Jetson; real labels not seen yet |
| Rule-based experts + IK | `robot_run.py --dry_run expert` | 🟡 plans on the Jetson (dry run); never moved the robot |
| Routine over four faces, checks, fallback | `robot/routine.py` | 🟡 sim-tested by its author; not run on the Jetson with a robot |
| Box pose from depth, camera calibration | `perception/box_pose.py`, `robot_run.py calib` | 🟡 needs the real camera and table |
| G1 arm control over `unitree_sdk2py` | `robot/g1.py` | 🟡 SDK installed on the Jetson; not run against the robot |
| Async chunk execution, depth guard | `policy_io.py`, `routine.py` | 🟡 sim-tested |
| Decision from the four reads | `perception/label_check.decide` | 🟡 60 of 60 offline (author's number); catalog holds placeholders |
| Depth + hi-res colour reaching the Jetson | – | ❌ only works with the D435i on the Jetson's USB |
| Tag attach (accept) and box removal (reject) motions | – | ❌ not written; input is `routine.decision` |
| Handling of `unsure` and `no_tag` | – | ❌ not written |
| Product catalog (part numbers, names, destinations) | `configs/catalog.yaml` | ❌ fill in on site from the three real tags |

## 6. Start order on the day

```bash
# 1. policy server (GPU), about 24 s to load
cd ~/robot && HF_HUB_OFFLINE=1 /mnt/ssd/jetson-groot/lerobot071-venv/bin/python policy_server_trt.py \
    --ckpt /mnt/ssd/jetson-groot/checkpoints/xvla_v1_30k --engines /mnt/ssd/jetson-groot/xvla_g1_trt --denoise_steps 5
# 2. the routine (robot side); expert-only first, then auto
cd ~/robot/g1-box-flip-vla && PYTHONPATH=src ~/robot/lerobot/.venv/bin/python scripts/robot_run.py --iface <nic> \
    --hand_side <left|right> --calib calib.json faces --executor auto --server tcp://127.0.0.1:5555 \
    --ocr_cmd "/home/jetson/robot/hht3/.venv-ocr/bin/python scripts/read_label.py"
```

The second command has not been run on the robot; treat it as the intended invocation, not a tested one.
