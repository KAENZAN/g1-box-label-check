# Research notes (2026-12-16)

All from web research; **nothing here has been run on our machines**. Items marked [unverified] come only from search snippets or inference.

## Event (https://luma.com/929bbo10)

- Humanoid Hack Tokyo 3, 12/19–20, GMO Humanoid Lab (Cerulean Tower, Shibuya).
- 3 Unitree G1s, one per challenge, shared by two teams; 30-minute slots, ~8 hours per team. Each has one hand on one arm, the other arm bare: Unitree Dex1-1 (two-finger gripper) on two, a Manmaru AI gripper on one; which robot and which arm is announced on the day; sim should use Dex1-1 (organizers, 12/17). Own end effectors are allowed. Dex1-1 is sold as separate left and right parts.
- The robot hangs from a gantry during development; low-level control allowed; Wi-Fi provided; no GPU provided.
- Teleoperation banned in demos; allowed for data collection with your own equipment.
- Post the team GitHub repo in Discord by 12/19 18:00; submit summary, repo, slides and demo video by 12/20 14:00.
- Not stated on the page: G1 variant, hand model, camera model, what each level requires.

## Models

**GR00T N1.7**
- `nvidia/GR00T-N1.7-3B`, 3B parameters; code Apache 2.0, weights NVIDIA Open Model License. https://github.com/NVIDIA/Isaac-GR00T · https://huggingface.co/nvidia/GR00T-N1.7-3B
- G1 embodiment tags: `REAL_G1` (pretrain; keys undocumented), `UNITREE_G1_SONIC` (whole body). Use `NEW_EMBODIMENT` + a modality config for custom data. https://github.com/NVIDIA/Isaac-GR00T/blob/main/getting_started/policy.md
- Fine-tune: `gr00t/experiment/launch_finetune.py`; data in LeRobot v2 layout + `meta/modality.json` (convert v3 with `scripts/lerobot_conversion/convert_v3_to_v2.py`); video must be H.264.
- Or through LeRobot: `lerobot-train --policy.type=groot --policy.base_model_path=nvidia/GR00T-N1.7-3B --policy.embodiment_tag=new_embodiment …`. https://huggingface.co/docs/lerobot/groot (whether it reads v3.0 natively is not stated [unverified])
- VRAM: 40GB+ recommended; ~35GB with frozen backbone; 80GB+ when tuning the LLM/vision tower. No official 24GB support. https://github.com/NVIDIA/Isaac-GR00T/blob/main/getting_started/hardware_recommendation.md
- Training time on a 96GB RTX PRO 6000: ~1–1.5 h for 10k steps at batch 32, derived from published throughput [estimate].
- Action horizon: README says 40, the real-robot workflow and LeRobot recipe say 16; check against the checkpoint.
- Inference latency (TensorRT, official): AGX Orin 149 ms, AGX Thor 77 ms, RTX PRO 6000 25 ms. Orin needs JetPack 7.2. https://github.com/NVIDIA/Isaac-GR00T/blob/main/scripts/deployment/README.md
- Official G1 example (apple pick-and-place): 200+ real demos, 68% over 100 rollouts. https://nvidia-isaac.github.io/GR00T-E2E-Reference-Workflow/

**Pi family**
- Open weights: pi0 / pi0-FAST / pi0.5 only (Apache 2.0). pi0.6 and pi0.7 are not open. https://github.com/Physical-Intelligence/openpi
- openpi VRAM: inference >8GB, LoRA >22.5GB (JAX only), full fine-tune >70GB.
- LeRobot ships `pi0` / `pi0_fast` / `pi05` with RTC support. https://huggingface.co/docs/lerobot/pi05
- G1 precedent: `unitree_lerobot` has a pi05 training command and `eval_g1.py`. https://github.com/unitreerobotics/unitree_lerobot
- Stock pi0.5 on the Orin: ~1–1.4 s [third-party, unverified].

**LeRobot**
- v0.7.1 (2026-12-10). Dataset v3.0: many episodes share each Parquet/MP4 file; boundaries live in metadata. https://huggingface.co/docs/lerobot/lerobot-dataset-v3
- G1: `unitree_g1`, `--robot.end_effector=dex1|dex3|dummy`, head camera over ZMQ at 640×480@30. https://huggingface.co/docs/lerobot/unitree_g1

## Simulation and data generation

- Isaac Lab 3.0.0 targets Isaac Sim 6.2 / Python 3.12; the RTX PRO 6000 Blackwell is the listed "Ideal" GPU; Ubuntu 22.04 works but is flagged deprecated. https://docs.isaacsim.omniverse.nvidia.com/6.2.0/installation/requirements.html
- `unitree_sim_isaaclab`: main targets Isaac Sim 6.2; fixed-base G1-29 + Dex1/Dex3; same DDS topics as the real robot; head stereo + wrist cameras; built-in joint latency/friction identification; **no box task**. https://github.com/unitreerobotics/unitree_sim_isaaclab
- Unitree LeRobot schema (`G1_Dex3_ToastedBread_Dataset`): 28-D state/action (14 arm + 2×7 hand), cameras `cam_left_high` etc., 30 fps. https://huggingface.co/datasets/unitreerobotics/G1_Dex3_ToastedBread_Dataset
- Teleop-free methods ranked for 3 days / 1 person / 1 GPU: a scripted state-machine expert is feasible; AutoData/Mimic/SkillGen (needs Pink IK seed demos), RL distillation, DexMimicGen, LLM-agent control and DreamGen/Cosmos are not. https://isaac-sim.github.io/AutoData/
- No G1 box-rotation or bimanual-reorientation dataset/model found on Hugging Face. Related only as embodiment priors: `nvidia/PhysicalAI-Robotics-GR00T-Teleop-G1` (fruit pick-and-place) and Unitree's task datasets.
- Box physics suggestions (engineering judgement, not literature): table friction 0.2–0.6, palm friction 0.4–1.0, mass 0.1–2kg with CoM offset, physics ≥120Hz, soft arm PD gains.

## Sim2real

- VIRAL (G1 + D435i, zero-shot RGB) randomization recipe; removing randomization cut success by ~35%. https://arxiv.org/abs/2511.15200
- Sim-and-real co-training (NVIDIA/UT Austin): 20 real + 1000 sim demos, 65%→95%; best at ~90–99% sim sampling; misaligned cameras 95%→70%. https://arxiv.org/abs/2503.24361
- Sim2Real-VLA (ICLR 2026): pi0 fine-tuned on sim only, zero-shot 3/20–11/20; mask-input method averages 60.8%. https://openreview.net/forum?id=H4SyKHjd4c
- Zero-HLM: G1 + GR00T N1.7 sim-only via a splat-based pipeline, 66.7% (abstract only). https://arxiv.org/abs/2610.35075
- Open-loop replay of sim trajectories on a real Franka: 200 replays, 100% completion; a policy trained only on the replays scored 6/20; quasi-static tasks only. https://arxiv.org/abs/2609.21817
- Real-time chunking: holds performance with 200ms injected delay, no retraining. https://arxiv.org/abs/2506.07339
- Not found: an official success rate for GR00T/pi fine-tuned only on simulated manipulation data and run zero-shot on a real robot; dedicated material on cardboard friction or Dex3 contact.
