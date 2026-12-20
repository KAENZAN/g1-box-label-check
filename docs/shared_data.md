# Shared training data

> **Recipe `pinch_v2` (12/19 19:15).** Same motion and scene as `pinch_v1`, plus a wider head-camera range: the camera
> is 0-8 cm higher and 0-4 deg steeper (one draw for both) on top of the +-3 cm / +-4.6 deg mount jitter, because the
> venue photos show the camera 2-7 cm higher above the table than the model. `scripts/gen_share.sh` now writes
> `pinch_v2_<name>_<seed>` and uploads to `raw/pinch_v2/`. `pinch_v1` data stays valid; train on both.
> Checked on one batch: 29 of 32 attempts kept, no body part in view.

Everybody generates demonstrations with the same recipe and uploads them to one public Hugging Face dataset:
**https://huggingface.co/datasets/borisww/g1-box-turn-sim**

The data is simulation only (scripted expert, Isaac Sim). Nothing from the venue network or the robots goes there.

## Recipe `pinch_v1`

"Show the next side face": the fingertip pinch turns the box at the reading spot, the head camera reads the
face with the box flat, the pinch turns it on 45 deg. Right arm Dex1-1, left arm rubber hand, scene of
`configs/sim.yaml` (72 cm table, #A0A4A4, pelvis 0.768 m +-3 cm, standing distance 10-25 cm, empty box).
Episodes are kept only when the face was square at the read (within 12 deg), the box ended at the spot turned
on, and every saved label and applied arm target (after noise and rate limiting) had at least 2 cm of
body clearance. This checks discrete commands only. It does not certify measured or swept poses.

Fixed for `pinch_v1` (12/19 16:40), from the teammates' sweeps (#19-#21, 96 boxes each): reading distance
0.33 m, turn ccw, squeeze 1.5 cm, turn in to square, turn out 45 deg, `rest_back` 0. In those sweeps this
motion qualifies about 90% of boxes with no arm command within 2.2 cm of the body. Do not change these
within `pinch_v1`; a different motion is a new recipe name.

### Steps

1. Once: install as in `docs/setup.md` section 1, `pip install -U huggingface_hub`, `hf auth login` (a token
   with write access; a free account is enough).
2. `git checkout main && git pull`
3. Take a seed range nobody else has (write your name next to it in the GitHub issue):

   | Person | First seed |
   |---|---|
   | 1 | 31000 |
   | 2 | 32000 |
   | 3 | 33000 |
   | 4 | 34000 |
   | 5 | 35000 |

4. Run (4 runs of 640 episodes, about 30 GB of GPU memory):

   ```bash
   UPLOAD=1 scripts/gen_share.sh <your-name> <your first seed>
   ```

   Smaller GPU: put `NUM_ENVS=32 BATCHES=20` in front (16 GB). More data: add a third argument, the number of
   runs, e.g. `... <your first seed> 12`. After an interruption, repeat the same command. A completed run is reused and an
   unsuccessful upload is retried. The local marker `outputs/<tag>/.uploaded` records a successful upload.
   Incomplete generation stays in a separate `.partial.*` directory. Use a new tag for old-format runs.
5. Paste the lines it prints (`pinch_v1_<name>_<seed>: TOTAL success ...`) into the GitHub issue.

Each upload opens a pull request on the dataset (no permission on it needed); the owner merges them.

### What is uploaded

`raw/pinch_v1/<name>_<seed>/`: per episode `epNNNNN.npz` (joint states and commands at 30 Hz, box pose,
instruction) and `epNNNNN.mp4` (head camera), for successful episodes only, plus `stats.json` (all attempts), `summary.txt`,
`sim_config.yaml` and `code_revision.txt`. Episode indices can have gaps. About 0.2 MB per
episode. Conversion to LeRobot v3 (`scripts/build_dataset.py`) happens once on the merged set, before training.
