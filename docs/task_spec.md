# Task specification (organizers' condition sheet, last updated 2026-12-18)

Challenge 3, "荷札貼り前のチェック" (check before attaching the shipping tag), Humanoid Hack Tokyo 3.
Teams on it: Team KAENZAN (us) and テサキー. This page restates the organizers' three documents; they
are the source of truth and "the latest version is always the document itself":

- Condition sheet (levels, rules): https://docs.google.com/document/d/1_E0pF8qRNkDkin8Qha-lGaCeyh5PTVsNcmRDrEMkro8/edit
- Item list (photos, sizes, weights): https://docs.google.com/document/d/1U0IDeoh1R_RwfBYTVKLQPR1noYknkv4KwJCaVUlC2O4/edit
- Development guide (robot, hands, rules of the venue, submission): https://docs.google.com/document/d/1NfWB5netN2j6-VPjlBMgow8MndPR083Uc_Sm0v2wdmo/edit

`configs/catalog.yaml` and `configs/sim.yaml` encode this page for the label check and the simulation.

## The job

Turn the box, read the labels on all faces, choose the shipping tag that matches and attach it. Reject
boxes whose labels disagree.

## Levels

A level is a stage reached, not a score. The organizers record the level reached **during the
presentation**; the judges use it when ranking.

| Level | Challenge 3 |
|---|---|
| L1 | Change the box's orientation and read the labels on all faces with the camera |
| L2 | Choose the right tag from what the labels say (a person may attach it) |
| L3 | Reject boxes whose labels disagree, and attach the tag to the right boxes |

## Presentation and judging

- **5 minutes of presentation + 2 minutes of questions per team; cut off when the time is over.** The
  level is judged inside these 5 minutes.
- 12/20 (Sun) from 15:05. Order: Stable Sort, Pickers, **Team KAENZAN (third)**, FLUX LAGOON, 東西ピッカーズ, テサキー.
- Each team connects its own PC to the projector and swaps the jigs of the presentation area itself.
- **In the demo the G1 is taken off the gantry**: it stands on its own, a person holds the emergency
  stop, and it works inside a line about 5 m from the display. During development it hangs on the gantry.
- Teleoperation is forbidden in the presentation and the level judging (allowed for collecting training data).
- How much a person does and how much the robot does is the team's choice; the degree of autonomy is judged.

## Objects

| Item | Spec | Count |
|---|---|---|
| Box | Cardboard cube, **12.5 cm** (small B-type box), **300 g or less** with contents. [Product page](https://www.amazon.co.jp/dp/B08B5FJBF1) | **8 boxes + 2 spare** |
| Product label (商品ラベル) | Printed on label paper, about **6 cm high x 9 cm wide**. 品名, 品番, 数量, **characters 8 mm high or more, text only, no QR code** | 1 to 4 per box |
| Shipping tag (荷札) | Cardboard card, about 6 cm high x 9 cm wide. Prints 行き先 (destination) and 品番. Back: a round hook-and-loop dot, 20 mm | **3 kinds x 6 cards** |
| Place for the tags, place for rejected boxes | **A shallow storage basket each** | 1 each |

### 品番 and tags

The product names are made up and have nothing to do with what is in the box.

| 品番 | 品名 | 数量 | Tag |
|---|---|---|---|
| P-101 | 緑茶ティーバッグ | 20袋 | 東京センター行き |
| P-202 | 紙コップ | 50個 | 大阪センター行き |
| P-303 | ボールペン | 10本 | 福岡センター行き |

## Rules

- Labels are on the **four side faces only** (front, back, left, right), **one label per face**. The
  top face carries the hook-and-loop dot for the tag; nothing is on the bottom.
- **Some boxes have faces that disagree in 品番 or 数量.** Those boxes are rejected; every other box
  gets the matching tag. Which boxes disagree is not given beforehand.
- A tag is attached by pressing its back (the dot) onto the **centre of the box's top face**. No sticker to peel.
- **The box may be lifted.**
- Where the boxes, the tag basket and the reject basket stand is announced on the day.

## Common to the three challenges

| Item | |
|---|---|
| Work table | A desk of the venue (GMO), **about 70 cm high**, covered with a **white background cloth** |
| Where things go | Announced on the day |
| Marks | The places of boxes, baskets and displays are marked with masking tape (養生テープ). When teams change, put the things back on their marks |
| Weight | 300 g or less per object |
| Hand | One hand per G1, on one arm: Unitree Dex1-1 (two robots) or a Manmaru AI gripper (one robot); which robot gets which is announced on the day. Simulate with Dex1-1 |

## Robot and venue (development guide)

- **Dex1-1 does not run with Unitree's official procedure**: both units have motor ID 7 and the official
  server (`dex1_1_service`) only looks for IDs 0 and 1 ("Motors not found"). Use the lender's server,
  which searches all IDs: https://github.com/team-WAZA/g1-teleop-console (`scripts/teleop/dex1_server/`).
  Left / right is set by the USB port (`DEX1_PORTS`), `-` for the side without a hand. Start once with
  `DEX1_DETECT_ONLY=1` to see the IDs and ports found. **Do not run the zero-point calibration**; if
  the angles look wrong, call the staff.
- Manmaru gripper tool (QDXP-Tool): linked in the development guide.
- Own end effectors are allowed: clamp-on (the wrist has no screw holes), about 500 g; a vacuum pump may
  stand on the table or floor with the tube along the arm.
- The G1 connects by **wired LAN** (bring a USB-LAN adapter). The G1 lecture is 12/19 (Sat) 11:25.
  Our Wi-Fi is the venue's guest network (name and password: development guide).
- Safety: know the emergency stop before moving; no firmware update; no violent motion; if the robot
  behaves oddly, step back and call the staff. Code that switches the robot's mode or has no stop is
  read by a person before it runs.
- No GPU from the organizers.
- **Submission by 12/20 (Sun) 14:00** through the form https://tally.so/r/o9B7AX : summary, repository URL,
  slides, demo video. A private repository needs the organizers' account as collaborator. Teams that do
  not submit cannot win.
- Questions: Discord `#hht-3-qa`.

## What follows for our design

- **Time.** 8 boxes in 5 minutes is 37 s per box, with the talk in the same 5 minutes. One box takes our
  routine about 2.5 minutes today (four faces: push, read, pull, two 45 deg turns each). The demo must be
  planned around the levels: one box read on all faces (L1), its tag chosen (L2), one disagreeing box
  rejected and one tag attached (L3). Every second per box counts.
- **Table height.** The desk is about 70 cm and the robot stands on its own in the demo. `configs/sim.yaml`
  now has the table at 0.70 m (6 cm below the pelvis at 0.76 m; it was 2 cm below), and the rotation zone
  4 cm closer to the robot. IK check of the scripted motions (12/18, 40 episodes each, share of episodes
  fully within reach, right / left gripper):

  | Table, rotation zone | rotate | straighten | push | pull |
  |---|---|---|---|---|
  | 0.74 m, x 0.22-0.25 (before) | 63-85% / 73-80% | 95% / 98% | 83% / 95% | 50% / 45% |
  | 0.70 m, x 0.22-0.25 | 35-55% / 45% | 75% / 80% | 25% / 25% | 0% / 0% |
  | **0.70 m, x 0.18-0.21 (now)** | 68-88% / 75-83% | 95% / 98% | 33% / 35% | **0% / 0%** |
  | 0.67 m, x 0.22-0.25 | 23% / 15-20% | 63% / 48% | 0% / 0% | 0% / 0% |

  **Rotating and straightening work at 70 cm; pushing the box out to read it and pulling it back do not**
  (the reading distance is set by the head camera, and the arms do not reach that far down and forward).
  Reading needs another way than push / pull. The standing pelvis height of the real G1 is measured first
  thing on 12/19. Datasets and models built before this change are for the 0.74 m table.
- **Tags lie in a shallow basket**, 18 cards, not spread on the table: picking one means finding the right
  kind in the basket. The 品番 -> destination table is known beforehand (`configs/catalog.yaml`).
- **A disagreement is in 品番 or 数量.** The check compares 品番, 品名 and 数量 between faces
  (`compare=` in `perception/label_check.decide`).
- Only the four side faces are read. A face without a label is a normal case. Accept needs all four
  faces looked at; a reject can be decided as soon as two faces disagree.
- Labels are text only: no QR decoding. Characters of 8 mm are about 10 px high in the 640x480 head image
  at the reading distance and 23 px in the 1440x1080 OCR crop.

## Not known yet

- The layout on the table (boxes, baskets, marks) and the size of the baskets.
- Label and tag layout and font; whether the unit (袋 / 個 / 本) is printed with the number.
- Which values a disagreeing label prints.
- Which arm carries the hand, and which hand our robot has.
- The exact desk height and the robot's standing pelvis height.
