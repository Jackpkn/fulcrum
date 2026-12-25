# Current experiment

## Work list, in this order

The architecture and the five moves (reach, touch, hold, move while touching, let go) do not change. The user asked for step 2;
steps 3 to 7 are proposed and not confirmed one by one.

1. Stop the wrong "done". Finished: `true_done_v1`, below.
2. Merge the two commits that were only on the local `main`. Below.
3. Real objects from YCB and Google Scanned Objects: true weights and friction, hollow ones split, a practice and a hidden set,
   a first score, a video.
4. Finish the five moves: pick, place and insert built only from them. Same objects before and after; nothing solved is lost.
5. The model looks once at the end and confirms the goal.
6. One command: choose objects, type a goal, watch live, disturb with the mouse.
7. A bag of unknown objects. A segmentation model only if a test shows the need.

## Wrist inspection and the plan ledger join the hand · branch merge/inspect-ledger, not on main

`f57fe58` and `7d44f4f` are merged into `physics/hand`. The features are kept: `inspect_wrist` looks from above a thing with the
wrist camera, and the ledger in `fulcrum-mcp` keeps a plan and what lies inside what. Where both sides had changed the same
motion, the scored hand was kept. Not taken from `f57fe58`:

- The deeper grip on wide things. Its own notes name the can that then failed at 35 N.
- Free space remembered 25 times longer everywhere. Now only what an inspection saw is kept, for 4 s.
- Free space where the robot's own body is, and a new picture right after the grip.
- Naming without a new picture. It is left out only at an inspected view, so that the revealed thing keeps its number.

A review found these errors in the ledger; each is fixed with a test:

- It could skip "put it in the bowl" because the spoon was remembered there, also after a person took it. A step is skipped only
  for what the live world shows. A thing just let go is looked at again first, for up to 1 s.
- A thing that moved unseen or got lost still counted as stored, and unseen places were written down as observed.
- Running one step of a plan replaced the whole plan, and "carry apple" ticked off "carry spoon".
- One try counted several times, and an old plan was carried into a restarted scene.
- A failed look changed how that thing was gripped later, and the hand tried to look at what it held.

Check that the hand did not change: the 79 scenes of `true_done_v1` were run again with the merged program. In all 79 the
result, the claim, the time and the force are the same as before: 20 of 25 and 46 of 54 solved, no wrong claim. This is a repeat
of known scenes, not a new score.

Tests: 429 passed, 1 failed, 2 ignored in the usual list. The failure is the limit of 1 ms for the control loop in
`shm_latency_and_mcp_stack_and_trace`, with other test programs running beside it. It passes when it runs alone. The loop
takes about 180 us alone, before and after the merge, and 300 to 390 us beside five other tests, also before and after. The merge
adds one more test that runs at the same time. `closing_sweep` still fails by 0.14 N, as before. Clippy still stops at older
errors in `fulcrum-shm`.

Not run: the real model with inspection or the ledger. The stand-in planner of the 79 scenes uses neither.

Known limit: after a bowl is poured out unseen, the ledger may still list its content as remembered. No step is skipped for it.

Next: step 3 of the work list.

## The robot says "done" only if the thing itself is seen there · dc85975 (branch physics/hand, not merged)

Failure: three wrong claims in `hand_v1`. Owner: what the memory believes of a thing (`fulcrum-memory`) and the last check of
the task runner (`fulcrum-control/src/task.rs`). Causes, from the recordings:

- Bin 728 and 722: a thing pointed at on top of another was believed to reach down to the ground. The hand gripped the one
  below and carried both; in 722 the wrong size also fitted an equal pile. A thing now ends where another colour begins, if
  that is above its middle. Below the middle nothing is concluded: a plug has two colours.
- Bin 722: an equal can had been lying in the heap all the time. Its place is remembered now (`twins.rs`).
- Belt 723: a can that rode away was taken for the one already in the box. Two things are never in one place
  (`one_place.rs`).
- At the end filled places counted as proof. Now every result must be seen as the thing itself, by size and colour, after the
  last motion. If not, the robot looks longer, steps back, and then reports the work as not confirmed. Things plugged in or
  covered by a later step are left out.

Frozen, then scored once on new scenes 730-738, messy with surprise, 320x240 colour cameras, stand-in planner told the true
start places. Old is the program of `hand_v1`:

| Task | Old | New |
|---|---:|---:|
| One cube | 4 of 4 | 4 of 4 |
| Plug | 6 of 6 | 6 of 6 |
| Bin | 6 of 9 | 6 of 9 |
| Belt, sort four | 5 of 6 | 4 of 6 |
| All 25 | 21 (86%) | 20 (85%) |
| Wrongly claimed done | 1 | **0** |
| Failed and said so | 3 | 5 |

**One wrong claim against none on 25 scenes proves little by itself, and one scene fewer was solved.** Practice on 701-729 (54
scenes, tuned on): 45 solved and 3 wrong claims before, 46 and none after. No solved scene of either set was reported as
unfinished. These scenes were easier than 721-729: the same old program solved 21 of 25 here and 17 of 25 there.

Gained: bin 733. Lost, and not changed after the score:

- Belt 733: the name of the last block jumped to the equal one that the hand was just putting into the box. The rule for one
  place leaves out things in the hand. The robot no longer claims it, but the block rode away.
- Bin 735: the can stood in its place, but never counted as seen, so the robot kept looking. The colour learned
  for it is greyer than the can, probably from a shaded view; that is not proven. Three seconds later a person took the can away, and it was not found again.

Known limits: a thing taken off something of its own colour may still count as seen; without colour cameras only size speaks.
`closing_sweep` fails by 0.14 N over its limit of 32 N, on 4d6c0af as well; it was not in the usual test list. Clippy stops at
older errors in `fulcrum-shm`.

Not run: the real model with this program.

Next: a thing being put down keeps its place against other names, and a colour is learned from good views only. Then the real
model on new scenes. Seeds 701-738 are used now; 601-605 and 131-136 are not.

## The hand makes room by touch and finishes on a belt · d0ece70 (branch physics/hand, not merged)

Failure: things that stood close together, rode on a belt or slipped were tried again and again in vain. Owner: the hand
(`fulcrum-control/src/skills`) and what the memory believes of a thing (`fulcrum-memory`). The planner did not change.

`physics/touch-move` is merged. Causes found in the recordings, each with a test:

- Noise of 2 mm on a flat belt filled voxels of 8 mm, and the way down to a block was refused.
- A thing half covered by the robot's own arm was learned as thin; a slab on a block as high as both; a block among
  others as large as all of them.
- A can in a box counted as a piece of the box. A can that slipped was believed to hang in the air.
- Space that no camera sees counted as solid even for fingers that feel their way.
- A can chattered in a soft grip and slid out; sturdy things are held more firmly now.
- A plug 17 mm deep was pulled out, because the cameras had shown it too short. The hand's own height decides now.
- Cancel and emergency stop did not end a grip or a retreat at once (found in review).

Frozen, then scored once on new scenes, messy with surprise, 320x240 colour cameras. Stand-in planner, told the true start
places. The old program is b1ebe8b with the pointing code of the new one:

| Task | Old | New |
|---|---:|---:|
| One cube | 4 of 4 | 4 of 4 |
| Plug | 3 of 6 | 4 of 6 |
| Bin | 1 of 9 | 5 of 9 |
| Belt, sort four | 2 of 6 | 4 of 6 |
| All 25 | 10 (49%) | 17 (74%) |
| Wrongly claimed done | 0 | **3** |

Nine scenes gained, two lost (belt 723, plug 724). Rows in `docs/validation/hand_v1/scores.csv`, seeds 721-729.

**Practice was 28 of 29 with the same program, on scenes it was tuned on. 17 of 25 is the number that counts.** The three
wrong claims are a step back. Bin 722: an equal blue can was carried instead of the one a person had moved. Bin 728: the
thing below the wanted one was gripped, and the step counted as done. Belt 723: one can was put down twice, the other rode
away, and both counted as done.

Not run: the real model with this hand. Not solved: two equal things stacked are taken as one (bin 717); a plug is pressed in
with up to 70 N; the hand is not shielded while its jaws move, only its speed and the force along the jaws are limited.

Next: a step may count as done only if the thing itself was followed to its place, not one that looks like it. Then the real
model on new scenes. Seeds 701-729 are used now; 601-605 and 131-136 are not.

## The model can point at things and is asked ahead of time · 8c24c1d (branch physics/vlm, not merged)

Failure: in `vlm_v1` the model saw things it could not name, because they had no number, and the robot stood still while the
model thought. Owner: the interface between the planner and the hands (`fulcrum-bench/src/vlm*`), not the model.

Cause of the missing numbers: marks came from one depth picture. Of 67 things in 8 scenes, 53 were a cluster of their own in
the first look, 61 in at least 3 of 10 looks, 64 in any. The rest touch something or are stacked.

- Marks are now gathered over a second of pictures.
- A step may give a pixel instead of a number. The robot takes the region of that colour, finds the depth points under it and
  measures them. Against the true places in 4 messy scenes (still, moving and in the bin): 28 of 28 visible things within
  1.5 cm and 1.2 cm in height; 5 more lay under others.
- When a step is given up and others are left, the hand backs away, the model is asked, and the robot goes on. No motion uses
  an answer before the time the model really took. Things the answer names are named in the picture that was asked about,
  as a robot would do that replays its last pictures.
- Goals that fit two things on the table are left out. By this rule cubes 701, 702 and 704 of `vlm_v1` were unclear too.

Frozen, then scored once on new scenes, messy with surprise, 320x240 colour cameras, same program for both planners:

| Task | Stand-in, told the true start places | Real model, goal in words |
|---|---:|---:|
| One cube | 4 of 4 | 4 of 4 |
| Plug | 2 of 4 | 3 of 4 |
| Bin | 0 of 5 | 2 of 5 |
| Belt, sort four | 2 of 4 | 0 of 4 (each 3 of 4 things) |
| All 17 | 8 (54%) | 9 (71%) |
| Wrongly claimed done | 1 | 1 |
| Simulated seconds per run | 29 | 59 |

3.5 questions per run, 4.4 s per answer. Tokens not measured. Rows in `docs/validation/vlm_v2/scores.csv`. Seeds 711-714 for
all tasks, 715 and 719 more for the bin; bin 713, 716, 717, 718 left out before the run because two equal things made the
words unclear. In both finished bin runs of the model nothing else left the box (checked in the recordings).

**`vlm_v1` was 7 of 17 on other scenes. Two more in 17 is within luck; so is the difference between the planners.** Practice
on 10 scenes of `vlm_v1`: 2 before, 5 after, with a build from before the review fixes. Of 4 of these run again with the final
build, 1 was done; plug 703 went from done to failed. Single runs are noisy.

Causes of the 8 failures, from the recordings:

- Belt, 4: the last thing leaves the reach. In 713 and 714 four tries for one thing cost over 35 s. The stand-in starts about
  6 s earlier and finished 2 of 4.
- Bin 714 and 715, plug 711: the fingers or the thing in the hand would touch a neighbour (clearance below 16 mm), slips,
  empty grasps.
- Bin 712, the wrong claim: a person moved the purple block while the model thought; memory gave its name to an equal block
  that had been lying outside the box all the time. A thing that was already there cannot be the one that moved.

Not solved: two touching things of one colour are taken as one.

Next: the hand. Make room by gentle pushing (`physics/touch-move`) and lose less time on tries that fail the same way; and
keep the names of equal things apart. Seeds 701-719 are used now; 601-605 and 131-136 are not.

## A real vision-language model plans from a picture and words · 8c842d8 (branch physics/vlm, not merged)

Failure: the planner in every score so far was a stand-in. It was told the true start places and the list of steps, so
"goal in words, plan, act, check, recover" was never tested on the benchmark. The user chose to do this now and to leave
"move while touching" on `physics/touch-move` (b77aeef), which did not pass its rule.

The solver `vlm` gets a picture with a number on everything the depth cameras found, and the goal in words. It answers with
steps, the robot carries them out and checks them, and a new picture follows. Simulated time goes on for as long as the
answer took. Free places are black squares on the table. The model was Claude Sonnet as a separate agent that saw only the
questions, through a folder used as mailbox; no API key. No simulator truth reaches it.

Frozen, then scored once on new scenes, messy with surprise, 320x240 colour cameras. Same program for both planners:

| Task | Stand-in | Real model |
|---|---:|---:|
| One cube | 4 of 4 | 3 of 4 |
| Plug | 2 of 4 | 2 of 4 |
| Bin | 1 of 5 | 2 of 5 |
| Belt, sort four | 1 of 4 (75%) | 0 of 4 (69%) |
| All 17 | 8 (59%) | 7 (57%) |
| Wrongly claimed done | 0 | 1 |
| Simulated seconds per run | 22 | 55 |

The model was asked 3.5 times per run and took 5.6 s per answer. Tokens were not measured. Rows in
`docs/validation/vlm_v1/scores.csv`. Seeds 701-704 for all tasks, 705-709 for the bin. 702, 703, 704 and 708 of the bin
were left out before they ran, because two equal things made the words ambiguous; 705-709 were added for that reason before
any bin result was seen.

**17 runs do not tell the two planners apart.** What the numbers hide:

- Cube 701, the one wrong claim: two equal red cubes were there and the goal said "the red cube". The model moved the other
  one. The check for equal things does not look at clutter yet.
- Bin 709 counts as done, but another thing came out with the wanted one. The judge does not check "leave the rest"; the
  model saw it and did not say done.
- Plug 704 was reported in by the robot 20 s after the time limit, after the model had changed the plan.

Practice on 115 and 116 before that: 5 of 8, with two faults found and fixed. The arm sank while it waited, because every look
held it anew where it was (`stand_by.rs`, tested). And a request for a new picture counted as giving up.

Causes of the failures, from the recordings:

- Things without a number of their own: a ball in the bin, a can that touches its box, stacked things seen as one. The model
  sees them in the picture but cannot name them.
- Belt: the first answer costs 6-8 s, the belt speeds up, and in all four runs at least one thing left the reach of the arm.
- Bin and plug: collisions and slips that the hand cannot solve, with either planner.

Both missing abilities, pointing and working while the model thinks, came with 8c24c1d (above).

## What the fingers sweep while they close: the press is gone, the rule is not met · physics/touch-move at d323b6d

Failure: the round below had two presses above 32 N, bin 111 and belt 106. Owner: grasp check and closing in control, names in memory. **Not merged.**
The fresh runs on 131-136 were not started, because practice failed first. Those seeds and 601-605 are unused.

Both presses had one cause, measured on the recordings. The right finger came down outside the wall and closed on it from there: in bin 111 on the top edge
(75.0 s, 60 N), on belt 106 on the outer face 11 mm below the rim (46.3 s, 32.7 N). The wall stood so close to the thing that its points bore the
thing's name, so it counted as allowed contact. The force came from impact: a jaw holds with 13 N and moved at 0.4 m/s.

39 matched practice runs. Stand-in, scenes and meter are those of f5a2e50, so the rows of 3bcca4f stay valid:

| Task | 3bcca4f | 4092fcc | 56bfccf | d323b6d |
|---|---:|---:|---:|---:|
| Control: one cube | 8 of 8 | 8 of 8 | 8 of 8 | 8 of 8 |
| Plug into socket | 11 of 12 | 11 of 12 | 10 of 12 | 10 of 12 |
| One thing from a bin | 1 of 8 | 6 of 8 | 5 of 8 | 4 of 8 |
| Moving belt, sort four | 7 of 11 | 8 of 11 | 5 of 11 | 7 of 11 |
| All 39 | 27 | **33** | 28 | **29** |
| Wrongly claimed done | 0 | 0 | 1 | **2** |

| Condition, d323b6d | Result |
|---|---|
| At least 4 more of the 39 finished | **not met**: +2 |
| False claims not higher | **not met**: 2 against 0, and one more on the 12 seen runs |
| No press above 32 N in the 39 | **not met**: 37 N on the stand of plug 117. Socket and the person in plug 118 left out |
| Fresh 12 | not run |

The 12 runs that were fresh last time, now practice: 8 of 12 (3bcca4f 7, 4092fcc 8). Largest press 19 N. Bin 111 finishes with 4 N instead of 60, belt 106 presses
14 N instead of 32.7. One false claim, on belt 104. This says that the named cause is fixed, not that the program is better.

One belt run of d323b6d (116 with surprise) was stopped by hand after 353 simulated seconds and counts as failed. The robot kept trying to set a can down
and never finished. The benchmark has no limit inside one command.

Changed:

- `closing_room.rs`: the space both pads sweep must be free of measured points, camera error taken off. Otherwise another grip is taken.
- `wrong_name.rs`: points with the name of the thing that go on where it ends are a wall.
- `closing.rs`: the jaws move at 0.25 m/s. The hand stands firm and gives way only sideways. A wall put there at the last moment gets 12 N in the closing, but
  31 N later if block and wall were gripped together and lifted.
- A thing lost during the pick-up that lies at its goal stays there. Six moments of loss are tested; the old code took 8.4 s, now 2 to 3 s.
- d323b6d: the hand moves along with a thing on the belt. In 56bfccf it stood still, and the slower jaws closed behind a can three times in a row.

Causes of what is left, measured:

- False claim, plug 121, both builds: the plug was caught in its stand and slid 2 cm in the fingers, then fell over. It was picked up lying on its side, and
  the robot took that as its upright size. Lying on the socket it then looked 22 mm deep inside. The check for a lying thing uses the same wrong size.
- False claim, bin 116 with surprise: the thing was put down correctly at 12.5 s and a person took it away at 13.5 s. The robot claimed success at 14.6 s.
  It accepts a thing that it saw a short while ago, without seeing it in the last picture.
- False claim, belt 104: a can fell beside the box at 38 s. The robot went on to grip at the box, where an identical can lay. Probably the name moved to that one;
  the memory was not recorded, so this is not proven.
- 37 N, plug 117: the stand is as wide as the plug and ends 4 mm above the finger tips. The hand gave way to one side and both fingers closed on the stand.
- Belt 115 lost its first can at the box wall in both of its runs. The can meets the same wall at the same place in 4092fcc, and falls in there.

How much of the drop from 33 to 29 is chance is not known: many runs hang on a millimetre, and 4092fcc had been tuned on these 39. Two of the
three false claims come from checks that this round did not touch.

Times: the 38 finished runs of d323b6d took 1079 simulated and 4881 wall seconds, 28 and 128 per run; 3bcca4f took 22 simulated seconds per run. Other
programs loaded the machine, so wall times do not compare.

Checks: 360 tests pass, 2 ignored. No separate reviewer. Film, old above, new below, practice runs only: `videos/physics/closing_fingers_old_vs_new.mp4`
(bin 111; belt 106 and 104; plug 121), local and not in git. Rows: `docs/validation/touch_practice/runs.csv`.

Next: judge depth and upright size from the size known before the first grip; claim only what the last picture shows; a time limit for setting things down.
Then the 39 again, and only then 131-136.

## Move while touching, second round: better, not merged · physics/touch-move at 4092fcc

Failure: in a bin or a part-filled box the robot refused grasps and places because the usual 16 mm to everything cannot be kept there. Owner:
grasp choice, the way down and the collision scope in control. **Not merged into `physics/bench`**: the rule fixed beforehand allows no press above
32 N on anything but the plug's socket, and two of the 12 fresh runs have more. Seeds 601-605 are unused, so there is no `bench_v5`.

39 matched practice runs, 320x240 colour cameras. Both programs use the stand-in for the VLM of f5a2e50 and the same force meter:

| Task | 3bcca4f | 4092fcc | Largest press on a loose or fixed thing, before / now (N) |
|---|---:|---:|---:|
| Control: one cube | 8 of 8 | 8 of 8 | 13 / 13 |
| Plug into socket | 11 of 12 | 11 of 12 | 374 / 374: a person throws a thing into the held plug (118); socket left out |
| One thing from a bin | 1 of 8 | **6 of 8** | 6 / 11 |
| Moving belt, sort four | 7 of 11 | 8 of 11 | 167 / **19** |
| All 39 | 27 | **33** | |

12 fresh runs, used once, after the program was final and committed:

| Task | 3bcca4f | 4092fcc | Largest press, before / now (N) |
|---|---:|---:|---:|
| One thing from a bin, 107-112 | 4 of 6 | 4 of 6 | 10 / **60** |
| Moving belt, 101-106 | 3 of 6 | 4 of 6 | 97 / **33** |

| Condition | Result |
|---|---|
| At least 4 more of the 39 finished | met: +6. 7 gained, 1 lost (belt 118) |
| False claims not higher | met: 0 and 0 in all 102 runs |
| No press above 32 N in the 39 | met, apart from the socket and the person in plug 118 |
| The 12 fresh not lower | met: 8 and 7 |
| No press above 32 N in the 12 fresh | **not met**: bin 111 with 60 N, belt 106 with 32.7 N |

Both presses have one cause: as the jaws closed, a finger just above or beside a wall caught it and pressed with the whole grip. In bin 111 the
thing leaned close to the wall. The way down is checked with open fingers, but not what they sweep over as they close.

Belt 118 is a borderline scene: of three builds of the old program (they differ only in the stand-in and the meter) one passed. On the fresh belt
101 and 102 were gained and 103 lost. One belt run says little.
The gain is on the practice bins, 5 of 8, which were used while working. On fresh bins there was none.
Rows of all these runs, and of the earlier revisions: `docs/validation/touch_practice/runs.csv`. The rows of 7d470e3 (32 against 26, but 60 N on the
belt) and of df34ddc stay there as earlier attempts.

Causes, measured on recordings with the true geometry:

- The open fingers do fit in most of these bins, with 0.9 to 24 mm of air, but 16 mm were asked for.
- 61 N on the bin: a finger landed on the wall at 4 cm/s. Of 4.7 mm of counted room only 1 mm was air, the rest was camera error.
- 138 N on the bin (128): the grip came up empty, and the hand left at 14 cm/s while a finger was still beside the wall.
- Slow was also weak: at 2 cm/s the controller pulled with 2.5 N and could not lift 250 g. Slow motions counted as stalled too.
- Bin 118: the way down was straight in joint angles and bowed by up to 1 cm into the wall. There was 0.9 mm of air.
- 60 N on the belt (115 with surprise): the hand went to grip bare belt. A block had gone out of view behind the arm at second 36.7. A patch of belt
  5 cm away cost 2.9 as a "partial view", saying the block was gone cost 8, so the patch won the name. Colour could not object: the block had been named
  out of a blob of two and never got one. Slivers then shrank its believed size until the patch fitted.
- 40 s for the first can on belt 115: it stopped on the box wall, slipped out of the fingers and fell into its box. The robot took it out again.

What changed, for all tasks alike:

- `swept::TouchZone`: a contact mode for one place and one skill. Inside it fingers and payload may brush things, the housing keeps 7 mm of clearance, the arm
  keeps the full distance, and delicate things are not touched. The motion runs at 2 to 5 cm/s and stops at 8 N. The shield and the 32 N limit are unchanged.
- `skills/touching.rs`: the usual grasp comes first, the roomiest one only if there is no room. The hand goes down straight, notes where it ran into
  something and tries beside it, and always leaves gently. A thing that stands too high is not let go.
- `skills/hanging.rs`: a thing of which only the top was seen is lifted higher until all of it is in view.
- Memory (0d817e4): what the support explains by itself is no sign of the thing on it. A cluster that stays below half of a thing's smallest size is
  never paired with it, slivers do not make a thing thinner, and a thing named without a colour gets it from the first whole view.
- `carry` (4092fcc): after a loss the robot looks first, and leaves a thing that dropped where it belongs. The first can takes 18 s now, 7.6 before.
- Stand-in of the benchmark: a pointed-at place must be the middle of what is named (f5a2e50). Both programs have it.

Films, old above, new below, local and not in git: `videos/physics/bin_practice_old_vs_touch.mp4` (bin 115-118 messy, 7d470e3) and
`videos/physics/belt_and_bin_111_old_vs_touch2.mp4` (belt 115-117 with surprise, and fresh bin 111 with its 60 N press).

Regressions: 346 tests pass, 2 ignored. The 1 ms budget test fails while simulations run beside it and passes alone. No separate reviewer: the author
reviewed the code and fixed two serious findings (the contact mode stayed open after a flip; a normal retreat had changed).

Open:

- Bin 128 still fails, now with 28 N at most: two stacked things are taken for one, in colours that differ.
- Bin 117: the wanted thing is not told apart from its neighbours, and the run ends at once with "cannot see".
- Worse than before: belt runs take longer, 63 s against 45 s on average. A thing that stops too high is not let go but tried again slowly.
- "Compare with what was felt" is still simple: a place that was hit is ruled out. The direction of the push is not used.

Followed up in the section above.

## Hold: who is who, and honest claims · 3bcca4f

Failure: on the belt the robot lost or mixed up things that look alike, and twice believed a goal was reached that was not. Owner:
memory (identity, places) and the step check in control. Merged by a rule fixed beforehand: at least 4 more finished runs on at least
39 matched practice runs, and no more false claims. Then both programs were scored once on unused seeds 501-505, 320x240 colour cameras.
Finished runs out of 5, and mean share of the goals reached:

| Task | Clean, 9c8ac5e | Clean, 3bcca4f | Messy, 9c8ac5e | Messy, 3bcca4f |
|---|---:|---:|---:|---:|
| Control: one cube | 5 (100%) | 5 (100%) | 5 (100%) | 5 (100%) |
| Plug into socket | 5 (100%) | 5 (100%) | 5 (100%) | 5 (100%) |
| One thing from a bin | 2 (40%) | 2 (40%) | 1 (20%) | 1 (20%) |
| Moving belt, sort four | 3 (75%) | **5 (100%)** | 2 (65%) | **4 (90%)** |
| All 20 | 15 (79%) | 17 (85%) | 13 (71%) | 15 (78%) |
| Wrongly claimed done | 0 | 0 | 0 | 0 |
| Simulated / wall seconds per run | 25 / 79 | 16 / 44 | 18 / 62 | 17 / 56 |

**The belt rises from 5 to 9 of 10, all together from 28 to 32 of 40. Nothing else changed.** Four belt runs were gained (504 and 505, clean
and messy), none lost. The plug had no room to improve on these seeds. Rows in `docs/validation/bench_v4/scores.csv`.

Practice before the merge, finished runs, 9c8ac5e against the merged program, no false claims in either:

| Runs | Before | Now |
|---|---:|---:|
| 39 used while working (115-118 all four tasks, 121-124 plug and belt) | 22 | 26 |
| 12 not used while working (125-130 plug and belt, messy) | 6 | 10 |

The 39 runs were scored with three versions (all 26), after an earlier one had 15 against 13 on 23 of them with one false
claim. The first two of the three were not merged: a review found that a thing of another colour could pass as the
lost one, and the two-arm suite found that a thing lost for seconds took the cluster of its twin. The last version repeated all 51 runs.

Causes, each proven in a recording or trace:

- Belt 116, false claim: the block's place stood still in memory while the belt moved it on, so it was lost. Then a grey piece of the box wall was
  taken for the red block, since nothing else seemed left. After a force fault the step check trusted that belief. The hand had never held the block.
  (The earlier note that the hand had not closed for 13 s was wrong: it closed once, empty, about 7 s before.)
- Plug 121, false claim: the plug fell over and was carried lying. Its size kept the old height, so lying across the socket looked like
  27 mm deep and upright.
- Two equal blocks with only belt between them were one body in about two of three pictures.
- Plug 124, grip judged too early: the hand was read after 160 ms while its jaws still closed from 35 to 28 mm, so a good grip counted as a slip.

What changed, for all tasks alike:

- `tracker/assign.rs`: each known thing gets one cluster or none, one to one, with the least total cost of place, size and colour. Without a clear
  lead it stays undecided. This replaces the local, global, twin and left-over rules; `standers` stays as evidence of what is another thing.
- `settled.rs`: things out of view move on at their last seen speed, at most 4 s and 12 cm; their last seen place stays an obstacle while they are hidden.
  A toppled thing is measured anew. `skirt.rs`: things joined only by a strip of support are separate.
- `task.rs`: after a failed skill a step counts only if the hand put the thing there or the cameras showed that very thing whole.
- `closing.rs`: jaws are read when they have come to rest.

Tried and removed: counting a can as gone when only the walls of its box show at its place. It lost cans that lay in the box.

Regressions at the merged program: 318 tests pass, 2 ignored (the long task and one in memory). Safety shield and collision checks were not changed.

Open:

- Belt: placing the last thing beside others in a small box stops on clearance (most of the remaining practice failures). On 501 messy a can fell
  over in its box and both programs then stopped at the start of the third step; not traced.
- Bin: 3 of 10. The open fingers do not fit between the things. Untouched by this work.
- A released thing whose place is hidden by its box can still be believed inside. An intermediate version claimed one such belt run wrongly (123);
  the merged one finishes it, but the cause is not removed.
- A person who throws something into the held plug (118 with surprise) still ends the run.
- Simulation only, five seeds per cell, the request stands in for the VLM.

Next: "move while touching" for the bin and for tight boxes. Develop on 101-130; seeds 501-505 are used now.

## Hold: first tries, not merged then · physics/hold-tries at 1ce1963

Order agreed with the user on 23 December: physics brain (done, below), five shared moves, VLM, mixed messy tasks with surprises.
"Hold" is the first shared move. On `physics/bench` only its test was added; the code changes are kept on `physics/hold-tries`.

**Losing a thing is noticed at once already** (`taken_from_hand.rs`, simulated, one cube, no VLM): taken out of the hand in the air
6 times, missed after 56 ms each time, and brought to its goal 6 of 6 times. Of 110 lifts in recorded benchmark runs the arm
moved on without its thing once, for 1.4 s, although the slip had been reported.

Practice scenes, messy with and without surprise, one run each, 9c8ac5e against the tries:

| Version | Runs | Finished before | Finished now | Wrongly claimed done |
|---|---:|---:|---:|---:|
| Standers, grip below the top, round things lie flat | 31 | 17 | 16 | 3 (before 0) |
| + known twins, presence, look again, upright by most points | 39 | 22 | 22 | 0 (before 0) |
| + lost thing found by elimination (plug and belt only) | 15 | 6 | 7 | 2 (before 0) |

Not scored on new seeds, because practice showed no clear gain. Causes found, each seen in recordings:

- Identity: a lost thing was taken for a lookalike that had stood elsewhere all along, or for its twin already in the box.
- Presence: four points of the belt or socket under a thing count as the thing, so the hand returns to an empty place.
- A thing of which only the top shows is believed to float; the support distance then puts the hand above it (five failed grasp series, seeds 401-404).
- Seeing nothing was taken as proof, both that a plug is in and that it is not, while the hand hid it.
- Bin: in 6 of 8 practice runs the open fingers do not fit between the things, so better holding cannot help there.

Both false claims were traced and fixed afterwards, see above.

## Beliefs instead of the last picture · 9c8ac5e

Failure: in messy scenes the robot acted on the last picture as if it were certain. Holes in the depth picture stopped it as
"glass", motor errors looked like contact, and a failed grasp was repeated unchanged. Owner: memory and skills.
Developed on seeds 101-114, frozen at 9c8ac5e, then both programs scored once on unused seeds 401-405 with the same
320x240 colour cameras. Learned eyes off, no training. Finished runs out of 5, and mean share of the goals reached:

| Task | Clean, 1146fb5 | Clean, 9c8ac5e | Messy, 1146fb5 | Messy, 9c8ac5e |
|---|---:|---:|---:|---:|
| Control: one cube | 5 (100%) | 5 (100%) | 2 (40%) | **5 (100%)** |
| Plug into socket | 4 (80%) | 5 (100%) | 1 (20%) | 3 (60%) |
| One thing from a bin | 2 (40%) | 2 (40%) | 1 (20%) | 2 (40%) |
| Moving belt, sort four | 0 (55%) | 3 (80%) | 0 (0%) | 1 (75%) |
| All 20 | 11 (69%) | 15 (80%) | 4 (20%) | **11 (69%)** |
| Wrongly claimed done | 0 | 0 | 0 | **1** |
| Simulated / wall seconds per run | 32 / 113 | 19 / 82 | 32 / 147 | 26 / 137 |

**The messy score rises from 4 to 11 of 20.** By seed, 8 messy runs were gained and 1 lost (plug 403). With 5 seeds per cell the
total means something, single cells little. Rows in `docs/validation/bench_v3/scores.csv`. Only these four of the ten tasks were scored.

What it does, all from pictures and touch, never from simulator truth:

- `doubt`: every place on the table gains or loses belief in a see-through thing over several pictures. A path is imagined with
  and without the doubtful things; if that differs, the arm looks again, goes round, or goes slowly. Believed things stay full obstacles.
- `settled`, `closing`, `eye_bias`: pose and size from many looks; the closed hand corrects place and turn; where things end up
  after they were held shows how far the cameras are off.
- `motor_belief`: motor scale and friction per joint, learned in free motion. No `MotionStalled` in the messy control since.
- `grasp_belief`: versions of where a thing may be; an empty hand speaks against some of them and the next grasp differs. **Weak evidence:**
  same score with and without it in 11 practice comparisons, one of them quicker (2 tries instead of 4).
- `free_place` leaves room for the next thing. A free motion stopped by a new obstacle looks again and plans a way round.

Worse, or not better:

- Plug, messy 402: the robot gripped a clutter object instead of the plug, pressed it onto the socket and claimed success. The plug never
  moved. The old program claimed nothing wrongly in these 40 runs.
- Belt, clean 405: 25% instead of 50%. Messy bin runs take longer (143 s instead of 103 s of wall time).
- Bin: a heap is still seen as one thing wider than the hand, the main
  cause seen on the practice seeds. 6 of 10 runs fail (7 before). In 2 of the 4
  finished ones (seed 404) the robot reported a failure although the judge found the thing delivered; the old program did so twice too.
- Belt: a thing that is lost from view once is not found again (`TrackingLost` until the tries run out).

Tried and removed: cutting a heap at the pointed place (no gain on 5 bin seeds).

Regressions at 9c8ac5e: safety, two-arm, zoo (floor 12), disturbance, push, bench, control, memory, simulator and MCP suites pass, 267 tests, 1 ignored.
`mcp_flip_180_and_blocker_refusal_auto_clear`, which failed before, passes now; why was not examined.

Limits: a real see-through thing that newly appears is an obstacle only after about 0.25-0.4 s of pictures, before that only a doubt that
slows or diverts planned motions. The camera error is assumed to be a constant shift. Runs were slower than real time with 8 in parallel.
Simulation only; the request stands in for the VLM.

Next: before closing the hand, and again before claiming success, check that the thing is the one that was asked for (colour and size
against the first look), and look for lost things again. Then separate heaps. Develop on 101-130, score on new seeds.

## Real surfaces, insertion by touch, learned eyes · 1146fb5

Failure: objects were treated as boxes, touching things became one, and a plug standing on its socket counted as in.
Developed on seeds 101-114, frozen at 1146fb5, then scored once on unused seeds 301-305. Finished runs out of 5:

| Task | da4dd86, 96x72 | new, 96x72 | new, 320x240 colour | + learned eyes |
|---|---:|---:|---:|---:|
| Plug, clean | 0 | 1 | **5** | 0 |
| Plug, messy | 0 | 0 | 0 | 0 |
| Bin, clean / messy | 0 / 2 | 0 / 2 | 0 / 0 | 2 / 1 |
| Belt, clean / messy (goals reached) | 0 (50% / 5%) | 0 (50% / 10%) | 0 (50% / 0%) | 0 (75% / 15%) |
| Control, clean / messy | 5 / 3 | 5 / 3 | 5 / 2 | 5 / 2 |
| All 40 | 10 | 11 | 12 | 10 |
| Wrongly claimed done | 6 | 3 | 1 | 7 |

**One clear gain: the plug with the sharper colour camera. Overall there is no clear gain.** The old code was not run with
the sharper camera, so that column mixes camera and skill. Rows in `docs/validation/bench_v2/scores.csv`. The cable, cap,
towel, hand-over, 20-step and unpacking tasks and the surprise conditions were not scored again.

- Insertion (`feel.rs`, `insert.rs`): soft landing, spiral until the tip drops, push home, camera check of the depth.
- Learned eyes (`training/eyes`, 789k weights, random simulated scenes only, allowed by the user as an exception to the rule
  against training): help in piles, but lose the plug and claim success wrongly 7 times. They stay **off by default**.
- Main cause of messy failures: 77 of 115 failed attempts with the colour camera are safety stops. `transparent.rs` takes depth
  holes for glass, 5,795-24,344 times in a run. On practice seeds 101-103 the messy cube was delivered 1/3 with colour and
  3/3 without. The check that a hole is ringed by table is too weak. Not fixed yet.

Regressions: control, memory, simulator, safety, zoo (14/18), push, disturbance, two-arm and bench suites pass. The tick-time check fails
under parallel load and passes alone (3/3). `mcp_flip_180_and_blocker_refusal_auto_clear` fails with the same numbers on cc6dedc.

Limits: a look with the learned eyes takes about 0.1-0.2 s on a laptop. Simulation only; the request stands in for the VLM.

Next: believe in glass only when a hole stays in place over several pictures, then measure the messy cells again on new seeds.

## Realistic benchmark: where today's system stands · da4dd86

Question: how far is the current system from general work, before changing anything? `crates/fulcrum-bench`
holds the tasks; the solver sees only the robot, its cameras and a request, and the judge reads simulator truth.
Frozen at da4dd86, then scored once on seeds 201-210, which were not used while building it. Finished runs out of 10, and
mean share of the goals reached:

| Task | Clean | + surprise | Messy | Messy + surprise |
|---|---:|---:|---:|---:|
| Control: one cube | 10 (100%) | 10 (100%) | 6 (60%) | 6 (60%) |
| Moving belt, sort four | 0 (50%) | 0 (48%) | 0 (20%) | 0 (15%) |
| Plug into socket | 0 | 0 | 0 | 0 |
| Screw a cap | 0 | 0 | 0 | 0 |
| Cable into clips | 0 | 0 | 0 | 0 |
| One thing from a messy bin | 1 (10%) | 1 (10%) | 1 (10%) | 0 |
| Hand-over between arms | 0 | 0 | 0 | 0 |
| Fold a towel | 0 | 0 | 0 | 0 |
| 20 steps: sort, then lay out | 0 (35%) | 0 (39%) | 0 (19%) | 0 (13%) |
| Unpack unknown things | 0 (5%) | 0 (4%) | 0 | 0 |

**3/360 without the control, 32/40 on the control.** Rows in `docs/validation/bench_v1/scores.csv`.

Causes seen in the logs, by owner:

- Perception: things that touch become one cluster (bin, unpack); a cable and small clips are too low to be seen;
  low trays vanish in noise.
- Placement: `carry` aims at the middle of a container. A second thing never went into the small belt boxes (0 of 80
  boxes); the long boxes of the 20-step task took up to four.
- Insertion: no alignment by touch, and "on the socket" passes as "in". 20 of 40 plug runs claimed success wrongly,
  the only false claims in the benchmark.
- Missing abilities: no command turns a cap, folds cloth or uses the second arm.
- Messy control: `MotionStalled` dominates; not yet traced to a sensor, motor or friction error.

Limits: the request stands in for the VLM and points at the right thing in the first picture, so this measures the
hands and not the choice of what to do; no live VLM was used. The surprise did not happen in many runs that failed
early (0-2 of 10 in the hand-over, screw, towel and unpacking), so those columns say little there. Noise levels are typical values, not
measured on a camera. Light changes pictures only; the system uses depth. Weight and balance errors do not
apply to the plug, cable, bottle and towel. The cap starts on its thread. Hand-over, screw and towel cannot be
solved with today's commands; the judge tests show that each goal is accepted when the end state is reached.

A review before the freeze found errors that would have falsified scores (work undone after the solver stopped,
cable pointed at by its end, late wrist pictures treated as new); each was fixed.

Regressions: control, memory, simulator and safety suites pass. `mcp_flip_180_and_blocker_refusal_auto_clear` fails with the same numbers
on the parent commit. The 600 us tick check fails when suites run in parallel and passes alone.

Next: use the measured surface instead of a box: separate touching things, choose finger contacts on the surface,
aim at free space in a container, and confirm an insertion by depth. Develop on other seeds; do not tune on 201-210.

## LIBERO: confirm a placement and carry on · f816979

Failure: an object inside a container, or touching its support, is one cluster with it, so the robot could
not confirm any of 13 container placements in the 30-task run and dropped the rest of the plan. Owner: the
placement check in the skill layer. Measured on new tasks, old and new code on the same saved decisions.

| 24 new tasks, one attempt each | 279ddf6 | f816979 |
|---|---:|---:|
| Several steps (15) | 1 | **7** |
| One step (9) | 7 | 7 |
| All | 8/24 | **14/24** |
| Unintended contacts | 35 | 57 |

Seed 20261225, unused layouts, but some task types were seen before. Decisions were written from the first
image and hashed before any run. Saved decisions replayed, not a live closed loop. The draw rule counted
three "yellow and white mug" tasks as multi-step; the table has them under one step. Contacts rise because
the arm now performs the later steps; most are in stacking and drawer tasks. In `docs/validation/libero_carry_on/`.

- `scene_change.py`, `arrival`: compares depth before the pick and after the release. The object must have
  left its place and appeared on the target, nowhere else. If it appeared nowhere, it counts only when it was
  held until released between the target's walls, and the target (not the arm) hides that spot. Two looks agree.
- `Unmoved`: an object whose own pixels persist, or slid up to 2 cm, keeps a known pose when a neighbour
  merges with it. It can be a target or be pushed; it cannot be grasped.
- No placement reported as confirmed was wrong in these runs. A mug left in front of the microwave (14), and
  a bowl and a milk carton that missed in the 30-task set (13, 20), stayed unconfirmed.
- A review found false confirmations in the first version (object behind a tall bin, view blocked by the arm,
  target knocked away, item too thin to notice). Each is now a test.
- The video encoder could deadlock the process (fork from a thread while BLAS was running). Fixed.

Misses left: pan, moka pot and milk grasps (1, 13, 20, 22), handle label lost after opening a drawer
(9, 15), drawer pushing (17), bowl path refused (12), microwave (14), and butter in a closed drawer whose
goal held but not at the end (6).

Limits: one fixed camera that does not move; an object dropped where the camera cannot see and released
between the walls is inferred, not seen; an item under about 7 mm thick cannot be judged.

Regressions: 30-task debug set 14 to 17, no task lost; six saved plans 6/6; control, memory, types and simd
tests pass. Five Python tests and one setup error fail as before on 279ddf6, and so do the shared-memory
daemon tests. Panda workcell, zoo and push benchmarks were not rerun; their executor was not changed.

Next: grasp selection for pans, pots and tall cartons, then keep a handle's label while pulling it.

## LIBERO: 30 random fresh tasks · 580770b

Wide check after the two-arm work, one arm. Tasks and layouts drawn at random (seed 20261224) from all five
suites. One decision per task, written from the first camera image before any run; one attempt; saved
decisions replayed, so not a live closed loop. Decisions and scores in `docs/validation/libero_wide30/`.

**14/30.** Earlier one-decision panel: 57/100; the difference is within chance for 30 tasks. By eye:

| Cause of the 16 misses | Tasks |
|---|---|
| First step done, result not confirmed, rest of the plan dropped | 0, 12, 15 |
| Mug on the plate but off centre, because the image edge cuts the plate | 7, 26 |
| Pushing a door, drawer or plate refused or short | 14, 22, 23 |
| Release or stacking refused near a wall, shelf or bowl | 10, 28, 29 |
| Poor grasp or bad landing | 13, 18, 20 |
| Book in the back slot (known) / needs a second look (closed drawer) | 25 / 3 |

Next: confirm a placement inside a container or on a plate by what changed in the image, and carry on when
the next step does not depend on it. Then estimate a cut-off plate's true centre from its rim. Score both
on new tasks.

## Two arms: the second arm holds a camera · branch physics/two-arms

Failure: with one fixed camera the working arm loses objects behind itself and may not enter space it
cannot see. A second Panda now stands across the table with its wrist camera. The working arm gets its
depth view and its body only through the shared world memory. Simulation only; the helper does not
handle objects.

Ten-step task with a person moving things, layouts 421-440, run once on a frozen build of 58ddbb9.
Data in `docs/validation/two_arms/scores.json`.

| Cameras of the working arm | All 10 steps | Mean steps |
|---|---:|---:|
| Front camera only | 8/20 | 5.7 |
| Front + helper, holding still | **18/20** | 9.4 |
| Front + helper, choosing its view | 16/20 | 8.8 |
| Same, camera believed 6 mm and 0.6 degrees off | 17/20 | 9.2 |
| Front + fixed side camera, no second arm | 18/20 | 9.4 |

The second view is what helps. Moving the helper did not beat holding it still, and a fixed side camera
does as well as either on this open table. The differences among the last four rows are within chance.
Holding still is the setting to use here.

- `2b6f6e6`: a map cell just above the table could never be proven empty, since no reading can be a full
  pad deeper than the table. A reading on the table now counts. On debug layouts 1-24 this took
  front + side camera from 19 to 24 and the still helper from 20 to 23.
- `helper_view.rs`: looks at objects, at space the fixed cameras leave hidden and most at the hand's next
  goal. When something stays missing it tries its other views in turn.
- Right of way: the working arm never waits. Attacked on purpose 12 times, the helper kept at least 150 mm
  true mesh distance; without giving way the arms touched in 11 of 12. In the 60 scored helper runs the
  smallest distance was 212 mm and it never had to give way.

Method: layouts 1-24 were used for debugging. A first scoring on 401-420 was stopped and left unread when
a code review found faults in the giving-way logic (the helper fled from its own motion and did not check
its path to the table and workspace after an escape). Those were fixed before 421-440 were run.

Regressions: two fixed cameras 40/40 on 361-400, zoo 14/18, disturbance 24/32, push 18/20 and heading
11/20, all as before. `mcp_flip_180...` still fails, as on 5b7d5c5. Two wall-clock tests fail when the
machine is overloaded and pass when it is not.

Risks: the table rule can miss a thing under about 12 mm tall if a camera is believed several mm too low.
The planner sees the helper's body only within 45 cm of the hand. Giving way has met no real arm.
Remaining misses: an object lost behind another (436, 438) and no free way into a tight gap (425, 431,
435). Next: a task where a fixed camera cannot work, such as looking into a bag or a shelf, which is where
a moving camera should pay; then the helper holding things.

## LIBERO: books into narrow slots · branch physics/libero

Merge d70b0fa had deleted the LIBERO runner, so no episode could start. 3f634c5 restores it, and the
six saved plans pass 6/6. Books into the caddy were the largest failure group in both older 100-layout
panels. The skill never turned the book to fit: it was pushed down across the slot and released on the rim.

Both versions got the same decision on each of 22 fresh layouts (11 tasks, seed 20261223). Each decision
was written from the first camera image before any run. One attempt, no replanning. These are paired
replays of visual decisions, not a live closed-loop score. Data in `docs/validation/libero_books/`.

| 22 fresh layouts | Before (3f634c5) | Now (4471e96) |
|---|---:|---:|
| Goal holds at the end | 5 | **16** |
| Book really in the asked slot, by eye | 5 | 18 |
| LIBERO's rule: goal held at any step | 9 | 20 |

No layout got worse. By slot, goal at the end: right 0 to 6 of 6, left 4 to 6 of 6, front 1 to 4 of 6,
back 0 to 0 of 4. LIBERO's rule is too generous here: it also counts books that only passed over the
slot and then fell. In the back slot a correctly standing book rests 4 mm below LIBERO's limit.

- `opening.py` measures the free rectangle between the walls from depth. A wall is anything above the
  slot's floor, so stepped rims work. Mostly within a few mm of the true walls.
- `place_program/fit.rs`: with room to spare nothing changes. Otherwise the payload turns the short
  way to line up and is centered.
- `place_program.rs` settles above the slot, lowers the payload 20 mm past the rim and feels. A wall
  pushes the hand away from itself, so the hand backs up, steps 6 mm that way and retries. After three
  tries it reports `InsertionBlocked` with the payload still held.

Six old layouts were used for debugging: 0/6 before, 5/6 at the end.

Open: in 0 and 1 the entry move keeps pushing after first touch and twists the book in the fingers. In
7 and 21 the book also missed the back slot. Recorded contacts rose from 45 to 63, four of them the
book brushing the rim during the carry. The controller reports `PlacementUnverified` even when the book
is in, because book and caddy merge into one cluster. Eight old shared-memory and daemon tests in
`agent/tests` fail, before and after. Next: stop at first touch, then books onto and under the shelf
(needs laying the book flat). Score on new layouts.

## Ten-step task: the last four failures · branch physics/long-task

Layouts 338, 340, 344 and 345 still failed at 5480996. The code was frozen before scoring, and both
versions ran the same unseen layouts once (simulated Panda, fixed plan, no VLM):

| Unseen seeds 361-400, check and repair | Finished correctly | Said done, but wrong |
|---|---:|---:|
| 5480996 | 37/40 | 2 |
| Now | **40/40** | 0 |

Now better on 379, 385 and 387, worse on none. 40/40 still allows a true failure rate of up to about
7% (95% bound). The four debugged layouts and 201-400 are now all seen.

- 338, wrong "done": when a covering view needs a jump of half the object or more and a camera sees
  its old place empty, the object is searched for again instead of being stretched to fit
  (`tracker.rs`). Elimination no longer grows a height.
- 344, 345: joint 7 ended at its stop. `pick.rs` takes the half turn with more joint room.
- 340: beside a neighbour the hand also tries grips up to 20 mm higher.
- Speed, an older bug: points seen as a thin line made the neighbour search in `segment.rs` scan
  without limit and stalled perception for minutes. The ring search now stops after 6 rings and
  scans the points once. Slow runs went from up to 484 s to about 80 s of computer time.

Regressions are unchanged: zoo 14/18, disturbance 24/32, push 18/20 and heading 11/20, held-out pushes
29/32 and heading 22/32, safety certification passes, MCP 5/6 (the same test fails).

Open: one fixed plan, one arm, rigid objects, simulation only. The 4 s blocked-view assumption below
must be solved before real hardware. Next: LIBERO on branch physics/libero. Use seeds 401+ here.

## Ten-step task: getting unstuck · branch physics/long-task

Same task as below. The 8 of 20 layouts that still failed were traced to these causes and fixed:

| Unseen seeds, check and repair | fa57c65 | Now | Now: said done, but wrong |
|---|---:|---:|---:|
| 321-360, final version | 27/40 | **36/40** | 1 |
| 301-320, version before review fixes | 16/20 | 19/20 | 0 |

Run once without checks, the 301-320 version finishes 8/20 and wrongly claims success 11 times.
Layouts 201-220 and 1-10 were used for debugging, 316 after its score. All of these are now seen.

- Memory: an object has left only if a camera sees through its place. While something blocks the
  view it stays `Occluded` for up to 4 s. Free space behind the robot is remembered as long.
- Belief: a cluster shared with a neighbour does not move an object whose old place may be hidden.
  A missing object can be recognised by elimination, which also corrects a size first seen half hidden.
- `rearrange.rs`: `carry` and every `push` round check the way and move a blocker aside first. After a
  refusal the payload is set down, so the next attempt starts with an empty hand.
- `pick.rs`: beside a neighbour the hand turns a quarter or grips up to 11 mm off-center.
- `task.rs`: the final state must be seen, not just "not seen to be wrong".

**Safety assumption changed:** before, unseen objects and free space were distrusted after 0.4 s with
up to 54 mm extra clearance. Now a blocked view keeps them for 4 s with one extra voxel (8 mm). A person
reaching in behind the arm during that time is caught only by the force reflex. The safety
certification tests pass, but they do not cover this case.

Regressions: zoo 14/18, disturbance 24/32, push 18/20 and heading 11/20, MCP 5/6 (the same test fails),
all unchanged. Held-out pushes (202 + 303) are 29/32 at goal and 22/32 with heading. The push branch had
30/32 and 23/32; fa57c65 had already lowered this to 28/32 and 22/32, which was not reported then.

Open: 344 and 345 stop on `MotionStalled` with a joint error just above the 4 mrad limit. In 340 the
hand does not fit between cube and base. In 338 a can moved 5 cm was believed closer to its old place, so
the task wrongly claimed success: a partial view moves the box only as far as needed. One fixed plan,
one arm, rigid objects, simulation only. Next: the stall limit and the 338 belief error, scored on 361+.

## Ten-step task with a person interfering · branch physics/long-task

Ten steps on six objects (stack, carry, push, unstack) while a simulated person moves one object
5-9 cm at up to two random moments. Simulated Panda, depth perception, ground truth used only for scoring.
The plan is fixed and no VLM is involved. Run `TASK_SEEDS=201-220 cargo test --release
-p fulcrum-mujoco --test long_task -- --ignored --nocapture`.

| Unseen seeds 201-220 | Finished correctly | Mean steps | Said done, but wrong |
|---|---:|---:|---:|
| Before, run once | 0/20 | 1.0 | 0 |
| Before, check and repair | 0/20 | 0.0 | 0 |
| Now, run once | 7/20 | 8.6 | 6 |
| Now, check and repair | 12/20 | 7.8 | 0 |

"Before" is 6a6c8ec plus only the task runner and this test. Seeds 1-10 were used for debugging
(9/10 at the end). Mean steps falls with repair because it can stop on an undone early step.

Observed failure: every run died by step 2. Mostly this was belief, not grasping. When the arm hid
part of an object, its estimated center slid 1-5 cm and the hand followed. Changes:

- `tracker/partial.rs`: an incomplete view moves the known box only as far as its points require.
  Only a complete view sets a new pose.
- `known_bodies.rs`: a depth blob is split into known objects stacked or pushed together.
- `place.rs` lifts the payload over known objects on the way. `pick.rs` allows contact with the
  object underneath during the first lift only.
- Safety margins changed: drift of a hidden object is capped by friction, and the shadow layer
  touching the table (one voxel) is no longer an obstacle. Safety certification tests still pass.
- `task.rs`: the camera must confirm each step, and undone results are restored.

Regressions: zoo 14/18 and disturbance 24/32 unchanged, push 18/20 at goal and heading 11/20 as on
the parent branch. `mcp_flip_180_and_blocker_refusal_auto_clear` still fails, as before.

Open: 8/20 still fail. Two patterns repeat. Holding an object, a rejected placement is retried
unchanged (202, 204, 214), and the last placement is refused as blocked (212, 217). Object sizes
come from the first view, so an object tagged half hidden stays too small. One plan, one arm and
rigid objects only. Next: when a placement is refused, back off or choose another approach instead
of repeating it, then score on new seeds (301+), since 201-220 have now been seen.

## Pushing with a hidden load · branch physics/push-dynamics

Observed failure: `push` drove a straight line through the geometric center, so a bar with its
weight off-center spun by up to 83 degrees. Owner: predictive motion engine. Three changes in Rust:

- `push_dynamics.rs` infers the center of friction `c` and friction length `l` from the observed
  turn, using `w = (r x v) / (l^2 + |r|^2)` with `r = p - c`. No mass, friction coefficient or force
  reading is needed. Contacts minimise expected error over the posterior. The law follows from the
  known ellipsoidal limit surface with a sticking contact. No novelty search has been completed.
- The hand backs off with closed jaws before lifting. Opening them in contact threw the object.
- While the hand hides the object, its predicted volume keeps its depth points from being treated
  as a foreign obstacle. A real neighbour within about 12 mm of that volume could be claimed too.

Simulated Panda, depth perception, ground-truth scoring. Run `cargo test --release -p fulcrum-mujoco
--test push_dynamics -- --nocapture`, with `PUSH_SEED=202` or `303` for the 32 held-out boxes.

| Held-out seeds 202 + 303 | Before | Back-off only | Full |
|---|---:|---:|---:|
| Center within 30 mm | 23/32 | 23/32 | 30/32 |
| And heading within 15 degrees | 15/32 | 17/32 | 23/32 |

The fixed 20-case table went from 14 to 18 at the goal, but heading fell from 12 to 11. Pushes take
longer, on average 31 s against 17 s of simulated time. Seed 101 was used for debugging. Object zoo stays 14/18
and the disturbance matrix 24/32. `open_world_native_capture_view...` now passes (0/6 before).
`mcp_flip_180_and_blocker_refusal_auto_clear` still fails, as it does at 11bbfb3.
Only rigid boxes on a flat table were scored. Next: correct heading after the position is reached,
then rolling objects (orange and banana pushes still fault).
## Fulcrum engine upgrades (Engine 1–4) · f57fe58

The numbers in this section were measured at `f57fe58`, before the merge. The merge left out some of point 3; see the top.

Unified `main` and `restore-f6bf845` at `d70b0fa`, then shipped all four
core Fulcrum Rust engine upgrades cleanly on `main` without VLM/VLA training or
scene-specific shortcuts:

1. **Engine 1 — Robust `10 mm` noisy, nested & transparent RGB-D perception (`fb07b9c`):**
   Added adaptive bilateral depth denoising, MAD sensor noise estimation, sparse
   3D speckle voxel pruning (`crates/fulcrum-memory/src/denoise.rs`), and
   missing-depth specular/transparent surface recovery
   (`crates/fulcrum-memory/src/transparent.rs`), wired end-to-end into
   `perceive_from_depth_frames` and MuJoCo depth simulation.
2. **Engine 2 — Held payload geometry, active wrist fallback & push/contact upgrades (`11bbfb3`):**
   Added shape-aware `HeldVolume` collision capsules (flat disks, elongated axes,
   compact blocks), held self-shadow attribution in `ObstacleSet::rebuild`,
   upper-crown centering for tall/curved objects, partial palm-occlusion
   stationary guards in `ObjectTracker`, and active on-demand `wrist_cam`
   fallback when fixed cameras lose tracked slots.
3. **Engine 3 & 4 — Active `wrist_cam` inspection + persistent `<plan>` & relation ledger (`f57fe58`):**
   Added `CommandOp::InspectView` (`execute_inspect_view`, `inspect_wrist` MCP
   tool, `inspect_anchor` persistence, `VisibilityGrid` table-floor exclusion and
   traversed-free retention, plus post-grasp `WorldMemory`/`ObstacleSet` resync
   before `pick_lift`) alongside `WorldLedger` (`crates/fulcrum-mcp/src/ledger.rs`)
   for `set_plan`, `update_plan_step`, `CLEAR`/`BLOCKED` predicates, and
   `STORED_INSIDE` containment permanence across occlusion.

Tested at `f57fe58` (`cargo build --release --workspace` 0 warnings;
`cargo test --release --workspace -- --test-threads=1` and
`PYTHONPATH=. .venv/bin/pytest agent/tests/test_cap_sensing.py real2sim/tests -q`):

- `fulcrum-control`: `79/79` unit (`src/lib.rs`) + `4/4` (`panda_motion`) passed
- `fulcrum-memory`: `35/35` passed
- `fulcrum-mujoco`: `16/16` unit (including `active_wrist_inspection_reveals_occluded_object_inside_cluttered_pocket`
  and `noisy_10mm_depth_raycast_pick_and_carry_succeeds_in_mujoco`), `disturbance_matrix`
  `1/1` (`adapted=24/32`), `object_zoo` `1/1` (`succeeded=12/18`), and
  `safety_certification` `2/2` passed (`ompl_fallback` `0` without `--features ompl`)
- `fulcrum-mcp`: `4/4` unit + `7/7` `e2e_daemon_mcp` (including `e2e_wrist_inspection_and_long_horizon_plan_ledger`) passed
- `fulcrum-real2sim` `3/3`, `fulcrum-shm` `3/3`, `fulcrum-simd` `2/2`, `fulcrum-types` `4/4` passed
- Python (`agent/tests/test_cap_sensing.py`, `real2sim/tests`): `18 passed`

Unresolved risks & next step:
- In `object_zoo` (`12/18`), `orange/Push` (`SweptCollision`), `banana/Push`
  (`TrackingLost`), `can/{Pick,Carry}` (`ForceLimitExceeded(35.03N)` near jaw
  capacity with full pad insert), and ungraspable `plate/{Pick,StackOnTwin}`
  (`UnreachablePose`) still fail cleanly via `SafeFault`.
- Next: wire the `object_zoo` `plate` edge-scoop / rim-grasp fallback and tune
  `can` jaw-Rim approach force margin without regressing `tall_blocker` (`e2e_daemon_mcp`),
  or run the live VLM trial via `fulcrum-mcp` + `fulcrum_daemon` on a multi-step
  occluded container task (`inspect_wrist` -> `set_plan` -> `carry`).

## Oak two-arm bottle bracing · 9601236

[Seed 72819](../validation/oak-caps-72819.json) · [Seed 91403](../validation/oak-caps-91403.json)
· [Seed 50317](../validation/oak-caps-50317.json) · Tested at `9601236`:
`27/27` (`9/9` per seed) first-attempt openings with `0` retries and `0/27`
false releases (`held clear` always matched `opened=true`), keeping bottle tilt
within `0.13–0.37°` even on high-torque caps (`0.274–0.292 Nm`). Ten unit tests
in `agent/tests/test_cap_sensing.py` and six `panda_pair` unit tests in
`fulcrum-control` (`cargo test --release -p fulcrum-control --lib panda_pair`)
pass after `caa6ab2` / `9601236`.

`panda_reach` accepts optional 6-DOF tool quaternions (`quats`), allowing
`scripts/panda/oak_open.py` to pinch the cap vertically with the left arm while
the right arm approaches horizontally from `+X` (`+1.5°` yaw, `80 mm` open
jaws, `+15 mm` East standoff derived from depth via `detect_brace_target`) and
clamps the bottle body below the shoulder before axial preload and unscrewing.
Unbracing releases cleanly after cap lift and before retry rescans. Next, move
to the core Fulcrum Rust engine bottlenecks in `docs/validation/control.md`
(closing the dead-code warning in `unscrew.rs`, RGB-D clustering/depth noise on
YCB-V, and contact/release handling).


**Updated 20 December 2026 · Open · Real-time manipulation and world model**

[Accepted architecture](fulcrum.md) · [Validation record](../validation/control.md)
· [Regression commands](../../scripts/libero/regression/README.md)

## Resume here

### Oak opening · 9961baf

Original oak XML has a rigid cap. The optional variant reuses the YCB tendon
model (4 mm pitch, 12 mm travel, 0.2 Nm resistance) with slide armature,
explicit cap-to-bottle collisions, elliptic contacts and impratio 100.
The cap follows the bottle tilt even after thread release. No tamper seal.
Use the paired binaries below and a graphics context. For a fresh run use
`.venv/bin/python -m scripts.panda.oak_open benchmarks/oak/open10 --cap 281 86`,
then `.venv/bin/python -m scripts.panda.oak_open_audit benchmarks/oak/open10`
and `.venv/bin/python -m scripts.panda.oak_video --threaded open10`.

Development on one layout with manual pixel selection. Early trials slipped,
tipped or spun the bottle. Discard open5 as a physics error (missing parent
collision). Open6 pulled the bottle, open7 stopped at 2.804 turns. Open8
with prior depth and open9 with fresh depth cleared the neck and held the cap
aside. Open9 peaked at 3.246 turns, ending 76.1 mm up and 121.6 mm lateral
with maximum bottle tilt 1.32 degrees. Local videos in benchmarks/oak/wide.
22 targeted tests passed. No hardware, OMPL, training or live VLM involved.
Rust provides paired IK. Python sequences five wrist strokes with axial
feedback. The preview omits the live correction and scene objects.
Next vary resistance and pose, detect release from sensors instead of
assuming a fixed stroke count, and test failure recovery.


### Oak cup placement · 231ee6d

Right arm, original oak simulation, hand-selected camera pixels. With the paired
binaries built as below, run `.venv/bin/python -m scripts.panda.oak_cup benchmarks/oak/cup3 --cup 330 253 --handle 329 290 --box 258 279`.
Use `scripts.panda.oak_cup_audit benchmarks/oak/cup3` and
`scripts.panda.oak_video cup3` as Python modules for scoring and HD replay.

The first attempt cup1 placed the cup but brushed the basket. Checking measured
table space for the opening fingers shifted the release 50 mm farther right
on cup2. The same saved depth frame was used for both. Cup2 lifted 45.6 mm,
settled 230.2 mm camera-right of the box with 2.1 mm offset on the other axis,
and recorded only finger-to-mug robot contacts. 20 targeted tests passed.
Local videos in benchmarks/oak/wide. These are two trials of one layout.
Grasp offsets and clearance sizes are heuristic. Next vary handle direction
and clutter, measuring unintended contact and release drift separately.


### Oak bottle insertion · 3fd635f

Run `.venv/bin/python -m scripts.panda.oak_insert benchmarks/oak/new --cap 281 86 --rim 246 179`
after building the paired binaries below. Add `--brace` in a separate folder.
Use `.venv/bin/python -m scripts.panda.oak_review benchmarks/oak/new` for offline video and scoring.
Tests used the same saved depth frame, manually chosen pixels and original rigid
models. The pixel arguments were extracted after testing and reproduce the same
3D measurements. Rust paired IK with Python sequencing, no OMPL or live VLM.

Local trials in benchmarks/oak. First lift1 slipped during transfer. A deeper
pinch and faster motion in lift2 lifted 184.7 mm but seated only about 23 mm
into the 155.4 mm jar, supported by walls. The bottle body spans 80.8 mm,
wider than the modeled neck. Paired1 gripped the rim but the arms collided and
the bottle fell. Restoring inter-arm preview blocked the conflicting approach
in paired2 and paired3. Lift3 incorrectly rejected closing on empty pad geometry.
Using the wider measured or commanded aperture for preview reproduced lift2
exactly in lift4. No full insertion. The empty workcell preview omits carried
geometry. Next check size compatibility before grasp and include payload in
paired clearance. This is a fixed-layout simulation diagnostic only.

### Oak tabletop · paired reach check at 0bd1c86

Build with `cargo build --release -p fulcrum-control --bin panda_reach -p fulcrum-mujoco --bin panda_model`.
Run `.venv/bin/python -m scripts.panda.oak_reach benchmarks/oak/repeat1` with a new output directory.
The original oak XML has six free objects and no arms. The wrapper adds two
fixed-base Panda models with finger grippers. In the first run (local
`benchmarks/oak/first/reach.mp4` and `results.json`), the Rust paired IK path
and camera-based preview took 407 ms and 205 ms including process startup for
jar/mug and box/can respectively. Both hover reaches and both returns settled
within 0.05 mm of commanded tool targets with no recorded robot contacts.
The coincident-goal test rejected both arcs at wrist link 6. 19 focused Python
tests passed. This did not exercise OMPL or object pickup.

Pixel selections were made manually from a fixed overhead view. The single
depth snapshot has a renderer precision warning and a cropped field of view.
The preview samples observed surfaces and an empty calibrated workcell. It
does not certify unseen obstacles. Contact pairs and tool errors are evaluation
only. Next test a measured grasp and lift, updating depth after interactions.


### Optional native OMPL fallback · 137ff70

The native GlobalPlanner can exhaust its search on a blocked direct segment.
Build with feature `ompl` and explicitly call `GlobalPlanner::set_ompl_budget`
with a nonzero Duration to add a single-threaded OMPL RRTConnect search
after native exhaustion. Default is off. The budget covers additional search,
not a hard end-to-end deadline. No ROS, MoveIt or VAMP. Tested on Apple Silicon
with Homebrew OMPL 2.0.3 (`brew install ompl`, or set OMPL_PREFIX to a compatible
installation). The Rust scene, held volume and verifier are reused for candidate
checks and returned edges. This does not change the LIBERO waypoint adapter.

`cargo test -p fulcrum-mujoco --features ompl --test ompl_fallback --test safety_certification`
passed three checks. A simulated palm obstruction forced a detour with native
search iterations set to zero. A point at the tool reference alone did not block
the goal, so the fixture now verifies the obstacle actually intersects the palm.
No physical execution. `cargo test -p fulcrum-control --lib` passed 77 checks.

Next compare native-only and OMPL-only detours on matched blocked reaches,
with equal time budgets and repeated seeds. Measure verified paths, planning
time and contact-free execution before enabling any fallback by default.

### Transfer review · selected known layouts

[Results by revision](../validation/libero100/transfer-review.csv). Local gallery
benchmarks/held955/index.html has 19 duration-checked videos. Preserve the
original 69/100. Interactive MCP at 955b353 reached 2/3 vs 1/3 on 53d15c4,
6 vs 10 requests. Scheduling and different agent decisions confound timing.
Usage unmetered. Earlier interrupted 075 remains in transfer955 outside scores.
083 needed the agent to correct the plate ID. Optional image bounds reject
inconsistent IDs. 091 retained both mugs with 4.472 s overlap. 075 stalled
again after one held transfer recovery. SweptCollision can denote a stall
even with clear preflight and zero audited contacts.

38d1956 sequential single-worker saved first decisions, 040/043/059/060/075/083,
passed 4/6 with reset and 4/6 with shared experience. Five changed sectors.
Both missed 075 and 083, including the archived wrong plate. Zero live requests.

30b8863 preserves projected coordinates on unchanged text retries. 77 Rust and
53 focused Python checks passed. Separate 075 reset with agent-selected inward
rim grip reached the goal, but PlacementUnverified and two bowl-to-bowl flags
during retract and idle remain. No autonomous grip change demonstrated.
Next compare pre-pick Rust candidate ranking by clearance through the entire
transfer against current ranking on these layouts. Inspect release verification
and retain raw contact flags. Validate on fresh layouts before generalizing.

### Adaptive D · live LIBERO panel at 53d15c4

[Manifest](../validation/libero100/adaptive/manifest.json) · [Scores](../validation/libero100/adaptive/scores.csv).
Cold shared SQLite database, seven workers, 596 recorded layouts excluded
before freezing seed 923718. All task IDs previously encountered. 100 new
task/layout pairs, 91 distinct instruction strings. Existing provider and backend
edits retained. Interactive MCP visual decisions were made by the agent, sometimes
batched. The call count measures planner requests, not API inference or billing.
The agent selected different strategies from the prior run. No model training.

69/100 goals, 37 successes free of contact flags, 147 flags across 53 episodes.
177 requests, 38 multi-request episodes, 8 with overlap (105.614 s total),
2 accepted continuations, 6 discarded. Wall median 52.76 s including interactive
scheduling, local median 17.684 s excluding unoverlapped planner wait. Cost and
tokens unmetered. All 100 videos probed and archive checked. Local gallery
benchmarks/adaptiveD/index.html and archive benchmarks/adaptiveD.zip.
The earlier four-worker one-request panel reached 54/100. On 76 shared task IDs
the scores were 41 then 55, with different layouts. No causal improvement claim.
76 controller tests and 50 targeted Python checks passed including report tests.

Review 091 for accepted lookahead, 068 for clearing a blocked drawer, 057
for stale stove identity and 083 for a planner binding the wrong destination.
The planning vocabulary cannot independently place after a blocked transfer.
Next test a bounded held-object recovery against the same saved failure frames
and compare identical layouts with matched worker counts and memory ablation.

### Six execution priorities · saved LIBERO programs

At d95a4fe a transient placement dropout triggers one observation cycle
and restarts the two-sample check. Persistent missing evidence remains a
fault. Rim carry retries advance the pinch rank. Only verified placement
earns positive grip and route credit. Existing scores were not migrated.
6e782da ranks continuous straight-segment axis-aligned payload clearance
ahead of prior route preferences. This assumes fixed orientation and static
boxes. The independent arm and payload sweep still decides feasibility.

6b65b8d checks shared destinations across steps, retains measured failures
after unrelated progress and starts eligible continuation requests earlier
while the approved prefix runs. A simulated planner reproduced execution
after a missing destination before the fix. Planner overlap is tested with
a stub. The one-request replay protocol does not exercise live lookahead.
f8776f6 requests fresh wrist evidence for eligible ambiguous placements.
Do not count an overhead merge or a release hint as a verified placement.

109 Rust control, Panda and memory tests passed. 136 Python tests passed
on the pre-wrist build with local graphics enabled. 56 focused Python tests
passed after the wrist change. Preserve existing local provider and backend
edits when reproducing this run.

[Matched replays](../validation/libero100/release-replays.csv) use the
hundred runner with --replay benchmarks/hundred1 --only 0 1 2 3 5 6 8 10 14 23.
Local gallery at benchmarks/reviewf8776f6/index.html. Both builds reached
5/10 goals, with 13 contact flags, seven unverified placements (three
scored successful) and one stale plan. No outcome changed with wrist
fallback. Median wall time 7.975 vs 6.525 s under variable concurrent load.
Zero live calls. The original three successes persisted. Cases 3 and 8
already recovered in earlier diagnostics, so no new gain established.
Next capture paired depth and failed fit reasons for cases 0, 1, 3, 5,
10, 14 and 23 before changing the geometric verifier. Test async overlap
and memory benefit separately with repeated live observations.

### Disturbance checks · 6b99e3d and 80b5848

The torque executor used to accept excessive upward force as touchdown
and ignore nonfinite feedback in the reflex check. Both failures reproduced
before the fix. Seed momentum before movement, check the latest jaw width,
and prioritize faults. Invalid state or a stalled/skipped synchronous step
returns EmergencyStop without computing a hold from corrupt samples.
Joint residuals above actuator ratings catch gross anomalies only.
A synthetic first-step impulse invisible to the wrist projection tripped
this check. No human contact threshold or hardware stop was validated.

The dual Panda moving lift now requires distinct depth peaks during
descent and before pinch. 100 seeded synthetic velocity traces covered
removal, reappearance, blank, delayed and expired frames. The assumed
5 mm horizontal gate can refuse occluded valid picks or confuse a substitute.
71 control, 4 Panda binary, 30 memory and 18 Python Panda tests passed.
No new LIBERO score or live VLM trial. Next run matched moving lift scenes
with camera dropouts and target substitutions in simulation. Measure false
stops, time from disturbance to interruption and residual travel. Check
the backend watchdog separately before any hardware use.

### LIBERO 100 · live MCP

[Manifest](../validation/libero100/manifest.json) · [First scores](../validation/libero100/scores.csv)
· [Separate diagnostics](../validation/libero100/diagnostics.csv) · [Runner](../../scripts/libero/hundred/README.md).
Local gallery at `benchmarks/hundred1/index.html`. Extract `benchmarks/libero100.zip`
and open hundred1/index.html for offline review.

The panel was frozen on 8eca28a with the e209ce0 runner in progress.
Existing local controller and provider edits were preserved. All 130 installed
suite/task IDs had local records. Sampling excluded 496 recorded layout tuples.
100 distinct task IDs, 86 distinct instruction texts, no claim of unseen goals.
The first 63 scores are in hundred1. Four observations interrupted before
any reply were reacquired at the same seeds. Cases 63–99 are in hundred2.
The first panel used the pre-fix binary. Each episode ran one agent-selected
visual program via the in-process MCP server with isolated route memory.
No training. Simulator goals were scored independently.

54/100, 100 visual calls, median local duration 7.40 s, mean 8.02 s,
mean wall duration 21.32 s including agent scheduling. Four parallel workers.
89 audit flags across 43 episodes. 32 successful episodes had no flags.
19 failures ended with unverified placement. That observation alone cannot
distinguish failed execution from an occluded release or wrong identification.

At 61c42bf the drawer backs out before lifting. Three single-drawer live
retries passed. On case 006 the drawer opened but the bowl track was lost.
At 62421f4 the retry logic changes rim sectors after a miss and permits
a handle-to-rim change on measured wide openings. Two of four selected
live retries passed. Both retained contact warnings and unverified placement.
The two pan-to-shelf retries failed. 14 separate saved-program replays
included four previously passing bowl controls, all four still passing.
The combined build has no fresh 100-case score. 66 Rust control tests and
48 targeted Python tests passed. Report tooling at d0c0b2c.

Next measure a second independent view for ambiguous releases before
continuing a queued action. Test false positives with empty and wrong-object
controls. Keep subsequent evaluations on new states, separate from retries.

### Two-finger cloth entry · 566f3b7 and f93b135

Use fresh seeds for evaluation. Reserve each new run with
`PYTHONPATH=. .venv/bin/python scripts/panda_panel.py --unseen JOB.json`
after a camera scan and visual assignment. The guard checks local Panda
requests and reservations only. A different layout in this workcell is
still the same family of simulated fabric. Separate historical regression
runs from unseen results and preserve failed first attempts.

[Six distinct trials](../validation/edge-trials.json) · local recordings in
`benchmarks/panda_lab/edge-trials.html`. All used two articulated Pandas and
standard box pads. No suction. The initial development slide hit a pad load
limit. At b626db7 short increments led to a shirt test lift and rejected fold
paths, and the towel missed one pinch. An intermediate shirt hit an approach
joint limit. The final two fresh shirts both passed the 24 mm proof lift and
executed the first transfer after candidate rejections. Neither completed a
fold. Both stopped on residual load. One also recorded finger-back contact.
The pad readings do not establish that a finger slid under a single layer.
The material is still a single triangulated sheet with varied pattern and
friction. Four motion tests and 24 targeted Python tests passed.

Next distinguish residual one-sided drape from bilateral pinching with
fresh views and pad loads before moving. Keep the loaded-retreat stop.
No inference about physical table contact safety follows from these runs.

### Feedback trials · fd1d8fd

Architecture unchanged. Rust rejects near-tied local matches, checks for jaw
opening before retracting and checks visible support placements twice across
three simulation steps. An exposed shallow support can supply local RGB-D
evidence when segmentation merges the load with its base. Wrist evidence is
single-use. The fit assumes one load and a roughly centered footprint. It
cannot establish unique identity in clutter. Geometry is a proxy for support,
not a direct contact measurement. Relative placements still lack this check.

[LIBERO pairs](../validation/feedback-libero.json) · [Panda requests and results](../validation/feedback-panda.json).
Use the regression README for commands. The local gallery is
`benchmarks/feedback_final/index.html`. First pass at b9cd180 is in
`benchmarks/feedback_new`. Baseline uses the preceding visual events panel
and two fresh pre-change trials at layout seed 841. The live planner used
the in-process MCP handler, matching motion intents on paired camera views.
Existing uncommitted controller edits remained present.

Both versions scored 6/6 on the frozen panel and 1/2 on added layouts.
LIBERO 10 task 6 layout 14 failed even though the overhead view appeared to
satisfy the request. No individual predicate failure was established.
The first pass still had seven verification faults. Final faults fell to five,
all can placements. Moka and both mug placements gained verification, while
the single-can trial lost it when a wrist frame could no longer count twice.
19 contact flags and 14 planner replies per version. Simulation steps rose
from 3508 to 3523. Local time fell from 151.86 to 112.72 s under different
machine loads. This is not evidence of a robot speed gain.

Separate articulated Panda MCP probes completed egg and delayed conveyor
lift sequences. Cap retention was unverified and the two-finger shirt test
lost contact on the corner lift. These exercise a separate controller.
64 control, 9 tracker and 71 targeted Python tests passed. Next collect
a second fresh wrist view before withdrawal, test hidden and wrong-object
negative controls, and isolate the failed relative placement on layout 14.
Keep simulation scoring outside the controller.

### LIBERO visual events · 5aaa58c

Keep the accepted architecture. Opt-in Rust tile updates use the previous
fixed-view depth as a static prediction. The full sensor grid is scanned at
observation boundaries. Only dirty tiles rebuild RGB-D means. Camera motion
invalidates the cache. Changed depth cannot distinguish occlusion from motion.
The planning bridge renders on demand. Same-observation text reuse requires a
stateful planner and was covered by tests only. Fresh observations still send
both views. Contact-dependent continuations wait for the outcome.

[Paired data](../validation/visual-events.json) · local gallery at
`benchmarks/visual_live/index.html`. Both live interactive MCP runs used the
same working tree including pre-existing controller edits, seed 0 and initial
state 3. The baseline disabled visual events. Both scored 6/6 with identical
video bytes and 2,461 simulation steps each. Calls fell from 11 to 9 by avoiding
two discarded replies. Both recorded four unverified placements and 12 contact
flags. Shared-machine runs took 198.07 versus 212.00 seconds including operator
handoffs, 114.16 versus 113.05 excluding non-overlapping planner wait. No
reliable speedup or token measurement. Two native tests and 46 targeted Python
tests passed. Next, investigate basket contact and placement verification on
fresh layouts before promoting the flag. Measure sequential runs in both orders.

### Prior cloth work

The cloth work stopped at two-finger cloth release on two simulated Franka
arms. Both garments remained loaded after the test lift failed. A previous
retreat dragged the cloth. The current controller stops before retreat. Neither
case completed a fold. The approved scope is simulation and recorded cameras.

### Wrist RGB comparison · 442aecf

The optional hand-mounted RGB cameras follow the moving wrists. The
[DROID Franka assembly](https://droid-dataset.github.io/droid/hardware-setup/assembly.html)
provides a hardware precedent. Our virtual camera poses are illustrative.
The simulation does not model bracket collisions, camera mass or wiring.
The overhead sensor still supplies the planning view.

    PYTHONPATH=. .venv/bin/python scripts/panda_panel.py --wrist-rgb scripts/panda/fixtures/shirt.json scripts/panda/fixtures/towel.json

Omit the flag for the original run. MCP panda_scan and panda_run take
`wrist_rgb: true` and return overhead, left and right images in that order.
The controller receives image motion alongside contact feedback, with no
authority for flow to change commands. The feature is off by default.

| Fixture | First weak grip tick / image tick | Median rendering and flow per pair | Wrist run directory | Baseline directory |
|---|---|---|---|---|
| Shirt | left 675 / 675 | 32.71 ms | 33155a824a484ed0a9edad4c66f737c5 | becfef95a32546899acfbf28220ce0c1 |
| Towel | right 684 / 680 | 31.16 ms | 20b2b631e1da4e9ea2da567c9ecfac42 | 232d1a3266bd4d7099783615fe4b48ad |

Both comparisons used saved MCP decisions. Under benchmarks/panda_lab each
run has a run.mp4 and trace.json. Wrist runs include wrist_contact_change
events in metrics.json. Both delivered 148 paired samples at 20 Hz simulation
time. Joint, aperture, contact and phase histories matched the baseline
exactly. Both stopped with fabric still on a finger. The shirt's weak hand
had only four tracked points and the other hand had larger image motion.
Flow includes viewpoint motion. It cannot independently establish slip.
The renderer warned about reduced depth accuracy on this graphics backend.

Start with [fabric control](../../crates/fulcrum-control/src/bin/panda_motion/fabric.rs)
and [feedback](../../crates/fulcrum-control/src/bin/panda_motion/main.rs)
at commit `1b0864c`. The MCP simulation bridge is in `700dc8a`.
The release check requires five consecutive samples with all four absolute
pad loads below 0.07 N within 20 samples. These are simulation settings.

| Case | First hand below contact threshold during proof lift | Final pad readings during release confirmation, left pair then right pair (N) | Local trace directory under benchmarks/panda_lab |
|---|---|---|---|
| Shirt, seed 913958 | Left | 0.423, 0.002 / 0.063, 0.413 | ded78dd4e31e4317b19e9f83aef2802c |
| Towel, seed 357001 | Right | 0.661, 0.462 / 0.000, 0.587 | 6b9964365c674a6a97d84dc4d97d8db7 |

Each directory contains trace.json, request.json, result.json and run.mp4.
The logs and videos are local. The saved camera decisions are tracked test fixtures.

```sh
cargo build --release --bin panda_model --bin panda_motion
PYTHONPATH=. .venv/bin/python scripts/panda_panel.py scripts/panda/fixtures/shirt.json scripts/panda/fixtures/towel.json
```

## Next experiment

1. Compare local motion against the expected optical motion of the support
   using camera calibration and measured joint displacement during the proof
   lift. Reject weak or ambiguous evidence. Evaluate on the saved traces
   before changing grip or release commands.
2. Test whether one hand loses its pinch while the other still carries tension.
   Check alternatives including table pressure and fabric wrapped around the
   outer pad. The traces alone do not identify the cause.
3. Test a bounded response in Rust for asymmetric loading. Use the same
   controller for both hands. Preserve overload and release checks. No adhesion,
   attachment, object IDs, seed branches or threshold relaxation to gain a pass.
4. Verify no loaded retreat, no garment drag and independent visual confirmation
   of the requested final geometry. A correct stop still counts as a failed fold.
   Keep failure videos. Repeat on unseen layouts before claiming generalization.

## Regression evidence to preserve

- Seeded LIBERO A scored 4/6. B, C and D each scored 6/6 on the same saved
  decisions. D still had 12 contact flags and four unverified placements.
  Use the [audit comparison](../../scripts/libero/regression/check.py) with
  `--audit`. The local reference is `benchmarks/seeded_panel_d`.
- The moving conveyor lift reached proof hold on seed 849899. A single replay
  does not establish moving-target reliability.
- Recorded YCB-V perception localized 47/84 visible objects within 4 cm.
  Keep nested plate verification covered by the Rust tracker and Python YCB
  tests. Full LIBERO-PRO, live-model timing and physical validation remain open.

When work resumes, update this file with the tested revision, result, failure
artifacts and next experiment. Keep the accepted architecture stable.
