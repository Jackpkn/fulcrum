# Current experiment

**Updated 16 December 2026 · Open · Real-time manipulation and world model**

[Accepted architecture](fulcrum.md) · [Validation record](../validation/control.md)
· [Regression commands](../../scripts/libero/regression/README.md)

## Resume here

The latest work stopped at two-finger cloth release on two simulated Franka
arms. Both garments remained loaded after the test lift failed. A previous
retreat dragged the cloth. The current controller stops before retreat. Neither
case completed a fold. The approved scope is simulation and recorded cameras.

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

1. Replay both traces offline. Align pad loads, aperture, wrist displacement
   from joint measurements and visible cloth motion on the same timeline.
   Mark missing camera observations explicitly. Add sensing during the proof
   lift if the images are missing.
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
