//! Where in an open container a held thing still fits, and how the hand must be turned to let go there.

use crate::skills::SkillContext;
use crate::swept::HeldVolume;
use fulcrum_memory::rotate_vec_by_quat;
use fulcrum_types::{ObjectKey, ObjectSlot, VisibilityState};
use std::f32::consts::{FRAC_PI_2, PI};

const STEP_M: f32 = 0.008;
/// Thickness of a container's wall: its outline is measured from outside (m).
const WALL_M: f32 = 0.005;
/// Room wanted round the thing and the fingers (m).
const ROOM_M: f32 = 0.008;
/// Enough where a wider choice would leave no room for the next thing (m).
const TIGHT_M: f32 = 0.005;
/// Still enough if nothing else leaves room for the next thing: a camera error less than the distance to the wall (m).
const LEAST_ROOM_M: f32 = 0.002;
/// Other things may be touched less than a wall: the safety check wants this much more distance to them (m).
const BESIDE_M: f32 = 0.018;
/// Set down by feeling the way (`touching`), a thing may stand this near to another one (m). That takes longer, but it
/// is better than squeezing the first thing against a wall to keep the others at a distance.
const BRUSH_M: f32 = 0.004;
/// What is tried in turn: the distance to other things now and for the next thing, and the least room beyond that.
const WAYS: [(f32, f32, f32); 5] = [
    (BESIDE_M, BESIDE_M, TIGHT_M),
    (BESIDE_M, BRUSH_M, TIGHT_M),
    (BRUSH_M, BRUSH_M, TIGHT_M),
    (BESIDE_M, BESIDE_M, LEAST_ROOM_M),
    (BRUSH_M, BRUSH_M, LEAST_ROOM_M),
];
/// Places tried for whether another thing fits beside: every so many of the sorted ones.
const PLACES_SKIPPED: usize = 4;
/// The fingers open this much more than the thing is wide, over both sides (m): the usual amount, and the least
/// one for a narrow container.
pub const LET_GO_M: f64 = 0.024;
const LET_GO_LEAST_M: f64 = 0.012;
/// Turning the hand a quarter costs as much as going this far from the middle (m).
const TURN_COST_M: f32 = 0.01;
/// Container walls are seen as things now and then; what is lower than this over the floor is no obstacle (m).
const FLOOR_M: f32 = 0.012;

/// Horizontal box: middle, half sizes and angle.
#[derive(Clone, Copy, Debug)]
pub struct Footprint {
    pub at: [f32; 2],
    pub half: [f32; 2],
    pub yaw: f32,
}

impl Footprint {
    pub fn of(slot: &ObjectSlot) -> Self {
        let [w, x, y, z] = slot.quat_world;
        Self {
            at: [slot.pos_world[0], slot.pos_world[1]],
            half: [slot.half_extents[0], slot.half_extents[1]],
            yaw: (2.0 * (w * z + x * y)).atan2(1.0 - 2.0 * (y * y + z * z)),
        }
    }

    fn local(&self, p: [f32; 2]) -> [f32; 2] {
        let (s, c) = self.yaw.sin_cos();
        let d = [p[0] - self.at[0], p[1] - self.at[1]];
        [d[0] * c + d[1] * s, d[1] * c - d[0] * s]
    }

    fn world(&self, p: [f32; 2]) -> [f32; 2] {
        let (s, c) = self.yaw.sin_cos();
        [
            self.at[0] + p[0] * c - p[1] * s,
            self.at[1] + p[0] * s + p[1] * c,
        ]
    }

    /// Distance of a point outside the box (negative inside).
    fn gap(&self, p: [f32; 2]) -> f32 {
        let l = self.local(p);
        let [x, y] = [0, 1].map(|k| l[k].abs() - self.half[k]);
        if x > 0.0 && y > 0.0 {
            x.hypot(y)
        } else {
            x.max(y)
        }
    }

    fn corners(&self) -> [[f32; 2]; 4] {
        let [a, b] = self.half;
        [[a, b], [a, -b], [-a, b], [-a, -b]].map(|p| self.world(p))
    }

    pub fn contains(&self, p: [f32; 2]) -> bool {
        self.gap(p) < 0.0
    }
}

/// The thing as the hand holds it, in the frame of a hand pointing straight down at yaw 0.
#[derive(Clone, Copy, Debug)]
pub struct InHand {
    pub thing: Footprint,
    /// Half size of one finger along and across the closing direction.
    pub finger: [f32; 2],
    /// Distance of an open finger's middle from the hand's middle.
    pub finger_at: f32,
    /// Distance wanted to other things (m).
    pub beside: f32,
}

#[derive(Clone, Copy, Debug)]
pub struct Place {
    pub at: [f32; 2],
    /// Turn of the hand about the vertical (rad).
    pub yaw: f32,
    /// Smallest distance to anything (m); negative if it does not fit.
    pub room: f32,
}

/// The place for a thing among others in a container, and which of the `hands` (they open differently) lets go there. A
/// place that leaves room for another thing like this one comes before any that does not; then the one with enough room
/// that is nearest to the middle, or the roomiest one if none has enough. `things` are points of what already lies inside.
pub fn free_place(
    container: &Footprint,
    things: &[[f32; 2]],
    hands: &[InHand],
) -> Option<(Place, usize)> {
    let keeping = |h: &InHand, beside| InHand { beside, ..*h };
    let leaving_room = WAYS.into_iter().find_map(|(now, next, least)| {
        hands.iter().enumerate().find_map(|(i, h)| {
            let all = places(container, things, &keeping(h, now), STEP_M);
            with_room_beside(container, things, &keeping(h, next), &all, least).map(|p| (p, i))
        })
    });
    leaving_room.or_else(|| {
        let first = |beside| {
            let best = hands.iter().enumerate().filter_map(|(i, h)| {
                let all = places(container, things, &keeping(h, beside), STEP_M);
                all.first().map(|p| (*p, i))
            });
            let best: Vec<_> = best.collect();
            let enough = best.iter().find(|(p, _)| p.room >= TIGHT_M);
            enough.or(best.last()).copied()
        };
        first(BESIDE_M)
            .filter(|(p, _)| p.room >= 0.0)
            .or_else(|| first(BRUSH_M))
    })
}

/// The place out of `all` nearest to the middle that has, and leaves the next thing, at least this much room.
fn with_room_beside(
    container: &Footprint,
    things: &[[f32; 2]],
    held: &InHand,
    all: &[Place],
    least: f32,
) -> Option<Place> {
    let leaves_room = |p: &&Place| {
        let mut then = things.to_vec();
        then.extend(outline(&Footprint {
            at: p.at,
            half: held.thing.half,
            yaw: held.thing.yaw + p.yaw,
        }));
        let next = places(container, &then, held, 2.0 * STEP_M);
        next.first().is_some_and(|n| n.room >= least)
    };
    let mut enough: Vec<&Place> = all.iter().filter(|p| p.room >= least).collect();
    let middle = |p: &Place| (p.at[0] - container.at[0]).hypot(p.at[1] - container.at[1]);
    enough.sort_by(|a, b| middle(a).total_cmp(&middle(b)));
    enough
        .into_iter()
        .step_by(PLACES_SKIPPED)
        .find(leaves_room)
        .copied()
}

/// All places a step apart, the best one first.
fn places(container: &Footprint, things: &[[f32; 2]], held: &InHand, step_m: f32) -> Vec<Place> {
    let inner = Footprint {
        half: container.half.map(|h| h - WALL_M),
        ..*container
    };
    let fold = |a: f32| (a + FRAC_PI_2).rem_euclid(PI) - FRAC_PI_2;
    // The thing's sides, not the hand's, go parallel to the walls.
    let square = inner.yaw - held.thing.yaw;
    let yaws = [0.0, fold(square), fold(square + FRAC_PI_2)];
    let steps = inner.half.map(|h| (h.max(0.0) / step_m) as i32);
    let mut all: Vec<(bool, f32, Place)> = Vec::new();
    for yaw in yaws {
        for i in -steps[0]..=steps[0] {
            for j in -steps[1]..=steps[1] {
                let local = [i as f32 * step_m, j as f32 * step_m];
                let at = inner.world(local);
                let room = room_at(&inner, things, held, at, yaw);
                let fits = room >= ROOM_M;
                let score = if fits {
                    -local[0].hypot(local[1]) - TURN_COST_M * yaw.abs() / FRAC_PI_2
                } else {
                    room
                };
                all.push((fits, score, Place { at, yaw, room }));
            }
        }
    }
    all.sort_by(|a, b| b.0.cmp(&a.0).then(b.1.total_cmp(&a.1)));
    all.into_iter().map(|p| p.2).collect()
}

/// `at` is where the thing's middle goes.
fn room_at(inner: &Footprint, things: &[[f32; 2]], held: &InHand, at: [f32; 2], yaw: f32) -> f32 {
    let thing = Footprint {
        at,
        half: held.thing.half,
        yaw: held.thing.yaw + yaw,
    };
    let hand = Footprint {
        at: [0.0; 2],
        half: [0.0; 2],
        yaw,
    };
    let to_thing = hand.world(held.thing.at);
    let finger = |side: f32| {
        let f = hand.world([0.0, side * held.finger_at]);
        Footprint {
            at: [0, 1].map(|k| at[k] - to_thing[k] + f[k]),
            half: held.finger,
            yaw,
        }
    };
    [thing, finger(1.0), finger(-1.0)]
        .iter()
        .flat_map(|part| {
            let walls = part.corners().map(|c| -inner.gap(c));
            let others = things.iter().map(|p| part.gap(*p) - held.beside);
            walls.into_iter().chain(others)
        })
        .fold(f32::MAX, f32::min)
}

impl InHand {
    /// `opens_by` is how much wider than the thing the hand will open.
    pub fn new(ctx: &SkillContext<'_>, held: &HeldVolume, width: f64, opens_by: f64) -> Self {
        // A hand pointing down at yaw 0 has its y axis along -y and its z axis along -z.
        let down = |v: [f32; 3]| [v[0], -v[1]];
        let axis = |v| down(rotate_vec_by_quat(held.quat_ee_local, v));
        let (x, y) = (axis([1.0, 0.0, 0.0]), axis([0.0, 1.0, 0.0]));
        let h = held.half_extents_local;
        let along = if x[0].hypot(x[1]) > 0.5 { x } else { y };
        let yaw = along[1].atan2(along[0]) - if along == x { 0.0 } else { FRAC_PI_2 };
        let robot = &ctx.cfg.robot;
        let thick = robot.gripper_finger_half_thick_m as f32;
        Self {
            thing: Footprint {
                at: down(held.offset_ee_local),
                half: [h[0], h[1]],
                yaw,
            },
            finger: [0.010, thick],
            finger_at: 0.5 * (width + opens_by).min(robot.gripper_max_width_m) as f32 + thick,
            beside: BESIDE_M,
        }
    }
}

/// Points of everything that lies in the container, except the held thing.
pub fn things_inside(
    ctx: &SkillContext<'_>,
    container: &ObjectSlot,
    held: ObjectKey,
) -> Vec<[f32; 2]> {
    let area = Footprint::of(container);
    let floor = container.pos_world[2] - container.half_extents[2] + FLOOR_M;
    let in_hand = VisibilityState::HeldByGripper as u8;
    let known = ctx.mem.objects.active_slots().iter().filter(|s| {
        s.key != container.key && s.key != held && s.is_container == 0 && s.visibility != in_hand
    });
    let known = known
        .map(Footprint::of)
        .filter(|f| area.contains(f.at))
        .flat_map(|f| outline(&f));
    let own = ctx.mem.objects.get(held).map(Footprint::of);
    let seen = ctx.mem.seen.iter().filter(|s| {
        let at = [s.cluster.centroid[0], s.cluster.centroid[1]];
        !s.container && area.contains(at) && !own.is_some_and(|o| o.contains(at))
    });
    let seen = seen
        .flat_map(|s| s.points.iter().step_by(4))
        .filter(|p| p[2] > floor)
        .map(|p| [p[0], p[1]]);
    known.chain(seen).collect()
}

/// Points round the edge of a footprint, close enough that nothing slips between them.
fn outline(f: &Footprint) -> Vec<[f32; 2]> {
    const EDGE: i32 = 4;
    (-EDGE..=EDGE)
        .flat_map(|i| {
            let t = i as f32 / EDGE as f32;
            let [a, b] = f.half;
            [[a * t, b], [a * t, -b], [a, b * t], [-a, b * t]]
        })
        .map(|p| f.world(p))
        .collect()
}

/// Whether `slot` lies between the walls of `container` and not on them.
pub fn is_between_walls(slot: &ObjectSlot, container: &ObjectSlot) -> bool {
    let narrow = slot.half_extents[0].min(slot.half_extents[1]);
    let outer = Footprint::of(container);
    let inner = Footprint {
        half: outer.half.map(|h| h - WALL_M - 0.5 * narrow),
        ..outer
    };
    inner.contains([slot.pos_world[0], slot.pos_world[1]])
}

/// Whether the middle of `slot` lies within the outline of `container`.
pub fn is_over(slot: &ObjectSlot, container: &ObjectSlot) -> bool {
    Footprint::of(container).contains([slot.pos_world[0], slot.pos_world[1]])
}

/// The place for the held thing in the container and how far the hand opens there, or `None` if it does not fit even
/// with the cameras' error. The hand opens less where only that leaves room for one more thing.
pub fn place_in(
    ctx: &SkillContext<'_>,
    container: &ObjectSlot,
    held: &HeldVolume,
    width: f64,
) -> Option<(Place, f64)> {
    let area = Footprint::of(container);
    let things = things_inside(ctx, container, held.key);
    let opens = [LET_GO_M, LET_GO_LEAST_M];
    let hands = opens.map(|by| InHand::new(ctx, held, width, by));
    free_place(&area, &things, &hands)
        .filter(|(p, _)| p.room > -ROOM_M)
        .map(|(p, i)| (p, opens[i]))
}

#[cfg(test)]
mod tests {
    use super::*;

    const LONG_BOX: Footprint = Footprint {
        at: [0.32, -0.17],
        half: [0.050, 0.155],
        yaw: 0.0,
    };

    fn can() -> InHand {
        InHand {
            thing: Footprint {
                at: [0.0; 2],
                half: [0.016; 2],
                yaw: 0.0,
            },
            finger: [0.010, 0.008],
            finger_at: 0.036,
            beside: BESIDE_M,
        }
    }

    #[test]
    fn an_empty_box_is_filled_in_the_middle_without_turning() {
        let p = free_place(&LONG_BOX, &[], &[can()]).unwrap().0;
        assert_eq!((p.at, p.yaw), (LONG_BOX.at, 0.0));
        assert!(p.room >= ROOM_M);
    }

    /// The belt's sorting box takes two blocks only if the first one does not stand in the middle. Seen a little
    /// smaller, and the block held a little off the middle of the hand, that is still so.
    #[test]
    fn the_first_block_leaves_room_for_the_second() {
        for (half, off) in [([0.061, 0.081], 0.0), ([0.0585, 0.079], 0.002)] {
            let small = Footprint { half, ..LONG_BOX };
            let block = InHand {
                thing: Footprint {
                    at: [off, 0.0],
                    half: [0.021; 2],
                    ..can().thing
                },
                finger: [0.010, 0.011],
                finger_at: 0.038,
                beside: BESIDE_M,
            };
            let first = free_place(&small, &[], &[block]).unwrap().0;
            let inside = outline(&Footprint {
                at: first.at,
                yaw: first.yaw,
                ..block.thing
            });
            let second = free_place(&small, &inside, &[block]).unwrap().0;
            assert!(
                first.room >= LEAST_ROOM_M && second.room >= LEAST_ROOM_M,
                "{first:?} {second:?}"
            );
        }
    }

    /// A corner across counted as near as its nearer side, and places that were free seemed too tight.
    #[test]
    fn a_corner_is_as_far_as_it_is() {
        let square = Footprint {
            at: [0.0; 2],
            half: [0.02; 2],
            yaw: 0.0,
        };
        assert!((square.gap([0.05, 0.06]) - 0.05).abs() < 1e-6);
        assert!((square.gap([0.05, 0.01]) - 0.03).abs() < 1e-6);
        assert!((square.gap([0.01, 0.0]) + 0.01).abs() < 1e-6);
    }

    /// A can went down 2 mm from the wall, to stay 18 mm away from the next one, and landed on the wall. The next box
    /// got its can in the middle, and there was no room for the second.
    #[test]
    fn two_cans_go_into_the_small_box_with_room_to_the_walls() {
        let small = Footprint {
            half: [0.060, 0.080],
            ..LONG_BOX
        };
        let can = InHand {
            thing: Footprint {
                half: [0.021; 2],
                ..can().thing
            },
            finger: [0.010, 0.011],
            finger_at: 0.044,
            ..can()
        };
        let hands = [
            can,
            InHand {
                finger_at: 0.038,
                ..can
            },
        ];
        let first = free_place(&small, &[], &hands).unwrap().0;
        let inside = outline(&Footprint {
            at: first.at,
            ..can.thing
        });
        let second = free_place(&small, &inside, &hands).unwrap().0;
        assert!(first.room >= TIGHT_M, "{first:?}");
        assert!(second.room >= TIGHT_M, "{second:?}");
    }

    #[test]
    fn five_things_fit_beside_each_other() {
        let mut inside = Vec::new();
        for n in 0..5 {
            let p = free_place(&LONG_BOX, &inside, &[can()]).unwrap().0;
            assert!(p.room > -ROOM_M, "thing {n}: {p:?}");
            inside.extend(outline(&Footprint {
                at: p.at,
                ..can().thing
            }));
        }
    }

    #[test]
    fn a_turned_box_turns_the_place_with_it() {
        let turned = Footprint {
            yaw: 0.7,
            half: [0.03, 0.10],
            ..LONG_BOX
        };
        let block = InHand {
            thing: Footprint {
                half: [0.018, 0.015],
                ..can().thing
            },
            ..can()
        };
        let p = free_place(&turned, &[], &[block]).unwrap().0;
        assert!((p.yaw - 0.7).abs() < 1e-3, "{p:?}");
    }

    #[test]
    fn a_thing_held_off_its_middle_is_still_aimed_by_its_middle() {
        let mut held = can();
        held.thing.at = [0.03, 0.0];
        let p = free_place(&LONG_BOX, &[], &[held]).unwrap().0;
        assert!((p.at[0] - LONG_BOX.at[0]).abs() <= 2.0 * STEP_M, "{p:?}");
    }
}
