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
/// The fingers open this much more than the thing is wide, over both sides (m).
pub const LET_GO_M: f64 = 0.024;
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
        (l[0].abs() - self.half[0]).max(l[1].abs() - self.half[1])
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
}

#[derive(Clone, Copy, Debug)]
pub struct Place {
    pub at: [f32; 2],
    /// Turn of the hand about the vertical (rad).
    pub yaw: f32,
    /// Smallest distance to anything (m); negative if it does not fit.
    pub room: f32,
}

/// The place with enough room that is nearest to the middle, or the roomiest one if none has enough.
/// `things` are points of what already lies inside.
pub fn free_place(container: &Footprint, things: &[[f32; 2]], held: &InHand) -> Option<Place> {
    let inner = Footprint {
        half: container.half.map(|h| h - WALL_M),
        ..*container
    };
    let fold = |a: f32| (a + FRAC_PI_2).rem_euclid(PI) - FRAC_PI_2;
    // The thing's sides, not the hand's, go parallel to the walls.
    let square = inner.yaw - held.thing.yaw;
    let yaws = [0.0, fold(square), fold(square + FRAC_PI_2)];
    let steps = inner.half.map(|h| (h.max(0.0) / STEP_M) as i32);
    let mut best: Option<(bool, f32, Place)> = None;
    for yaw in yaws {
        for i in -steps[0]..=steps[0] {
            for j in -steps[1]..=steps[1] {
                let local = [i as f32 * STEP_M, j as f32 * STEP_M];
                let at = inner.world(local);
                let room = room_at(&inner, things, held, at, yaw);
                let fits = room >= ROOM_M;
                let score = if fits {
                    -local[0].hypot(local[1]) - TURN_COST_M * yaw.abs() / FRAC_PI_2
                } else {
                    room
                };
                if best.is_none_or(|(f, s, _)| (fits, score) > (f, s)) {
                    best = Some((fits, score, Place { at, yaw, room }));
                }
            }
        }
    }
    best.map(|b| b.2)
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
            let others = things.iter().map(|p| part.gap(*p));
            walls.into_iter().chain(others)
        })
        .fold(f32::MAX, f32::min)
}

impl InHand {
    pub fn new(ctx: &SkillContext<'_>, held: &HeldVolume, width: f64) -> Self {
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
            finger_at: 0.5 * (width + LET_GO_M).min(robot.gripper_max_width_m) as f32 + thick,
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

/// The place for the held thing in the container, or `None` if it does not fit even with the cameras' error.
pub fn place_in(
    ctx: &SkillContext<'_>,
    container: &ObjectSlot,
    held: &HeldVolume,
    width: f64,
) -> Option<Place> {
    let area = Footprint::of(container);
    let things = things_inside(ctx, container, held.key);
    free_place(&area, &things, &InHand::new(ctx, held, width)).filter(|p| p.room > -ROOM_M)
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
        }
    }

    #[test]
    fn an_empty_box_is_filled_in_the_middle_without_turning() {
        let p = free_place(&LONG_BOX, &[], &can()).unwrap();
        assert_eq!((p.at, p.yaw), (LONG_BOX.at, 0.0));
        assert!(p.room >= ROOM_M);
    }

    #[test]
    fn five_things_fit_beside_each_other() {
        let mut inside = Vec::new();
        for n in 0..5 {
            let p = free_place(&LONG_BOX, &inside, &can()).unwrap();
            assert!(p.room > 0.0, "thing {n}: {p:?}");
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
        let p = free_place(&turned, &[], &block).unwrap();
        assert!((p.yaw - 0.7).abs() < 1e-3, "{p:?}");
    }

    #[test]
    fn a_thing_held_off_its_middle_is_still_aimed_by_its_middle() {
        let mut held = can();
        held.thing.at = [0.03, 0.0];
        let p = free_place(&LONG_BOX, &[], &held).unwrap();
        assert!((p.at[0] - LONG_BOX.at[0]).abs() <= 2.0 * STEP_M, "{p:?}");
    }
}
