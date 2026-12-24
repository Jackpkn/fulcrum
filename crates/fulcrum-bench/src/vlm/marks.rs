//! The numbers on the picture: what gets one, where it is, and whether it moves by itself.

use super::{CAMERA, NAME, PICTURE};
use crate::hands::{Hands, Seen, gap};
use crate::planner::{Mark, Question};
use crate::world::Workcell;
use fulcrum_mujoco::Photo;
use fulcrum_mujoco::png::RgbCanvas;
use fulcrum_types::ObjectSlot;

/// Time between two looks.
pub(super) const LOOK_S: f64 = 0.1;
/// A thing moves less than this between two looks.
pub(super) const DRIFT_M: f64 = 0.03;
/// Slower than this is standing still, and a shorter time does not tell.
const STILL_M_S: f64 = 0.005;
const SHORT_S: f64 = 0.45;
/// One picture misses some things and shows others that are not there: what counts is seen in this share of them.
const SEEN_SHARE: f64 = 0.3;
/// What was not seen for this long has gone away.
const GONE_S: f64 = 0.35;
const NEW: [u8; 3] = [20, 24, 30];
const KNOWN: [u8; 3] = [18, 138, 68];

/// A mark and what the robot itself knows about it.
pub(super) struct Marked {
    pub number: u32,
    /// As it was seen last.
    pub seen: Seen,
    /// It has a name and is followed by the robot's memory.
    pub known: bool,
    first: ([f64; 2], f64),
    last_s: f64,
    hits: u32,
}

impl Marked {
    pub fn new(number: u32, seen: Seen, now_s: f64) -> Self {
        Self {
            number,
            known: false,
            first: (seen.at, now_s),
            last_s: now_s,
            hits: 1,
            seen,
        }
    }

    fn centre(&self) -> [f32; 3] {
        let [x, y] = self.seen.at;
        [x, y, self.seen.top_m - self.seen.half[2]].map(|v| v as f32)
    }

    fn see(&mut self, seen: Seen, now_s: f64) {
        self.seen = seen;
        self.last_s = now_s;
        self.hits += 1;
    }

    /// Metres per second, if it was watched long enough and moves at all.
    fn speed(&self) -> Option<[f64; 2]> {
        let (from, since) = self.first;
        let seconds = self.last_s - since;
        let v = [0, 1].map(|i| (self.seen.at[i] - from[i]) / seconds.max(LOOK_S));
        (seconds > SHORT_S && v[0].hypot(v[1]) > STILL_M_S).then_some(v)
    }
}

/// Every mark goes along with the thing it was put on. Each thing is given to one mark only; what is left gets a
/// new mark from `next`.
pub(super) fn follow(marked: &mut Vec<Marked>, mut seen: Vec<Seen>, now_s: f64, next: &mut u32) {
    for m in marked.iter_mut().filter(|m| !m.known) {
        let away = |s: &Seen| gap(s.at, m.seen.at);
        let nearest = seen
            .iter()
            .enumerate()
            .filter(|(_, s)| away(s) < DRIFT_M && s.is_like(&m.seen))
            .min_by(|a, b| away(a.1).total_cmp(&away(b.1)))
            .map(|(i, _)| i);
        if let Some(i) = nearest {
            m.see(seen.swap_remove(i), now_s);
        }
    }
    for s in seen {
        marked.push(Marked::new(*next, s, now_s));
        *next += 1;
    }
}

/// Watch for some seconds with the arm at `rest`, and mark what is seen often enough.
pub(super) fn watch(
    hands: &mut Hands,
    world: &mut dyn Workcell,
    rest: &[f64],
    seconds: f64,
    next: &mut u32,
) -> Vec<Marked> {
    let mut marked = Vec::new();
    let looks = (seconds / LOOK_S).round().max(1.0) as u32;
    for _ in 0..looks {
        hands.kernel.wait_at(world, rest, LOOK_S);
        let now_s = world.time_s();
        follow(&mut marked, hands.nameless(), now_s, next);
        for now in known(hands, world) {
            match marked.iter_mut().find(|m| m.number == now.number) {
                Some(m) => m.see(now.seen, now_s),
                None => marked.push(now),
            }
        }
    }
    // The points that belong to the picture taken next.
    hands.look(world);
    let end_s = world.time_s();
    let enough = (SEEN_SHARE * f64::from(looks)).ceil() as u32;
    marked.retain(|m| m.known || (m.hits >= enough && end_s - m.last_s < GONE_S));
    marked
}

/// Things with a name that are in sight now.
fn known(hands: &Hands, world: &dyn Workcell) -> Vec<Marked> {
    let mem = &hands.kernel.mem;
    let now = world.state().timestamp_ns;
    let age = hands.kernel.cfg.spatial.tracking_max_age_ns;
    let number = |o: &ObjectSlot| {
        let name = hands.name_of(o.key)?;
        name.strip_prefix(NAME)?.parse().ok()
    };
    let in_sight = |o: &&ObjectSlot| mem.objects.require_observed(o.key, now, age).is_ok();
    let marked = |o: &ObjectSlot| {
        Some(Marked {
            known: true,
            ..Marked::new(number(o)?, Seen::slot(o), world.time_s())
        })
    };
    let slots = mem.objects.active_slots().iter();
    slots.filter(in_sight).filter_map(marked).collect()
}

/// The picture with the marks on it, and the same picture without them.
pub(super) fn show(
    world: &dyn Workcell,
    marked: &[Marked],
    goal: &str,
    story: &[String],
) -> Result<(Question, Photo), String> {
    let clean = world.photo(CAMERA, PICTURE)?;
    let mut photo = clean.clone();
    let mut marks = Vec::new();
    for m in marked {
        let Some(pixel) = photo.pixel_of(m.centre()) else {
            continue;
        };
        let next = m.speed().and_then(|v| {
            let ahead = [0, 1].map(|i| (m.seen.at[i] + v[i]) as f32);
            photo.pixel_of([ahead[0], ahead[1], m.centre()[2]])
        });
        marks.push(Mark {
            number: m.number,
            pixel,
            size_cm: m.seen.half.map(|h| 200.0 * h),
            next,
        });
        draw(
            &mut photo,
            pixel,
            m.number,
            if m.known { KNOWN } else { NEW },
        );
    }
    let question = Question {
        goal: goal.into(),
        sides: sides(&photo),
        photo,
        at_work: None,
        marks,
        story: story.to_vec(),
    };
    Ok((question, clean))
}

fn draw(photo: &mut Photo, pixel: [i32; 2], number: u32, colour: [u8; 3]) {
    let mut canvas = RgbCanvas {
        width: photo.width as i32,
        height: photo.height as i32,
        buf: &mut photo.rgb,
    };
    canvas.draw_badge(pixel[0], pixel[1], &number.to_string(), colour);
}

/// Left and right are the robot's own, whatever way the camera looks.
fn sides(photo: &Photo) -> String {
    let side = |axis: usize| {
        let along = [
            photo.camera.cam_rot[3 * axis],
            photo.camera.cam_rot[3 * axis + 1],
        ];
        match (
            along[0].abs() > along[1].abs(),
            along[0] > 0.0,
            along[1] > 0.0,
        ) {
            (true, true, _) => "right",
            (true, false, _) => "left",
            (false, _, true) => "top",
            (false, _, false) => "bottom",
        }
    };
    let other = |s: &str| match s {
        "right" => "left",
        "left" => "right",
        "top" => "bottom",
        _ => "top",
    };
    let (front, left) = (side(0), side(1));
    format!(
        "The robot stands at the {} of the picture and looks towards the {front}. Its left is the {left} side of the picture, its right is the {} side. Left and right in the goal are the robot's.",
        other(front),
        other(left)
    )
}
