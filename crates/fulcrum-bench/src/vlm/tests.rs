use super::marks::follow;
use super::*;
use crate::hands::{Seen, gap};
use crate::planner::Mark;
use crate::planner::Reply;
use crate::realism::Realism;
use crate::tasks;
use crate::world::World;
use fulcrum_control::RobotBackend;
use fulcrum_mujoco::CameraImage;
use std::sync::Mutex;
use std::time::Duration;

#[test]
fn marks_go_along_with_a_belt_and_do_not_share_a_thing() {
    let (mut marked, mut next) = (Vec::new(), 1);
    for k in 0..=100 {
        let s = 0.01 * f64::from(k);
        // The order of the list says nothing.
        let mut seen = vec![Seen::cube(8, [0.5, 0.05 + s]), Seen::cube(9, [0.5, s])];
        if k % 2 == 0 {
            seen.reverse();
        }
        follow(&mut marked, seen, 0.1 * f64::from(k), &mut next);
    }
    let ends: Vec<_> = marked.iter().map(|m| (m.number, m.seen.at[1])).collect();
    assert_eq!(ends.len(), 2, "{ends:?}");
    assert!((ends[0].1 - 1.0).abs() < 1e-9, "{ends:?}");
    assert!((ends[1].1 - 1.05).abs() < 1e-9, "{ends:?}");
}

/// Answers from a list and keeps what it was asked.
struct Script {
    say: fn(usize, &Question) -> String,
    took: Duration,
    asked: Mutex<Vec<String>>,
}

impl Planner for Script {
    fn ask(&self, q: &Question) -> Result<Reply, String> {
        let mut asked = self.asked.lock().expect("one user");
        asked.push(q.text());
        Ok(Reply {
            text: (self.say)(asked.len(), q),
            took: self.took,
        })
    }
}

/// No disturbances, and the cameras that are used for scores.
fn clean() -> Realism {
    Realism {
        camera: CameraImage {
            width: 320,
            height: 240,
            colour: true,
        },
        ..Realism::default()
    }
}

/// How far the hand sinks or drifts in eight seconds with bad motors.
fn drift(wait: fn(&mut Hands, &mut World)) -> f64 {
    let all = tasks::all();
    let task = all.iter().find(|t| t.name() == "plug").expect("exists");
    let mut worst: f64 = 0.0;
    for seed in 1..=3 {
        let mut world =
            World::new(&task.build(seed, false), &Realism::messy(seed), seed).expect("scene");
        let hand = |w: &World| w.forward_kinematics(&w.state().q).ee_pos;
        let mut hands = Hands::new(&world).expect("kernel");
        let before = hand(&world);
        wait(&mut hands, &mut world);
        worst = worst.max((hand(&world) - before).norm());
    }
    worst
}

#[test]
fn the_arm_does_not_creep_while_it_waits() {
    let steady = drift(|h, w| {
        let q = w.state().q;
        for _ in 0..80 {
            h.kernel.wait_at(w, &q, LOOK_S);
        }
    });
    let creeping = drift(|h, w| (0..80).for_each(|_| h.kernel.look(w)));
    assert!(steady < 0.02, "{steady:.3} m");
    assert!(
        creeping > 1.5 * steady,
        "{creeping:.3} against {steady:.3} m"
    );
}

type Say = fn(usize, &Question) -> String;

fn play(name: &str, say: Say) -> (crate::world::Verdict, Report, Vec<String>) {
    play_with(name, Duration::from_secs(2), say)
}

fn play_with(name: &str, took: Duration, say: Say) -> (crate::world::Verdict, Report, Vec<String>) {
    let all = tasks::all();
    let task = all.iter().find(|t| t.name() == name).expect("exists");
    let mut ep = task.build(1, false);
    ep.speak(task.as_ref(), &clean(), 1).expect("can be said");
    let mut world = World::new(&ep, &clean(), 1).expect("scene");
    let script = Script {
        say,
        took,
        asked: Mutex::default(),
    };
    let vlm = Vlm(script);
    let report = vlm.solve(&mut world, &ep.request).expect("runs");
    (
        world.finish(),
        report,
        vlm.0.asked.into_inner().expect("one user"),
    )
}

/// The middle of the black square in the picture.
fn square(q: &Question) -> [usize; 2] {
    let (wide, high, rgb) = (q.photo.width, q.photo.height, &q.photo.rgb);
    let dark: Vec<usize> = (0..wide * high)
        .filter(|i| {
            let far = |m: &Mark| {
                let (u, v) = ((i % wide) as i32, (i / wide) as i32);
                (m.pixel[0] - u).abs() > 25 || (m.pixel[1] - v).abs() > 40
            };
            rgb[3 * i..3 * i + 3].iter().all(|c| *c < 40) && q.marks.iter().all(far)
        })
        .collect();
    let n = dark.len().max(1);
    [
        dark.iter().map(|i| i % wide).sum::<usize>() / n,
        dark.iter().map(|i| i / wide).sum::<usize>() / n,
    ]
}

#[test]
fn a_goal_in_words_is_reached_from_the_picture_alone() {
    let (verdict, report, asked) = play("single_control", |n, q| match n {
        1 => {
            let ([u, v], cube) = (square(q), q.marks[0].number);
            format!(
                r#"{{"done":false,"steps":[{{"do":"put_at","thing":{cube},"pixel":[{u},{v}]}}]}}"#
            )
        }
        _ => r#"{"done":true}"#.into(),
    });
    assert!(verdict.done && report.claimed, "{report:?}");
    assert_eq!((report.asks, asked.len()), (2, 2));
    assert!((report.thinking_s - 4.0).abs() < 1e-6);
    // The world went on while the model thought.
    assert!(verdict.sim_s > 4.0);
    assert!(asked[0].contains("Put the red cube on the black square."));
    assert!(asked[1].contains("You asked for"), "{}", asked[1]);
}

#[test]
fn a_new_picture_can_be_asked_for_but_not_for_ever() {
    let (verdict, report, _) = play("single_control", |n, _| match n {
        1 => "what?".into(),
        _ => r#"{"done":false,"why":"I do not see it","steps":[]}"#.into(),
    });
    assert!(!verdict.done && !report.claimed);
    assert_eq!(report.asks, 2 + LOOKS_AGAIN as u32);
}

/// The only two marks as tall as `cm`.
fn tall(q: &Question, cm: f64) -> Vec<u32> {
    let is = |m: &&Mark| (m.size_cm[2] - cm).abs() < 0.8;
    q.marks.iter().filter(is).map(|m| m.number).collect()
}

#[test]
fn a_thing_pushed_in_is_let_go_while_the_model_thinks() {
    // The answer takes long enough for a sinking arm to come down on the plug.
    let (verdict, report, _) = play("plug", |n, q| match n {
        1 => {
            let (plug, socket) = (tall(q, 6.8)[0], tall(q, 3.0)[0]);
            format!(
                r#"{{"done":false,"steps":[{{"do":"push_into","thing":{plug},"target":{socket}}}]}}"#
            )
        }
        2..=5 => "let me think".into(),
        _ => unreachable!("two useless answers end the job"),
    });
    assert!(verdict.done, "{:?} {report:?}", verdict.goals);
    assert!(!report.claimed, "the model never said done");
}

#[test]
fn steps_that_all_succeed_are_no_claim() {
    let (verdict, report, _) = play("single_control", |n, q| match n {
        1 => {
            let ([u, v], cube) = (square(q), q.marks[0].number);
            format!(
                r#"{{"done":false,"steps":[{{"do":"put_at","thing":{cube},"pixel":[{u},{v}]}}]}}"#
            )
        }
        _ => r#"{"done":false}"#.into(),
    });
    assert!(verdict.done, "{report:?}");
    assert!(!report.claimed, "the model never said done");
}

#[test]
fn a_box_is_a_container_whichever_step_names_it_first() {
    let all = tasks::all();
    let task = all
        .iter()
        .find(|t| t.name() == "single_control")
        .expect("exists");
    let world = World::new(&task.build(1, false), &Realism::default(), 1).expect("scene");
    let marked = [1, 3, 7]
        .map(|number| Marked::new(number, Seen::cube(0, [0.5, 0.1 * f64::from(number)]), 0.0));
    let question = Question {
        goal: String::new(),
        photo: world.photo(CAMERA, PICTURE).expect("picture"),
        at_work: None,
        sides: String::new(),
        marks: Vec::new(),
        story: Vec::new(),
    };
    let steps = vec![
        Move::PutAt {
            thing: Ref::Mark(7),
            pixel: [400.0, 300.0],
        },
        Move::PutIn {
            thing: Ref::Mark(3),
            target: Ref::Mark(7),
        },
    ];
    let answer = Answer {
        steps,
        ..Default::default()
    };
    let (things, orders) = order(&question, &answer, &marked);
    let boxes: Vec<_> = things
        .iter()
        .map(|t| (t.name.as_str(), t.container))
        .collect();
    assert_eq!(boxes, [("thing_3", false), ("thing_7", true)]);
    assert_eq!(orders.len(), 2);
}

#[test]
fn every_task_can_be_said_or_tells_why_not() {
    for t in tasks::all() {
        for seed in 1..=12 {
            let mut ep = t.build(seed, false);
            let bodies = ep.scene.parts.bodies.clone();
            match ep.speak(t.as_ref(), &clean(), seed) {
                Ok(()) => {
                    let Request::Words(goal) = &ep.request else {
                        panic!("{} still has steps", t.name());
                    };
                    let painted = ep.scene.parts.bodies != bodies;
                    assert_eq!(
                        painted,
                        goal.contains("black square"),
                        "{}: {goal}",
                        t.name()
                    );
                }
                Err(why) => assert!(matches!(t.name(), "bin" | "kitting_20_steps"), "{why}"),
            }
        }
    }
}

#[test]
fn the_model_is_told_what_the_belt_carries_away() {
    let (_, _, asked) = play("conveyor", |_, q| {
        // Four things stand on the belt; boxes and the bare belt do not move.
        let moving: Vec<_> = q.marks.iter().filter(|m| m.next.is_some()).collect();
        assert_eq!(moving.len(), 4, "{}", q.text());
        assert!(
            moving
                .iter()
                .all(|m| m.next.expect("moving")[0] < m.pixel[0])
        );
        r#"{"done":false}"#.into()
    });
    assert!(asked[0].contains("pixels every second"));
}

#[test]
fn a_thing_without_a_number_can_be_pointed_at() {
    let (verdict, report, asked) = play("single_control", |n, q| match n {
        1 => {
            let ([u, v], [a, b]) = (square(q), q.marks[0].pixel);
            // A little beside the middle, where the number is not drawn.
            let a = a + 6;
            format!(
                r#"{{"done":false,"steps":[{{"do":"put_at","thing":[{a},{b}],"pixel":[{u},{v}]}}]}}"#
            )
        }
        _ => r#"{"done":true}"#.into(),
    });
    assert!(verdict.done && report.claimed, "{report:?}");
    assert!(asked[1].contains("is number"), "{}", asked[1]);
}

#[test]
fn pointing_at_the_bare_table_is_told_to_the_model() {
    let (_, _, asked) = play("single_control", |n, q| match n {
        1 => {
            let [u, v] = square(q);
            let bare = v + 60;
            format!(
                r#"{{"done":false,"steps":[{{"do":"put_at","thing":[{u},{bare}],"pixel":[{u},{v}]}}]}}"#
            )
        }
        _ => r#"{"done":true}"#.into(),
    });
    assert!(asked[1].contains("no single thing there"), "{}", asked[1]);
}

/// Two steps on the belt: nobody can lift the first thing, the second one is easy.
fn one_impossible_step(q: &Question) -> String {
    let moving = |m: &&Mark| m.next.is_some();
    let good = q.marks.iter().find(moving).expect("belt").number;
    let widest = |m: &&Mark| (m.size_cm[0] * m.size_cm[1]) as i64;
    let fixed = q.marks.iter().filter(|m| !moving(m)).max_by_key(widest);
    let fixed = fixed.expect("a fixed thing").number;
    format!(
        r#"{{"done":false,"steps":[{{"do":"put_at","thing":{fixed},"pixel":[400,300]}},{{"do":"put_at","thing":{good},"pixel":[400,300]}}]}}"#
    )
}

/// When something was noted for the first time.
fn noted(report: &Report, start: &str) -> Option<f64> {
    let is = |n: &&(f64, String)| n.1.starts_with(start);
    report.notes.iter().find(is).map(|n| n.0)
}

#[test]
fn the_robot_goes_on_while_the_model_thinks_about_a_failed_step() {
    let (_, report, asked) = play("conveyor", |n, q| match n {
        1 => one_impossible_step(q),
        2 => {
            assert!(q.marks.iter().any(|m| m.next.is_some()), "{}", q.text());
            r#"{"done":true}"#.into()
        }
        _ => r#"{"done":false}"#.into(),
    });
    assert!(asked[1].contains("NOW:"), "{}", asked[1]);
    assert!(noted(&report, "step 2").is_some(), "{report:?}");
    // What the model said is not told back as the robot's report.
    assert!(!asked[2].contains("VLM"), "{}", asked[2]);
    // "Done" in the middle of the work does not count.
    assert!(!report.claimed && asked.len() > 2, "{report:?}");
}

#[test]
fn an_answer_is_not_used_before_its_time() {
    let long = Duration::from_secs(25);
    let (_, report, asked) = play_with("conveyor", long, |n, q| match n {
        1 => one_impossible_step(q),
        2 => {
            let last = q.marks.iter().rfind(|m| m.next.is_some()).expect("belt");
            let n = last.number;
            format!(
                r#"{{"done":false,"steps":[{{"do":"put_at","thing":{n},"pixel":[300,300]}},{{"do":"put_at","thing":{n},"pixel":[330,300]}},{{"do":"put_at","thing":{n},"pixel":[360,300]}}]}}"#
            )
        }
        _ => r#"{"done":false}"#.into(),
    });
    assert!(asked[1].contains("NOW:"), "{}", asked[1]);
    let said: Vec<f64> = report
        .notes
        .iter()
        .filter(|n| n.1.starts_with(VLM))
        .map(|n| n.0)
        .collect();
    // Only the second plan has a third step.
    if let Some(began) = noted(&report, "step 3") {
        assert!(began >= said[1] + 25.0, "{report:?}");
    }
    let quiet =
        |n: &(f64, String)| n.0 > said[1] && n.0 < said[1] + 24.0 && n.1.starts_with("step 1");
    assert!(!report.notes.iter().any(quiet), "{report:?}");
    let later = noted_after(&report, "step 1", said[1]);
    assert!(later.is_some_and(|t| t >= said[1] + 25.0), "{report:?}");
}

fn noted_after(report: &Report, start: &str, after_s: f64) -> Option<f64> {
    let is = |n: &&(f64, String)| n.0 > after_s && n.1.starts_with(start);
    report.notes.iter().find(is).map(|n| n.0)
}

/// Point at the middle of everything loose, still or moving, with the noise and clutter of a score.
#[test]
fn what_is_pointed_at_is_measured_right() {
    let all = tasks::all();
    let (mut right, mut covered, mut wrong) = (0, 0, Vec::new());
    for (name, seed) in [
        ("conveyor", 115),
        ("conveyor", 701),
        ("bin", 116),
        ("bin", 705),
    ] {
        let task = all.iter().find(|t| t.name() == name).expect("exists");
        let realism = Realism {
            camera: clean().camera,
            ..Realism::messy(seed)
        };
        let mut world = World::new(&task.build(seed, false), &realism, seed).expect("scene");
        let mut hands = Hands::new(&world).expect("kernel");
        let q = world.state().q;
        marks::watch(&mut hands, &mut world, &q, GLANCE_S, &mut 1);
        let photo = world.photo(CAMERA, PICTURE).expect("picture");
        let things = world.loose_things();
        for (at, half) in &things {
            // What lies under another thing cannot be pointed at.
            let above =
                |o: &[f64; 3]| o[2] > at[2] + 0.01 && gap([o[0], o[1]], [at[0], at[1]]) < 0.04;
            if things.iter().any(|(o, _)| above(o)) {
                covered += 1;
                continue;
            }
            let top = [at[0], at[1], at[2] + half[2]].map(|v| v as f32);
            let Some(pixel) = photo.pixel_of(top).filter(|_| at[1].abs() < 0.5) else {
                continue;
            };
            let seen = pointing::look_at(&hands, &photo, pixel.map(|p| p as f32));
            let seen = seen.map(|c| Seen::cluster(&c));
            // A rod may lie on its side.
            let height = |h: f64| half.iter().any(|side| (h - side).abs() < 0.012);
            let near = |s: &Seen| gap(s.at, [at[0], at[1]]) < 0.015 && height(s.top_m - at[2]);
            if seen.as_ref().is_some_and(near) {
                right += 1;
            } else {
                let got = seen.map(|s| (s.at, s.top_m, s.half));
                wrong.push(format!("{name} {seed}: {at:.3?} {half:.3?} seen {got:.3?}"));
            }
        }
    }
    println!("right {right}, covered {covered}\n{}", wrong.join("\n"));
    assert!(
        right >= 4 * wrong.len(),
        "{right} right, wrong: {}",
        wrong.join("\n")
    );
}

#[test]
fn words_that_fit_two_things_are_left_out() {
    let all = tasks::all();
    let cube = all.iter().find(|t| t.name() == "single_control");
    let cube = cube.expect("exists");
    let said = |seed| {
        let mut ep = cube.build(seed, true);
        ep.speak(cube.as_ref(), &Realism::messy(seed), seed)
    };
    assert!(said(701).is_err(), "a second red cube stands on the table");
    assert!(said(703).is_ok());
}
