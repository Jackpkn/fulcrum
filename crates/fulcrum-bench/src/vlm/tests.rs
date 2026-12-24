use super::*;
use crate::planner::Reply;
use crate::realism::Realism;
use crate::tasks;
use crate::world::World;
use fulcrum_control::RobotBackend;
use fulcrum_mujoco::CameraImage;
use std::sync::Mutex;
use std::time::Duration;

fn seen(id: u32, at: [f64; 2]) -> Seen {
    Seen {
        id,
        at,
        top_m: 0.04,
        half: [0.02; 3],
    }
}

#[test]
fn marks_go_along_with_a_belt_and_do_not_share_a_thing() {
    let mark = |number, y| Marked {
        ..Marked::new(number, &seen(0, [0.5, y]))
    };
    let mut marked = [mark(1, 0.0), mark(2, 0.05)];
    for k in 1..=100 {
        let s = 0.01 * f64::from(k);
        follow(&mut marked, &[seen(8, [0.5, 0.05 + s]), seen(9, [0.5, s])]);
    }
    assert!((marked[0].at[1] - 1.0).abs() < 1e-9, "{}", marked[0].at[1]);
    assert!((marked[1].at[1] - 1.05).abs() < 1e-9, "{}", marked[1].at[1]);
}

/// Answers from a list and keeps what it was asked.
struct Script {
    say: fn(usize, &Question) -> String,
    asked: Mutex<Vec<String>>,
}

impl Planner for Script {
    fn ask(&self, q: &Question) -> Result<Reply, String> {
        let mut asked = self.asked.lock().expect("one user");
        asked.push(q.text());
        Ok(Reply {
            text: (self.say)(asked.len(), q),
            took: Duration::from_secs(2),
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
    let all = tasks::all();
    let task = all.iter().find(|t| t.name() == name).expect("exists");
    let mut ep = task.build(1, false);
    ep.speak(task.as_ref()).expect("can be said");
    let mut world = World::new(&ep, &clean(), 1).expect("scene");
    let script = Script {
        say,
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
    let marked =
        [1, 3, 7].map(|number| Marked::new(number, &seen(0, [0.5, 0.1 * f64::from(number)])));
    let question = Question {
        goal: String::new(),
        photo: world.photo(CAMERA, PICTURE).expect("picture"),
        sides: String::new(),
        marks: Vec::new(),
        story: Vec::new(),
    };
    let steps = vec![
        Move::PutAt {
            thing: 7,
            pixel: [400.0, 300.0],
        },
        Move::PutIn {
            thing: 3,
            target: 7,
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
            match ep.speak(t.as_ref()) {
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
