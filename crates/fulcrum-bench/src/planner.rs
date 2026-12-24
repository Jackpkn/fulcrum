//! What the vision-language model is shown and what it may answer.
//!
//! Any model can sit behind `Planner`. `Mailbox` hands questions over as files, so the model needs no key here.

use fulcrum_mujoco::Photo;
use fulcrum_mujoco::png::encode_rgb_png;
use serde::{Deserialize, Serialize};
use std::fmt;
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant, SystemTime};

const RULES: &str = include_str!("planner_rules.txt");
const POLL: Duration = Duration::from_millis(50);
/// A model that takes longer than this has not answered.
const PATIENCE: Duration = Duration::from_secs(600);

/// A thing the depth cameras see, with the number written on it in the picture.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Mark {
    pub number: u32,
    /// Pixels from the left and from the top.
    pub pixel: [i32; 2],
    /// Length, width and height.
    pub size_cm: [f64; 3],
    /// Where it will be one second later if it moves by itself, for example on a belt.
    pub next: Option<[i32; 2]>,
}

pub struct Question {
    pub goal: String,
    /// With the marks drawn on it.
    pub photo: Photo,
    /// The robot is still at work: what it goes on with.
    pub at_work: Option<String>,
    /// Which way the robot's left and front lie in the picture.
    pub sides: String,
    pub marks: Vec<Mark>,
    /// What was asked for and what came of it, oldest first.
    pub story: Vec<String>,
}

/// A thing the model speaks of: by its number, or by a pixel on it if it has none.
#[derive(Clone, Copy, Debug, Deserialize, PartialEq)]
#[serde(untagged)]
pub enum Ref {
    Mark(u32),
    Pixel([f32; 2]),
}

impl fmt::Display for Ref {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Mark(n) => write!(f, "{n}"),
            Self::Pixel([u, v]) => write!(f, "the thing at {u:.0},{v:.0}"),
        }
    }
}

#[derive(Clone, Copy, Debug, Deserialize, PartialEq)]
#[serde(tag = "do", rename_all = "snake_case", deny_unknown_fields)]
pub enum Move {
    PutIn { thing: Ref, target: Ref },
    PutOn { thing: Ref, target: Ref },
    PushInto { thing: Ref, target: Ref },
    PutAt { thing: Ref, pixel: [f32; 2] },
}

impl Move {
    pub fn thing(&self) -> Ref {
        match *self {
            Self::PutIn { thing, .. }
            | Self::PutOn { thing, .. }
            | Self::PushInto { thing, .. }
            | Self::PutAt { thing, .. } => thing,
        }
    }

    pub fn target(&self) -> Option<Ref> {
        match *self {
            Self::PutIn { target, .. }
            | Self::PutOn { target, .. }
            | Self::PushInto { target, .. } => Some(target),
            Self::PutAt { .. } => None,
        }
    }

    /// The same step with every thing replaced by what `f` finds for it; nothing if one is not found.
    pub fn with(&self, mut f: impl FnMut(Ref) -> Option<Ref>) -> Option<Self> {
        let thing = f(self.thing())?;
        Some(match *self {
            Self::PutIn { target, .. } => Self::PutIn {
                thing,
                target: f(target)?,
            },
            Self::PutOn { target, .. } => Self::PutOn {
                thing,
                target: f(target)?,
            },
            Self::PushInto { target, .. } => Self::PushInto {
                thing,
                target: f(target)?,
            },
            Self::PutAt { pixel, .. } => Self::PutAt { thing, pixel },
        })
    }

    pub fn words(&self) -> String {
        match self {
            Self::PutIn { thing, target } => format!("put {thing} in {target}"),
            Self::PutOn { thing, target } => format!("put {thing} on {target}"),
            Self::PushInto { thing, target } => format!("push {thing} into {target}"),
            Self::PutAt {
                thing,
                pixel: [u, v],
            } => format!("put {thing} at pixel {u:.0},{v:.0}"),
        }
    }
}

#[derive(Clone, Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Answer {
    /// The picture shows that the whole goal is reached.
    pub done: bool,
    #[serde(default)]
    pub why: String,
    #[serde(default)]
    pub steps: Vec<Move>,
}

impl Question {
    pub fn text(&self) -> String {
        let marks: Vec<String> = self
            .marks
            .iter()
            .map(|m| {
                let ([u, v], [a, b, c]) = (m.pixel, m.size_cm);
                let moves = m.next.map_or(String::new(), |[x, y]| {
                    format!(", moves by {},{} pixels every second", x - u, y - v)
                });
                format!(
                    "{} at pixel {u},{v}, {a:.0} x {b:.0} x {c:.0} cm{moves}",
                    m.number
                )
            })
            .collect();
        let story = if self.story.is_empty() {
            "Nothing has been done yet.".into()
        } else {
            self.story.join("\n")
        };
        let now = self.at_work.as_ref().map_or(String::new(), |w| {
            format!("\nNOW: {w} Give only what is to be done after that. The arm may hide things.")
        });
        format!(
            "{RULES}\nPICTURE: {} x {} pixels. {}\nMARKS (number, place, length x width x height):\n{}\n\nSO FAR:\n{story}{now}\n\nGOAL: {}\n",
            self.photo.width,
            self.photo.height,
            self.sides,
            marks.join("\n"),
            self.goal
        )
    }

    /// The place on the table at a pixel of the picture.
    pub fn table_at(&self, pixel: [f32; 2]) -> Option<[f32; 2]> {
        let size = [self.photo.width as f32, self.photo.height as f32];
        let inside = (0..2).all(|i| (0.0..size[i]).contains(&pixel[i]));
        self.photo.table_at(pixel).filter(|_| inside)
    }

    /// Read an answer; every number in it must be one of the marks.
    pub fn check(&self, text: &str) -> Result<Answer, String> {
        let (from, to) = (text.find('{'), text.rfind('}'));
        let (Some(from), Some(to)) = (from, to) else {
            return Err("the answer has no JSON object".into());
        };
        let json = text.get(from..=to).ok_or("the answer has no JSON object")?;
        let answer: Answer = serde_json::from_str(json).map_err(|e| e.to_string())?;
        if answer.done && !answer.steps.is_empty() {
            return Err("done, but there are steps left".into());
        }
        for step in &answer.steps {
            for r in [Some(step.thing()), step.target()].into_iter().flatten() {
                match r {
                    Ref::Mark(n) if self.marks.iter().all(|m| m.number != n) => {
                        return Err(format!("there is no mark {n}"));
                    }
                    Ref::Pixel(p) if self.table_at(p).is_none() => {
                        return Err(format!("pixel {p:?} is not in the picture"));
                    }
                    _ => {}
                }
            }
            if step.target() == Some(step.thing()) {
                return Err(format!("{} cannot go to itself", step.thing()));
            }
            if let Move::PutAt { pixel, .. } = step
                && self.table_at(*pixel).is_none()
            {
                return Err(format!("pixel {pixel:?} is not on the table"));
            }
        }
        Ok(answer)
    }
}

/// A reply and how long the model took for it.
pub struct Reply {
    pub text: String,
    pub took: Duration,
}

pub trait Planner: Sync {
    fn ask(&self, question: &Question) -> Result<Reply, String>;
}

/// Puts `qNNN.png` and `qNNN.txt` into a folder and waits until `qNNN.answer` appears there. Write the answer under
/// another name and rename it: it is read as soon as it is there.
pub struct Mailbox {
    folder: PathBuf,
    next: AtomicUsize,
}

impl Mailbox {
    pub fn new(folder: PathBuf) -> std::io::Result<Self> {
        std::fs::create_dir_all(&folder)?;
        // Answers left from an earlier run would be taken for new ones.
        if std::fs::read_dir(&folder)?.next().is_some() {
            return Err(std::io::Error::other(format!(
                "{} is not empty",
                folder.display()
            )));
        }
        Ok(Self {
            folder,
            next: AtomicUsize::new(1),
        })
    }
}

impl Planner for Mailbox {
    fn ask(&self, question: &Question) -> Result<Reply, String> {
        let name = format!("q{:03}", self.next.fetch_add(1, Ordering::Relaxed));
        let at = |end: &str| self.folder.join(format!("{name}.{end}"));
        let io = |e: std::io::Error| format!("{name}: {e}");
        let photo = &question.photo;
        let png = encode_rgb_png(photo.width as u32, photo.height as u32, &photo.rgb);
        std::fs::write(at("png"), png).map_err(io)?;
        // The text comes last and all at once: when it is there, the question is complete.
        std::fs::write(at("part"), question.text()).map_err(io)?;
        std::fs::rename(at("part"), at("txt")).map_err(io)?;
        let (since, asked) = (Instant::now(), SystemTime::now());
        while since.elapsed() < PATIENCE {
            if at("answer").is_file() {
                let written = std::fs::metadata(at("answer")).and_then(|m| m.modified());
                let took = written.ok().and_then(|t| t.duration_since(asked).ok());
                return Ok(Reply {
                    text: std::fs::read_to_string(at("answer")).map_err(io)?,
                    took: took.unwrap_or_else(|| since.elapsed()),
                });
            }
            std::thread::sleep(POLL);
        }
        Err(format!("{name}: no answer"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use fulcrum_simd::DepthCameraSpec;

    /// A camera one metre above the table that looks straight down.
    fn from_above() -> Photo {
        Photo {
            width: 64,
            height: 48,
            rgb: vec![0; 64 * 48 * 3],
            camera: DepthCameraSpec {
                width: 64,
                height: 48,
                stride_px: 1,
                fx: 50.0,
                fy: 50.0,
                cx: 32.0,
                cy: 24.0,
                z_sign: -1.0,
                cam_rot: [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
                cam_pos: [0.5, 0.0, 1.0],
            },
        }
    }

    #[test]
    fn a_pixel_and_its_place_on_the_table_belong_together() {
        let photo = from_above();
        assert_eq!(photo.pixel_of([0.6, 0.1, 0.0]), Some([37, 19]));
        let [x, y] = photo.table_at([37.0, 19.0]).expect("below the camera");
        assert!((x - 0.6).abs() < 1e-5 && (y - 0.1).abs() < 1e-5, "{x} {y}");
        assert_eq!(photo.pixel_of([0.5, 0.0, 1.5]), None);
    }

    fn question() -> Question {
        let mark = |number| Mark {
            number,
            pixel: [10, 20],
            size_cm: [4.0, 4.0, 5.0],
            next: Some([1, 20]),
        };
        Question {
            goal: "Put the cube in the box.".into(),
            photo: from_above(),
            at_work: None,
            sides: String::new(),
            marks: vec![mark(3), mark(7)],
            story: Vec::new(),
        }
    }

    #[test]
    fn an_answer_may_only_use_what_is_marked() {
        let q = question();
        let ok = q.check(r#"Sure: {"done":false,"steps":[{"do":"put_in","thing":3,"target":7}]}"#);
        let step = Move::PutIn {
            thing: Ref::Mark(3),
            target: Ref::Mark(7),
        };
        assert_eq!(ok.expect("valid").steps, [step]);
        let pointed =
            q.check(r#"{"done":false,"steps":[{"do":"put_in","thing":[30,20],"target":7}]}"#);
        assert_eq!(
            pointed.expect("valid").steps[0].words(),
            "put the thing at 30,20 in 7"
        );
        for bad in [
            r#"{"done":false,"steps":[{"do":"put_in","thing":3,"target":9}]}"#,
            r#"{"done":false,"steps":[{"do":"put_on","thing":3,"target":3}]}"#,
            r#"{"done":false,"steps":[{"do":"throw","thing":3,"target":7}]}"#,
            r#"{"done":false,"steps":[{"do":"put_at","thing":3,"pixel":[64,10]}]}"#,
            r#"{"done":true,"steps":[{"do":"put_in","thing":3,"target":7}]}"#,
            r#"{"done":false,"steps":[{"do":"put_in","thing":[90,20],"target":7}]}"#,
            r#"{"steps":[]}"#,
            "} no {",
            "I cannot do that",
        ] {
            assert!(q.check(bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn the_question_tells_the_goal_and_the_marks() {
        let mut q = question();
        q.story.push("put 3 in 7: failed".into());
        let text = q.text();
        for part in [
            "Put the cube in the box.",
            "7 at pixel 10,20, 4 x 4 x 5 cm, moves by -9,0 pixels every second",
            "put 3 in 7: failed",
        ] {
            assert!(text.contains(part), "{part}\n{text}");
        }
    }

    #[test]
    fn a_mailbox_waits_for_the_answer_and_refuses_old_ones() {
        let dir = std::env::temp_dir().join(format!("fulcrum_mail_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let mail = Mailbox::new(dir.clone()).expect("empty folder");
        let reply = std::thread::scope(|s| {
            s.spawn(|| {
                while !dir.join("q001.txt").is_file() {
                    std::thread::sleep(POLL);
                }
                assert!(dir.join("q001.png").is_file());
                std::fs::write(dir.join("q001.answer.part"), r#"{"done":true}"#).expect("write");
                let to = dir.join("q001.answer");
                std::fs::rename(dir.join("q001.answer.part"), to).expect("rename");
            });
            mail.ask(&question())
        });
        assert_eq!(reply.expect("answered").text, r#"{"done":true}"#);
        assert!(Mailbox::new(dir.clone()).is_err());
        std::fs::remove_dir_all(dir).expect("own folder");
    }
}
