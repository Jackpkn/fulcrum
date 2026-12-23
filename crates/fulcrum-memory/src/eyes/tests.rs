use super::net::{Grid, Net};
use super::*;

const WEIGHTS: &[u8] = include_bytes!("../../../../assets/eyes/eyes.bin");
/// Written by `training/eyes/export.py --check` from the same weights with PyTorch.
const EXPECTED: &str = include_str!("../../../../assets/eyes/check.json");

#[test]
fn gives_the_same_numbers_as_the_training_framework() {
    let net = Net::read(WEIGHTS).expect("weights");
    let (h, w) = (32, 48);
    let data = (0..INPUTS * h * w)
        .map(|i| {
            let (c, y, x) = (i / (h * w), i / w % h, i % w);
            (0.37 * c as f64 + 0.21 * y as f64 + 0.13 * x as f64).sin() as f32
        })
        .collect();
    let y = net.run(&Grid {
        channels: INPUTS,
        height: h,
        width: w,
        data,
    });
    let want = EXPECTED.trim().trim_matches(['[', ']']).split(',');
    let want: Vec<f32> = want.map(|v| v.trim().parse().expect("number")).collect();
    let got: Vec<f32> = y.data.iter().step_by(97).copied().collect();
    assert_eq!(got.len(), want.len());
    for (g, w) in got.iter().zip(&want) {
        assert!((g - w).abs() < 1e-3 * (1.0 + w.abs()), "{g} instead of {w}");
    }
}

#[test]
fn broken_weight_files_are_refused() {
    assert!(Eyes::read(b"hello").is_err());
    assert!(Eyes::read(&WEIGHTS[..WEIGHTS.len() - 4]).is_err());
    assert!(Eyes::read(&WEIGHTS[..8]).is_err());
}

#[test]
fn a_half_seen_thing_keeps_its_middle() {
    // Only the near half of a 4 cm cube is seen; its middle is known.
    let points: Vec<[f32; 3]> = (0..100)
        .map(|i| {
            [
                0.48 + 0.002 * (i % 10) as f32,
                0.0044 * (i / 10) as f32 - 0.02,
                0.04,
            ]
        })
        .collect();
    let c = around_middle(&points, [0.5, 0.0, 0.02], 0.0).expect("cluster");
    assert!((c.centroid[0] - 0.5).abs() < 1e-4 && (c.centroid[2] - 0.02).abs() < 1e-4);
    assert!(
        c.half_extents.iter().all(|h| (h - 0.02).abs() < 0.002),
        "{c:?}"
    );
}

#[test]
fn parts_with_a_gap_are_two() {
    let row = |x: f32| (0..10).map(move |i| [x + 0.01 * i as f32, 0.0, 0.0]);
    let points: Vec<_> = row(0.0).chain(row(0.3)).collect();
    let sizes: Vec<_> = connected(&points, 0.02).iter().map(Vec::len).collect();
    assert_eq!(sizes, [10, 10]);
}

/// Prints the time one picture takes: `cargo test --release eyes -- --ignored --nocapture`.
#[test]
#[ignore = "a measurement"]
fn time_of_one_picture() {
    let net = Net::read(WEIGHTS).expect("weights");
    let x = Grid {
        channels: INPUTS,
        height: 240,
        width: 320,
        data: vec![0.3; INPUTS * 240 * 320],
    };
    net.run(&x);
    let t = std::time::Instant::now();
    for _ in 0..10 {
        std::hint::black_box(net.run(&x));
    }
    println!("{:.1} ms per picture", t.elapsed().as_secs_f64() * 100.0);
}
