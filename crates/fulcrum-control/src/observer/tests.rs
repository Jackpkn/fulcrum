use super::*;
use fulcrum_types::FaultKind;

fn config() -> SafetyConfig {
    SafetyConfig {
        default_force_limit_n: 20.,
        touchdown_force_n: 3.,
        slip_jaw_collapse_m: 0.002,
        slip_payload_drop_ratio: 0.5,
        observer_gain_hz: 25.,
        stack_com_margin_ratio: 0.1,
        stack_max_surface_tilt_rad: 0.1,
        flip_pivot_contact_force_n: 4.,
    }
}

#[test]
fn expected_touch_does_not_mask_disturbances() {
    let cfg = config();
    let obs = MomentumObserver::new(4, &cfg);
    let check =
        |x, z, jaw| obs.evaluate_reflex(Vector3::new(x, 0., z), jaw, Some(0.002), true, 20., &cfg);
    assert_eq!(check(0., 4., 0.03), Ok(ContactReflex::Touchdown));
    assert_eq!(
        check(25., 4., 0.03).unwrap_err().kind,
        FaultKind::ForceLimitExceeded
    );
    assert_eq!(check(0., 4., 0.).unwrap_err().kind, FaultKind::SlipDetected);
}

#[test]
fn bad_measurement_is_never_clear() {
    let cfg = config();
    let obs = MomentumObserver::new(4, &cfg);
    for bad in [f64::NAN, f64::INFINITY] {
        assert!(
            obs.evaluate_reflex(Vector3::repeat(bad), 0.02, None, false, 20., &cfg)
                .is_err()
        );
        assert!(
            obs.evaluate_reflex(Vector3::zeros(), bad, Some(0.002), false, 20., &cfg)
                .is_err()
        );
    }
}

#[test]
fn first_tick_disturbance_in_wrist_null_space() {
    let mut obs = MomentumObserver::new(4, &config());
    let mass = DMatrix::identity(4, 4);
    let jac = DMatrix::identity(3, 4);
    for impulse in [0., -0.2, 0.2] {
        obs.reset();
        obs.prime(&mass, &[0.; 4]);
        let force = obs.update(
            &mass,
            &DVector::zeros(4),
            &jac,
            &[0., 0., 0., impulse],
            &[0.; 4],
            0.001,
        );
        assert_eq!(force, Vector3::zeros());
        assert_eq!(obs.check_residual(&[20.; 4]).is_err(), impulse != 0.);
    }
}
