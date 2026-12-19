//! Decide from pad pressure, jaw aperture, unloaded axial reference and tool travel.
//! The caller requires consecutive clear samples before moving sideways.
#[derive(Debug, PartialEq)]
#[repr(i32)]
enum Evidence {
    Invalid = -2,
    Lost = -1,
    Continue = 0,
    Resisted = 1,
    Clear = 2,
}

fn classify(pad_a: f64, pad_b: f64, gap: f64, load: f64, rise: f64) -> Evidence {
    if ![pad_a, pad_b, gap, load, rise]
        .into_iter()
        .all(f64::is_finite)
    {
        return Evidence::Invalid;
    }
    if pad_a.min(pad_b) < 0.1 || !(0.009..0.065).contains(&gap) {
        return Evidence::Lost;
    }
    if load > 2.8 {
        return Evidence::Resisted;
    }
    if rise >= 0.012 && load.abs() < 1.25 {
        return Evidence::Clear;
    }
    Evidence::Continue
}

#[unsafe(no_mangle)]
pub extern "C" fn fulcrum_cap_probe(pad_a: f64, pad_b: f64, gap: f64, load: f64, rise: f64) -> i32 {
    classify(pad_a, pad_b, gap, load, rise) as i32
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn require_a_held_light_object_and_positive_travel() {
        assert_eq!(classify(5., 5., 0.032, 0.2, 0.014), Evidence::Clear);
        assert_eq!(classify(5., 5., 0.032, 4., 0.014), Evidence::Resisted);
        assert_eq!(classify(5., 5., 0.032, 0.2, 0.003), Evidence::Continue);
        assert_eq!(classify(5., 0., 0.032, 0.2, 0.014), Evidence::Lost);
        assert_eq!(classify(5., 5., 0., 0.2, 0.014), Evidence::Lost);
        assert_eq!(classify(5., 5., 0.032, f64::NAN, 0.014), Evidence::Invalid);
    }
}
