//! Single-threaded native fallback. All geometry stays in Fulcrum.
use std::{
    ffi::c_void,
    panic::{AssertUnwindSafe, catch_unwind},
    slice,
    time::Duration,
};

type Check = unsafe extern "C" fn(*mut c_void, *const f64, *const f64) -> bool;
unsafe extern "C" {
    fn fulcrum_ompl_path(
        n: u32,
        lo: *const f64,
        hi: *const f64,
        start: *const f64,
        goal: *const f64,
        step: f64,
        seconds: f64,
        ctx: *mut c_void,
        check: Check,
        out: *mut f64,
        capacity: usize,
    ) -> usize;
}
struct Query<'a> {
    lo: &'a [f64],
    hi: &'a [f64],
    verify: &'a mut dyn FnMut(&[f64], Option<&[f64]>) -> bool,
    failed: bool,
}
impl Query<'_> {
    fn within(&self, q: &[f64]) -> bool {
        q.len() == self.lo.len()
            && q.iter()
                .enumerate()
                .all(|(j, &v)| v.is_finite() && self.lo[j] <= v && v <= self.hi[j])
    }
}
unsafe extern "C" fn check(ctx: *mut c_void, a: *const f64, b: *const f64) -> bool {
    // SAFETY: bridge.cpp calls serially during solve, with n real-vector coordinates.
    let q = unsafe { &mut *ctx.cast::<Query<'_>>() };
    if q.failed || a.is_null() {
        return false;
    }
    let n = q.lo.len();
    let a = unsafe { slice::from_raw_parts(a, n) };
    let b = (!b.is_null()).then(|| unsafe { slice::from_raw_parts(b, n) });
    if !q.within(a) || b.is_some_and(|v| !q.within(v)) {
        return false;
    }
    catch_unwind(AssertUnwindSafe(|| (q.verify)(a, b))).unwrap_or_else(|_| {
        q.failed = true;
        false
    })
}

pub(super) fn solve(
    lo: &[f64],
    hi: &[f64],
    start: &[f64],
    goal: &[f64],
    step: f64,
    budget: Duration,
    mut verify: impl FnMut(&[f64], Option<&[f64]>) -> bool,
) -> Option<Vec<Vec<f64>>> {
    let n = lo.len();
    if n == 0
        || n > 256
        || hi.len() != n
        || budget.is_zero()
        || !step.is_finite()
        || step <= 0.
        || lo
            .iter()
            .zip(hi)
            .any(|(a, b)| !a.is_finite() || !b.is_finite() || a >= b)
    {
        return None;
    }
    let mut query = Query {
        lo,
        hi,
        verify: &mut verify,
        failed: false,
    };
    if !query.within(start) || !query.within(goal) {
        return None;
    }
    const CAP: usize = 4096;
    let mut out = vec![0.; CAP * n];
    // SAFETY: all input arrays have n elements. The bridge bounds writes by CAP
    // states and never retains the query pointer beyond this synchronous call.
    let count = unsafe {
        fulcrum_ompl_path(
            n as u32,
            lo.as_ptr(),
            hi.as_ptr(),
            start.as_ptr(),
            goal.as_ptr(),
            step,
            budget.as_secs_f64(),
            (&raw mut query).cast(),
            check,
            out.as_mut_ptr(),
            CAP,
        )
    };
    if query.failed || !(2..=CAP).contains(&count) {
        return None;
    }
    let path: Vec<_> = out[..count * n]
        .chunks_exact(n)
        .map(<[f64]>::to_vec)
        .collect();
    if path[0] != start || path[count - 1] != goal || path.iter().any(|q| !query.within(q)) {
        return None;
    }
    for edge in path.windows(2) {
        if !(query.verify)(&edge[0], Some(&edge[1])) {
            return None;
        }
    }
    Some(path)
}
