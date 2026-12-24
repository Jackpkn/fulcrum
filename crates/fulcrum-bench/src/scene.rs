//! A workcell under construction: loose objects, fixtures and an optional second arm.

use fulcrum_mujoco::{ObjectShape, SceneObjectSpec, SceneParts, SecondArm};

/// Simulator body name of a thing.
pub fn body(thing: &str) -> String {
    format!("obj_{thing}")
}

#[derive(Clone, Debug, Default)]
pub struct Scene {
    pub objects: Vec<SceneObjectSpec>,
    pub yaws: Vec<f64>,
    pub parts: SceneParts,
    /// Bodies written as parts that are loose and get a random friction like objects.
    pub loose_parts: Vec<String>,
    pub second_arm: Option<SecondArm>,
    /// Motor settings from the start.
    pub motors: Vec<(String, f64)>,
    /// Table areas (centre, half size) that clutter must leave free.
    pub used: Vec<([f64; 2], [f64; 2])>,
}

/// Shape, half size and weight of an everyday object.
#[derive(Clone, Copy, Debug)]
pub struct Item {
    pub shape: ObjectShape,
    pub half: [f64; 3],
    pub mass_kg: f64,
    pub rgb: [f32; 3],
}

impl Item {
    pub const fn new(shape: ObjectShape, half: [f64; 3], mass_kg: f64, rgb: [f32; 3]) -> Self {
        Self {
            shape,
            half,
            mass_kg,
            rgb,
        }
    }
}

impl Scene {
    /// Add a loose object standing at `xy`, its underside at height `z`.
    pub fn put(&mut self, name: &str, item: Item, xy: [f64; 2], z: f64, yaw_rad: f64) {
        let [r, g, b] = item.rgb;
        self.objects.push(SceneObjectSpec {
            name: name.into(),
            pos: [xy[0], xy[1], z + item.half[2]],
            half_extents: item.half,
            mass_kg: item.mass_kg,
            rgba: [r, g, b, 1.0],
            shape: item.shape,
            com_offset: [0.0; 3],
        });
        self.yaws.push(yaw_rad);
        let reach = item.half[0].hypot(item.half[1]);
        self.keep_clear(xy, [reach; 2]);
    }

    pub fn keep_clear(&mut self, centre: [f64; 2], half: [f64; 2]) {
        self.used.push((centre, half));
    }

    /// Whether a disc of `radius` at `xy` touches nothing planned so far.
    pub fn is_free(&self, xy: [f64; 2], radius: f64) -> bool {
        self.used
            .iter()
            .all(|(c, h)| (0..2).any(|i| (xy[i] - c[i]).abs() > h[i] + radius))
    }

    /// Things that look the same as this one, itself included.
    pub fn how_many_like(&self, thing: &str) -> usize {
        let this = self.objects.iter().find(|o| o.name == thing);
        let like = |a: &SceneObjectSpec| {
            this.is_some_and(|b| a.shape == b.shape && a.rgba[..3] == b.rgba[..3])
        };
        self.objects.iter().filter(|o| like(o)).count()
    }

    pub fn finished_parts(&self) -> SceneParts {
        let mut parts = self.parts.clone();
        parts.add_objects(&self.objects, &self.yaws);
        parts
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn free_space_excludes_objects_and_reserved_areas() {
        let mut s = Scene::default();
        s.keep_clear([0.5, 0.0], [0.1, 0.05]);
        assert!(!s.is_free([0.61, 0.0], 0.02));
        assert!(s.is_free([0.63, 0.0], 0.02));
        assert!(s.is_free([0.5, 0.08], 0.02));
        let cube = Item::new(ObjectShape::Box, [0.03, 0.04, 0.02], 0.1, [1.0; 3]);
        s.put("cube", cube, [0.3, 0.3], 0.0, 0.0);
        assert!(!s.is_free([0.35, 0.3], 0.01));
    }
}
