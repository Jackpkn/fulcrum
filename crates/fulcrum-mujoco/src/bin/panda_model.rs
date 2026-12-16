//! Export the same articulated model used by the native workcell.
use fulcrum_mujoco::{RobotPreset, build_workcell_xml_for};
fn main() {
    println!(
        "{}",
        build_workcell_xml_for(RobotPreset::FrankaPanda, &[], 0.001)
    );
}
