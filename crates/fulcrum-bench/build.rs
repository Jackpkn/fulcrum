fn main() {
    if let Ok(out_dir) = std::env::var("DEP_MUJOCO_OUT_DIR") {
        println!("cargo:rustc-link-arg=-Wl,-rpath,{out_dir}");
    }
}
