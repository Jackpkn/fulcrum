use std::env;
use std::path::PathBuf;

fn locate_mujoco_dir() -> PathBuf {
    if let Ok(p) = env::var("MUJOCO_DIR") {
        let pb = PathBuf::from(p);
        if pb.is_dir() {
            return pb;
        }
    }
    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let repo_root = manifest_dir.parent().unwrap().parent().unwrap();
    let projects_root = repo_root.parent().unwrap();

    let candidates = [
        repo_root.join(".venv/lib/python3.12/site-packages/mujoco"),
        projects_root.join("teleop-lab/.venv/lib/python3.12/site-packages/mujoco"),
    ];
    for cand in candidates {
        if cand.join("include/mujoco/mujoco.h").is_file() {
            return cand;
        }
    }
    panic!(
        "Could not locate MuJoCo C headers/dylib. Set MUJOCO_DIR to your mujoco package directory."
    );
}

fn main() {
    let mujoco_dir = locate_mujoco_dir();
    let include_dir = mujoco_dir.join("include");

    let mut dylib_fname: Option<String> = None;
    for entry in std::fs::read_dir(&mujoco_dir).expect("read mujoco_dir") {
        let fname = entry.unwrap().file_name().to_string_lossy().to_string();
        if fname.starts_with("libmujoco") && (fname.ends_with(".dylib") || fname.ends_with(".so")) {
            dylib_fname = Some(fname);
            break;
        }
    }
    let dylib_fname = dylib_fname.expect("No libmujoco shared library found");
    let lib_name = dylib_fname
        .trim_start_matches("lib")
        .trim_end_matches(".dylib")
        .trim_end_matches(".so")
        .to_string();

    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());
    #[cfg(target_os = "macos")]
    {
        let fw_dir = out_dir.join("mujoco.framework/Versions/A");
        std::fs::create_dir_all(&fw_dir).expect("create mujoco.framework");
        let link_path = fw_dir.join(&dylib_fname);
        let _ = std::fs::remove_file(&link_path);
        std::os::unix::fs::symlink(mujoco_dir.join(&dylib_fname), &link_path)
            .expect("symlink libmujoco");
    }

    println!("cargo:rerun-if-changed=csrc/mj_bridge.c");
    println!("cargo:rerun-if-changed=csrc/mj_viewer.c");
    println!("cargo:rerun-if-env-changed=MUJOCO_DIR");

    cc::Build::new()
        .file("csrc/mj_bridge.c")
        .file("csrc/mj_viewer.c")
        .include(&include_dir)
        .flag_if_supported("-O3")
        .flag_if_supported("-Wno-unused-parameter")
        .compile("fulcrum_mj_bridge");

    println!("cargo:out_dir={}", out_dir.display());
    println!("cargo:rustc-link-search=native={}", mujoco_dir.display());
    println!("cargo:rustc-link-lib=dylib={lib_name}");
    println!("cargo:rustc-link-arg=-Wl,-rpath,{}", mujoco_dir.display());
    println!("cargo:rustc-link-arg=-Wl,-rpath,{}", out_dir.display());
}
