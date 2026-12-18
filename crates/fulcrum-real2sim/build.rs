use std::env;
use std::path::PathBuf;

fn locate_mujoco_dir() -> PathBuf {
    if let Ok(p) = env::var("MUJOCO_DIR") {
        let pb = PathBuf::from(p);
        if pb.join("include/mujoco/mujoco.h").is_file() {
            return pb;
        }
    }
    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR"));
    let repo_root = manifest_dir.parent().unwrap().parent().unwrap();
    let candidate = repo_root.join(".venv/lib/python3.12/site-packages/mujoco");
    if candidate.join("include/mujoco/mujoco.h").is_file() {
        return candidate;
    }
    panic!("Could not locate MuJoCo C headers/dylib. Set MUJOCO_DIR to your mujoco directory.");
}

fn find_mujoco_dylib(mujoco_dir: &PathBuf) -> String {
    for entry in std::fs::read_dir(mujoco_dir).expect("read mujoco_dir") {
        let fname = entry.unwrap().file_name().to_string_lossy().to_string();
        if fname.starts_with("libmujoco") && (fname.ends_with(".dylib") || fname.ends_with(".so")) {
            return fname;
        }
    }
    panic!(
        "No libmujoco shared library found in {}",
        mujoco_dir.display()
    );
}

fn main() {
    let mujoco_dir = locate_mujoco_dir();
    let include_dir = mujoco_dir.join("include");
    let dylib_fname = find_mujoco_dylib(&mujoco_dir);
    let lib_name = dylib_fname
        .trim_start_matches("lib")
        .trim_end_matches(".dylib")
        .trim_end_matches(".so");

    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR"));
    #[cfg(target_os = "macos")]
    {
        let fw_dir = out_dir.join("mujoco.framework/Versions/A");
        std::fs::create_dir_all(&fw_dir).expect("create mujoco.framework");
        let link_path = fw_dir.join(&dylib_fname);
        let _ = std::fs::remove_file(&link_path);
        std::os::unix::fs::symlink(mujoco_dir.join(&dylib_fname), &link_path)
            .expect("symlink libmujoco");
    }

    println!("cargo:rerun-if-changed=cpp/vec_mujoco.hpp");
    println!("cargo:rerun-if-changed=cpp/vec_mujoco.cpp");
    println!("cargo:rerun-if-env-changed=MUJOCO_DIR");

    cc::Build::new()
        .cpp(true)
        .file("cpp/vec_mujoco.cpp")
        .include(&include_dir)
        .include("cpp")
        .flag_if_supported("-std=c++17")
        .flag_if_supported("-O3")
        .flag_if_supported("-Wno-unused-parameter")
        .compile("fulcrum_r2s_vec");

    println!("cargo:rustc-link-search=native={}", mujoco_dir.display());
    println!("cargo:rustc-link-lib=dylib={lib_name}");
    println!("cargo:rustc-link-arg=-Wl,-rpath,{}", mujoco_dir.display());
    println!("cargo:rustc-link-arg=-Wl,-rpath,{}", out_dir.display());
}
