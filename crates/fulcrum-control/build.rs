fn main() {
    #[cfg(feature = "ompl")]
    build_ompl();
}

#[cfg(feature = "ompl")]
fn build_ompl() {
    use std::{env, path::PathBuf};
    println!("cargo:rerun-if-env-changed=OMPL_PREFIX");
    println!("cargo:rerun-if-changed=src/planner/bridge.cpp");
    let prefix = env::var_os("OMPL_PREFIX")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            ["/opt/homebrew", "/usr/local", "/usr"]
                .into_iter()
                .map(PathBuf::from)
                .find(|p| {
                    p.join("include/ompl-2.0/ompl").exists() || p.join("include/ompl").exists()
                })
                .expect("Install OMPL 2.0 or set OMPL_PREFIX")
        });
    let include = prefix.join("include");
    cc::Build::new()
        .cpp(true)
        .std("c++17")
        .include(include.join("ompl-2.0"))
        .include(include.join("eigen3"))
        .include(include)
        .file("src/planner/bridge.cpp")
        .compile("fulcrum_ompl");
    println!(
        "cargo:rustc-link-search=native={}",
        prefix.join("lib").display()
    );
    println!("cargo:rustc-link-lib=dylib=ompl");
}
