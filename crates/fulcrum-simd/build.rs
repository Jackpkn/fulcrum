fn main() {
    println!("cargo:rerun-if-changed=csrc/geometry_neon.c");
    cc::Build::new()
        .file("csrc/geometry_neon.c")
        .flag_if_supported("-O3")
        .flag_if_supported("-ffast-math")
        .flag_if_supported("-Wall")
        .flag_if_supported("-Wextra")
        .compile("fulcrum_simd_c");
}
