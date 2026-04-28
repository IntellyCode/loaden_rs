fn main() {
    let simulate = std::env::var("CARGO_FEATURE_SIMULATE").is_ok();
    let target_os = std::env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    if simulate || target_os != "linux" { return; }

    let out_dir = std::env::var("OUT_DIR").unwrap();

    cc::Build::new()
        .file("vendor/rpi_ws281x_pi5/pio_rp1.c")
        .file("vendor/rpi_ws281x_pi5/piolib.c")
        .file("vendor/rpi_ws281x_pi5/shim.c")
        .include("vendor/rpi_ws281x_pi5")
        .include("vendor/rpi_ws281x_pi5/include")
        .include("vendor/rpi_ws281x_pi5/include/hardware")
        .compile("pi5neopixel");

    // The piolib chip-registration mechanism uses a GNU linker "piochips" section
    // with __start_piochips / __stop_piochips anchors.  These anchors are only
    // created when the linker sees at least one input object in that section.
    // With --gc-sections the piochips section (holding the rp1 chip pointer) can
    // be discarded because no C code directly references __ptr_rp1_pio_chip by
    // name.  -u forces the linker to keep that symbol and therefore the section.
    let _ = out_dir; // keep the variable used
    println!("cargo:rustc-link-arg=-Wl,-u,__ptr_rp1_pio_chip");

    println!("cargo:rerun-if-changed=vendor/rpi_ws281x_pi5");
}
