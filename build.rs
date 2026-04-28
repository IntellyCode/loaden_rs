fn main() {
    let simulate = std::env::var("CARGO_FEATURE_SIMULATE").is_ok();
    let target_os = std::env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    if simulate || target_os != "linux" { return; }
    cc::Build::new()
        .file("vendor/rpi_ws281x/ws2811.c")
        .file("vendor/rpi_ws281x/mailbox.c")
        .file("vendor/rpi_ws281x/pwm.c")
        .file("vendor/rpi_ws281x/pcm.c")
        .file("vendor/rpi_ws281x/dma.c")
        .file("vendor/rpi_ws281x/rpihw.c")
        .include("vendor/rpi_ws281x")
        .compile("ws2811");
    println!("cargo:rerun-if-changed=vendor/rpi_ws281x");
}
