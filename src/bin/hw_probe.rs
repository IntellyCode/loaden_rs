//! Hardware probe binary — scans every piece of connected hardware and prints
//! a per-device pass/fail summary.
//!
//! Only meaningful in `--no-default-features` mode on Linux (real hardware).
//! On any other platform or with `simulate` enabled, the binary exits with a
//! clear error message explaining how to rebuild.

#[cfg(all(not(feature = "simulate"), target_os = "linux"))]
fn main() {
    use std::collections::HashSet;
    use std::mem::MaybeUninit;

    println!("loaden_rs hw_probe — scanning connected hardware\n");

    // -------------------------------------------------------------------------
    // I2C bus 1
    // -------------------------------------------------------------------------
    probe_section("I2C bus 1", || {
        rppal::i2c::I2c::with_bus(1)
            .map(|_| String::new())
            .map_err(|e| format!("{e}"))
    });

    // -------------------------------------------------------------------------
    // PCA9685 @ 0x40
    // -------------------------------------------------------------------------
    probe_section("PCA9685 @ 0x40", || {
        use loaden_rs::hardware::modules::RpiPca9685;
        use loaden_rs::hardware::modules::Pca9685 as _;
        RpiPca9685::new(1, 0x40)
            .map(|pca| format!("frequency={:.0}Hz", pca.frequency()))
            .map_err(|e| format!("{e}"))
    });

    // -------------------------------------------------------------------------
    // ADS1115 @ 0x48
    // -------------------------------------------------------------------------
    probe_section("ADS1115 @ 0x48", || {
        use loaden_rs::hardware::modules::Ads1115 as _;
        use loaden_rs::hardware::modules::RpiAds1115;
        RpiAds1115::new(1, 0x48)
            .map(|ads| {
                let raw = ads.read(0);
                format!("channel0={raw} raw")
            })
            .map_err(|e| format!("{e}"))
    });

    // -------------------------------------------------------------------------
    // BNO055 @ 0x29
    // -------------------------------------------------------------------------
    probe_section("BNO055 @ 0x29", || {
        use loaden_rs::hardware::modules::Bno055 as _;
        use loaden_rs::hardware::modules::RpiBno055;
        RpiBno055::new(1, 0x29)
            .map(|imu| {
                let cal = imu.calibration_status();
                let temp = imu.temperature();
                format!(
                    "cal=[sys={} gyr={} acc={} mag={}] temp={}°C",
                    cal[0], cal[1], cal[2], cal[3], temp
                )
            })
            .map_err(|e| format!("{e}"))
    });

    // -------------------------------------------------------------------------
    // GPIO (rppal)
    // -------------------------------------------------------------------------
    probe_section("GPIO (rppal)", || {
        // Use catch_unwind because RpiGpio::new() calls .expect() internally.
        let result = std::panic::catch_unwind(|| {
            rppal::gpio::Gpio::new()
        });
        match result {
            Ok(Ok(_)) => Ok("accessible".to_string()),
            Ok(Err(e)) => Err(format!("{e}")),
            Err(_) => Err("panic during GPIO init".to_string()),
        }
    });

    // -------------------------------------------------------------------------
    // RealSense camera
    // -------------------------------------------------------------------------
    probe_section("RealSense camera", || {
        use realsense_rust::{context::Context, kind::Rs2ProductLine};
        let ctx = Context::new().map_err(|e| format!("context: {e}"))?;
        let devices = ctx.query_devices(HashSet::from([Rs2ProductLine::Any]));
        let count = devices.len();
        if count == 0 {
            return Err("no devices found".to_string());
        }
        let first = &devices[0];
        let serial = first
            .info(realsense_rust::kind::Rs2CameraInfo::SerialNumber)
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_else(|| "?".to_string());
        let model = first
            .info(realsense_rust::kind::Rs2CameraInfo::Name)
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_else(|| "?".to_string());
        Ok(format!("count={count} first={model} serial={serial}"))
    });

    // -------------------------------------------------------------------------
    // Hailo (hailort)
    // -------------------------------------------------------------------------
    probe_section("Hailo (hailort)", || {
        use std::ffi::CString;
        use hailort_sys::{
            enums::HAILO_SCHEDULING_ALGORITHM_ROUND_ROBIN,
            ffi::{hailo_create_vdevice, hailo_init_vdevice_params, hailo_release_vdevice},
            handles::hailo_vdevice,
            status::HAILO_SUCCESS,
            types::hailo_vdevice_params_t,
        };

        let status = unsafe {
            let mut p = MaybeUninit::<hailo_vdevice_params_t>::uninit();
            let init_status = hailo_init_vdevice_params(p.as_mut_ptr());
            if init_status != HAILO_SUCCESS {
                return Err(format!("hailo_init_vdevice_params failed: {init_status}"));
            }
            let mut params = p.assume_init();
            params.scheduling_algorithm = HAILO_SCHEDULING_ALGORITHM_ROUND_ROBIN;

            let mut handle = MaybeUninit::<hailo_vdevice>::uninit();
            let create_status = hailo_create_vdevice(&mut params as *mut _, handle.as_mut_ptr());
            if create_status == HAILO_SUCCESS {
                let vdev = handle.assume_init();
                hailo_release_vdevice(vdev);
                Ok("device opened successfully".to_string())
            } else {
                Err(format!("hailo_create_vdevice status={create_status}"))
            }
        };
        status
    });

    // -------------------------------------------------------------------------
    // Gamepad (gilrs)
    // -------------------------------------------------------------------------
    probe_section("Gamepad (gilrs)", || {
        let gilrs = gilrs::Gilrs::new().map_err(|e| format!("gilrs init: {e}"))?;
        let mut pads = gilrs.gamepads();
        match pads.next() {
            Some((_id, pad)) => Ok(format!("\"{}\"", pad.name())),
            None => Err("no gamepads connected".to_string()),
        }
    });

    println!("\nhw_probe complete.");
}

/// Print a labelled probe result, overwriting the "pending" line in-place.
#[cfg(all(not(feature = "simulate"), target_os = "linux"))]
fn probe_section(name: &str, probe_fn: impl FnOnce() -> Result<String, String>) {
    print!("[      ] {name}...");
    use std::io::Write as _;
    let _ = std::io::stdout().flush();
    match probe_fn() {
        Ok(msg) => {
            if msg.is_empty() {
                println!("\r[  OK  ] {name}");
            } else {
                println!("\r[  OK  ] {name} — {msg}");
            }
        }
        Err(e) => println!("\r[ FAIL ] {name} — {e}"),
    }
}

// ---------------------------------------------------------------------------
// Stub main for non-Linux or simulate builds
// ---------------------------------------------------------------------------

#[cfg(not(all(not(feature = "simulate"), target_os = "linux")))]
fn main() {
    eprintln!("hw_probe is only supported in real-hardware mode on Linux.");
    eprintln!("Rebuild with: cargo build --release --bin hw_probe --no-default-features");
    std::process::exit(1);
}
