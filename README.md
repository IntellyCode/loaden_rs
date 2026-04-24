# loaden_rs

Rust port of the `wall_building_robot` Python codebase (`optimizations` branch).

## Build

### Simulate mode (macOS / CI, default)

```sh
# debug
cargo build --bins

# release
cargo build --release --bins
```

Requires no Linux-only hardware; uses ONNX Runtime for inference.

### Real hardware mode (Raspberry Pi / Linux, no default features)

```sh
cargo build --bins --no-default-features
cargo build --release --bins --no-default-features
```

Uses Hailo 8 NPU (`hailort-sys`), `rppal`, `bno055`, `ads1x1x`, and `pwm-pca9685`.
Will **not** compile on macOS — this is enforced by `compile_error!` in `src/lib.rs`.

## Binaries

| Binary | Purpose | Example |
|---|---|---|
| `autonomous` | Full autonomous loop (camera → YOLO → ByteTrack → pathfinding → motors) | `./target/release/autonomous --config config.json` |
| `manual` | Gamepad-driven manual control | `./target/release/manual --config config.json` |
| `hw_probe` | One-shot hardware diagnostics (sensors, IMU, cameras) | `./target/release/hw_probe --config config.json` |

## Tests

```sh
cargo test --lib   # 190 unit tests
```

## Further reading

Full porting history and per-phase progress notes: `../tmp/progress.md`
