# loaden_rs

`loaden_rs` is the Rust runtime for the Loaden wall-building robot. It wires camera input, person detection/tracking, ReID, depth processing, autonomous guidance, manual control, motor output, LEDs, logging, and optional recording into a single robot process.

The port is still hardware- and model-dependent. This README documents what the current Rust crate exposes; it does not claim complete feature or performance parity with any Python codebase.

## Modes

The default build enables the `simulate` feature. It uses fake hardware modules and compiles the ONNX Runtime inference backend. This is the mode to use on macOS and for local development that does not need Raspberry Pi hardware.

Real hardware mode is built with `--no-default-features` on Linux. It compiles Raspberry Pi GPIO/PCA9685 support, RealSense camera access, and Hailo inference support. Non-Linux real-hardware builds fail at compile time.

## Build

```sh
cargo build --bins
cargo build --release --bins
```

For real hardware on Linux:

```sh
cargo build --bins --no-default-features
cargo build --release --bins --no-default-features
```

## Run

Run commands from the crate root. `autonomous` and `manual` do not accept a config flag; both load `robot/config.json` relative to the current working directory.

```sh
cargo run --bin autonomous
cargo run --bin manual
```

Release binaries use the same fixed config path:

```sh
./target/release/autonomous
./target/release/manual
```

`hw_probe` is a Linux real-hardware diagnostic:

```sh
cargo run --bin hw_probe --no-default-features
./target/release/hw_probe
```

## Runtime Behavior

`autonomous` starts vision and base-driver operations, asks for confirmation with `Should I start (Y/N):`, selects a tracked person, and sends planner output to the base driver until Ctrl+C or shutdown.

`manual` starts controller and base-driver operations, maps configured controller inputs to manual drive intents, and stops on Ctrl+C or when the configured `b_button` input is active.

If the `vision` block is missing, vision runs in stub mode with empty tracks. If model loading or inference fails, the pipeline logs warnings and skips affected frames rather than proving model availability.

## Configuration

The active configuration file is:

```text
robot/config.json
```

Important blocks include `motors`, `busses`, `logging`, `controller`, `sensors`, `vision`, `autonomous_planner`, `motion_controller`, and optional `leds`. See [configuration](docs/configuration.md) for field-level notes.

## Logging And Recording

Logging is configured by the `logging` block in `robot/config.json`. The supported modes are `default` and `tabular`. When `logging.path` is set, the runtime creates that directory relative to the crate root for the standard `robot/config.json` layout and writes rolling `robot.log` files there.

Set top-level `recording` to `true` to write MJPEG AVI files under `recordings/` during vision operation. Recording only starts when a vision camera configuration is active and the writer can be opened.

## Tests

```sh
cargo test --lib
```

No fixed test count is documented because it changes as the crate evolves.

## Layout

```text
src/bin/          binary entry points
src/config.rs    JSON configuration loading and validation
src/runtime/     autonomous and manual robot runtimes
src/parallel/    operation runners and shared contexts
src/hardware/    simulated and real hardware modules
src/vision/      inference, tracking, ReID, recording
src/planning/    autonomous and manual planning
src/motion/      motor and base-driver control
robot/           runtime configuration
recordings/      optional AVI output
docs/            operator and developer notes
```

Further reading:

- [Runtime](docs/runtime.md)
- [Configuration](docs/configuration.md)
- [Hardware](docs/hardware.md)
- [Vision pipeline](docs/vision-pipeline.md)
- [Development](docs/development.md)
