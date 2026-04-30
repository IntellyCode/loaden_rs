# Configuration

The runtime configuration is `robot/config.json`. The `autonomous` and `manual` binaries load exactly that path relative to the current working directory, so run them from the crate root unless the same `robot/config.json` layout exists elsewhere.

## Top-level Fields

- `motors`: base-driver motor definitions. `reversed: true` swaps the configured forward/reverse pins during validation.
- `busses`: PWM frequency and source settings. Current validation accepts `gpio` and `pca` source names.
- `logging`: log destination, default level, mode, and per-module level overrides.
- `controller`: named controller inputs used by manual control.
- `sleep_time`: loop delay in seconds where the runtime uses a configured sleep.
- `recording`: enables MJPEG AVI recording during vision operation.
- `sensors`: map of known sensor keys to strict booleans.
- `vision`: camera, inference, tracker, processor, ReID, and profiling settings.
- `autonomous_planner`: guide-point, lookahead, fallback-depth, and VFH guider settings.
- `motion_controller`: distance, speed, rotation, angular velocity, and deadband settings.
- `leds`: optional LED strip settings and named event colors/zones.

## Logging

`logging.mode` must be `default` or `tabular`. `default_level` uses the enum values accepted by `config.rs`: `TRACE`, `DEBUG`, `INFO`, `SUCCESS`, `WARNING`, `ERROR`, or `CRITICAL`.

For the standard `robot/config.json` location, `logging.path: "logs"` resolves to `logs/` at the crate root. The runtime creates the directory if needed.

## Vision Models

`vision.inference.model` and `vision.reid.model` are paths consumed by the configured backend. The default `simulate` feature compiles ONNX inference. Real hardware mode compiles Hailo-backed inference on Linux.

The configuration can name model files, but that does not prove the files or accelerators are present on a given machine.
