# Vision Pipeline

`VisionOperation` owns the camera-to-tracks path used by autonomous mode.

The configured camera is set up from `vision.camera`. Each frame is converted to an RGB image, passed through YOLO inference, filtered by configured class ID and confidence, transformed back from letterboxed coordinates, and sent through ByteTrack.

Tracked boxes are then passed to ReID. ReID assigns person IDs, keeps similarity state, estimates smoothed depth from the depth frame, and emits tabular confidence entries when tabular logging is active.

The final `VisionSnapshot` contains the shared depth frame and tracked people. The autonomous runtime reads this snapshot and sends it to the planner.

## Backends

Default `simulate` builds compile the ONNX backend. Linux real-hardware builds without default features compile the Hailo backend.

The pipeline logs warnings and continues with empty detections when a model cannot load or inference fails. That behavior keeps the runtime alive, but it should be treated as a degraded state during testing.

## Profiling And Recording

`vision.profile_interval` controls averaged tabular timing output. `0` disables profiling output.

When top-level `recording` is `true`, frames are written as timestamped MJPEG AVI files in `recordings/`, provided recording initialization succeeds.
