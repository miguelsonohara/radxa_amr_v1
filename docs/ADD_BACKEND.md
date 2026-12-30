# Adding a Detector Backend (`yolov11_pose_detector`)

Step-by-step contract for adding a new `detector_backend` to `src/yolov11_pose_detector/`. See `wavenet` (`wavenet_engine.py` + `wavenet_gestures.py`, current LiteRT `movenet.tflite` default with lazy runtime import and explicit `RuntimeError`) and `yolox_cnn` (`yolox_wave_engine.py`) as concrete reference implementations.

---

## 1. Module Isolation
- Put the detector, gesture classifier, and person tracker in a **dedicated module or subpackage** under `src/yolov11_pose_detector/yolov11_pose_detector/` (for example `wavenet_engine.py` + `wavenet_gestures.py`).
- Keep `pose_detector_node.py` thin: it should only select the backend, call it, and consume its output.
- Do **not** mix new backend code, gesture rules, or trackers into `yolox_wave_engine.py`.

## 2. Lazy Runtime Imports & Edge-Device Discipline
- Import inference runtimes (such as `ai_edge_litert` / `tflite_runtime` or `onnxruntime`) **only inside the new backend module** (loaded conditionally when `self.detector_backend == '<name>'`, as `WaveNetDetector` does for `.tflite` vs `.onnx`), so unused backends do not consume RAM.
- Check what is already installed in the ROS Python environment before adding dependencies.
- Stick to `numpy`, `cv2`, `ai-edge-litert`, `onnxruntime`, and `ncnn` — do **not** add `torch` or `ultralytics`. Ask the user before introducing any extra package, stating the reason plus disk/RAM cost.

## 3. Explicit Failure (No Silent Fallback)
- When `detector_backend == '<name>'` is explicitly selected and its runtime package or model file is missing (or fails to load), raise a clear `RuntimeError` immediately (e.g. `WaveNetDetector` raises `RuntimeError` when `movenet.tflite`/`wavenet.onnx` or `ai-edge-litert`/`onnxruntime` is missing).
- Do **not** silently fall through to legacy NCNN/ONNX/PyTorch backends.

## 4. Model Asset Packaging & Resolution
- Place model binaries in `src/yolov11_pose_detector/models/`.
- Verify `src/yolov11_pose_detector/setup.py` installs `models/*` into `share/yolov11_pose_detector/models` so the node works without the source tree.
- Resolve an empty `<backend>_model_path` ROS parameter using the shared `resolve_model_file(filename, workspace_dir, extra_path)` helper from `yolox_wave_engine.py` (checks explicit override, `ament_index` package share `models/`, local package `../models/`, and workspace paths).

## 5. Wiring in `pose_detector_node.py`
1. **Declare parameters** in `YoloV11PoseDetectorNode.__init__`: e.g. `<backend>_model_path` (`''`), `<backend>_input_size`, `<backend>_threads`, and any backend-specific thresholds.
2. **Initialize in `_init_yolo_model`**: add an explicit `if self.detector_backend == '<name>':` branch. Because `_init_yolo_model` runs inside `_init_yolo_model_pinned`, created runtime thread pools inherit big-core CPU affinity automatically.
3. **Invoke in `_ai_inference_worker`**: call the backend on `cv_img`. If the backend uses temporal gesture logic (e.g. rolling window / confirm / hold durations), pass a **real frame timestamp** using `_extract_frame_timestamp(header)` (camera `header.stamp` with monotonic fallback).

## 6. Detection Dict Contract
Return a list of detection dicts per frame:
- **Required keys:**
  - `box`: `(x1, y1, x2, y2)` pixel coordinates in the original image.
  - `score`: `float` detection confidence/probability.
- **Optional keys supported by `pose_detector_node.py`:**
  - `tid`: `int` track ID (displayed by `_render_worker`).
  - `waving`: `bool` — if present, `_select_target_person` uses it directly instead of calling `_is_arm_raised`.
  - `kpts`: `(17, 2)` float pixel array in COCO-17 keypoint order.
  - `kpts_conf`: `(17,)` float confidence array aligned with `kpts`.
  - Display metadata (e.g. `gesture` label or `stage`) for `_render_worker` overlays.

**Gesture buffer bypass:**
- Legacy single-frame backends pass `raw_waving` through the node's `gesture_buffer` (`gesture_trigger_threshold` of `gesture_buffer_size`, default 4 of 6).
- Stateful backends that already perform temporal confirmation/hold internally (`wavenet` and `yolox_cnn`) must bypass `gesture_buffer` by setting `self.gesture_active = raw_waving` directly in `_ai_inference_worker`.

**Distance tracking behavior:**
- When `target_det.get('kpts') is not None`, `_ai_inference_worker` calls `_process_person_tracking(kpts, kpts_conf)`, which checks shoulders `(5, 6)` against `kp_conf_threshold` and returns `None` if either shoulder is missing/low-confidence or <= `5.0` px apart.
- As in `wavenet`, fall back to `_process_person_tracking_from_box(target_det['box'])` when `_process_person_tracking` returns `None` if the backend emits lower-confidence keypoints.

## 7. HUD & Debug Overlay
- Update `_draw_hud` to set the HUD title and `Engine: ...` label for the new backend.
- Update `_render_worker` label formatting if the backend provides track IDs or gesture labels (`_draw_skeleton` accepts an optional `conf_threshold` override, e.g. `0.2` for `wavenet` vs `kp_conf_threshold` for legacy backends).

## 8. Changing the Default Backend
Search the entire repo for `detector_backend` (`src/`, `scripts/`, `start_robot_bringup.sh`, launch files, YAML configs) and update every place that declares or overrides it so the new default applies everywhere.

## 9. Testing & Safety
- Add unit tests under `src/yolov11_pose_detector/test/` covering:
  - Detection output dict contract (`box`, `score`, `tid`, `waving`, `kpts`, `kpts_conf`).
  - Gesture triggering (synthetic or recorded keypoints with realistic timestamps).
  - Clear failure when the runtime or model file is missing (no silent fallback).
  - Regression checks confirming existing backends (e.g. `yolox_cnn`) still work.
- For ROS 2 smoke tests, always use a **separate `ROS_DOMAIN_ID`** (e.g. `42`) and a **dummy `nav_action_server`** (e.g. `/dummy_navigate_to_pose`). Ask the user before running any test on the real robot.

## 10. Documentation Sync
Per `.agents/skills/radxa-amr-core/SKILL.md`, update `AGENTS.md`, `docs/ARCHITECTURE.md`, `docs/CODE_MAP.md`, and this guide in the **same task**. A backend change is not done until the docs match the code.
