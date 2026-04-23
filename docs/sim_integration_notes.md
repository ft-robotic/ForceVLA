# ForceVLA sim integration notes (step 1 inventory)

## 1) Where training configs live

- Primary training configs are Python dataclass configs in:
  - `src/openpi/training/config.py` (`_CONFIGS`, `TrainConfig`, `DataConfigFactory` variants)
- There is no top-level `configs/` or `conf/` YAML directory for ForceVLA training.
- The ForceVLA training config currently used is:
  - `name="forcevla_lora"` in `src/openpi/training/config.py`

## 2) Data loader expected observation/action format (exact keys/shapes)

### Canonical model-side format

Defined in `src/openpi/models/model.py`:

- `image` (dict):
  - `base_0_rgb`: `[*b, h, w, 3]` (`uint8` or `float32`; `uint8` converted to `[-1,1] float32`)
  - `left_wrist_0_rgb`: `[*b, h, w, 3]`
  - `right_wrist_0_rgb`: `[*b, h, w, 3]`
- `image_mask` (dict):
  - same keys as `image`, each `bool[*b]`
- `state`: `float32[*b, s]`
- `tokenized_prompt`: `int32[*b, l]` (after prompt tokenization)
- `tokenized_prompt_mask`: `bool[*b, l]`
- `actions`: `float32[*b, ah, ad]`

`IMAGE_KEYS` are fixed to `("base_0_rgb", "left_wrist_0_rgb", "right_wrist_0_rgb")`.

### ForceVLA dataset-side mapping used in training

From `LeRobotForcevlaDataConfig` + `forcevla_policy.Forcevla_inputs`:

- Repack (`src/openpi/training/config.py`):
  - `observation.image -> image`
  - `observation.wrist_image -> wrist_image`
  - `observation.state -> state`
  - `action -> actions`
  - `prompt -> prompt`
- ForceVLA input transform (`src/openpi/policies/forcevla_policy.py`):
  - `base_0_rgb` mapped from `data["image"]`
  - `left_wrist_0_rgb` mapped from `data["wrist_image"]`
  - `right_wrist_0_rgb` currently zero-filled
  - `state` padded to `action_dim` via `transforms.pad_to_dim`
  - `actions` padded to `action_dim` if present

### Shapes specific to current ForceVLA model config

From `Pi0_GuidanceConfig` (`src/openpi/models/pi0_force.py`):

- `action_dim = 32`
- `action_horizon = 50`
- `max_token_len = 48`
- Model input spec:
  - images: `[batch, 224, 224, 3]`
  - image masks: `[batch]`
  - state: `[batch, 32]`
  - tokenized prompt: `[batch, 48]`
  - actions: `[batch, 50, 32]`

### Proprioceptive state `s`, force-torque `f`, and action chunks

- In ForceVLA comments/code (`src/openpi/models/pi0_force.py`), semantic state is treated as:
  - first 7 dims: proprio (`xyz + rpy + gripper`)
  - next 6 dims: force-torque
  - i.e., logical `[13]` before any padding
- `force_in_proj` is `Linear(6, paligemma_width)` and consumes `obs.state[:, 7:13]`.
- `state_proj` path uses only the first 7 dims (`obs.state[:, :7]`) with zeros elsewhere.
- Action chunks are formed by LeRobot timestamps in `data_loader.py` using `action_horizon`.
  - For ForceVLA config: one sample action chunk shape is `[50, 32]` after padding.
  - The unpadded task action is expected to be 7D (ForceVLA outputs slice back to first 7 dims).

## 3) Where norm stats are computed and loaded

- Computation:
  - `scripts/compute_norm_stats.py`
  - Computes running stats for keys `state` and `actions`
  - Saves to `norm_stats.json` under `config.assets_dirs / data_config.repo_id`
- Serialization helpers:
  - `src/openpi/shared/normalize.py` (`save`, `load`, `serialize_json`, `deserialize_json`)
- Loading into training data pipeline:
  - `DataConfigFactory._load_norm_stats` in `src/openpi/training/config.py`
  - Loaded from `assets_dir/asset_id` (or fallback config assets dir)
  - Applied in `training/data_loader.py` via `_transforms.Normalize(...)`
- Saved into checkpoints:
  - `src/openpi/training/checkpoints.py::save_state` writes stats under checkpoint `assets/<asset_id>/norm_stats.json`

## 4) Where FVLMoE module is defined and wired into π0 action expert

In this repo, the MoE block is implemented as `LIMoEBlock`:

- Definition: `src/openpi/models/limoe_simple.py` (`class LIMoEBlock`)
- Wired in ForceVLA model:
  - `src/openpi/models/pi0_force.py`
  - `self.limoe = _limoe.LIMoEBlock(...)`
  - During forward:
    - compute visual-language prefix tokens (`prefix_out`)
    - project force token from `obs.state[:, 7:13]`
    - concatenate `[prefix_out, force_tokens]` into LIMoE
    - combine LIMoE output with diffusion suffix tokens before `action_out_proj`
- Baseline `pi0` (`src/openpi/models/pi0.py`) does **not** include LIMoE or force pathway.

## 5) Can training initialize from π0 base checkpoint?

Yes.

- In `forcevla_lora` config (`src/openpi/training/config.py`), initialization is:
  - `weight_loader=weight_loaders.Pi0GuidanceWeightLoader("gs://openpi-assets/checkpoints/pi0_base/params")`
- `Pi0GuidanceWeightLoader` (`src/openpi/training/weight_loaders.py`) loads checkpoint params and merges missing ForceVLA-specific params using:
  - `missing_regex=".*lora.*|.*limoe.*|.*force.*"`
- This is explicitly designed to start ForceVLA from `pi0_base` while newly introduced force/LIMoE params are initialized from model defaults.

## Data format details for sim matching

This section answers the sim-adapter questions using repository code plus dataset metadata for
`data_lerobot/flexiv_peel_cucumber_inputForce`.

### 1) State vector specification

- `obs.state[:3]` (TCP position):
  - The dataset metadata names `observation.state` as `["current_eef_pose", "gripper_width", "f_ext_base_frame"]`
    with shape `[13]`, which implies first 6 are EEF pose and index 6 is gripper width.
  - **Units/frame are not explicitly documented in repo code.**
  - Based on value ranges (`x,y,z` around `0.47,-0.07,0.36`), this is consistent with **meters**, but this is an inference.
  - Evidence: `/tmp/forcevla_meta/info.json:27-36`, `/tmp/forcevla_meta/episodes_stats.jsonl:1`.

- `obs.state[3:6]` (orientation):
  - Code comments call it `xyz+rpy` (roll/pitch/yaw), but **do not specify Euler convention order beyond “rpy”**.
  - Magnitudes (~`-1.46` to `1.76`, `2.09` to `3.12`, `-1.52` to `1.86`) strongly indicate **radians**, not degrees.
  - **Exact convention (XYZ intrinsic vs ZYX extrinsic, etc.) cannot be determined from available code/metadata.**
  - Evidence: `src/openpi/models/pi0_force.py:234-237`, `/tmp/forcevla_meta/episodes_stats.jsonl:1`.

- `obs.state[6]` (gripper):
  - Metadata names this component `gripper_width`.
  - Observed range is approximately `0.0116` to `0.10005`, so it is **not normalized [0,1]** in this dataset.
  - The name suggests physical width (likely meters), but metadata does not explicitly declare units.
  - Evidence: `/tmp/forcevla_meta/info.json:32-36`, `/tmp/forcevla_meta/episodes_stats.jsonl:1`.

- `obs.state[7:13]` (external wrench frame + magnitudes):
  - Metadata explicitly names this block `f_ext_base_frame`, so this is **external wrench in robot base frame**.
  - Approx global ranges across episode stats:
    - dim7: `[-10.42, 10.11]`
    - dim8: `[-7.63, 29.66]`
    - dim9: `[-7.06, 36.75]`
    - dim10: `[-1.53, 6.10]`
    - dim11: `[-0.01, 3.28]`
    - dim12: `[-1.16, 2.54]`
  - ForceVLA model also slices force as `obs.state[:, 7:13]`.
  - Evidence: `/tmp/forcevla_meta/info.json:32-36`, `/tmp/forcevla_meta/episodes_stats.jsonl:1`, `src/openpi/models/pi0_force.py:259`.

### 2) Action vector specification

- Is 7D action absolute or delta?
  - Dataset feature `action` is named `["target_eef_pose", "target_gripper_width"]` (shape `[7]`), indicating absolute target semantics.
  - Training config applies `DeltaActions(mask=make_bool_mask(6, -1))`, which converts the first 6 dims from absolute to delta relative to current state.
  - So: **raw dataset action is absolute target pose + absolute gripper width; training input to model uses delta for first 6 dims, gripper stays absolute.**
  - Evidence: `/tmp/forcevla_meta/info.json:17-25`, `src/openpi/training/config.py:453-470`, `src/openpi/transforms.py:197-214`.

- Orientation representation in action:
  - Code comments describe 7D action as `xyz + rpy + gripper`, so orientation format is intended to match state pose style.
  - **Exact Euler convention remains unspecified** in available code.
  - Evidence: `src/openpi/training/config.py:465-466`, `src/openpi/policies/forcevla_policy.py:108-110`.

- Control frequency:
  - Dataset metadata reports `fps: 30`.
  - Action chunks in training are built from timestamps `t / fps`, i.e., one action step per dataset frame at 30 Hz.
  - **Robot low-level controller loop frequency is not stated; confirmed frequency is dataset action/logging frequency (30 Hz).**
  - Evidence: `/tmp/forcevla_meta/info.json:10`, `src/openpi/training/data_loader.py:142-144`.

### 3) Prompt format

- ForceVLA training config uses `prompt_from_task=True`, so prompt text is derived from LeRobot task labels.
- In this dataset, `tasks.jsonl` contains a single task: `"Peel cucumber skin."`
- Therefore prompts are short imperative/task strings, and here effectively constant across episodes.
- Evidence: `src/openpi/training/config.py:814-816`, `src/openpi/transforms.py:296-310`, `/tmp/forcevla_meta/tasks.jsonl:1`, `/tmp/forcevla_meta/episodes.jsonl:1`.

### Uncertainties explicitly flagged

- Not determinable from available repo code/metadata:
  - exact Euler convention (XYZ/ZYX, intrinsic/extrinsic),
  - explicit SI units declaration for pose/orientation/gripper in the metadata files,
  - whether data was recorded in world vs base frame for pose (wrench frame is explicit as base frame).

## Step 3 progress summary (robosuite bridge)

### (a) What works

- Implemented `sim/robosuite_bridge/env_wrapper.py` with `RobosuiteForceVLAEnv`.
- `reset()` and `step(action_7d)` now return ForceVLA-style dicts with:
  - `image` (`agentview`) as `uint8[224,224,3]`
  - `wrist_image` (`robot0_eye_in_hand`) as `uint8[224,224,3]`
  - `state` as `float32[13]`
  - `prompt` as `"Wipe the markings off the board."`
- Implemented `_build_state()`:
  - TCP pos converted to robot-base frame
  - quat → RPY with scipy `Rotation` and explicit `"zyx"` sequence (ZYX extrinsic)
  - gripper width from `robot0_gripper_qpos`
  - force / torque rotated into base frame.
- Added absolute-7D to OSC delta action conversion internally so `step()` accepts the locked action format while robosuite controller remains `OSC_POSE`.

### (b) What’s weird or surprising

- robosuite default `OSC_POSE` config is `input_type: "delta"`, so absolute target action input requires explicit conversion in wrapper.
- robosuite observations expose both body- and site-based EEF orientation conventions in different keys in core robot code, so consistency needs attention when mixing position and orientation signals.
- Camera images from robosuite need axis flipping in practice to match orientation used elsewhere in this repo (consistent with existing LIBERO example handling).

### (c) Judgment calls made

- Gripper width definition: used `sum(robot0_gripper_qpos)` (meters) and clipped by initial opening as max. This was chosen for physical interpretability and because robosuite Wipe uses a rigid wiping gripper.
- Wrench frame handling: assumed `robot0_eef_force/torque` are EE-frame signals and rotated to base frame using current EEF orientation. This is implemented, but frame origin/convention for these observation keys was not explicitly documented in the sources reviewed and should be confirmed before large-scale data collection.
- Euler storage order: derived with ZYX extrinsic (`as_euler("zyx")`) and stored in state/action as `[roll, pitch, yaw]` to preserve the locked ForceVLA `xyz + rpy + gripper` layout.

## Step 3 verification (wrench frame + Euler convention)

### 1) Robosuite wrench frame verification

#### Source-level verification

- In robosuite's Wipe gripper MJCF (`wiping_gripper.xml`), force/torque sensors are explicitly attached to site `ft_frame`:
  - `<force name="force_ee" site="ft_frame"/>`
  - `<torque name="torque_ee" site="ft_frame"/>`
  - Site definition is on the gripper body: `<site name="ft_frame" .../>`.
- robosuite robot code reads these sensors directly via `sim.data.sensordata`:
  - `ee_force` returns `get_sensor_measurement(self.gripper[arm].important_sensors["force_ee"])`
  - `ee_torque` returns `get_sensor_measurement(self.gripper[arm].important_sensors["torque_ee"])`.
- MuJoCo XML reference (`sensor/force`, `sensor/torque`) states force/torque are **expressed in the site frame defining the sensor**.

Conclusion from source evidence:
- `robot0_eef_force` and `robot0_eef_torque` are in the sensor site frame (here `ft_frame`), i.e., local EE/gripper frame for Wipe/Panda.
- Rotating them into robot base frame in `_build_state()` is conceptually correct for ForceVLA's expected `f_ext_base_frame`.

#### Empirical verification status

- Runtime orientation-flip experiment was run in `Wipe` by:
  - pushing down into board contact,
  - rotating wrist yaw through ~0°, 30°, 60°, 90°,
  - comparing local wrench (`ee_force` / `ee_torque`) vs world-rotated wrench (`R_world_eef @ local`).
- Observed force samples:
  - local force changed strongly with wrist yaw (example Y component: `+0.0439 → -0.0650`)
  - world-rotated force stayed comparatively stable in contact direction (example Z around `0.2857..0.2885`)
  - aggregate variation was lower in rotated/world force components than local for yaw-sensitive axes:
    - force local std ≈ `[0.019259, 0.043571, 0.000828]`
    - force world std ≈ `[0.012243, 0.014601, 0.00103]`
- Interpretation:
  - wrench vector rotates with EEF orientation, consistent with sensor-site / local-frame output.
  - This matches MuJoCo `sensor/force` and `sensor/torque` semantics.

Final verdict:
- Source-level verdict: rotation is correct.
- Runtime verdict: rotation from EE local frame to robot base frame in `_build_state()` is **necessary and correct** for ForceVLA `f_ext_base_frame`.

### 2) Euler convention consistency verification

#### Repository / dataset convention check

- ForceVLA code comments and policy mapping specify orientation slots as `RPY` in both state/action (`xyz + rpy + gripper`) but do not define intrinsic/extrinsic convention explicitly.
- Dataset metadata names pose fields (`current_eef_pose`, `target_eef_pose`) but does not encode Euler-sequence semantics.
- So the exact original Flexiv Euler convention is **not explicitly recoverable from this repo/metadata alone**.

#### Sanity check for current wrapper mapping

- Wrapper implementation:
  - `zyx = r_base_eef.as_euler("zyx")` (returns `[yaw, pitch, roll]` in axis order)
  - stored as `rpy = [zyx[2], zyx[1], zyx[0]]` so state slots remain `[roll, pitch, yaw]`.
- Numerical check with known rotations confirms slot alignment:
  - pure roll 30°  → out `[30, 0, 0]`
  - pure pitch 30° → out `[0, 30, 0]`
  - pure yaw 30°   → out `[0, 0, 30]`
  - mixed 10/20/30 → out `[10, 20, 30]`

Conclusion:
- Current `_build_state()` is internally consistent and does **not** place yaw in roll slot.
- No code change required for axis ordering in the current wrapper.

### 3) Remaining ambiguities / risk notes

- The exact sim-to-real Euler convention match to Flexiv logs remains an open assumption because this repo does not document the source convention at the level of intrinsic/extrinsic sequence.
- robosuite version differences matter in practice: in this environment, Wipe observations do not expose `robot0_eef_force/torque` keys directly, so wrapper now falls back to `env.robots[0].ee_force/ee_torque`.
- robosuite controller schema also differs from earlier assumptions (`body_parts.right` vs `body_parts.arms.right`, and action dim can be 6 in Wipe), so wrapper now handles both.
