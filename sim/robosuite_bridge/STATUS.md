# ForceVLA Sim Integration Status

We are validating the ForceVLA architecture in robosuite sim before committing to real hardware, with Wipe as the target task. Section 2 is complete: the training and data spec has been inventoried, the robosuite wrapper is built and verified, the scripted policy is in place, and the current state is ready for demo collection and dataset conversion.

## What's done

### Inventory and specification

- [x] Repo structure inventoried: training configs, data loader format, norm stats, FVLMoE wiring, and π0 base initialization support are mapped out in [docs/sim_integration_notes.md](../../docs/sim_integration_notes.md) and backed by [src/openpi/training/config.py](../../src/openpi/training/config.py), [src/openpi/models/pi0_force.py](../../src/openpi/models/pi0_force.py), [src/openpi/models/limoe_simple.py](../../src/openpi/models/limoe_simple.py), [src/openpi/shared/normalize.py](../../src/openpi/shared/normalize.py), and [src/openpi/training/weight_loaders.py](../../src/openpi/training/weight_loaders.py).
- [x] Data format details confirmed: state layout, action layout, prompt format, and control frequency are documented in [docs/sim_integration_notes.md](../../docs/sim_integration_notes.md) with source pointers into [src/openpi/models/model.py](../../src/openpi/models/model.py), [src/openpi/policies/forcevla_policy.py](../../src/openpi/policies/forcevla_policy.py), and [src/openpi/training/data_loader.py](../../src/openpi/training/data_loader.py).
- [x] Known ambiguities documented: the Flexiv Euler convention for sim-to-real transfer and the pose frame ambiguity are called out in [docs/sim_integration_notes.md](../../docs/sim_integration_notes.md).

### Environment wrapper (`env_wrapper.py`)

- [x] `RobosuiteForceVLAEnv` is built with `reset()` and `step()` returning ForceVLA-shaped dicts; implementation lives in [sim/robosuite_bridge/env_wrapper.py](env_wrapper.py) and is summarized in [docs/sim_integration_notes.md](../../docs/sim_integration_notes.md).
- [x] State vector assembly is implemented: position is converted into the robot base frame, orientation is stored as RPY via scipy ZYX extrinsic, gripper width is extracted, and force/torque are rotated to the base frame; evidence is in [sim/robosuite_bridge/env_wrapper.py](env_wrapper.py) and the verification notes in [docs/sim_integration_notes.md](../../docs/sim_integration_notes.md).
- [x] Wrench frame was verified empirically: the yaw-rotation test showed the EEF sensor behaves as a local-frame signal that must be rotated into base frame; see the wrench verification section in [docs/sim_integration_notes.md](../../docs/sim_integration_notes.md).
- [x] Euler slot order was verified: pure roll/pitch/yaw rotations map into the correct state slots; see the Euler convention verification in [docs/sim_integration_notes.md](../../docs/sim_integration_notes.md).
- [x] Controller handling was corrected for absolute 7D inputs: the wrapper now keeps robosuite on `OSC_POSE` and performs the internal delta conversion needed after the earlier delta-scaling bug; see [sim/robosuite_bridge/env_wrapper.py](env_wrapper.py) and [docs/sim_integration_notes.md](../../docs/sim_integration_notes.md).
- [x] Absolute-control end-to-end tracking was verified in free space with sub-millimeter tracking and correct orientation; the result is captured in the working notes in [docs/sim_integration_notes.md](../../docs/sim_integration_notes.md).
- [x] Task-info surface is exposed: `board_center_base`, `board_half_extents`, `board_surface_z_base`, `wipe_centroid_base`, and `proportion_wiped` are surfaced by the wrapper; see [sim/robosuite_bridge/env_wrapper.py](env_wrapper.py) and the wrapper notes in [docs/sim_integration_notes.md](../../docs/sim_integration_notes.md).
- [x] Robosuite version quirks are handled with fallbacks: `ee_force`/`ee_torque` access, `action` dim 6 vs 7, and `body_parts` key paths are accounted for in [sim/robosuite_bridge/env_wrapper.py](env_wrapper.py).

### Scripted policy (`scripted_wipe_policy.py`)

- [x] The 5-phase state machine is implemented (`APPROACH`, `DESCEND`, `WIPE`, `LIFT`, `DONE`); see [sim/robosuite_bridge/scripted_wipe_policy.py](scripted_wipe_policy.py).
- [x] Fixed wiping orientation `[π, 0, 0]` has been validated without joint-limit issues across the workspace; evidence is recorded in [docs/sim_integration_notes.md](../../docs/sim_integration_notes.md).
- [x] Board surface probing is complete, with the working surface estimated at `z ≈ -0.012` in base frame; see [docs/sim_integration_notes.md](../../docs/sim_integration_notes.md).
- [x] WIPE phase uses a fixed z command slightly below the surface (`-0.011`) and no force-P controller after the destabilization issue was removed; see [sim/robosuite_bridge/scripted_wipe_policy.py](scripted_wipe_policy.py) and the notes in [docs/sim_integration_notes.md](../../docs/sim_integration_notes.md).
- [x] Raster generation includes fallback ordering from dirt-adaptive to centroid-proxy to board-extents to workspace-defaults; see [sim/robosuite_bridge/scripted_wipe_policy.py](scripted_wipe_policy.py).
- [x] Waypoint logging during WIPE is in place for debugging; see [sim/robosuite_bridge/scripted_wipe_policy.py](scripted_wipe_policy.py).

### Policy performance (current)

- [x] All 5/5 evaluation episodes reach `DONE` across seeds; see the runtime summary in [docs/sim_integration_notes.md](../../docs/sim_integration_notes.md).
- [x] Mean contact force is about `2.7 N` during WIPE, which sits in the target band; see [docs/sim_integration_notes.md](../../docs/sim_integration_notes.md).
- [x] Peak `f_z` is at least `5 N` on all 5 seeds, confirming real contact; see [docs/sim_integration_notes.md](../../docs/sim_integration_notes.md).
- [x] Force traces separate cleanly across free-space, contact, and scrubbing phases; see [docs/sim_integration_notes.md](../../docs/sim_integration_notes.md).
- [x] Mean `proportion_wiped` is about `0.21`, which is acceptable for training data generation; see [docs/sim_integration_notes.md](../../docs/sim_integration_notes.md).

## What's NOT done

### Section 3: Demo collection (next up)

- [ ] Implement `collect_demos.py` with `--num-demos`, `--output-dir`, `--seed`, and `--task`; collect 50 successful episodes and save one `.npz` per episode.
- [ ] Save per-episode arrays for `images`, `wrist_images`, `states`, `actions`, and `prompt` with the requested shapes and dtypes.
- [ ] Print a collection summary with success counts, mean episode length, and force-magnitude stats.

### Section 3: LeRobot dataset conversion

- [ ] Implement `convert_to_lerobot.py` to convert `.npz` episodes into the LeRobot dataset format that matches `LeRobotForcevlaDataConfig`.
- [ ] Write `observation.image`, `observation.wrist_image`, `observation.state` (13D), and `action` (7D).
- [ ] Write LeRobot metadata, including `fps=30`, episode indices, and task string `Wipe the markings off the board.`
- [ ] Output the dataset to `data_lerobot/robosuite_wipe_sim/`.

### Section 3: Smoke test

- [ ] Implement `smoke_test.py` to load the first episode from the LeRobot dataset and pass it through the `LeRobotForcevlaDataConfig` repack plus `Forcevla_inputs` transform.
- [ ] Verify the tensor shapes match the model input spec, including `state [1, 32]` after padding.

### Section 4: Training (future)

- [ ] Add `forcevla_lora_sim` in [src/openpi/training/config.py](../../src/openpi/training/config.py) pointing at the new dataset.
- [ ] Run [scripts/compute_norm_stats.py](../../scripts/compute_norm_stats.py) for the new config.
- [ ] Train from the π0 base checkpoint, not the ForceVLA final weights, because the sim force distribution will not match the real-world priors.
- [ ] Run the key ablation: FVLMoE vs π0-base with force concatenated to state and no MoE fusion.

## Known open questions and risks

- Exact Euler convention match between sim-produced data and real Flexiv logs is still unresolved; the sim stack is self-consistent, but sim-to-real transfer will need an explicit conversion step.
- Robosuite version-coupled fallbacks (`ee_force`/`torque` access and controller schema) may break on future robosuite upgrades.
- Scripted policy coverage is around `21%`, which is below the paper's real-world task completion; it is acceptable for data generation, not for benchmark claims.
- The Wipe env success flag rarely triggers because it expects roughly `90%` coverage; `DONE`-phase reach is the current completion criterion.

## How to resume

- Use the repo venv via [`.venv/bin/python`](../../.venv/bin/python), or run commands through `uv` from the repo root if that is your normal workflow.
- Set `MUJOCO_GL=egl` before running the sim environment.
- To rerun the current policy test, use the existing Wipe bridge entrypoint in [sim/robosuite_bridge/scripted_wipe_policy.py](scripted_wipe_policy.py) and the command pattern documented in [docs/sim_integration_notes.md](../../docs/sim_integration_notes.md).
- The relevant files are [sim/robosuite_bridge/env_wrapper.py](env_wrapper.py), [sim/robosuite_bridge/scripted_wipe_policy.py](scripted_wipe_policy.py), [docs/sim_integration_notes.md](../../docs/sim_integration_notes.md), and this [STATUS.md](STATUS.md).
- Next concrete command to run: implement `collect_demos.py`.