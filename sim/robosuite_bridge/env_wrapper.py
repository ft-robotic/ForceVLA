from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

import robosuite as suite
from robosuite.controllers import load_composite_controller_config


PROMPT = "Wipe the markings off the board."
IMAGE_SIZE = 224


@dataclass
class StepResult:
    obs: dict[str, Any]
    reward: float
    done: bool
    info: dict[str, Any]


class RobosuiteForceVLAEnv:
    """Wraps robosuite Wipe and emits ForceVLA-compatible observations.

    Exposed observation dict keys:
      - image: uint8[224,224,3] from agentview
      - wrist_image: uint8[224,224,3] from robot0_eye_in_hand
      - state: float32[13]
      - prompt: str
    """

    def __init__(
        self,
        *,
        control_freq: int = 30,
        seed: int | None = None,
        horizon: int = 1000,
        has_renderer: bool = False,
        has_offscreen_renderer: bool = True,
    ) -> None:
        controller_config = load_composite_controller_config(robot="Panda")
        # Ensure OSC_POSE is active for Panda arm and use absolute goals in base frame.
        body_parts = controller_config["body_parts"]
        arm_cfg = body_parts["right"] if "right" in body_parts else body_parts["arms"]["right"]
        arm_cfg["type"] = "OSC_POSE"
        arm_cfg["input_type"] = "absolute"
        arm_cfg["input_ref_frame"] = "base"
        self._arm_controller_cfg = arm_cfg
        self._osc_input_type = str(arm_cfg.get("input_type", "delta"))
        output_max = np.asarray(arm_cfg.get("output_max", [0.05, 0.05, 0.05, 0.5, 0.5, 0.5]), dtype=np.float64)
        self._osc_output_max = output_max.reshape(6)

        self.env = suite.make(
            "Wipe",
            robots="Panda",
            controller_configs=controller_config,
            has_renderer=has_renderer,
            has_offscreen_renderer=has_offscreen_renderer,
            use_camera_obs=True,
            use_object_obs=True,
            camera_names=["agentview", "robot0_eye_in_hand"],
            camera_heights=IMAGE_SIZE,
            camera_widths=IMAGE_SIZE,
            control_freq=control_freq,
            horizon=horizon,
            reward_shaping=True,
            seed=seed,
        )
        self.prompt = PROMPT
        self.control_freq = control_freq
        self._last_raw_obs: dict[str, Any] | None = None
        self._last_obs: dict[str, Any] | None = None
        self._max_gripper_opening: float | None = None
        self._base_pos_world: np.ndarray | None = None
        self._r_base_world: np.ndarray | None = None

    def reset(self) -> dict[str, Any]:
        raw_obs = self.env.reset()
        self._last_raw_obs = raw_obs
        self._cache_base_pose_world()
        self._init_gripper_opening(raw_obs)
        obs = self._convert_obs(raw_obs)
        self._last_obs = obs
        return obs

    def step(self, action_7d: np.ndarray) -> tuple[dict[str, Any], float, bool, dict[str, Any]]:
        if self._last_obs is None:
            raise RuntimeError("Call reset() before step().")
        action_7d = np.asarray(action_7d, dtype=np.float32).reshape(7)
        robosuite_action = self._to_controller_action(action_7d, self._last_obs["state"])
        raw_obs, reward, done, info = self.env.step(robosuite_action)
        self._last_raw_obs = raw_obs
        obs = self._convert_obs(raw_obs)
        self._last_obs = obs
        return obs, float(reward), bool(done), info

    def close(self) -> None:
        self.env.close()

    def _convert_obs(self, robosuite_obs: dict[str, Any]) -> dict[str, Any]:
        base_img = self._resize_image(robosuite_obs["agentview_image"])
        wrist_img = self._resize_image(robosuite_obs["robot0_eye_in_hand_image"])
        state = self._build_state(robosuite_obs)
        wipe_centroid_world = np.asarray(robosuite_obs["wipe_centroid"], dtype=np.float64) if "wipe_centroid" in robosuite_obs else None
        wipe_centroid_base = self._world_to_base(wipe_centroid_world) if wipe_centroid_world is not None else None
        gripper_to_wipe_centroid = np.asarray(robosuite_obs["gripper_to_wipe_centroid"], dtype=np.float64)
        task_info = self._build_task_info(robosuite_obs, wipe_centroid_base)
        return {
            "image": base_img,
            "wrist_image": wrist_img,
            "state": state,
            "prompt": self.prompt,
            "wipe_centroid": None if wipe_centroid_base is None else wipe_centroid_base.astype(np.float32),
            "wipe_radius": float(robosuite_obs["wipe_radius"]) if "wipe_radius" in robosuite_obs else 0.0,
            "proportion_wiped": float(robosuite_obs["proportion_wiped"]) if "proportion_wiped" in robosuite_obs else 0.0,
            "gripper_to_wipe_centroid": gripper_to_wipe_centroid.astype(np.float32),
            "task_info": task_info,
            "raw_obs": robosuite_obs,
        }

    def _build_state(self, robosuite_obs: dict[str, Any]) -> np.ndarray:
        eef_pos_world = np.asarray(robosuite_obs["robot0_eef_pos"], dtype=np.float64)
        eef_quat_world_xyzw = np.asarray(robosuite_obs["robot0_eef_quat"], dtype=np.float64)
        eef_force_local, eef_torque_local = self._get_eef_wrench_local(robosuite_obs)

        base_pos_world, r_base_world = self._get_base_pose_world()
        r_world_eef = Rotation.from_quat(eef_quat_world_xyzw)
        r_base_eef = Rotation.from_matrix(r_base_world.T @ r_world_eef.as_matrix())

        # robosuite's eef_pos is in world frame; convert to robot base frame.
        eef_pos_base = r_base_world.T @ (eef_pos_world - base_pos_world)

        # ZYX extrinsic convention in scipy is lowercase "zyx". We store as [roll, pitch, yaw].
        zyx = r_base_eef.as_euler("zyx", degrees=False)
        rpy = np.asarray([zyx[2], zyx[1], zyx[0]], dtype=np.float64)

        gripper_width = self._compute_gripper_width_m(robosuite_obs)

        # Force / torque sensors are attached at the EE; convert from EE frame to robot base frame.
        # We only apply rotation because wrench components are represented at the same EE point.
        force_base = r_base_eef.as_matrix() @ eef_force_local
        torque_base = r_base_eef.as_matrix() @ eef_torque_local

        state = np.concatenate([eef_pos_base, rpy, [gripper_width], force_base, torque_base], axis=0)
        return state.astype(np.float32)

    def _get_eef_wrench_local(self, robosuite_obs: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
        if "robot0_eef_force" in robosuite_obs and "robot0_eef_torque" in robosuite_obs:
            force = np.asarray(robosuite_obs["robot0_eef_force"], dtype=np.float64)
            torque = np.asarray(robosuite_obs["robot0_eef_torque"], dtype=np.float64)
            return force, torque

        # robosuite's Wipe observations in this environment expose F/T through robot properties.
        ee_force = self.env.robots[0].ee_force
        ee_torque = self.env.robots[0].ee_torque
        if "right" not in ee_force or "right" not in ee_torque:
            raise KeyError("Unable to read end-effector force/torque for right arm from robosuite.")
        force = np.asarray(ee_force["right"], dtype=np.float64)
        torque = np.asarray(ee_torque["right"], dtype=np.float64)
        return force, torque

    def _resize_image(self, img: np.ndarray) -> np.ndarray:
        # robosuite camera images are conventionally flipped before policy use in this codebase.
        img = np.ascontiguousarray(img[::-1, ::-1])
        if img.dtype != np.uint8:
            if np.issubdtype(img.dtype, np.floating):
                img = np.clip(img * 255.0, 0, 255).astype(np.uint8)
            else:
                img = img.astype(np.uint8)
        if img.shape[:2] != (IMAGE_SIZE, IMAGE_SIZE):
            img = cv2.resize(img, (IMAGE_SIZE, IMAGE_SIZE), interpolation=cv2.INTER_AREA)
        return img

    def _get_base_pose_world(self) -> tuple[np.ndarray, np.ndarray]:
        if self._base_pos_world is None or self._r_base_world is None:
            self._cache_base_pose_world()
        assert self._base_pos_world is not None and self._r_base_world is not None
        return self._base_pos_world.copy(), self._r_base_world.copy()

    def _cache_base_pose_world(self) -> None:
        robot = self.env.robots[0]
        if getattr(robot, "base_pos", None) is not None and getattr(robot, "base_ori", None) is not None:
            base_pos_world = np.asarray(robot.base_pos, dtype=np.float64)
            base_rot_world = np.asarray(robot.base_ori, dtype=np.float64).reshape(3, 3)
            self._base_pos_world = base_pos_world
            self._r_base_world = base_rot_world
            return
        root_body = self.env.robots[0].robot_model.root_body
        base_pos_world = np.asarray(self.env.sim.data.get_body_xpos(root_body), dtype=np.float64)
        base_rot_world = np.asarray(self.env.sim.data.get_body_xmat(root_body), dtype=np.float64).reshape(3, 3)
        self._base_pos_world = base_pos_world
        self._r_base_world = base_rot_world

    def _world_to_base(self, point_world: np.ndarray) -> np.ndarray:
        base_pos_world, r_base_world = self._get_base_pose_world()
        return r_base_world.T @ (np.asarray(point_world, dtype=np.float64) - base_pos_world)

    def _base_to_world(self, point_base: np.ndarray) -> np.ndarray:
        base_pos_world, r_base_world = self._get_base_pose_world()
        return r_base_world @ np.asarray(point_base, dtype=np.float64) + base_pos_world

    def _build_task_info(self, robosuite_obs: dict[str, Any], wipe_centroid_base: np.ndarray | None) -> dict[str, Any]:
        table_offset_world = np.asarray(getattr(self.env, "table_offset", np.array([0.15, 0.0, 0.9])), dtype=np.float64)
        table_size = np.asarray(getattr(self.env, "table_full_size", np.array([0.5, 0.8, 0.05])), dtype=np.float64)
        coverage = float(getattr(self.env, "coverage_factor", 0.6))
        board_center_base = self._world_to_base(table_offset_world)
        board_surface_z_base = float(board_center_base[2])
        board_half_extents = np.asarray(
            [0.5 * table_size[0] * coverage, 0.5 * table_size[1] * coverage], dtype=np.float32
        )
        return {
            "board_center_base": board_center_base.astype(np.float32),
            "board_half_extents": board_half_extents,
            "board_surface_z_base": board_surface_z_base,
            "wipe_centroid_base": None if wipe_centroid_base is None else wipe_centroid_base.astype(np.float32),
            "proportion_wiped": float(robosuite_obs.get("proportion_wiped", 0.0)),
        }

    def _init_gripper_opening(self, robosuite_obs: dict[str, Any]) -> None:
        qpos = np.asarray(robosuite_obs["robot0_gripper_qpos"], dtype=np.float64).reshape(-1)
        # Choice documented: width is modeled as sum of finger joint openings (meters).
        self._max_gripper_opening = float(np.sum(qpos))

    def _compute_gripper_width_m(self, robosuite_obs: dict[str, Any]) -> float:
        qpos = np.asarray(robosuite_obs["robot0_gripper_qpos"], dtype=np.float64).reshape(-1)
        width = float(np.sum(qpos))
        if self._max_gripper_opening is not None:
            width = float(np.clip(width, 0.0, self._max_gripper_opening))
        return width

    def _to_controller_action(self, action_abs_7d: np.ndarray, current_state_13d: np.ndarray) -> np.ndarray:
        if self._osc_input_type == "absolute":
            return self._absolute_to_osc_absolute_action(action_abs_7d)
        return self._absolute_to_osc_delta_action(action_abs_7d, current_state_13d)

    def _absolute_to_osc_absolute_action(self, action_abs_7d: np.ndarray) -> np.ndarray:
        target_pos = np.asarray(action_abs_7d[:3], dtype=np.float64)
        target_rpy = np.asarray(action_abs_7d[3:6], dtype=np.float64)
        # OSC absolute orientation is axis-angle in controller frame.
        target_rotvec = Rotation.from_euler(
            "zyx", [target_rpy[2], target_rpy[1], target_rpy[0]], degrees=False
        ).as_rotvec()
        if self.env.action_dim == 6:
            return np.concatenate([target_pos, target_rotvec], axis=0).astype(np.float32)
        target_grip_width = float(action_abs_7d[6])
        gripper_cmd = self._gripper_width_to_cmd(target_grip_width)
        return np.concatenate([target_pos, target_rotvec, [gripper_cmd]], axis=0).astype(np.float32)

    def _absolute_to_osc_delta_action(self, action_abs_7d: np.ndarray, current_state_13d: np.ndarray) -> np.ndarray:
        target_pos = np.asarray(action_abs_7d[:3], dtype=np.float64)
        target_rpy = np.asarray(action_abs_7d[3:6], dtype=np.float64)
        target_grip_width = float(action_abs_7d[6])

        cur_pos = np.asarray(current_state_13d[:3], dtype=np.float64)
        cur_rpy = np.asarray(current_state_13d[3:6], dtype=np.float64)

        delta_pos = target_pos - cur_pos
        r_cur = Rotation.from_euler("zyx", [cur_rpy[2], cur_rpy[1], cur_rpy[0]], degrees=False)
        r_tgt = Rotation.from_euler("zyx", [target_rpy[2], target_rpy[1], target_rpy[0]], degrees=False)
        delta_rotvec = (r_tgt * r_cur.inv()).as_rotvec()

        # Default OSC_POSE controller limits in robosuite config.
        scale = np.maximum(self._osc_output_max, 1e-8)
        delta_pos = np.clip(delta_pos / scale[:3], -1.0, 1.0)
        delta_rotvec = np.clip(delta_rotvec / scale[3:6], -1.0, 1.0)

        if self.env.action_dim == 6:
            return np.concatenate([delta_pos, delta_rotvec], axis=0).astype(np.float32)

        gripper_cmd = self._gripper_width_to_cmd(target_grip_width)
        return np.concatenate([delta_pos, delta_rotvec, [gripper_cmd]], axis=0).astype(np.float32)

    def _gripper_width_to_cmd(self, target_width_m: float) -> float:
        if self._max_gripper_opening is None or self._max_gripper_opening <= 1e-6:
            return -1.0
        target_width_m = float(np.clip(target_width_m, 0.0, self._max_gripper_opening))
        # Map width to GRIP command range [-1, 1], where -1 is close and +1 is open.
        normalized = target_width_m / self._max_gripper_opening
        return float(np.clip(2.0 * normalized - 1.0, -1.0, 1.0))
