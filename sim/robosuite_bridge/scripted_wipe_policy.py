from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass
class PolicyState:
    phase: str = "APPROACH"
    contact_steps: int = 0
    wipe_index: int = 0
    wipe_steps: int = 0
    lift_steps: int = 0


class ScriptedWipePolicy:
    PHASES = ["APPROACH", "DESCEND", "WIPE", "LIFT", "DONE"]

    def __init__(
        self,
        *,
        contact_force_threshold: float = 3.0,
        target_wipe_force: float = 8.0,
        approach_height: float = 0.10,
        wipe_z: float = 0.0,
        raster_x_range: tuple[float, float] = (0.33, 0.55),
        raster_y_range: tuple[float, float] = (-0.20, 0.20),
        raster_spacing: float = 0.02,
        waypoint_tol_xy: float = 0.015,
    ) -> None:
        self.wiping_rpy = np.array([np.pi, 0.0, 0.0], dtype=np.float32)
        self.state = PolicyState()
        self.phase = "APPROACH"
        self.contact_force_threshold = float(contact_force_threshold)
        self.target_wipe_force = float(target_wipe_force)
        self.approach_height = float(approach_height)
        self.wipe_z = float(wipe_z)
        self.raster_x_range = (float(raster_x_range[0]), float(raster_x_range[1]))
        self.raster_y_range = (float(raster_y_range[0]), float(raster_y_range[1]))
        self.raster_spacing = float(raster_spacing)
        self.waypoint_tol_xy = float(waypoint_tol_xy)
        self.waypoints: list[np.ndarray] = []
        self.wp_idx = 0
        self.descend_steps = 0
        self._wipe_step_counter = 0
        self._wipe_log_stride = 20
        self.fallback_used = False
        self._board_surface_z: float | None = None
        self._wipe_z_cmd: float = float(wipe_z)

    def reset(self, obs: dict[str, Any]) -> None:
        self.state = PolicyState()
        self.phase = "APPROACH"
        self.descend_steps = 0
        self.wp_idx = 0
        self._wipe_step_counter = 0
        self.waypoints = self._build_raster(obs)

    def act(self, obs: dict[str, Any]) -> np.ndarray:
        state = np.asarray(obs["state"], dtype=np.float32)
        pos = state[:3]
        gripper = float(state[6])
        fz = float(state[9])
        task_info = obs.get("task_info", {})
        proportion_wiped = float(task_info.get("proportion_wiped", 0.0))
        board_surface_z = self._board_surface_z if self._board_surface_z is not None else float(pos[2] - 0.1)
        approach_z = board_surface_z + self.approach_height
        lift_z = board_surface_z + 0.08

        if not self.waypoints:
            self.reset(obs)

        if self.phase == "APPROACH":
            first_xy = self.waypoints[0][:2]
            target = np.array([first_xy[0], first_xy[1], approach_z], dtype=np.float32)
            if np.linalg.norm(pos[:2] - first_xy) < 0.02 and abs(float(pos[2] - approach_z)) < 0.01:
                self.phase = "DESCEND"
                self.state.phase = self.phase
            return self._compose_action(target, gripper)

        if self.phase == "DESCEND":
            self.descend_steps += 1
            target = np.array([pos[0], pos[1], self._wipe_z_cmd], dtype=np.float32)
            if abs(fz) >= self.contact_force_threshold:
                self.phase = "WIPE"
                self.state.phase = self.phase
                return self._compose_action(target, gripper)
            if self.descend_steps >= 50:
                print("[ScriptedWipePolicy] WARN: no contact in DESCEND after 50 steps; transitioning to WIPE.")
                self.phase = "WIPE"
                self.state.phase = self.phase
            return self._compose_action(target, gripper)

        if self.phase == "WIPE":
            if self.wp_idx >= len(self.waypoints) or proportion_wiped > 0.9:
                self.phase = "LIFT"
                self.state.phase = self.phase
                target = np.array([pos[0], pos[1], lift_z], dtype=np.float32)
                return self._compose_action(target, gripper)

            wp = self.waypoints[self.wp_idx]
            current_xy = pos[:2]
            target_xy = wp[:2]
            dist = float(np.linalg.norm(current_xy - target_xy))
            if self._log_every_n_steps(self._wipe_log_stride):
                print(
                    f"  WIPE wp={self.wp_idx}/{len(self.waypoints)} "
                    f"target_xy={target_xy} current_xy={current_xy} "
                    f"dist={dist:.3f} fz={fz:.2f}"
                )

            target = np.array([wp[0], wp[1], self._wipe_z_cmd], dtype=np.float32)
            if dist < self.waypoint_tol_xy:
                self.wp_idx += 1
            self.state.wipe_steps += 1
            self.state.wipe_index = self.wp_idx
            return self._compose_action(target, gripper)

        if self.phase == "LIFT":
            self.state.lift_steps += 1
            target = np.array([pos[0], pos[1], lift_z], dtype=np.float32)
            if abs(float(pos[2] - lift_z)) < 0.01:
                self.phase = "DONE"
                self.state.phase = self.phase
            return self._compose_action(target, gripper)

        # DONE: hold current pose
        hold = np.array([pos[0], pos[1], pos[2]], dtype=np.float32)
        self.state.phase = self.phase
        return self._compose_action(hold, gripper)

    def _compose_action(self, target_pos: np.ndarray, gripper: float) -> np.ndarray:
        action = np.zeros(7, dtype=np.float32)
        action[:3] = target_pos.astype(np.float32)
        action[3:6] = self.wiping_rpy
        action[6] = float(gripper)
        return action

    def _build_raster(self, obs: dict[str, Any]) -> list[np.ndarray]:
        task_info = obs.get("task_info", {})
        self.fallback_used = False
        ws_x_min, ws_x_max = self.raster_x_range
        ws_y_min, ws_y_max = self.raster_y_range

        if "board_center_base" in task_info and "board_half_extents" in task_info:
            center = np.asarray(task_info["board_center_base"], dtype=np.float32)
            half = np.asarray(task_info["board_half_extents"], dtype=np.float32)
            self._board_surface_z = float(task_info.get("board_surface_z_base", obs["state"][2] - 0.1))
            self._wipe_z_cmd = self._board_surface_z + 0.001
            dirt_positions = None
            if "dirt_positions" in task_info:
                dirt_positions = np.asarray(task_info["dirt_positions"], dtype=np.float32)
            elif "markers_pos" in task_info:
                dirt_positions = np.asarray(task_info["markers_pos"], dtype=np.float32)

            if dirt_positions is not None and dirt_positions.size > 0:
                x_min = float(dirt_positions[:, 0].min() - 0.03)
                x_max = float(dirt_positions[:, 0].max() + 0.03)
                y_min = float(dirt_positions[:, 1].min() - 0.03)
                y_max = float(dirt_positions[:, 1].max() + 0.03)
            elif "wipe_centroid_base" in task_info:
                centroid = np.asarray(task_info["wipe_centroid_base"], dtype=np.float32)
                # Without marker cloud, center a tighter sweep around current dirt centroid.
                x_half = min(float(half[0]), 0.08)
                y_half = min(float(half[1]), 0.10)
                x_min = float(centroid[0] - x_half)
                x_max = float(centroid[0] + x_half)
                y_min = float(centroid[1] - y_half)
                y_max = float(centroid[1] + y_half)
            else:
                x_min = float(center[0] - half[0])
                x_max = float(center[0] + half[0])
                y_min = float(center[1] - half[1])
                y_max = float(center[1] + half[1])
        else:
            self.fallback_used = True
            self._board_surface_z = float(obs["state"][2] - self.approach_height)
            self._wipe_z_cmd = self.wipe_z
            x_min, x_max = ws_x_min, ws_x_max
            y_min, y_max = ws_y_min, ws_y_max

        x_min = max(ws_x_min, x_min)
        x_max = min(ws_x_max, x_max)
        y_min = max(ws_y_min, y_min)
        y_max = min(ws_y_max, y_max)

        xs = np.arange(x_min, x_max + 1e-9, self.raster_spacing, dtype=np.float32)
        points: list[np.ndarray] = []
        for i, x in enumerate(xs):
            if i % 2 == 0:
                ys = np.arange(y_min, y_max + 1e-9, self.raster_spacing, dtype=np.float32)
            else:
                ys = np.arange(y_max, y_min - 1e-9, -self.raster_spacing, dtype=np.float32)
            for y in ys:
                points.append(np.array([x, y, self._wipe_z_cmd], dtype=np.float32))
        return points

    def _log_every_n_steps(self, n: int) -> bool:
        self._wipe_step_counter += 1
        return self._wipe_step_counter % n == 0
