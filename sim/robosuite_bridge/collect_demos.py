"""Collect demonstration episodes using the scripted wipe policy.

Usage:
    python -m sim.robosuite_bridge.collect_demos \
        --num-demos 50 --output-dir data/wipe_sim_demos --seed 0 --task Wipe
"""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import numpy as np

from sim.robosuite_bridge.env_wrapper import RobosuiteForceVLAEnv
from sim.robosuite_bridge.scripted_wipe_policy import ScriptedWipePolicy

EPISODE_STEP_CAP = 3000
PEAK_FZ_THRESHOLD = 5.0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Collect scripted wipe demonstrations.")
    parser.add_argument("--num-demos", type=int, default=50)
    parser.add_argument("--output-dir", type=str, default="data/wipe_sim_demos")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--task", type=str, default="Wipe")
    return parser.parse_args()


def run_episode(seed: int) -> dict:
    """Run one episode, return trajectory data and metadata."""
    env = RobosuiteForceVLAEnv(seed=seed, horizon=EPISODE_STEP_CAP)
    policy = ScriptedWipePolicy()
    try:
        obs = env.reset()
        policy.reset(obs)

        images, wrist_images, states, actions = [], [], [], []
        peak_fz = 0.0
        peak_fxy = 0.0

        images.append(obs["image"])
        wrist_images.append(obs["wrist_image"])
        states.append(obs["state"])

        for step_i in range(EPISODE_STEP_CAP):
            action = policy.act(obs)
            obs, reward, done, info = env.step(action)

            images.append(obs["image"])
            wrist_images.append(obs["wrist_image"])
            states.append(obs["state"])
            actions.append(action)

            ft = obs["state"][7:13]
            fz_abs = float(np.abs(ft[2]))
            fxy = float(np.linalg.norm(ft[:2]))
            peak_fz = max(peak_fz, fz_abs)
            peak_fxy = max(peak_fxy, fxy)

            if policy.phase == "DONE":
                break

        proportion_wiped = float(obs.get("proportion_wiped", 0.0))
        reached_done = policy.phase == "DONE"
        success = reached_done and peak_fz >= PEAK_FZ_THRESHOLD
        num_steps = len(actions)

        reason = ""
        if not reached_done:
            reason = f"phase={policy.phase}"
        elif peak_fz < PEAK_FZ_THRESHOLD:
            reason = f"peak_fz={peak_fz:.2f}<{PEAK_FZ_THRESHOLD}"

        return {
            "images": np.stack(images[: num_steps + 1], axis=0),
            "wrist_images": np.stack(wrist_images[: num_steps + 1], axis=0),
            "states": np.stack(states[: num_steps + 1], axis=0),
            "actions": np.stack(actions, axis=0),
            "prompt": env.prompt,
            "success": success,
            "num_steps": num_steps,
            "proportion_wiped": proportion_wiped,
            "peak_fz": peak_fz,
            "peak_fxy": peak_fxy,
            "reason": reason,
        }
    finally:
        env.close()


def save_episode(out_dir: Path, idx: int, ep: dict) -> Path:
    path = out_dir / f"episode_{idx:04d}.npz"
    np.savez_compressed(
        path,
        images=ep["images"],
        wrist_images=ep["wrist_images"],
        states=ep["states"],
        actions=ep["actions"],
        prompt=np.array(ep["prompt"], dtype=object),
    )
    return path


def format_summary(
    collected: int,
    attempted: int,
    ep_lengths: list[int],
    peak_fzs: list[float],
    peak_fxys: list[float],
    proportions: list[float],
    wall_time: float,
) -> str:
    lines = [
        "=" * 60,
        "Collection Summary",
        "=" * 60,
        f"Successful / Attempted: {collected} / {attempted}",
    ]
    if ep_lengths:
        arr = np.array(ep_lengths)
        lines.append(f"Episode length (steps): mean={arr.mean():.1f}  min={arr.min()}  max={arr.max()}")
        fz = np.array(peak_fzs)
        lines.append(f"Peak |fz| (N):  min={fz.min():.2f}  median={np.median(fz):.2f}  max={fz.max():.2f}")
        fxy = np.array(peak_fxys)
        lines.append(f"Peak |fxy| (N): min={fxy.min():.2f}  median={np.median(fxy):.2f}  max={fxy.max():.2f}")
        pw = np.array(proportions)
        lines.append(f"Proportion wiped: min={pw.min():.3f}  mean={pw.mean():.3f}  max={pw.max():.3f}")
    lines.append(f"Wall time: {wall_time:.1f}s")
    lines.append("=" * 60)
    return "\n".join(lines)


def main() -> None:
    args = parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    max_attempts = 3 * args.num_demos
    collected = 0
    attempted = 0
    seed = args.seed

    ep_lengths: list[int] = []
    peak_fzs: list[float] = []
    peak_fxys: list[float] = []
    proportions: list[float] = []

    t0 = time.time()

    while collected < args.num_demos and attempted < max_attempts:
        try:
            ep = run_episode(seed)
        except Exception as exc:
            attempted += 1
            print(f"[{attempted:3d}] seed={seed:4d}  FAIL  (exception: {exc})")
            seed += 1
            continue
        attempted += 1
        status = "OK" if ep["success"] else "FAIL"
        print(
            f"[{attempted:3d}] seed={seed:4d}  {status}  "
            f"wiped={ep['proportion_wiped']:.3f}  peak_fz={ep['peak_fz']:.2f}  "
            f"steps={ep['num_steps']}"
            + (f"  reason={ep['reason']}" if ep["reason"] else "")
        )

        if ep["success"]:
            path = save_episode(out_dir, collected, ep)
            collected += 1
            ep_lengths.append(ep["num_steps"])
            peak_fzs.append(ep["peak_fz"])
            peak_fxys.append(ep["peak_fxy"])
            proportions.append(ep["proportion_wiped"])
            size_mb = path.stat().st_size / 1e6
            print(f"       -> saved {path.name} ({size_mb:.1f} MB)")

        seed += 1

    wall_time = time.time() - t0

    if collected < args.num_demos:
        print(
            f"\nWARNING: only collected {collected}/{args.num_demos} demos "
            f"after {max_attempts} attempts."
        )

    summary = format_summary(collected, attempted, ep_lengths, peak_fzs, peak_fxys, proportions, wall_time)
    print(f"\n{summary}")

    summary_path = out_dir / "collection_summary.txt"
    summary_path.write_text(summary + "\n")
    print(f"Summary written to {summary_path}")


if __name__ == "__main__":
    main()
