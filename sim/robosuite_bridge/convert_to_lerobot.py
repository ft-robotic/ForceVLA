"""Convert .npz demonstration episodes to a LeRobot dataset.

Produces a dataset compatible with LeRobotForcevlaDataConfig:
  observation.image   – uint8 [224, 224, 3]
  observation.wrist_image – uint8 [224, 224, 3]
  observation.state   – float32 [13]
  action              – float32 [7]
  task                – str (via LeRobot task metadata)

Usage:
    python -m sim.robosuite_bridge.convert_to_lerobot \
        --input-dir data/wipe_sim_demos \
        --output-dir data_lerobot/robosuite_wipe_sim \
        --task-string "Wipe the markings off the board."
"""

from __future__ import annotations

import argparse
import gc
import json
import shutil
from pathlib import Path

import numpy as np
from lerobot.common.datasets.lerobot_dataset import LeRobotDataset


FEATURES = {
    "observation.image": {
        "dtype": "image",
        "shape": (224, 224, 3),
        "names": ["height", "width", "channel"],
    },
    "observation.wrist_image": {
        "dtype": "image",
        "shape": (224, 224, 3),
        "names": ["height", "width", "channel"],
    },
    "observation.state": {
        "dtype": "float32",
        "shape": (13,),
        "names": {
            "axes": ["channels"],
            "channels": [
                "current_eef_pose",
                "current_eef_pose",
                "current_eef_pose",
                "current_eef_pose",
                "current_eef_pose",
                "current_eef_pose",
                "gripper_width",
                "f_ext_base_frame",
                "f_ext_base_frame",
                "f_ext_base_frame",
                "f_ext_base_frame",
                "f_ext_base_frame",
                "f_ext_base_frame",
            ],
        },
    },
    "action": {
        "dtype": "float32",
        "shape": (7,),
        "names": {
            "axes": ["channels"],
            "channels": [
                "target_eef_pose",
                "target_eef_pose",
                "target_eef_pose",
                "target_eef_pose",
                "target_eef_pose",
                "target_eef_pose",
                "target_gripper_width",
            ],
        },
    },
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Convert .npz demos to LeRobot dataset.")
    parser.add_argument("--input-dir", type=str, default="data/wipe_sim_demos")
    parser.add_argument("--output-dir", type=str, default="data_lerobot/robosuite_wipe_sim")
    parser.add_argument("--repo-id", type=str, default="robosuite_wipe_sim")
    parser.add_argument("--task-string", type=str, default="Wipe the markings off the board.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)

    npz_files = sorted(input_dir.glob("episode_*.npz"))
    if not npz_files:
        raise FileNotFoundError(f"No episode_*.npz files found in {input_dir}")
    print(f"Found {len(npz_files)} episode files in {input_dir}")

    if output_dir.exists():
        print(f"Removing existing output directory: {output_dir}")
        shutil.rmtree(output_dir)

    dataset = LeRobotDataset.create(
        repo_id=args.repo_id,
        fps=30,
        root=str(output_dir),
        robot_type="panda",
        features=FEATURES,
        use_videos=False,
    )

    total_frames = 0
    for episode_idx, npz_path in enumerate(npz_files):
        ep = np.load(npz_path, allow_pickle=True)
        T = ep["actions"].shape[0]
        print(f"  Episode {episode_idx:3d}: {npz_path.name}  T={T} frames")

        for t in range(T):
            dataset.add_frame({
                "observation.image": ep["images"][t],
                "observation.wrist_image": ep["wrist_images"][t],
                "observation.state": ep["states"][t].astype(np.float32),
                "action": ep["actions"][t].astype(np.float32),
                "task": args.task_string,
            })
        dataset.save_episode()
        total_frames += T

        # Release accumulated in-memory Arrow table to avoid OOM.
        # Each episode's parquet is already written to disk by save_episode.
        dataset.hf_dataset = dataset.create_hf_dataset()
        gc.collect()

    print(f"\nConversion complete.")
    print(f"  Episodes: {len(npz_files)}")
    print(f"  Total frames: {total_frames}")

    info_path = output_dir / "meta" / "info.json"
    if info_path.exists():
        info = json.loads(info_path.read_text())
        print(f"\nGenerated info.json:")
        print(json.dumps(info, indent=2))
    else:
        print(f"\nWARNING: {info_path} not found")

    print("\n--- Load-back verification ---")
    ds = LeRobotDataset(args.repo_id, root=str(output_dir))
    print(f"num_episodes: {ds.num_episodes}")
    print(f"num_frames:   {ds.num_frames}")
    sample = ds[0]
    print(f"first frame keys: {sorted(sample.keys())}")
    print(f"  observation.state shape: {sample['observation.state'].shape}")
    print(f"  observation.image shape: {sample['observation.image'].shape}")
    print(f"  observation.wrist_image shape: {sample['observation.wrist_image'].shape}")
    print(f"  action shape: {sample['action'].shape}")
    print(f"  task_index: {sample['task_index']}")
    print("Load-back verification passed.")


if __name__ == "__main__":
    main()
