# Robosuite ForceVLA bridge

## Sim assumptions and known gaps

**Euler convention.** The wrapper uses scipy `as_euler("zyx")` (ZYX extrinsic) and stores orientation in state/action as `[roll, pitch, yaw]` by reordering `[yaw, pitch, roll] -> [roll, pitch, yaw]`. This is internally consistent in the sim bridge, but the exact Flexiv logging convention in the real dataset is not explicitly documented in this repo; verify against real samples before attempting sim-to-real transfer.

**Wrench frame.** Robosuite/MuJoCo force-torque sensors for Wipe are defined on an EE site (`ft_frame`) and reported in that local sensor frame. The wrapper rotates this wrench into robot base frame so ForceVLA state `[7:13]` matches the expected `f_ext_base_frame` convention.

**Robosuite observation fallback.** In the robosuite version used here, `robot0_eef_force` / `robot0_eef_torque` are not present in the environment observation dict for Wipe, so the wrapper reads `env.robots[0].ee_force` / `env.robots[0].ee_torque` instead. This is version-coupled behavior and may need to be updated when robosuite is upgraded.

**Gripper dimension in Wipe.** Wipe uses a rigid wiping end-effector with no active gripper DoF, so the environment effectively ignores the 7th action dimension. The bridge still keeps a 7D `xyz + rpy + gripper` API and 13D ForceVLA state layout for compatibility, with gripper width in state effectively constant in this task.
