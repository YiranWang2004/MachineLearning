"""Shared G1 and Q1 curriculum from envs/readme.md. Apply once to a fresh YAML config."""

# The T1 notes specify only the endpoints for sole yaw. The two intermediate
# values are G1 presets. Stage 3d corresponds to the second "3" in the notes.
SOLE_SIGMAS = {"3a": 0.5, "3b": 0.25, "3c": 0.1}
KICK_STAGES = ("1", "2", *SOLE_SIGMAS, "3d", "4a", "4b", "5", "6a", "6b")
KICK_SIGMAS = (0.25, 0.2, 0.15, 0.1, 0.05)


def apply_g1_stage(cfg, stage, kick_sigma=None):
    task = cfg["basic"]["task"]
    is_kick = task in ("G1_Ball", "Q1_Ball")
    if kick_sigma is not None and (not is_kick or stage not in ("5", "6a", "6b")):
        raise ValueError("--kick_sigma requires a kick task at stage 5, 6a or 6b")
    if stage is None:
        return
    if task in ("G1", "G1_History_Walk_V2", "Q1", "Q1_WalkForKick") and stage in ("1", "2"):
        cfg["rewards"]["use_swing_reward_scaling"] = stage == "2"
        return
    if not is_kick or stage not in KICK_STAGES:
        raise ValueError(f"Unsupported stage {stage} for {task}")

    algorithm = cfg["algorithm"]
    commands = cfg["commands"]
    scales = cfg["rewards"]["scales"]
    ball = cfg["rewards"]["ball_parameters"]
    if stage == "1":
        return

    ball.update(
        target_sole_yaw_angle=1.5705,
        disable_sole_yaw_direction_penalty=True,
        disable_deviation_flag=False,
    )
    scales["ball_sole_yaw"] = 25
    for axis in ("x", "y"):
        cfg["noise"][f"ball_pos_noise_{axis}"]["range"][0] = 0.03
    if stage == "2":
        return

    scales.update(ball_walk_speed=1, ball_sole_yaw=15)
    algorithm["entropy_range"].update(min=-15, max=-14)
    algorithm["learning_rate_range"]["min"] = 1e-5
    ball["target_sole_yaw_sigma"] = SOLE_SIGMAS.get(stage, 0.1)
    if stage in SOLE_SIGMAS:
        return

    ball.update(disable_sole_yaw_direction_penalty=False, kick_direction_negative_factor=3.0)
    scales.update(ball_sole_yaw=5, ball_walk_target_overshoot=-10, feet_swing=0.75)
    if stage == "3d":
        return

    sigma = 0.75 if stage == "4a" else 0.5
    ball.update(kick_direction_sigma_range=sigma, kick_direction_sigma_just_hit=sigma)
    if stage in ("4a", "4b"):
        return

    scales["ball_sole_yaw"] = 0
    ball["kick_direction_sigma_range"] = kick_sigma if kick_sigma is not None else 0.2
    algorithm["desired_kl"] = 0.003
    algorithm["entropy_range"].update(min=-16.6, max=-16.5)
    commands["random_ball_distance_reset"] = 0.0005
    if stage == "5":
        return

    # Introduce the final disturbances at 10% of their target probabilities.
    fraction = 0.1 if stage == "6a" else 1.0
    commands.update(
        random_ball_reset=[p * fraction for p in (0.01, 0.02, 0.02)],
        reset_ball_request=0.005 * fraction,
        add_ball_vel=0.001 * fraction,
        add_ball_vel_in_direction=0.001 * fraction,
    )
    scales.update(ball_kick_direction=5.0, ball_walk_speed=0.75)
    ball["heavy_ball"] = 0.0001 * fraction
    if stage == "6b":
        ball.update(kick_pose_increase_value=0.2, ball_distance_offset=0.7 if task == "Q1_Ball" else 0.83, ball_rotation_offset=0.2)
