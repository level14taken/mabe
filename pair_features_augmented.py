%%writefile pair_features.py
import numpy as np
import pandas as pd
import polars as pl
import itertools

BODY_PARTS = [
    "ear_left",
    "ear_right",
    "nose",
    "neck",
    "body_center",
    "lateral_left",
    "lateral_right",
    "hip_left",
    "hip_right",
    "tail_base",
    "tail_tip",
]

# ==================== FPS-AWARE SCALING ====================
def _scale(n_frames_at_30fps, fps, ref=30.0):
    """Scale a frame count defined at 30 fps to the current video's fps."""
    return max(1, int(round(n_frames_at_30fps * float(fps) / ref)))

def _scale_signed(n_frames_at_30fps, fps, ref=30.0):
    """Signed version of _scale for forward/backward shifts."""
    if n_frames_at_30fps == 0:
        return 0
    s = 1 if n_frames_at_30fps > 0 else -1
    mag = max(1, int(round(abs(n_frames_at_30fps) * float(fps) / ref)))
    return s * mag

# ==================== INTERACTION FEATURES ====================
def add_interaction_features(df, agent_x, agent_y, target_x, target_y, fps):
    """Social interaction features - leading, following, chase."""
    # Relative position
    rel_x = agent_x - target_x
    rel_y = agent_y - target_y
    rel_dist = (rel_x.pow(2) + rel_y.pow(2)).sqrt()

    # Velocities
    A_vx = agent_x.diff()
    A_vy = agent_y.diff()
    B_vx = target_x.diff()
    B_vy = target_y.diff()

    # Leading indicators (dot product of velocity with relative position)
    A_lead = (A_vx * rel_x + A_vy * rel_y) / ((A_vx.pow(2) + A_vy.pow(2)).sqrt() * rel_dist + 1e-6)
    B_lead = (B_vx * (-rel_x) + B_vy * (-rel_y)) / ((B_vx.pow(2) + B_vy.pow(2)).sqrt() * rel_dist + 1e-6)

    for window in [30, 60]:
        ws = _scale(window, fps)
        df = df.with_columns([
            A_lead.rolling_mean(window_size=ws, min_samples=max(1, ws // 6), center=True)
            .alias(f'agent__lead_{window}'),
            B_lead.rolling_mean(window_size=ws, min_samples=max(1, ws // 6), center=True)
            .alias(f'target__lead_{window}')
        ])

    # Approach (negative of distance change)
    approach = -rel_dist.diff()

    # Chase indicator (approach weighted by target leading)
    chase = approach * B_lead
    w = 30
    ws = _scale(w, fps)
    df = df.with_columns(
        chase.rolling_mean(window_size=ws, min_samples=max(1, ws // 6), center=True)
        .alias(f'chase_{w}')
    )

    # Speed correlation between mice
    for window in [60, 120]:
        ws = _scale(window, fps)
        A_sp = (A_vx.pow(2) + A_vy.pow(2)).sqrt()
        B_sp = (B_vx.pow(2) + B_vy.pow(2)).sqrt()

        # Manual correlation calculation
        A_mean = A_sp.rolling_mean(window_size=ws, min_samples=max(1, ws // 6), center=True)
        B_mean = B_sp.rolling_mean(window_size=ws, min_samples=max(1, ws // 6), center=True)
        A_std = A_sp.rolling_std(window_size=ws, min_samples=max(1, ws // 6), center=True)
        B_std = B_sp.rolling_std(window_size=ws, min_samples=max(1, ws // 6), center=True)

        cov = ((A_sp - A_mean) * (B_sp - B_mean)).rolling_mean(window_size=ws, min_samples=max(1, ws // 6), center=True)
        corr = cov / ((A_std * B_std) + 1e-6)

        df = df.with_columns(
            corr.alias(f'sp_cor{window}')
        )

    return df

def add_facing_features(df, agent_nose_x, agent_nose_y, agent_tail_x, agent_tail_y,
                        target_nose_x, target_nose_y, target_tail_x, target_tail_y,
                        agent_body_x, agent_body_y, target_body_x, target_body_y, fps):
    """Facing direction features - is agent facing target?"""

    # Agent direction (nose - tail)
    A_dir_x = agent_nose_x - agent_tail_x
    A_dir_y = agent_nose_y - agent_tail_y
    A_mag = (A_dir_x.pow(2) + A_dir_y.pow(2)).sqrt() + 1e-6

    # Target direction
    B_dir_x = target_nose_x - target_tail_x
    B_dir_y = target_nose_y - target_tail_y
    B_mag = (B_dir_x.pow(2) + B_dir_y.pow(2)).sqrt() + 1e-6

    # Vector from agent to target
    ABx = target_body_x - agent_body_x
    ABy = target_body_y - agent_body_y
    AB_mag = (ABx.pow(2) + ABy.pow(2)).sqrt() + 1e-6

    # Dot product (cos of angle) - is agent facing target?
    A_face_B = ((A_dir_x / A_mag) * (ABx / AB_mag) + (A_dir_y / A_mag) * (ABy / AB_mag))

    # Is target facing agent?
    BAx = -ABx
    BAy = -ABy
    B_face_A = ((B_dir_x / B_mag) * (BAx / AB_mag) + (B_dir_y / B_mag) * (BAy / AB_mag))

    ws = _scale(30, fps)
    df = df.with_columns([
        A_face_B.rolling_mean(window_size=ws, min_samples=1, center=True).alias('agent__face_target'),
        B_face_A.rolling_mean(window_size=ws, min_samples=1, center=True).alias('target__face_agent')
    ])

    return df

def add_curvature_features(df, center_x, center_y, fps, prefix):
    """Trajectory curvature features."""
    vel_x = center_x.diff()
    vel_y = center_y.diff()

    acc_x = vel_x.diff()
    acc_y = vel_y.diff()

    cross_prod = vel_x * acc_y - vel_y * acc_x
    vel_mag = (vel_x.pow(2) + vel_y.pow(2)).sqrt()
    curvature = cross_prod.abs() / (vel_mag.pow(3) + 1e-6)

    for w in [30, 60]:
        ws = _scale(w, fps)
        df = df.with_columns(
            curvature.rolling_mean(window_size=ws, min_samples=max(1, ws // 6), center=True)
            .alias(f'{prefix}__curv_mean_{w}')
        )

    angle = pl.arctan2(vel_y,vel_x)
    angle_change = angle.diff().abs()
    w = 30
    ws = _scale(w, fps)
    df = df.with_columns(
        angle_change.rolling_sum(window_size=ws, min_samples=max(1, ws // 6), center=True)
        .alias(f'{prefix}__turn_rate_{w}')
    )

    return df

def add_multiscale_features(df, center_x, center_y, fps, prefix):
    """Multi-scale temporal features."""
    speed = ((center_x.diff().pow(2) + center_y.diff().pow(2)).sqrt()) * float(fps)

    scales = [10, 40, 160]
    for scale in scales:
        ws = _scale(scale, fps)
        df = df.with_columns([
            speed.rolling_mean(window_size=ws, min_samples=max(1, ws // 4), center=True)
            .alias(f'{prefix}__sp_m{scale}'),
            speed.rolling_std(window_size=ws, min_samples=max(1, ws // 4), center=True)
            .alias(f'{prefix}__sp_s{scale}')
        ])

    if f'{prefix}__sp_m{scales[0]}' in df.columns and f'{prefix}__sp_m{scales[-1]}' in df.columns:
        df = df.with_columns(
            (pl.col(f'{prefix}__sp_m{scales[0]}') / (pl.col(f'{prefix}__sp_m{scales[-1]}') + 1e-6))
            .alias(f'{prefix}__sp_ratio')
        )

    return df

def add_state_features(df, center_x, center_y, fps, prefix):
    """Behavioral state transitions - FULL VERSION."""
    speed = ((center_x.diff().pow(2) + center_y.diff().pow(2)).sqrt()) * float(fps)
    w_ma = _scale(15, fps)
    speed_ma = speed.rolling_mean(window_size=w_ma, min_samples=max(1, w_ma // 3), center=True)

    bins = [0.5 * fps, 2.0 * fps, 5.0 * fps]
    state_0 = speed_ma <= bins[0]
    state_1 = (speed_ma > bins[0]) & (speed_ma <= bins[1])
    state_2 = (speed_ma > bins[1]) & (speed_ma <= bins[2])
    state_3 = speed_ma > bins[2]

    for window in [60, 120]:
        ws = _scale(window, fps)
        df = df.with_columns([
            state_0.cast(pl.Float32).rolling_mean(window_size=ws, min_samples=max(1, ws // 6), center=True)
            .alias(f'{prefix}__s0_{window}'),
            state_1.cast(pl.Float32).rolling_mean(window_size=ws, min_samples=max(1, ws // 6), center=True)
            .alias(f'{prefix}__s1_{window}'),
            state_2.cast(pl.Float32).rolling_mean(window_size=ws, min_samples=max(1, ws // 6), center=True)
            .alias(f'{prefix}__s2_{window}'),
            state_3.cast(pl.Float32).rolling_mean(window_size=ws, min_samples=max(1, ws // 6), center=True)
            .alias(f'{prefix}__s3_{window}')
        ])

        state_changes = (speed_ma != speed_ma.shift(1)).cast(pl.Float32)
        df = df.with_columns(
            state_changes.rolling_sum(window_size=ws, min_samples=max(1, ws // 6), center=True)
            .alias(f'{prefix}__trans_{window}')
        )

    return df


def make_pair_features(
    metadata: dict,
    tracking: pl.DataFrame,
) -> pl.DataFrame:
    """Enhanced pair-behavior feature extraction with FPS-aware advanced features."""

    def body_parts_distance(agent_or_target_1, body_part_1, agent_or_target_2, body_part_2):
        # agent-targetの体の各部位間距離(cm)
        assert agent_or_target_1 == "agent" or agent_or_target_1 == "target"
        assert agent_or_target_2 == "agent" or agent_or_target_2 == "target"
        assert body_part_1 in BODY_PARTS
        assert body_part_2 in BODY_PARTS
        return (
            (pl.col(f"{agent_or_target_1}_x_{body_part_1}") - pl.col(f"{agent_or_target_2}_x_{body_part_2}")).pow(2)
            + (pl.col(f"{agent_or_target_1}_y_{body_part_1}") - pl.col(f"{agent_or_target_2}_y_{body_part_2}")).pow(2)
        ).sqrt() / metadata["pix_per_cm_approx"]

    def body_part_speed(agent_or_target, body_part, period_ms):
        # 部位の推定速度(cm/s)
        assert agent_or_target == "agent" or agent_or_target == "target"
        assert body_part in BODY_PARTS
        window_frames = max(1, int(round(period_ms * metadata["frames_per_second"] / 1000.0)))
        return (
            (
                (pl.col(f"{agent_or_target}_x_{body_part}").diff()).pow(2)
                + (pl.col(f"{agent_or_target}_y_{body_part}").diff()).pow(2)
            ).sqrt()
            / metadata["pix_per_cm_approx"]
            * metadata["frames_per_second"]
        ).rolling_mean(window_size=window_frames, center=True)

    def elongation(agent_or_target):
        # 伸長度(cm)
        assert agent_or_target == "agent" or agent_or_target == "target"
        d1 = body_parts_distance(agent_or_target, "nose", agent_or_target, "tail_base")
        d2 = body_parts_distance(agent_or_target, "ear_left", agent_or_target, "ear_right")
        return d1 / (d2 + 1e-06)

    def body_angle(agent_or_target):
        # 体角度(deg)
        assert agent_or_target == "agent" or agent_or_target == "target"
        v1x = pl.col(f"{agent_or_target}_x_nose") - pl.col(f"{agent_or_target}_x_body_center")
        v1y = pl.col(f"{agent_or_target}_y_nose") - pl.col(f"{agent_or_target}_y_body_center")
        v2x = pl.col(f"{agent_or_target}_x_tail_base") - pl.col(f"{agent_or_target}_x_body_center")
        v2y = pl.col(f"{agent_or_target}_y_tail_base") - pl.col(f"{agent_or_target}_y_body_center")
        return (v1x * v2x + v1y * v2y) / ((v1x.pow(2) + v1y.pow(2)).sqrt() * (v2x.pow(2) + v2y.pow(2)).sqrt() + 1e-06)

    n_mice = (
        (metadata["mouse1_strain"] is not None)
        + (metadata["mouse2_strain"] is not None)
        + (metadata["mouse3_strain"] is not None)
        + (metadata["mouse4_strain"] is not None)
    )
    start_frame = tracking.select(pl.col("video_frame").min()).item()
    end_frame = tracking.select(pl.col("video_frame").max()).item()
    fps = float(metadata["frames_per_second"])
    pix_per_cm = metadata["pix_per_cm_approx"]

    result = []

    pivot = tracking.pivot(
        on=["bodypart"],
        index=["video_frame", "mouse_id"],
        values=["x", "y"],
    ).sort(["mouse_id", "video_frame"])
    pivot_trackings = {mouse_id: pivot.filter(pl.col("mouse_id") == mouse_id) for mouse_id in range(1, n_mice + 1)}

    for agent_mouse_id, target_mouse_id in itertools.permutations(range(1, n_mice + 1), 2):
        result_element = pl.DataFrame(
            {
                "video_id": metadata["video_id"],
                "agent_mouse_id": agent_mouse_id,
                "target_mouse_id": target_mouse_id,
                "video_frame": pl.arange(start_frame, end_frame + 1, eager=True),
            },
            schema={
                "video_id": pl.Int32,
                "agent_mouse_id": pl.Int8,
                "target_mouse_id": pl.Int8,
                "video_frame": pl.Int32,
            },
        )

        merged_pivot = (
            pivot_trackings[agent_mouse_id]
            .select(
                pl.col("video_frame"),
                pl.exclude("video_frame").name.prefix("agent_"),
            )
            .join(
                pivot_trackings[target_mouse_id].select(
                    pl.col("video_frame"),
                    pl.exclude("video_frame").name.prefix("target_"),
                ),
                on="video_frame",
                how="inner",
            )
        )
        columns = merged_pivot.columns
        merged_pivot = merged_pivot.with_columns(
            *[pl.lit(None).cast(pl.Float32).alias(f"agent_x_{bp}") for bp in BODY_PARTS if f"agent_x_{bp}" not in columns],
            *[pl.lit(None).cast(pl.Float32).alias(f"agent_y_{bp}") for bp in BODY_PARTS if f"agent_y_{bp}" not in columns],
            *[pl.lit(None).cast(pl.Float32).alias(f"target_x_{bp}") for bp in BODY_PARTS if f"target_x_{bp}" not in columns],
            *[pl.lit(None).cast(pl.Float32).alias(f"target_y_{bp}") for bp in BODY_PARTS if f"target_y_{bp}" not in columns],
        )

        # ==================== COMPUTE ALL FEATURES ON merged_pivot ====================
        # First add metadata columns
        features = merged_pivot.with_columns(
            pl.lit(agent_mouse_id).alias("agent_mouse_id"),
            pl.lit(target_mouse_id).alias("target_mouse_id"),
        )

        # Compute body_center coordinates in cm for augmented features
        agent_x = pl.col("agent_x_body_center") / pix_per_cm
        agent_y = pl.col("agent_y_body_center") / pix_per_cm
        target_x = pl.col("target_x_body_center") / pix_per_cm
        target_y = pl.col("target_y_body_center") / pix_per_cm

        # Add all computed features as new columns
        features = features.with_columns([
            # Original: Inter-mouse distances
            *[
                body_parts_distance("agent", agent_body_part, "target", target_body_part).alias(
                    f"at__{agent_body_part}__{target_body_part}__distance"
                )
                for agent_body_part, target_body_part in itertools.product(BODY_PARTS, repeat=2)
            ],
            # Original: Speed features
            *[
                body_part_speed("agent", body_part, period_ms).alias(f"agent__{body_part}__speed_{period_ms}ms")
                for body_part, period_ms in itertools.product(["ear_left", "ear_right", "tail_base"], [500, 1000, 2000, 3000])
            ],
            *[
                body_part_speed("target", body_part, period_ms).alias(f"target__{body_part}__speed_{period_ms}ms")
                for body_part, period_ms in itertools.product(["ear_left", "ear_right", "tail_base"], [500, 1000, 2000, 3000])
            ],
            # Original: Elongation and body angle
            elongation("agent").alias("agent__elongation"),
            elongation("target").alias("target__elongation"),
            body_angle("agent").alias("agent__body_angle"),
            body_angle("target").alias("target__body_angle"),
        ])

        # ==================== AUGMENTED FEATURES ====================
        # Add interaction features (social behaviors)
        features = add_interaction_features(features, agent_x, agent_y, target_x, target_y, fps)

        # Add facing features
        if all(f"agent_x_{bp}" in features.columns for bp in ["nose", "tail_base", "body_center"]) and \
           all(f"target_x_{bp}" in features.columns for bp in ["nose", "tail_base", "body_center"]):
            features = add_facing_features(
                features,
                pl.col("agent_x_nose") / pix_per_cm, pl.col("agent_y_nose") / pix_per_cm,
                pl.col("agent_x_tail_base") / pix_per_cm, pl.col("agent_y_tail_base") / pix_per_cm,
                pl.col("target_x_nose") / pix_per_cm, pl.col("target_y_nose") / pix_per_cm,
                pl.col("target_x_tail_base") / pix_per_cm, pl.col("target_y_tail_base") / pix_per_cm,
                agent_x, agent_y, target_x, target_y, fps
            )

        # Add advanced temporal features for both mice
        features = add_curvature_features(features, agent_x, agent_y, fps, prefix="agent")
        features = add_curvature_features(features, target_x, target_y, fps, prefix="target")

        features = add_multiscale_features(features, agent_x, agent_y, fps, prefix="agent")
        features = add_multiscale_features(features, target_x, target_y, fps, prefix="target")

        features = add_state_features(features, agent_x, agent_y, fps, prefix="agent")
        features = add_state_features(features, target_x, target_y, fps, prefix="target")

        # ==================== SELECT FINAL FEATURES ====================
        # Drop raw body part coordinates, keep only computed features
        keep_cols = ["video_frame", "agent_mouse_id", "target_mouse_id"]
        drop_patterns = ["agent_x_", "agent_y_", "target_x_", "target_y_", "agent_mouse_id_mouse_id", "target_mouse_id_mouse_id"]
        feature_cols = [c for c in features.columns if c in keep_cols or not any(c.startswith(p) for p in drop_patterns)]
        features = features.select(feature_cols)

        result_element = result_element.join(
            features,
            on=["video_frame", "agent_mouse_id", "target_mouse_id"],
            how="left",
        )
        result.append(result_element)

    return pl.concat(result, how="vertical")
