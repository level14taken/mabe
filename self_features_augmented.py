%%writefile self_features.py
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

# ==================== ADVANCED FEATURE FUNCTIONS ====================
def add_curvature_features(df, center_x, center_y, fps, prefix="agent"):
    """Trajectory curvature features - how much the mouse is turning."""
    vel_x = center_x.diff()
    vel_y = center_y.diff()

    acc_x = vel_x.diff()
    acc_y = vel_y.diff()

    # Curvature = |v × a| / |v|^3 (invariant to time scaling)
    cross_prod = vel_x * acc_y - vel_y * acc_x
    vel_mag = (vel_x**2 + vel_y**2).sqrt()
    curvature = cross_prod.abs() / (vel_mag.pow(3) + 1e-6)

    for w in [30, 60]:
        ws = _scale(w, fps)
        df = df.with_columns(
            curvature.rolling_mean(window_size=ws, min_samples=max(1, ws // 6), center=True)
            .alias(f'{prefix}__curv_mean_{w}')
        )

    # Turn rate - sum of angle changes
    angle = pl.arctan2(vel_y,vel_x)
    angle_change = angle.diff().abs()
    w = 30
    ws = _scale(w, fps)
    df = df.with_columns(
        angle_change.rolling_sum(window_size=ws, min_samples=max(1, ws // 6), center=True)
        .alias(f'{prefix}__turn_rate_{w}')
    )

    return df

def add_multiscale_features(df, center_x, center_y, fps, prefix="agent"):
    """Multi-scale temporal features - speed stats at different time scales."""
    # Speed in cm/s (fps-normalized)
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

    # Speed ratio (short-term vs long-term)
    if f'{prefix}__sp_m{scales[0]}' in df.columns and f'{prefix}__sp_m{scales[-1]}' in df.columns:
        df = df.with_columns(
            (pl.col(f'{prefix}__sp_m{scales[0]}') / (pl.col(f'{prefix}__sp_m{scales[-1]}') + 1e-6))
            .alias(f'{prefix}__sp_ratio')
        )

    return df

def add_state_features(df, center_x, center_y, fps, prefix="agent"):
    """Behavioral state transitions based on speed bins - FULL VERSION."""
    speed = ((center_x.diff().pow(2) + center_y.diff().pow(2)).sqrt()) * float(fps)
    w_ma = _scale(15, fps)
    speed_ma = speed.rolling_mean(window_size=w_ma, min_samples=max(1, w_ma // 3), center=True)

    # Speed bins in cm/s (fps-normalized)
    # 0: very slow, 1: slow, 2: medium, 3: fast
    bins = [0.5 * fps, 2.0 * fps, 5.0 * fps]

    # Create state indicators
    state_0 = speed_ma <= bins[0]
    state_1 = (speed_ma > bins[0]) & (speed_ma <= bins[1])
    state_2 = (speed_ma > bins[1]) & (speed_ma <= bins[2])
    state_3 = speed_ma > bins[2]

    for window in [60, 120]:
        ws = _scale(window, fps)
        # Proportion of time in each state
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

        # State transitions
        state_changes = (speed_ma != speed_ma.shift(1)).cast(pl.Float32)
        df = df.with_columns(
            state_changes.rolling_sum(window_size=ws, min_samples=max(1, ws // 6), center=True)
            .alias(f'{prefix}__trans_{window}')
        )

    return df

def add_longrange_features(df, center_x, center_y, fps, prefix="agent"):
    """Long-range temporal features - FULL VERSION."""
    speed = ((center_x.diff().pow(2) + center_y.diff().pow(2)).sqrt()) * float(fps)

    for window in [120, 240]:
        ws = _scale(window, fps)
        df = df.with_columns([
            center_x.rolling_mean(window_size=ws, min_samples=max(5, ws // 6), center=True)
            .alias(f'{prefix}__x_ml{window}'),
            center_y.rolling_mean(window_size=ws, min_samples=max(5, ws // 6), center=True)
            .alias(f'{prefix}__y_ml{window}')
        ])

    # Speed percentile ranking
    for window in [60, 120]:
        ws = _scale(window, fps)
        df = df.with_columns(
            speed.rolling_quantile(quantile=0.5, window_size=ws, min_samples=max(5, ws // 6), center=True)
            .alias(f'{prefix}__sp_pct{window}')
        )

    return df

def add_body_angle_features(df, nose_x, nose_y, body_x, body_y, tail_x, tail_y, fps, prefix="agent"):
    """Body orientation and angle features."""
    # Vector from body_center to nose
    v1x = nose_x - body_x
    v1y = nose_y - body_y

    # Vector from body_center to tail_base
    v2x = tail_x - body_x
    v2y = tail_y - body_y

    # Cosine of angle between vectors
    df = df.with_columns(
        ((v1x * v2x + v1y * v2y) /
         ((v1x.pow(2) + v1y.pow(2)).sqrt() * (v2x.pow(2) + v2y.pow(2)).sqrt() + 1e-6))
        .alias(f'{prefix}__body_ang_cos')
    )

    # Actual angle from arctan2
    angle = pl.arctan2(v1y,v1x)
    body_ang = pl.arctan2(v2y,v2x)

    # Angle difference
    df = df.with_columns(
        (angle - body_ang).alias(f'{prefix}__body_ang_diff')
    )

    return df


def make_self_features(
    metadata: dict,
    tracking: pl.DataFrame,
) -> pl.DataFrame:
    """Enhanced self-behavior feature extraction with FPS-aware advanced features."""

    def body_parts_distance(body_part_1, body_part_2):
        # agentの体の各部位間距離(cm)
        assert body_part_1 in BODY_PARTS
        assert body_part_2 in BODY_PARTS
        return (
            (pl.col(f"agent_x_{body_part_1}") - pl.col(f"agent_x_{body_part_2}")).pow(2)
            + (pl.col(f"agent_y_{body_part_1}") - pl.col(f"agent_y_{body_part_2}")).pow(2)
        ).sqrt() / metadata["pix_per_cm_approx"]

    def body_part_speed(body_part, period_ms):
        # 部位の推定速度(cm/s)
        assert body_part in BODY_PARTS
        window_frames = max(1, int(round(period_ms * metadata["frames_per_second"] / 1000.0)))
        return (
            ((pl.col(f"agent_x_{body_part}").diff()).pow(2) + (pl.col(f"agent_y_{body_part}").diff()).pow(2)).sqrt()
            / metadata["pix_per_cm_approx"]
            * metadata["frames_per_second"]
        ).rolling_mean(window_size=window_frames, center=True, min_samples=1)

    def elongation():
        # 伸長度
        d1 = body_parts_distance("nose", "tail_base")
        d2 = body_parts_distance("ear_left", "ear_right")
        return d1 / (d2 + 1e-06)

    def body_angle():
        # 体角度(deg)
        v1x = pl.col("agent_x_nose") - pl.col("agent_x_body_center")
        v1y = pl.col("agent_y_nose") - pl.col("agent_y_body_center")
        v2x = pl.col("agent_x_tail_base") - pl.col("agent_x_body_center")
        v2y = pl.col("agent_y_tail_base") - pl.col("agent_y_body_center")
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

    for agent_mouse_id in range(1, n_mice + 1):
        result_element = pl.DataFrame(
            {
                "video_id": metadata["video_id"],
                "agent_mouse_id": agent_mouse_id,
                "target_mouse_id": -1,
                "video_frame": pl.arange(start_frame, end_frame + 1, eager=True),
            },
            schema={
                "video_id": pl.Int32,
                "agent_mouse_id": pl.Int8,
                "target_mouse_id": pl.Int8,
                "video_frame": pl.Int32,
            },
        )

        pivot_mouse = pivot_trackings[agent_mouse_id].select(
            pl.col("video_frame"),
            pl.exclude("video_frame").name.prefix("agent_"),
        )
        columns = pivot_mouse.columns
        pivot_mouse = pivot_mouse.with_columns(
            *[pl.lit(None).cast(pl.Float32).alias(f"agent_x_{bp}") for bp in BODY_PARTS if f"agent_x_{bp}" not in columns],
            *[pl.lit(None).cast(pl.Float32).alias(f"agent_y_{bp}") for bp in BODY_PARTS if f"agent_y_{bp}" not in columns],
        )

        # ==================== COMPUTE ALL FEATURES ON pivot_mouse ====================
        # First add metadata columns and compute features
        features = pivot_mouse.with_columns(
            pl.lit(agent_mouse_id).alias("agent_mouse_id"),
            pl.lit(-1).alias("target_mouse_id"),
        )

        # Compute body_center coordinates in cm for augmented features
        center_x = (pl.col("agent_x_body_center") / pix_per_cm)
        center_y = (pl.col("agent_y_body_center") / pix_per_cm)

        # Add all computed features as new columns
        features = features.with_columns([
            # Original: Body part distances
            *[
                body_parts_distance(body_part_1, body_part_2).alias(f"aa__{body_part_1}__{body_part_2}__distance")
                for body_part_1, body_part_2 in itertools.combinations(BODY_PARTS, 2)
            ],
            # Original: Speed features
            *[
                body_part_speed(body_part, period_ms).alias(f"agent__{body_part}__speed_{period_ms}ms")
                for body_part, period_ms in itertools.product(["ear_left", "ear_right", "tail_base"], [500, 1000, 2000, 3000])
            ],
            # Original: Elongation and body angle
            elongation().alias("agent__elongation"),
            body_angle().alias("agent__body_angle"),
        ])

        # ==================== AUGMENTED FEATURES ====================
        # Add advanced features (these functions modify dataframe in place)
        features = add_curvature_features(features, center_x, center_y, fps, prefix="agent")
        features = add_multiscale_features(features, center_x, center_y, fps, prefix="agent")
        features = add_state_features(features, center_x, center_y, fps, prefix="agent")
        features = add_longrange_features(features, center_x, center_y, fps, prefix="agent")

        # Add enhanced body angle features
        if all(f"agent_x_{bp}" in features.columns for bp in ["nose", "body_center", "tail_base"]):
            nose_x = pl.col("agent_x_nose") / pix_per_cm
            nose_y = pl.col("agent_y_nose") / pix_per_cm
            body_x = center_x
            body_y = center_y
            tail_x = pl.col("agent_x_tail_base") / pix_per_cm
            tail_y = pl.col("agent_y_tail_base") / pix_per_cm
            features = add_body_angle_features(features, nose_x, nose_y, body_x, body_y, tail_x, tail_y, fps, prefix="agent")

        # ==================== SELECT FINAL FEATURES ====================
        # Now select only the feature columns we want (drop raw coordinates)
        feature_cols = [c for c in features.columns if c not in ["agent_mouse_id"] or c in ["video_frame", "agent_mouse_id", "target_mouse_id"]]
        # Keep index cols and all computed features, drop raw body part coordinates
        keep_cols = ["video_frame", "agent_mouse_id", "target_mouse_id"]
        drop_patterns = ["agent_x_", "agent_y_", "agent_mouse_id_mouse_id"]  # Drop raw coordinates
        feature_cols = [c for c in features.columns if c in keep_cols or not any(c.startswith(p) for p in drop_patterns)]
        features = features.select(feature_cols)

        result_element = result_element.join(
            features,
            on=["video_frame", "agent_mouse_id", "target_mouse_id"],
            how="left",
        )
        result.append(result_element)

    return pl.concat(result, how="vertical")
