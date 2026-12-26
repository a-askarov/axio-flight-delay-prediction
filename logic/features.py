"""
Leak-safe feature engineering for AXIO flight-delay prediction.
Operational assumption:
Predictions are made PRED_HORIZON_MIN (60 min) before scheduled departure.
 No feature may use outcomes observed after T_pred = sched_dep_dt - 60 min.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

PRED_HORIZON_MIN = 60
DELAY_CONFIRM_MIN = 15
# To know at (T - 60m) whether a past flight was delayed >= 15m,
# its scheduled departure must be at least 75m earlier.
ROLLING_LAG_MIN = PRED_HORIZON_MIN + DELAY_CONFIRM_MIN


def add_time_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["sched_dep_local"] = df["sched_dep_local"].astype(str).str.zfill(5)
    df["sched_dep_dt"] = pd.to_datetime(
        df["date"].astype(str) + " " + df["sched_dep_local"],
        format="%Y-%m-%d %H:%M",
        errors="coerce",
    )

    df["scheduled_arr_local"] = df["scheduled_arr_local"].astype(str).str.zfill(5)
    df["sched_arr_dt"] = pd.to_datetime(
        df["date"].astype(str) + " " + df["scheduled_arr_local"],
        format="%Y-%m-%d %H:%M",
        errors="coerce",
    )
    overnight = df["sched_arr_dt"] < df["sched_dep_dt"]
    df.loc[overnight, "sched_arr_dt"] += pd.Timedelta(days=1)

    if "dep_hour" not in df.columns or df["dep_hour"].isna().all():
        df["dep_hour"] = df["sched_dep_dt"].dt.hour
    if "day_of_week" not in df.columns or df["day_of_week"].isna().all():
        df["day_of_week"] = df["sched_dep_dt"].dt.dayofweek + 1

    df["route"] = df["origin"].astype(str) + "_" + df["dest"].astype(str)
    return df


def add_cascade_features(df: pd.DataFrame) -> pd.DataFrame:
    """Leak-safe aircraft rotation features using only events completed before T_pred."""
    df = df.copy().sort_values(["tail_number", "sched_dep_dt"]).reset_index(drop=True)
    grp = df.groupby("tail_number", sort=False)

    prev_flight_id = grp["flight_id"].shift(1)
    prev_dest = grp["dest"].shift(1)
    prev_sched_dep_dt = grp["sched_dep_dt"].shift(1)
    prev_sched_arr_dt = grp["sched_arr_dt"].shift(1)
    prev_dep_delay_raw = pd.to_numeric(grp["dep_delay_min"].shift(1), errors="coerce")
    prev_arr_delay_raw = pd.to_numeric(grp["arr_delay_min"].shift(1), errors="coerce")
    prev_cancelled_raw = pd.to_numeric(grp["cancelled"].shift(1), errors="coerce")

    pred_dt = df["sched_dep_dt"] - pd.Timedelta(minutes=PRED_HORIZON_MIN)
    prev_actual_dep_dt = prev_sched_dep_dt + pd.to_timedelta(prev_dep_delay_raw, unit="m")
    prev_actual_arr_dt = prev_sched_arr_dt + pd.to_timedelta(prev_arr_delay_raw, unit="m")

    # Strict observability checks: only use delays already known at T_pred
    dep_known = prev_actual_dep_dt.notna() & (prev_actual_dep_dt <= pred_dt)
    arr_known = prev_actual_arr_dt.notna() & (prev_actual_arr_dt <= pred_dt)
    cancel_known = (prev_cancelled_raw == 1) & (prev_sched_dep_dt <= pred_dt)

    df["has_prev_leg"] = prev_flight_id.notna().astype(int)
    df["has_known_prev_dep"] = dep_known.astype(int)
    df["has_known_prev_arr"] = arr_known.astype(int)
    df["prev_leg_cancelled"] = cancel_known.astype(int)

    df["prev_dep_delay_min"] = np.where(dep_known, prev_dep_delay_raw, np.nan)
    df["prev_arr_delay_min"] = np.where(arr_known, prev_arr_delay_raw, np.nan)
    df["had_late_inbound"] = (df["prev_arr_delay_min"] >= 15).astype(int)

    # Real turnaround ONLY when previous leg actually landed at current origin
    raw_buffer = (df["sched_dep_dt"] - prev_sched_arr_dt).dt.total_seconds() / 60.0
    is_direct = (prev_dest == df["origin"]) & raw_buffer.between(0, 480)
    df["is_direct_turnaround"] = is_direct.astype(int)
    df["turnaround_buffer_min"] = np.where(is_direct, raw_buffer, np.nan)
    df["tight_turnaround"] = (df["turnaround_buffer_min"] <= 45).astype(int)

    # Carry-over delay is defined only for verified direct turnarounds with known arrival
    df["inbound_delay_after_buffer_min"] = (
        df["prev_arr_delay_min"] - df["turnaround_buffer_min"]
    ).clip(lower=0)

    return df


def _time_lagged_rolling_mean(
    df: pd.DataFrame,
    group_col: str,
    value_col: str,
    window: int,
    min_periods: int,
    lag_minutes: int = ROLLING_LAG_MIN,
) -> np.ndarray:
    """
    For each row, compute mean of up to `window` past non-NaN observations
    in the same group whose `sched_dep_dt <= current_sched_dep_dt - lag_minutes`.
    Requires `df` to be sorted by `sched_dep_dt` with a clean RangeIndex.
    """
    all_times = df["sched_dep_dt"].to_numpy()
    all_cutoffs = (df["sched_dep_dt"] - pd.Timedelta(minutes=lag_minutes)).to_numpy()
    all_vals = pd.to_numeric(df[value_col], errors="coerce").to_numpy(dtype=float)

    out = np.full(len(df), np.nan, dtype=float)

    for _, pos in df.groupby(group_col, sort=False).indices.items():
        vals = all_vals[pos]
        valid = ~np.isnan(vals)
        if not valid.any():
            continue

        v_times = all_times[pos[valid]]
        v_vals = vals[valid]
        csum = np.concatenate(([0.0], np.cumsum(v_vals)))

        end = np.searchsorted(v_times, all_cutoffs[pos], side="right")
        start = np.maximum(0, end - window)
        cnt = end - start

        out[pos] = np.where(
            cnt >= min_periods,
            (csum[end] - csum[start]) / np.maximum(cnt, 1),
            np.nan,
        )
    return out


def add_rolling_delay_features(df: pd.DataFrame) -> pd.DataFrame:
    """Time-lagged historical delay and cancellation rates (zero same-minute leakage)."""
    df = df.copy().sort_values("sched_dep_dt").reset_index(drop=True)

    dep_delay = pd.to_numeric(df["dep_delay_min"], errors="coerce")
    cancelled = pd.to_numeric(df["cancelled"], errors="coerce").fillna(0)

    # Cancelled flights are NaN for delay rate (never falsely counted as on-time 0.0!)
    df["was_delayed_15"] = np.where(
        (cancelled == 1) | dep_delay.isna(),
        np.nan,
        (dep_delay >= 15).astype(float),
    )
    df["_was_cancelled"] = cancelled.astype(float)

    df["origin_recent_delay_rate"] = _time_lagged_rolling_mean(
        df, "origin", "was_delayed_15", window=50, min_periods=10
    )
    df["carrier_recent_delay_rate"] = _time_lagged_rolling_mean(
        df, "carrier", "was_delayed_15", window=100, min_periods=5
    )
    df["route_recent_delay_rate"] = _time_lagged_rolling_mean(
        df, "route", "was_delayed_15", window=50, min_periods=5
    )
    df["origin_recent_cancel_rate"] = _time_lagged_rolling_mean(
        df, "origin", "_was_cancelled", window=50, min_periods=10
    )

    df.drop(columns=["_was_cancelled"], inplace=True)
    return df


def add_weather_features(df: pd.DataFrame) -> pd.DataFrame:
    """Weather features aligned with actual data distribution from EDA."""
    df = df.copy()
    for col in ("temp_c", "wind_speed_kmh", "wind_gust_kmh", "precip_mm", "snowfall_cm", "cloud_cover_pct", "weather_code"):
        if col not in df.columns:
            df[col] = 0.0

    wc = pd.to_numeric(df["weather_code"], errors="coerce").fillna(0).astype(int)
    df["weather_code_cat"] = wc.astype(str)

    # Split weak snow (71: 53.7% delay) vs moderate snow (73: 89.1% delay)
    df["is_light_snow"] = (wc == 71).astype(int)
    df["is_moderate_snow"] = (wc == 73).astype(int)

    # Keep dashboard compatibility columns (even if 0 on winter dataset)
    df["is_fog_code"] = (wc == 45).astype(int)
    df["is_thunderstorm_code"] = (wc == 95).astype(int)

    # Rescaled severity score (0..100 intuitive scale aligned with real maxes: snow~0.56cm, precip~0.8mm, gust~55km/h)
    snow = pd.to_numeric(df["snowfall_cm"], errors="coerce").fillna(0)
    precip = pd.to_numeric(df["precip_mm"], errors="coerce").fillna(0)
    gust = pd.to_numeric(df["wind_gust_kmh"], errors="coerce").fillna(0)
    temp = pd.to_numeric(df["temp_c"], errors="coerce").fillna(0)

    df["weather_severity_score"] = (
        40.0 * (snow / 0.5).clip(upper=1.5)
        + 20.0 * (precip / 0.8).clip(upper=1.5)
        + 20.0 * ((gust - 20.0).clip(lower=0) / 35.0).clip(upper=1.5)
        + 10.0 * ((-temp - 5.0).clip(lower=0) / 20.0).clip(upper=1.0)
        + 25.0 * df["is_moderate_snow"]
    ).clip(0, 100).round(1)

    return df


def add_schedule_features(df: pd.DataFrame) -> pd.DataFrame:
    """Published schedule & traffic pressure features (known before flight day)."""
    df = df.copy()
    df["dep_hour"] = pd.to_numeric(df["dep_hour"], errors="coerce")
    df["day_of_week"] = pd.to_numeric(df["day_of_week"], errors="coerce")

    dep_hour_key = df["dep_hour"].astype(float).astype("Int64")
    df["_dep_hour_key"] = dep_hour_key

    df["departures_origin_hour"] = df.groupby(
        ["origin", "date", "_dep_hour_key"], dropna=False
    )["flight_id"].transform("count")
    df["dest_origin_hour_count"] = df.groupby(
        ["dest", "date", "_dep_hour_key"], dropna=False
    )["flight_id"].transform("count")
    df["carrier_origin_hour_count"] = df.groupby(
        ["carrier", "origin", "date", "_dep_hour_key"], dropna=False
    )["flight_id"].transform("count")
    df["route_day_count"] = df.groupby(
        ["route", "date"], dropna=False
    )["flight_id"].transform("count")

    df["is_early_bank"] = ((df["dep_hour"] >= 5) & (df["dep_hour"] <= 8)).astype(int)
    df["is_evening_bank"] = ((df["dep_hour"] >= 16) & (df["dep_hour"] <= 20)).astype(int)
    df["is_weekend"] = df["day_of_week"].isin([6, 7]).astype(int)

    df["dep_hour_sin"] = np.sin(2 * np.pi * df["dep_hour"] / 24)
    df["dep_hour_cos"] = np.cos(2 * np.pi * df["dep_hour"] / 24)
    df["dow_sin"] = np.sin(2 * np.pi * df["day_of_week"] / 7)
    df["dow_cos"] = np.cos(2 * np.pi * df["day_of_week"] / 7)

    df.drop(columns=["_dep_hour_key"], inplace=True)
    return df


def fit_congestion_reference(train_df: pd.DataFrame) -> dict[str, np.ndarray]:
    """Learn per-origin departure-volume distributions strictly on TRAIN."""
    ref: dict[str, np.ndarray] = {}
    for origin, grp in train_df.groupby("origin"):
        ref[str(origin)] = np.sort(grp["departures_origin_hour"].to_numpy(dtype=float))
    return ref


def apply_congestion_pctile(df: pd.DataFrame, ref: dict[str, np.ndarray]) -> pd.Series:
    """Map departures_origin_hour to train-based percentile (0..1) without test leakage."""
    out = np.full(len(df), 0.5, dtype=float)
    vals = df["departures_origin_hour"].to_numpy(dtype=float)
    origins = df["origin"].astype(str).to_numpy()
    for origin, sorted_ref in ref.items():
        mask = origins == origin
        if mask.any() and len(sorted_ref) > 0:
            out[mask] = np.searchsorted(sorted_ref, vals[mask], side="right") / len(sorted_ref)
    return pd.Series(out, index=df.index, name="origin_hour_congestion_pctile")


def build_feature_table(df: pd.DataFrame) -> pd.DataFrame:
    """Build all leak-safe row/time features (call congestion pctile after train/test split!)."""
    df = add_time_columns(df)
    df = add_cascade_features(df)
    df = add_weather_features(df)
    df = add_rolling_delay_features(df)
    df = add_schedule_features(df)
    df = df.sort_values("sched_dep_dt").reset_index(drop=True)
    return df


def get_feature_columns() -> tuple[list[str], list[str]]:
    """Curated leak-free feature lists (no date_ordinal, no zero-variance weather flags)."""
    numeric_features = [
        "day_of_week",
        "dep_hour",
        "distance_km",
        "temp_c",
        "wind_gust_kmh",          # dropped wind_speed_kmh (0.92 collinearity with gusts)
        "precip_mm",
        "snowfall_cm",
        "cloud_cover_pct",
        "prev_arr_delay_min",
        "prev_dep_delay_min",
        "turnaround_buffer_min",
        "inbound_delay_after_buffer_min",
        "has_prev_leg",
        "has_known_prev_dep",
        "has_known_prev_arr",
        "prev_leg_cancelled",
        "is_direct_turnaround",
        "had_late_inbound",
        "tight_turnaround",
        "departures_origin_hour",
        "origin_hour_congestion_pctile",
        "is_early_bank",
        "is_evening_bank",
        "is_light_snow",
        "is_moderate_snow",
        "weather_severity_score",
        "origin_recent_delay_rate",
        "carrier_recent_delay_rate",
        "route_recent_delay_rate",
        "origin_recent_cancel_rate",
        "dep_hour_sin",
        "dep_hour_cos",
        "dow_sin",
        "dow_cos",
        "is_weekend",
        "dest_origin_hour_count",
        "carrier_origin_hour_count",
        "route_day_count",
    ]
    categorical_features = ["carrier", "origin", "dest", "route", "weather_code_cat"]
    return numeric_features, categorical_features