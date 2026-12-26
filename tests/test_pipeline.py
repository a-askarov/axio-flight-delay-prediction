from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from logic.features import (
    add_cascade_features,
    add_rolling_delay_features,
    add_time_columns,
    add_weather_features,
    apply_congestion_pctile,
    build_feature_table,
    fit_congestion_reference,
    get_feature_columns,
)


def _make_flight(
    flight_id: str,
    date: str = "2024-01-10",
    dep: str = "08:00",
    arr: str = "10:00",
    origin: str = "ORD",
    dest: str = "DEN",
    carrier: str = "UA",
    tail: str = "N100AA",
    dep_delay: float = 0.0,
    arr_delay: float = 0.0,
    cancelled: int = 0,
    weather_code: int = 0,
    snowfall_cm: float = 0.0,
    precip_mm: float = 0.0,
    wind_gust_kmh: float = 20.0,
    temp_c: float = -2.0,
) -> dict:
    return {
        "flight_id": flight_id,
        "date": date,
        "sched_dep_local": dep,
        "scheduled_arr_local": arr,
        "origin": origin,
        "dest": dest,
        "carrier": carrier,
        "tail_number": tail,
        "dep_delay_min": dep_delay,
        "arr_delay_min": arr_delay,
        "cancelled": cancelled,
        "distance_km": 1430.0,
        "temp_c": temp_c,
        "wind_speed_kmh": 15.0,
        "wind_gust_kmh": wind_gust_kmh,
        "precip_mm": precip_mm,
        "snowfall_cm": snowfall_cm,
        "cloud_cover_pct": 50.0,
        "weather_code": weather_code,
    }


def test_cascade_respects_t60_observability_cutoff():
    df = pd.DataFrame(
        [
            # Leg 1: actual dep 08:10, actual arr 10:30
            _make_flight("F1", dep="08:00", arr="10:00", origin="ORD", dest="DEN", dep_delay=10, arr_delay=30),
            # Leg 2: sched dep 11:00 -> T_pred = 10:00 (dep known, arr NOT yet known)
            _make_flight("F2", dep="11:00", arr="13:00", origin="DEN", dest="ORD", dep_delay=5, arr_delay=45),
            # Leg 3: sched dep 15:00 -> T_pred = 14:00 (Leg 2 actual arr 13:45 IS known)
            _make_flight("F3", dep="15:00", arr="17:00", origin="ORD", dest="LAX", dep_delay=0, arr_delay=0),
        ]
    )
    out = add_cascade_features(add_time_columns(df)).set_index("flight_id")

    # Leg 2: prev dep (08:10 <= 10:00) known, prev arr (10:30 > 10:00) masked
    assert out.loc["F2", "has_known_prev_dep"] == 1
    assert out.loc["F2", "prev_dep_delay_min"] == 10.0
    assert out.loc["F2", "has_known_prev_arr"] == 0
    assert pd.isna(out.loc["F2", "prev_arr_delay_min"])
    assert out.loc["F2", "had_late_inbound"] == 0
    assert out.loc["F2", "is_direct_turnaround"] == 1
    assert out.loc["F2", "turnaround_buffer_min"] == 60.0

    # Leg 3: prev arr (13:45 <= 14:00) known
    assert out.loc["F3", "has_known_prev_arr"] == 1
    assert out.loc["F3", "prev_arr_delay_min"] == 45.0
    assert out.loc["F3", "had_late_inbound"] == 1
    assert out.loc["F3", "inbound_delay_after_buffer_min"] == 0.0


def test_non_matching_airport_not_direct_turnaround():
    df = pd.DataFrame(
        [
            _make_flight("F1", dep="08:00", arr="10:00", origin="ORD", dest="JFK", arr_delay=20),
            # Same tail, but departs from DEN instead of JFK -> not a direct turnaround
            _make_flight("F2", dep="12:00", arr="14:00", origin="DEN", dest="ORD", arr_delay=0),
        ]
    )
    out = add_cascade_features(add_time_columns(df)).set_index("flight_id")

    assert out.loc["F2", "is_direct_turnaround"] == 0
    assert pd.isna(out.loc["F2", "turnaround_buffer_min"])
    assert out.loc["F2", "tight_turnaround"] == 0
    assert pd.isna(out.loc["F2", "inbound_delay_after_buffer_min"])


def test_cancelled_flights_excluded_from_delay_rate():
    rows = []
    # 5 delayed completed flights
    for i in range(5):
        rows.append(_make_flight(f"D{i}", dep=f"06:{i * 5:02d}", arr="08:00", dep_delay=30, cancelled=0))
    # 5 cancelled flights (even with dep_delay=0, must NOT be counted as on-time 0.0)
    for i in range(5):
        rows.append(_make_flight(f"C{i}", dep=f"06:{25 + i * 5:02d}", arr="08:30", dep_delay=0, cancelled=1))
    # Target flight > 75 min after all previous flights
    rows.append(_make_flight("TARGET", dep="09:00", arr="11:00", dep_delay=0, cancelled=0))

    out = add_rolling_delay_features(add_time_columns(pd.DataFrame(rows))).set_index("flight_id")

    assert out.loc["C0", "was_delayed_15"] != out.loc["C0", "was_delayed_15"]  # NaN
    # Carrier delay rate (min_periods=5): 5 delayed / 5 completed = 1.0 (not 0.5)
    assert out.loc["TARGET", "carrier_recent_delay_rate"] == pytest.approx(1.0)
    # Origin delay rate (min_periods=10): only 5 valid non-cancelled observations -> NaN
    assert pd.isna(out.loc["TARGET", "origin_recent_delay_rate"])
    # Origin cancel rate (min_periods=10): 5 cancelled / 10 flights = 0.5
    assert out.loc["TARGET", "origin_recent_cancel_rate"] == pytest.approx(0.5)


def test_rolling_delay_enforces_75_minute_lag():
    rows = []
    # 5 on-time flights: 08:00..08:20
    for i in range(5):
        rows.append(_make_flight(f"EARLY{i}", dep=f"08:{i * 5:02d}", arr="10:00", dep_delay=0))
    # 5 delayed flights: 09:30..09:50 (inside the 75-min blackout window for 10:00)
    for i in range(5):
        rows.append(_make_flight(f"LATE{i}", dep=f"09:{30 + i * 5:02d}", arr="11:30", dep_delay=60))
    # Target at 10:00 -> cutoff is 08:45 (only EARLY flights visible -> rate = 0.0)
    rows.append(_make_flight("T1000", dep="10:00", arr="12:00", dep_delay=0))
    # Target at 11:05 -> cutoff is 09:50 (all 10 flights visible -> rate = 0.5)
    rows.append(_make_flight("T1105", dep="11:05", arr="13:05", dep_delay=0))

    out = add_rolling_delay_features(add_time_columns(pd.DataFrame(rows))).set_index("flight_id")

    assert out.loc["T1000", "carrier_recent_delay_rate"] == pytest.approx(0.0)
    assert out.loc["T1105", "carrier_recent_delay_rate"] == pytest.approx(0.5)


def test_congestion_percentile_uses_train_reference_only():
    train = pd.DataFrame({"origin": ["ORD"] * 4, "departures_origin_hour": [10, 20, 30, 40]})
    ref = fit_congestion_reference(train)

    test_small = pd.DataFrame({"origin": ["ORD"], "departures_origin_hour": [25]})
    test_with_outliers = pd.DataFrame({"origin": ["ORD", "ORD", "LAX"], "departures_origin_hour": [25, 999, 50]})

    pct_small = apply_congestion_pctile(test_small, ref)
    pct_outliers = apply_congestion_pctile(test_with_outliers, ref)

    assert pct_small.iloc[0] == pytest.approx(0.5)
    assert pct_outliers.iloc[0] == pytest.approx(0.5)
    assert pct_outliers.iloc[2] == pytest.approx(0.5)  # unseen origin fallback


def test_weather_features_and_severity_bounds():
    df = pd.DataFrame(
        [
            _make_flight("CLEAR", weather_code=0, snowfall_cm=0.0, precip_mm=0.0, wind_gust_kmh=10.0, temp_c=5.0),
            _make_flight("LIGHT", weather_code=71, snowfall_cm=0.2, precip_mm=0.2, wind_gust_kmh=30.0, temp_c=-5.0),
            _make_flight("MOD", weather_code=73, snowfall_cm=5.0, precip_mm=5.0, wind_gust_kmh=120.0, temp_c=-30.0),
        ]
    )
    out = add_weather_features(df).set_index("flight_id")

    assert out.loc["LIGHT", "is_light_snow"] == 1
    assert out.loc["LIGHT", "is_moderate_snow"] == 0
    assert out.loc["MOD", "is_moderate_snow"] == 1
    assert out.loc["MOD", "is_light_snow"] == 0
    assert (out["weather_severity_score"] >= 0.0).all()
    assert (out["weather_severity_score"] <= 100.0).all()
    assert out.loc["MOD", "weather_severity_score"] > out.loc["LIGHT", "weather_severity_score"] > out.loc["CLEAR", "weather_severity_score"]


def test_build_feature_table_matches_curated_schema_without_leakage():
    df = pd.DataFrame(
        [
            _make_flight("F1", dep="08:00", arr="10:00", origin="ORD", dest="DEN"),
            _make_flight("F2", dep="23:30", arr="01:15", origin="DEN", dest="ORD"),
        ]
    )
    feat = build_feature_table(df)
    ref = fit_congestion_reference(feat)
    feat["origin_hour_congestion_pctile"] = apply_congestion_pctile(feat, ref)

    num_cols, cat_cols = get_feature_columns()
    all_features = set(num_cols + cat_cols)

    assert all_features.issubset(set(feat.columns))

    forbidden = {"dep_delay_min", "arr_delay_min", "cancelled", "was_delayed_15", "date_ordinal", "wind_speed_kmh"}
    assert all_features.isdisjoint(forbidden)
