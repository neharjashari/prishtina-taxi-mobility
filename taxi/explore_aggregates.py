"""Exploration of the aggregates: outliers, summary statistics, the OLAP cube, and the
comparison of weekdays with weekends.

Aggregate rules (flags only, they remove nothing):
- O10 cell_hour: average speed above CELL_FAST_KMH; class low_support when the movement
  lasts less than MIN_SUPPORT_MOVING_MIN minutes;
- O11 vehicle_day: fewer than MIN_OBSERVED_H observed hours (low_support);
- O12 vehicle_day: within each vehicle, robust z-score and Tukey fences for km, moving_h
  (on a log scale), and di2_share. Class error when the day is no longer flagged by the same
  method once the steps of the point rules O01, O02 and O04 are left out of km and moving_h
  (the flag comes from error points, which stay flagged in the points); otherwise real. A
  di2_share flag is real: those steps are checked for km and moving_h only;
- O13 fleet_hour: the residual from the median of the same hour of the week, with a
  robust z-score. Class real on an official holiday; otherwise unreviewed.

Outputs:
- T18 outliers_aggregates.csv: the flagged rows with their method, value, score, and class;
- T19 summary_aggregates.csv: stats.summarize by group, with and without the T18 rows;
  municipality_activity.csv: municipalities by observed time;
- T19 olap_cube.csv: municipality x time of day x day type with GROUP BY CUBE;
- T20 group_tests.csv: weekdays against weekends, with the vehicle as the unit;
  holiday_wednesdays.csv: Kurban Bajram among the Wednesdays;
- parked_reports_impact.csv: what changes if the hourly reports of parked vehicles count
  as observed time;
- F17 and F18.
"""

import duckdb
import numpy as np
import pandas as pd
from scipy import stats as sps

from taxi import PipelineError, config, figures, io, outliers, stats

DAY_TYPES = ["working day", "weekend", "holiday"]
# Point rules whose steps an O12 day is checked without (the steps they flag stay in the
# points because their action is flag).
ERROR_STEP_RULES = ["O01", "O02", "O04"]
# The O12 variables those steps add to, with their units; a di2_share flag is class real.
ERROR_STEP_UNITS = {"km": "km", "moving_h": "h"}
DAY_VARIABLES = [
    "km",
    "observed_h",
    "moving_h",
    "moving_share",
    "avg_speed_moving_kmh",
    "max_speed_kmh",
    "di1_share",
    "di2_share",
    "n_gaps",
]
DAY_OUTLIER_VARIABLES = {"km": True, "moving_h": True, "di2_share": False}
CELL_VARIABLES = ["avg_speed_moving_kmh", "moving_min", "observed_min", "n_vehicles"]
FLEET_VARIABLES = [
    "n_vehicles_active",
    "n_vehicles_moving",
    "avg_speed_moving_kmh",
    "di2_share",
]
FLEET_OUTLIER_VARIABLES = ["n_vehicles_active", "n_vehicles_moving"]
TEST_METRICS = [
    "km",
    "moving_share",
    "di2_share",
    "avg_speed_moving_kmh",
    "n_trips",
    "night_trip_share",
]
WEDNESDAY_METRICS = ["vehicles", "km", "moving_h", "n_trips"]
N_RESAMPLES = 9999
T18_COLUMNS = [
    "table",
    "rule_id",
    "method",
    "variable",
    "vehicle_id",
    "date_local",
    "hour",
    "cell_id",
    "value",
    "score",
    "direction",
    "class",
    "note",
]
DAY_TYPE_SQL = (
    "CASE WHEN is_holiday THEN 'holiday' WHEN is_weekend THEN 'weekend' "
    "ELSE 'working day' END"
)


def day_type(df: pd.DataFrame) -> pd.Series:
    out = np.where(
        df["is_holiday"],
        "holiday",
        np.where(df["is_weekend"], "weekend", "working day"),
    )
    return pd.Series(out, index=df.index)


def read_tables() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    vd = io.read_table("vehicle_day")
    vd["moving_share"] = (
        vd["moving_h"] / vd["observed_h"].where(vd["observed_h"] > 0)
    ).astype("float32")
    vd["day_type"] = day_type(vd)
    ch = io.read_table("cell_hour")
    ch["tod_bucket"] = pd.cut(
        ch["hour"], config.TOD_BUCKETS, right=False, labels=config.TOD_LABELS
    )
    fh = io.read_table("fleet_hour")
    calendar = vd.groupby("date_local")[["is_weekend", "is_holiday"]].first()
    fh["date_local"] = fh["hour_start_local"].dt.date
    fh = fh.join(calendar, on="date_local")
    fh["day_type"] = day_type(fh.fillna({"is_weekend": False, "is_holiday": False}))
    fh["hour"] = fh["hour_start_local"].dt.hour
    return vd, ch, fh


def cell_hour_outliers(ch: pd.DataFrame) -> pd.DataFrame:
    fast = ch[ch["avg_speed_moving_kmh"] > config.CELL_FAST_KMH]
    low = fast["moving_min"] < config.MIN_SUPPORT_MOVING_MIN
    return pd.DataFrame(
        {
            "table": "cell_hour",
            "rule_id": "O10",
            "method": "threshold",
            "variable": "avg_speed_moving_kmh",
            "date_local": fast["date_local"],
            "hour": fast["hour"],
            "cell_id": fast["cell_id"],
            "value": fast["avg_speed_moving_kmh"],
            "score": fast["moving_min"],
            "direction": "high",
            "class": np.where(low, "low_support", "unreviewed"),
            "note": "score is moving_min",
        }
    )


def flagged_step_sums(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """km and moving_h per vehicle-day of the steps of ERROR_STEP_RULES.

    A step belongs to a rule when it starts at a row the rule flags (O02 and O04 flag the
    step, O01 the point) or ends at an O01 point; km and moving_h are summed as in
    aggregate.steps.
    """
    flags = io.table_path(outliers.FLAGS_TABLE).as_posix()
    rules = ", ".join(f"'{r}'" for r in ERROR_STEP_RULES)
    out = con.execute(
        f"""WITH f AS (
                SELECT DISTINCT vehicle_id, source_row, rule_id
                FROM read_parquet('{flags}') WHERE rule_id IN ({rules})
            ),
            st AS (
                SELECT vehicle_id, date_local, source_row, dist_m, dt_s, speed_kmh, observed,
                       lead(source_row) OVER (
                           PARTITION BY vehicle_id ORDER BY ts_utc, source_row
                       ) AS next_row
                FROM s
            )
            SELECT vehicle_id, date_local,
                   sum(CASE WHEN observed AND dist_m IS NOT NULL THEN dist_m ELSE 0 END)
                       / 1000 AS km,
                   sum(CASE WHEN observed AND speed_kmh >= {config.V_MOVE_KMH}
                            THEN dt_s ELSE 0 END) / 3600 AS moving_h
            FROM st
            WHERE EXISTS (SELECT 1 FROM f WHERE f.vehicle_id = st.vehicle_id
                                            AND f.source_row = st.source_row)
               OR EXISTS (SELECT 1 FROM f WHERE f.vehicle_id = st.vehicle_id
                                            AND f.source_row = st.next_row
                                            AND f.rule_id = 'O01')
            GROUP BY ALL"""
    ).df()
    out["date_local"] = pd.to_datetime(out["date_local"]).dt.date
    return out


def vehicle_day_outliers(vd: pd.DataFrame, flagged: pd.DataFrame) -> pd.DataFrame:
    low = vd[vd["observed_h"] < config.MIN_OBSERVED_H]
    parts = [
        pd.DataFrame(
            {
                "table": "vehicle_day",
                "rule_id": "O11",
                "method": "threshold",
                "variable": "observed_h",
                "vehicle_id": low["vehicle_id"],
                "date_local": low["date_local"],
                "value": low["observed_h"],
                "score": low["observed_h"],
                "direction": "low",
                "class": "low_support",
            }
        )
    ]
    covered = vd[vd["observed_h"] >= config.MIN_OBSERVED_H].copy()
    keys = ["vehicle_id", "date_local"]
    error_steps = (
        covered[keys]
        .merge(flagged, on=keys, how="left")
        .fillna({"km": 0.0, "moving_h": 0.0})
    )
    for var, log_scale in DAY_OUTLIER_VARIABLES.items():
        without = covered[var].to_numpy(dtype="float64")
        error_part = np.zeros(len(covered))
        if var in ERROR_STEP_UNITS:
            error_part = error_steps[var].to_numpy()
            without = np.clip(without - error_part, 0, None)
        covered["without"] = without
        covered["error_part"] = error_part
        for v, days in covered.groupby("vehicle_id"):
            hits = day_hits(days[var], log_scale)
            hits_without = day_hits(days["without"], log_scale)
            for method, (x, score, hit) in hits.items():
                hit = hit & np.isfinite(np.asarray(score, dtype=float))
                rows = days[hit]
                real = hits_without[method][2][hit]
                parts.append(
                    pd.DataFrame(
                        {
                            "table": "vehicle_day",
                            "rule_id": "O12",
                            "method": method,
                            "variable": var,
                            "vehicle_id": v,
                            "date_local": rows["date_local"],
                            "value": rows[var],
                            "score": np.asarray(score)[hit],
                            "direction": np.where(
                                np.asarray(x)[hit] > np.nanmedian(x), "high", "low"
                            ),
                            "class": np.where(real, "real", "error"),
                            "note": [
                                day_note(var, log_scale, ok, part)
                                for ok, part in zip(real, rows["error_part"])
                            ],
                        }
                    )
                )
    return pd.concat(parts, ignore_index=True)


def day_note(var: str, log_scale: bool, still_flagged: bool, error_part: float) -> str:
    note = "within vehicle" + (", log1p scale" if log_scale else "")
    if var not in ERROR_STEP_UNITS:
        return f"{note}; the error steps are checked for km and moving_h only"
    state = "still flagged" if still_flagged else "not flagged"
    rules = ", ".join(ERROR_STEP_RULES)
    unit = ERROR_STEP_UNITS[var]
    return f"{note}; {state} without the steps of {rules} ({error_part:.2f} {unit} on them)"


def day_hits(values: pd.Series, log_scale: bool) -> dict:
    """Per O12 method: the values on its scale, the score, and which days it flags."""
    x = np.log1p(values) if log_scale else values
    z = stats.robust_z(x)
    lo, hi = stats.tukey_fences(x)
    return {
        "robust_z": (x, z, np.asarray(np.abs(z) > config.ROBUST_Z_MAX)),
        "tukey": (x, x, np.asarray((x < lo) | (x > hi))),
    }


def fleet_hour_outliers(fh: pd.DataFrame) -> pd.DataFrame:
    hour_of_week = fh["hour_start_local"].dt.dayofweek * 24 + fh["hour"]
    parts = []
    for var in FLEET_OUTLIER_VARIABLES:
        expected = fh.groupby(hour_of_week)[var].transform("median")
        residual = fh[var] - expected
        z = stats.robust_z(residual)
        hit = np.abs(z) > config.ROBUST_Z_MAX
        run_id = (hit != np.roll(hit, 1)).cumsum()
        run_hours = pd.Series(hit).groupby(run_id).transform("sum").to_numpy()
        rows = fh[hit]
        holiday = rows["is_holiday"].eq(True).to_numpy()
        parts.append(
            pd.DataFrame(
                {
                    "table": "fleet_hour",
                    "rule_id": "O13",
                    "method": "robust_z of residual from hour-of-week median",
                    "variable": var,
                    "date_local": rows["date_local"],
                    "hour": rows["hour"],
                    "value": rows[var],
                    "score": z[hit],
                    "direction": np.where(z[hit] > 0, "high", "low"),
                    "class": np.where(holiday, "real", "unreviewed"),
                    "note": [
                        f"expected {e:g}, run of {n} flagged hours"
                        + ("; official holiday" if h else "")
                        for e, n, h in zip(expected[hit], run_hours[hit], holiday)
                    ],
                }
            )
        )
    return pd.concat(parts, ignore_index=True)


def summary_rows(
    table: str, df: pd.DataFrame, variables: list[str], groups: list[str], flagged: str
) -> list[dict]:
    rows = []
    for group in ["all", *groups]:
        parts = [("all", df)] if group == "all" else df.groupby(group, observed=True)
        for value, part in parts:
            for var in variables:
                rows.append(
                    {
                        "table": table,
                        "variable": var,
                        "group": group,
                        "group_value": value,
                        "flagged_rows": flagged,
                        **stats.summarize(part[var]),
                    }
                )
    return rows


def summary_table(
    vd: pd.DataFrame, ch: pd.DataFrame, fh: pd.DataFrame, t18: pd.DataFrame
) -> pd.DataFrame:
    days = vd[vd["observed_h"] >= config.MIN_OBSERVED_H]
    day_keys = t18.loc[t18["rule_id"] == "O12", ["vehicle_id", "date_local"]]
    flagged_day = days.set_index(["vehicle_id", "date_local"]).index.isin(
        day_keys.set_index(["vehicle_id", "date_local"]).index
    )
    cells = ch[ch["moving_min"] >= config.MIN_SUPPORT_MOVING_MIN]
    hours = fh.set_index(["date_local", "hour"]).index
    hour_keys = t18.loc[t18["rule_id"] == "O13"].set_index(["date_local", "hour"]).index
    flagged_hour = hours.isin(hour_keys)

    medians = days.groupby("vehicle_id")[DAY_VARIABLES].median()
    rows = []
    for flagged, d, h in (
        ("included", days, fh),
        ("excluded", days[~flagged_day], fh[~flagged_hour]),
    ):
        rows += summary_rows("vehicle_day", d, DAY_VARIABLES, ["day_type"], flagged)
        rows += summary_rows(
            "fleet_hour", h, FLEET_VARIABLES, ["hour", "day_type"], flagged
        )
    rows += [
        {**r, "group": "vehicle medians"}
        for r in summary_rows("vehicle_day", medians, DAY_VARIABLES, [], "included")
    ]
    rows += summary_rows(
        "cell_hour",
        cells,
        CELL_VARIABLES,
        ["tod_bucket", "municipality"],
        "passes O10 support",
    )
    return pd.DataFrame(rows)


def municipality_activity(ch: pd.DataFrame) -> pd.DataFrame:
    name = ch["municipality"].astype("string").fillna("outside Kosovo")
    out = (
        (ch.groupby(name)["observed_min"].sum() / 60).rename("observed_h").reset_index()
    )
    out = out.rename(columns={"index": "municipality"}).sort_values(
        "observed_h", ascending=False
    )
    out["share"] = out["observed_h"] / out["observed_h"].sum()
    out["is_mode"] = out["observed_h"] == out["observed_h"].max()
    return out.reset_index(drop=True)


def connect() -> duckdb.DuckDBPyConnection:
    if not io.vehicle_ids("final"):
        raise PipelineError("No final points: run the features and trips stages first.")
    files = str(config.points_dir("final") / "*.parquet")
    con = duckdb.connect()
    con.execute(
        f"""CREATE VIEW s AS SELECT *,
               lead(ts_has_seconds) OVER w AS next_seconds,
               lead(di1) OVER w AS next_di1,
               lead(speed_kmh) OVER w AS next_speed,
               NOT gap_after AND dt_s IS NOT NULL AS observed
            FROM read_parquet('{files}')
            WINDOW w AS (PARTITION BY vehicle_id ORDER BY ts_utc, source_row)"""
    )
    io.count_rows(rows_in=con.execute("SELECT count(*) FROM s").fetchone()[0])
    return con


def olap_cube(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    moving = f"observed AND speed_kmh >= {config.V_MOVE_KMH}"
    speed_step = f"{moving} AND ts_has_seconds AND COALESCE(next_seconds, TRUE) AND dist_m IS NOT NULL"
    cube = con.execute(
        f"""WITH p AS (
                SELECT COALESCE(CAST(municipality AS VARCHAR), 'outside Kosovo') AS municipality,
                       CAST(tod_bucket AS VARCHAR) AS tod_bucket, {DAY_TYPE_SQL} AS day_type, *
                    EXCLUDE (municipality, tod_bucket)
                FROM s)
            SELECT municipality, tod_bucket, day_type,
                   grouping(municipality, tod_bucket, day_type) AS grouping_id,
                   count(*) AS points,
                   sum(CASE WHEN observed THEN dt_s ELSE 0 END) / 3600 AS observed_h,
                   sum(CASE WHEN {moving} THEN dt_s ELSE 0 END) / 3600 AS moving_h,
                   sum(CASE WHEN observed AND dist_m IS NOT NULL THEN dist_m ELSE 0 END) / 1000 AS km,
                   sum(CASE WHEN {speed_step} THEN dist_m ELSE 0 END) * 3.6
                       / nullif(sum(CASE WHEN {speed_step} THEN dt_s ELSE 0 END), 0)
                       AS avg_speed_moving_kmh,
                   count(DISTINCT vehicle_id) AS n_vehicles
            FROM p GROUP BY CUBE (municipality, tod_bucket, day_type)
            ORDER BY grouping_id, municipality, tod_bucket, day_type"""
    ).df()
    for col in ["municipality", "tod_bucket", "day_type"]:
        cube[col] = cube[col].fillna("all")
    return cube


def parked_reports(con: duckdb.DuckDBPyConnection, vd: pd.DataFrame) -> pd.DataFrame:
    lo, hi = config.PARKED_REPORT_S
    qualifies = (
        f"gap_after AND dt_s BETWEEN {lo} AND {hi} AND NOT di1 AND NOT next_di1 "
        f"AND speed_kmh = 0 AND next_speed = 0 AND dist_m < {config.DRIFT_MIN_M}"
    )
    added = con.execute(
        f"""SELECT vehicle_id, date_local, sum(dt_s) / 3600 AS added_h, count(*) AS steps
            FROM s WHERE {qualifies} GROUP BY ALL"""
    ).df()
    added["date_local"] = added["date_local"].dt.date
    n_gaps = con.execute("SELECT count(*) FROM s WHERE gap_after").fetchone()[0]
    days = vd.merge(added, on=["vehicle_id", "date_local"], how="left").fillna(
        {"added_h": 0, "steps": 0}
    )
    new_observed = days["observed_h"] + days["added_h"]
    di1_on = days["di1_share"] * days["observed_h"]
    measures = {
        "gaps": (n_gaps, n_gaps - days["steps"].sum()),
        "observed_h": (days["observed_h"].sum(), new_observed.sum()),
        "di1_share (fleet, time-weighted)": (
            di1_on.sum() / days["observed_h"].sum(),
            di1_on.sum() / new_observed.sum(),
        ),
        "moving_share (fleet)": (
            days["moving_h"].sum() / days["observed_h"].sum(),
            days["moving_h"].sum() / new_observed.sum(),
        ),
        "vehicle-days that change": (0, int((days["added_h"] > 0).sum())),
        f"vehicle-days under MIN_OBSERVED_H ({config.MIN_OBSERVED_H} h)": (
            int((days["observed_h"] < config.MIN_OBSERVED_H).sum()),
            int((new_observed < config.MIN_OBSERVED_H).sum()),
        ),
        "median observed_h of the days that change": (
            days.loc[days["added_h"] > 0, "observed_h"].median(),
            new_observed[days["added_h"] > 0].median(),
        ),
    }
    out = pd.DataFrame(
        [
            {"measure": k, "current": a, "if_counted": b}
            for k, (a, b) in measures.items()
        ]
    )
    out["change"] = out["if_counted"] - out["current"]
    out["rule"] = (
        f"gap step of {lo}-{hi} s, di1 false and speed 0 at both ends, under {config.DRIFT_MIN_M} m"
    )
    return out


def vehicle_medians(days: pd.DataFrame, metric: str) -> pd.DataFrame:
    medians = days.pivot_table(
        index="vehicle_id", columns="day_type", values=metric, aggfunc="median"
    )
    return medians.dropna(subset=["working day", "weekend"])


def vehicle_test(days: pd.DataFrame, metric: str) -> dict:
    m = vehicle_medians(days, metric)
    diff = (m["weekend"] - m["working day"]).to_numpy()
    wilcoxon = sps.wilcoxon(diff)
    permutation = sps.permutation_test(
        (diff,),
        np.median,
        permutation_type="samples",
        n_resamples=N_RESAMPLES,
        random_state=config.SEED,
    )
    ci = sps.bootstrap(
        (diff,),
        np.median,
        n_resamples=N_RESAMPLES,
        method="percentile",
        random_state=config.SEED,
    ).confidence_interval
    return {
        "family": "vehicle (paired medians)",
        "metric": metric,
        "unit": "vehicle",
        "n": len(diff),
        "test": "Wilcoxon signed-rank",
        "statistic": wilcoxon.statistic,
        "p": wilcoxon.pvalue,
        "p_permutation": permutation.pvalue,
        "effect": "median of weekend - working day",
        "effect_value": np.median(diff),
        "ci_low": ci.low,
        "ci_high": ci.high,
        "share_up": np.mean(diff > 0),
    }


def pooled_test(days: pd.DataFrame, metric: str) -> dict:
    weekend = days.loc[days["day_type"] == "weekend", metric].dropna()
    working = days.loc[days["day_type"] == "working day", metric].dropna()
    result = sps.mannwhitneyu(weekend, working)
    return {
        "family": "vehicle-day (pooled, wrong unit)",
        "metric": metric,
        "unit": "vehicle-day",
        "n": len(weekend) + len(working),
        "test": "Mann-Whitney U",
        "statistic": result.statistic,
        "p": result.pvalue,
        "effect": "median weekend - median working day",
        "effect_value": weekend.median() - working.median(),
    }


def point_tests(con: duckdb.DuckDBPyConnection) -> list[dict]:
    where = "NOT is_holiday"
    speed = (
        con.execute(
            f"""SELECT is_weekend, count(*) AS n, avg(speed_kmh) AS mean, var_samp(speed_kmh) AS var
            FROM s WHERE {where} AND is_moving GROUP BY ALL"""
        )
        .df()
        .set_index("is_weekend")
    )
    t = sps.ttest_ind_from_stats(
        speed.loc[True, "mean"],
        np.sqrt(speed.loc[True, "var"]),
        speed.loc[True, "n"],
        speed.loc[False, "mean"],
        np.sqrt(speed.loc[False, "var"]),
        speed.loc[False, "n"],
        equal_var=False,
    )
    rows = [
        {
            "metric": "avg_speed_moving_kmh",
            "n": int(speed["n"].sum()),
            "test": "Welch t (moving points)",
            "statistic": t.statistic,
            "p": t.pvalue,
            "effect": "mean speed of moving points, weekend - working day",
            "effect_value": speed.loc[True, "mean"] - speed.loc[False, "mean"],
        }
    ]
    for metric, column in (("moving_share", "is_moving"), ("di2_share", "di2")):
        counts = (
            con.execute(
                f"""SELECT is_weekend, count(*) FILTER ({column}) AS yes, count(*) FILTER (NOT {column}) AS no
                FROM s WHERE {where} AND {column} IS NOT NULL GROUP BY ALL"""
            )
            .df()
            .set_index("is_weekend")
        )
        chi2 = sps.chi2_contingency(counts[["yes", "no"]].to_numpy())
        share = counts["yes"] / (counts["yes"] + counts["no"])
        rows.append(
            {
                "metric": metric,
                "n": int(counts.to_numpy().sum()),
                "test": "chi-square (points)",
                "statistic": chi2.statistic,
                "p": chi2.pvalue,
                "effect": "share of points, weekend - working day",
                "effect_value": share[True] - share[False],
            }
        )
    return [{"family": "point (wrong unit)", "unit": "point", **r} for r in rows]


def group_tests(vd: pd.DataFrame, con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    model = io.read_table("model/vehicle_day_model")[
        ["vehicle_id", "date_local", "n_trips", "night_trip_share"]
    ]
    days = vd.merge(model, on=["vehicle_id", "date_local"], how="left")
    days = days[
        (days["observed_h"] >= config.MIN_OBSERVED_H) & (days["day_type"] != "holiday")
    ]
    rows = [vehicle_test(days, m) for m in TEST_METRICS]
    rows += [pooled_test(days, m) for m in TEST_METRICS]
    rows += point_tests(con)
    out = pd.DataFrame(rows)
    out["q_bh"] = out.groupby("family")["p"].transform(lambda p: stats.bh_adjust(p))
    out["p_bonferroni"] = (
        out["p"] * out.groupby("family")["p"].transform("size")
    ).clip(upper=1)
    out["significant_bh"] = out["q_bh"] <= config.FDR_Q
    return out


def holiday_wednesdays(vd: pd.DataFrame) -> pd.DataFrame:
    model = io.read_table("model/vehicle_day_model")[
        ["vehicle_id", "date_local", "n_trips"]
    ]
    days = vd.merge(model, on=["vehicle_id", "date_local"], how="left")
    days = days[pd.to_datetime(days["date_local"]).dt.dayofweek == 2]
    out = days.groupby("date_local").agg(
        is_holiday=("is_holiday", "first"),
        vehicles=("vehicle_id", "nunique"),
        km=("km", "sum"),
        moving_h=("moving_h", "sum"),
        n_trips=("n_trips", "sum"),
    )
    for metric in WEDNESDAY_METRICS:
        out[f"{metric}_rank"] = (
            out[metric].rank(ascending=False, method="min").astype(int)
        )
    out["min_one_sided_p"] = 1 / len(out)
    return out.reset_index()


def figure_anomalies(ch: pd.DataFrame, fh: pd.DataFrame, t18: pd.DataFrame) -> None:
    fig, (ax1, ax2) = figures.subplots(12, 4.5, ncols=2)
    cells = ch[ch["moving_min"] > 0]
    ax1.scatter(
        cells["moving_min"],
        cells["avg_speed_moving_kmh"],
        s=1,
        alpha=0.3,
        color=figures.SERIES[0],
        rasterized=True,
    )
    ax1.axvline(
        config.MIN_SUPPORT_MOVING_MIN,
        color=figures.SERIES[1],
        linestyle="--",
        linewidth=1,
    )
    ax1.axhline(
        config.CELL_FAST_KMH, color=figures.INK_MUTED, linestyle="--", linewidth=0.8
    )
    ax1.set_xscale("log")
    ax1.set_xlabel("Moving time in the cell-hour (min, log scale)")
    ax1.set_ylabel("Average moving speed (km/h)")
    ax1.set_title(
        f"Cell-hours: MIN_SUPPORT_MOVING_MIN {config.MIN_SUPPORT_MOVING_MIN} min, "
        f"CELL_FAST_KMH {config.CELL_FAST_KMH}"
    )

    var = "n_vehicles_moving"
    hour_of_week = fh["hour_start_local"].dt.dayofweek * 24 + fh["hour"]
    residual = fh[var] - fh.groupby(hour_of_week)[var].transform("median")
    x = fh["hour_start_local"].dt.tz_localize(None)
    ax2.plot(x, residual, color=figures.SERIES[0], linewidth=0.6)
    flagged = t18[(t18["rule_id"] == "O13") & (t18["variable"] == var)]
    hit = fh.set_index(["date_local", "hour"]).index.isin(
        flagged.set_index(["date_local", "hour"]).index
    )
    ax2.scatter(
        x[hit],
        residual[hit],
        s=10,
        color=figures.SERIES[1],
        zorder=3,
        label="flagged (O13)",
    )
    ax2.set_xlabel("Local date")
    ax2.set_ylabel("Moving vehicles minus hour-of-week median")
    ax2.set_title("Fleet-hour residuals over the 92 days")
    ax2.legend(loc="lower left")
    fig.autofmt_xdate()
    fig.suptitle("F17. Aggregate anomalies", x=0.01, ha="left", fontweight="bold")
    figures.save_figure(fig, "f17_aggregate_anomalies")


def figure_groups(vd: pd.DataFrame, fh: pd.DataFrame) -> None:
    days = vd[vd["observed_h"] >= config.MIN_OBSERVED_H]
    fh = fh.assign(
        tod_bucket=pd.cut(
            fh["hour"], config.TOD_BUCKETS, right=False, labels=config.TOD_LABELS
        )
    )
    fig, axes = figures.subplots(13, 4.5, ncols=3)
    panels = [
        (days, "km", "day_type", DAY_TYPES, "km per vehicle-day (km)"),
        (days, "moving_share", "day_type", DAY_TYPES, "Moving share of observed time"),
        (
            fh,
            "n_vehicles_moving",
            "tod_bucket",
            config.TOD_LABELS,
            "Moving vehicles per fleet-hour",
        ),
    ]
    for ax, (df, var, group, labels, ylabel) in zip(axes, panels):
        data = [df.loc[df[group] == g, var].dropna() for g in labels]
        ax.boxplot(
            data, tick_labels=labels, showfliers=True, flierprops={"markersize": 2}
        )
        ax.set_xlabel("Day type" if group == "day_type" else "Time of day")
        ax.set_ylabel(ylabel)
        ax.tick_params(axis="x", rotation=20)
    fig.suptitle(
        f"F18. Vehicle-days by day type ({len(days):,} days with at least {config.MIN_OBSERVED_H} h) "
        "and fleet activity by time of day",
        x=0.01,
        ha="left",
        fontweight="bold",
    )
    figures.save_figure(fig, "f18_vehicle_day_by_group")


def run(dev: bool) -> None:
    vd, ch, fh = read_tables()
    con = connect()
    t18 = pd.concat(
        [
            cell_hour_outliers(ch),
            vehicle_day_outliers(vd, flagged_step_sums(con)),
            fleet_hour_outliers(fh),
        ],
        ignore_index=True,
    ).reindex(columns=T18_COLUMNS)
    tables = {
        "outliers_aggregates": t18,
        "summary_aggregates": summary_table(vd, ch, fh, t18),
        "municipality_activity": municipality_activity(ch),
        "olap_cube": olap_cube(con),
        "group_tests": group_tests(vd, con),
        "holiday_wednesdays": holiday_wednesdays(vd),
        "parked_reports_impact": parked_reports(con, vd),
    }
    for name, table in tables.items():
        io.write_report_table(table, name)
        io.count_rows(rows_out=len(table))
    figure_anomalies(ch, fh, t18)
    figure_groups(vd, fh)

    print(t18.groupby(["rule_id", "class"]).size().to_string())
    tests = tables["group_tests"]
    print(tests[["family", "metric", "p", "q_bh", "effect_value"]].to_string())
