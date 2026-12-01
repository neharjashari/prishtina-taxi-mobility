"""Removal of errors: points_clean to points_screened.

For each vehicle, the rules O01-O04 found by the detect stage (point_flags.parquet) are
applied with the action config.OUTLIER_ACTIONS gives them, in the order they assume: O01,
then the steps are recomputed with clean.add_steps, then O02, O04 and O03. "drop" removes
the points; "set_na" blanks what the rule found wrong (O02 and O04: dist_m and
implied_speed_kmh of the step, dt_s stays; O03: speed_kmh, which M2 fills again as in the
clean stage); "flag" changes nothing, and the detections stay in point_flags. Every rule
is logged in cleaning_log.csv, also when it affects no row.

What the removal changes (T17 screen_impact.csv, F16): the same measures, with the
functions of aggregate.py, on points_clean (before) and on points_screened (after), per
vehicle and for the whole fleet, together with the rows each rule affected.
"""

import numpy as np
import pandas as pd

from taxi import PipelineError, aggregate, clean, config, figures, io, missing, outliers
from taxi.ingest import INTERIM_DICTIONARY

STAGE = "screen"
SCREENED_DATASET = "processed/points_screened"
STEP_COLUMNS = ["dist_m", "implied_speed_kmh"]
HIST_BINS = np.logspace(-1, 5, 121)
NOTES = {
    "O01": "spike: the position jumps away and back",
    "O02": f"step faster than JUMP_KMH ({config.JUMP_KMH} km/h): dist_m and "
    "implied_speed_kmh",
    "O03": f"reported speed its neighbours cannot explain (ACCEL_MAX_MS2 "
    f"{config.ACCEL_MAX_MS2} m/s²): speed_kmh",
    "O04": f"parked drift of DRIFT_MIN_M ({config.DRIFT_MIN_M} m) or more: dist_m and "
    "implied_speed_kmh",
}

SCREENED_DICTIONARY = [
    {
        "column": "outlier_rule",
        "attribute_type": "nominal",
        "values": "rule ids (O02, O03, O04), several joined with a comma; NA",
        "description": "The outlier rules that changed this row: those whose action in "
        "config.OUTLIER_ACTIONS is set_na, which blanks what the rule found wrong (O02, O04: "
        "dist_m and implied_speed_kmh of the step that starts here, dt_s is kept; O03: "
        "speed_kmh, which M2 may fill again, speed_imputed). Rules whose action is flag change "
        "nothing; their detections are in outliers/point_flags.",
        "source": "outliers/point_flags",
        "owner": STAGE,
    },
]


def run(dev: bool) -> None:
    ids = io.vehicle_ids("clean")
    if not ids:
        raise PipelineError("No clean points: run the clean stage first.")
    for stale in sorted(set(io.vehicle_ids("screened")) - set(ids)):
        io.points_path("screened", stale).unlink()

    flags = io.read_table(outliers.FLAGS_TABLE)
    rows, days, cells = [], {"before": [], "after": []}, {"before": [], "after": []}
    hist = {"before": 0, "after": 0}
    for v in ids:
        before = io.read_points("clean", [v])
        df = screen_vehicle(before, flags[flags["vehicle_id"] == v])
        io.write_points(df, "screened")
        for when, part in (("before", before), ("after", df)):
            s = aggregate.steps(part)
            vd = aggregate.vehicle_day(part, s)
            days[when].append(vd)
            cells[when].append(
                aggregate.cell_hour_part(part, s)[["t_speed", "d_speed"]]
            )
            hist[when] = (
                hist[when]
                + np.histogram(part["implied_speed_kmh"].dropna(), HIST_BINS)[0]
            )
            rows.append({"vehicle_id": v, "when": when, **vehicle_measures(part, vd)})

    dictionary = (
        [{**r, "owner": "ingest"} for r in INTERIM_DICTIONARY]
        + [{**r, "owner": "clean"} for r in clean.CLEAN_DICTIONARY]
        + SCREENED_DICTIONARY
    )
    io.write_dictionary(SCREENED_DATASET, dictionary, df, owner=STAGE)

    days = {when: pd.concat(parts, ignore_index=True) for when, parts in days.items()}
    impact = impact_table(rows, cells)
    io.write_report_table(impact, "screen_impact")
    figure_before_after(hist, days)
    fleet = impact[impact["vehicle_id"] == "all"].set_index("measure")
    print(fleet[["before", "after", "change"]].to_string())


def screen_vehicle(df: pd.DataFrame, flags: pd.DataFrame) -> pd.DataFrame:
    vehicle_id = int(df["vehicle_id"].iloc[0])
    df = df.sort_values(["ts_utc", "source_row"], kind="stable").reset_index(drop=True)
    rows_in = len(df)
    dropped = 0

    def flagged(rule_id: str) -> pd.Series:
        return df["source_row"].isin(
            flags.loc[flags["rule_id"] == rule_id, "source_row"]
        )

    def apply(rule_id: str, columns: list[str]) -> None:
        nonlocal df, dropped
        mask = flagged(rule_id)
        n = int(mask.sum())
        action = config.OUTLIER_ACTIONS[rule_id]
        io.log_step(STAGE, rule_id, action, vehicle_id, len(df), n, NOTES[rule_id])
        if action == "drop" and n > config.MAX_DROP_SHARE * rows_in:
            raise PipelineError(
                f"Vehicle {vehicle_id}: {rule_id} drops {n:,} of {rows_in:,} rows "
                f"({n / rows_in:.2%}), above MAX_DROP_SHARE ({config.MAX_DROP_SHARE:.0%}). "
                "Look at the rows before changing anything."
            )
        if action == "drop":
            df = df[~mask].reset_index(drop=True)
            dropped += n
        if action == "set_na":
            df.loc[mask, columns] = np.nan

    apply("O01", [])
    clean.add_steps(df)
    apply("O02", STEP_COLUMNS)
    apply("O04", STEP_COLUMNS)
    apply("O03", ["speed_kmh"])

    missing_speed = df["speed_kmh"].isna()
    estimate = missing.speed_estimate(df, config.IMPUTE_METHOD)
    filled = (
        missing_speed
        & missing.impute_eligible(df, config.IMPUTE_MAX_DT_S)
        & estimate.notna()
    )
    df["speed_kmh"] = df["speed_kmh"].mask(filled, estimate)
    df["speed_imputed"] = df["speed_imputed"] | filled
    io.log_step(
        STAGE,
        "M2",
        "impute",
        vehicle_id,
        len(df),
        int(filled.sum()),
        f"{int(missing_speed.sum()):,} speeds missing after O03, "
        f"{int(filled.sum()):,} filled with {config.IMPUTE_METHOD}",
    )

    changed = flags[
        flags["rule_id"].map(config.OUTLIER_ACTIONS) == "set_na"
    ].sort_values("rule_id")
    labels = changed.groupby("source_row")["rule_id"].agg(",".join)
    df["outlier_rule"] = df["source_row"].map(labels).astype("string")

    if len(df) + dropped != rows_in:
        raise PipelineError(
            f"Vehicle {vehicle_id}: {len(df):,} kept + {dropped:,} dropped != {rows_in:,} rows in"
        )
    return df


def vehicle_measures(df: pd.DataFrame, days: pd.DataFrame) -> dict:
    return {
        "points": len(df),
        "km": days["km"].sum(),
        "observed_h": days["observed_h"].sum(),
        "moving_h": days["moving_h"].sum(),
        "max_implied_speed_kmh": df["implied_speed_kmh"].max(),
        f"vehicle_days_above_{config.DAY_HIGH_KM}_km": (
            days["km"] > config.DAY_HIGH_KM
        ).sum(),
    }


def cell_hour_counts(parts: list[pd.DataFrame]) -> dict:
    sums = pd.concat(parts).groupby(level=[0, 1, 2]).sum()
    cell_speed = aggregate.speed(sums["d_speed"], sums["t_speed"])
    return {
        f"cell_hours_above_{config.JUMP_KMH}_kmh": (cell_speed > config.JUMP_KMH).sum(),
        f"cell_hours_above_{config.CELL_FAST_KMH}_kmh": (
            cell_speed > config.CELL_FAST_KMH
        ).sum(),
        "max_cell_hour_speed_kmh": cell_speed.max(),
    }


def impact_table(rows: list[dict], cells: dict) -> pd.DataFrame:
    long = pd.DataFrame(rows).melt(["vehicle_id", "when"], var_name="measure")
    per_vehicle = long.pivot_table(
        index=["vehicle_id", "measure"], columns="when", values="value", sort=False
    ).reset_index()

    fleet = per_vehicle.groupby("measure", sort=False)[["before", "after"]].sum()
    fleet.loc["max_implied_speed_kmh"] = per_vehicle.loc[
        per_vehicle["measure"] == "max_implied_speed_kmh", ["before", "after"]
    ].max()
    counts = {when: cell_hour_counts(parts) for when, parts in cells.items()}
    fleet = (
        pd.concat([fleet, pd.DataFrame(counts)]).rename_axis("measure").reset_index()
    )

    log = io.read_log()
    log = log[log["stage"] == STAGE]
    rules = pd.DataFrame(
        {
            "vehicle_id": log["vehicle_id"].astype(int),
            "measure": log["rule_id"] + " rows " + log["action"],
            "before": 0,
            "after": log["rows_affected"],
        }
    )
    rule_fleet = rules.groupby("measure", as_index=False, sort=False)[
        ["before", "after"]
    ].sum()

    out = pd.concat(
        [
            pd.concat([rule_fleet, fleet]).assign(vehicle_id="all"),
            pd.concat([rules, per_vehicle]).astype({"vehicle_id": str}),
        ],
        ignore_index=True,
    )
    out["change"] = out["after"] - out["before"]
    return out[["vehicle_id", "measure", "before", "after", "change"]].round(3)


def figure_before_after(hist: dict, days: dict) -> None:
    fig, (ax1, ax2) = figures.subplots(11, 4.5, ncols=2)
    for i, when in enumerate(["before", "after"]):
        label = "points_clean (before)" if when == "before" else "screened (after)"
        ax1.stairs(hist[when], HIST_BINS, color=figures.SERIES[i], label=label)
    ax1.axvline(config.JUMP_KMH, color=figures.INK_MUTED, linestyle="--", linewidth=0.8)
    ax1.set_xscale("log")
    ax1.set_yscale("log")
    ax1.set_xlabel("Implied speed of the step (km/h, log scale)")
    ax1.set_ylabel("Steps (log scale)")
    ax1.set_title(f"Implied speed (dashed: JUMP_KMH, {config.JUMP_KMH} km/h)")
    ax1.legend()

    keys = ["vehicle_id", "date_local"]
    both = days["before"][[*keys, "km"]].merge(
        days["after"][[*keys, "km"]], on=keys, suffixes=("_before", "_after")
    )
    ax2.scatter(
        both["km_before"], both["km_after"], s=6, color=figures.SERIES[0], alpha=0.6
    )
    top = both[["km_before", "km_after"]].to_numpy().max() * 1.05
    ax2.plot([0, top], [0, top], color=figures.INK_MUTED, linewidth=0.8, linestyle="--")
    ax2.set_xlim(0, top)
    ax2.set_ylim(0, top)
    ax2.set_xlabel("km per vehicle-day, before (km)")
    ax2.set_ylabel("km per vehicle-day, after (km)")
    ax2.set_title(f"Daily km ({len(both):,} vehicle-days; dashed: no change)")
    fig.suptitle(
        "F16. Before and after removing the errors",
        x=0.01,
        ha="left",
        fontweight="bold",
    )
    figures.save_figure(fig, "f16_screen_before_after")
