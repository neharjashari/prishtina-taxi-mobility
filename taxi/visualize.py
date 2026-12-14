"""Visualization by data type, and the extracts the dashboards are built on.

This stage draws nothing new: it reads the tables the earlier stages wrote and shows
them with the technique that fits each data type. One variable goes in a histogram next
to a box plot, time goes in a line and a heatmap, and the spatial and higher-dimensional
types are drawn by visualize_spatial and visualize_multidim, which this module calls.

Two tables record what was drawn and what the dashboards read:
- T25 viz_catalog.csv: one row per visualization, static or interactive, with its data
  type, its technique, and where it is shown. The three modules declare their own rows;
  this one concatenates them.
- T26 bi_extracts.csv: one row per extract, with its grain, its size, and its source.

The extracts go to data/processed/bi/ as CSV, not into the export directory, because the
export stage wipes that directory before it rebuilds the package; it copies them in.
They are published on a public dashboard service, so bi_point_sample.csv has the night
and ignition-off positions withheld (rule S01) before it is written.

Outputs:
- T25 viz_catalog.csv, T26 bi_extracts.csv;
- F22 one variable: histogram and box plot of four variables, point- and time-weighted;
- F23 time: the 92 days of the window, and hour of day against day of week;
- the extracts bi_calendar, bi_vehicle_day, bi_fleet_hour, bi_point_sample.
"""

import importlib
from pathlib import Path

import duckdb
import matplotlib.colors as mcolors
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from taxi import PipelineError, config, figures, io, sample, stats

# Time weight of a point: the duration of the step that starts at it, 0 across a gap.
# The same expression explore_points uses, so the two figures weight time identically.
TIME_WEIGHT = "CASE WHEN NOT gap_after AND dt_s IS NOT NULL THEN dt_s ELSE 0 END"

WEEKDAYS = [
    "Monday",
    "Tuesday",
    "Wednesday",
    "Thursday",
    "Friday",
    "Saturday",
    "Sunday",
]
# A day is one of these three, so a dashboard filters on one field instead of two flags.
DAY_TYPES = ["working day", "weekend", "holiday"]

# Modules that draw the other data types. They are called through importlib so this
# stage still runs while one of them is being written; the run says which are missing.
MODULES = ("taxi.visualize_spatial", "taxi.visualize_multidim")

# T25 rows for the figures of this module. Every module declares its own, including one
# row per dashboard sheet once the workbook exists.
CATALOG = [
    {
        "viz_id": "F22a",
        "data_type": "one variable",
        "technique": "histogram",
        "static_or_interactive": "static",
        "source": "processed/points",
        "measure": "reported speed (km/h), by points and by time",
        "what_it_shows": (
            "the shape of the speed distribution, and how much it moves when time, "
            "not point count, is the weight"
        ),
        "where": "f22_distributions_by_type.png",
    },
    {
        "viz_id": "F22b",
        "data_type": "one variable",
        "technique": "box plot",
        "static_or_interactive": "static",
        "source": "processed/points, processed/trips, processed/vehicle_day",
        "measure": "speed (km/h), step distance (m), trip distance (km), daily km",
        "what_it_shows": (
            "the five numbers of each distribution and how much lies beyond the fences; "
            "beyond a fence is unusual, not wrong"
        ),
        "where": "f22_distributions_by_type.png",
    },
    {
        "viz_id": "F23a",
        "data_type": "time",
        "technique": "line",
        "static_or_interactive": "static",
        "source": "processed/vehicle_day",
        "measure": "kilometres per day, vehicles reporting per day",
        "what_it_shows": (
            "the 92 days of the window with the weekends marked and Kurban Bajram "
            "labelled; described, not tested"
        ),
        "where": "f23_time_series.png",
    },
    {
        "viz_id": "F23b",
        "data_type": "time, categorical pair",
        "technique": "heatmap",
        "static_or_interactive": "static",
        "source": "processed/fleet_hour",
        "measure": "vehicles moving, averaged over the weeks",
        "what_it_shows": "the weekly rhythm: hour of day against day of week",
        "where": "f23_time_series.png",
    },
]

# The labels the calendar join adds to an extract, described once.
DAY_LABEL_ROWS = {
    "weekday": {
        "unit": "",
        "attribute_type": "nominal",
        "values": ", ".join(WEEKDAYS),
        "description": "Name of the day of the week, from ts_local.",
        "source": "calendar_2023.csv",
    },
    "week": {
        "unit": "",
        "attribute_type": "ordinal",
        "values": "ISO week number",
        "description": "ISO week of the date, so a dashboard can group the window by week.",
        "source": "calendar_2023.csv",
    },
    "month": {
        "unit": "",
        "attribute_type": "nominal",
        "values": "June, July, August",
        "description": "Name of the month of the date.",
        "source": "calendar_2023.csv",
    },
    "day_type": {
        "unit": "",
        "attribute_type": "nominal",
        "values": ", ".join(DAY_TYPES),
        "description": (
            "The two day flags as one field, so a dashboard filters on one. A holiday "
            "counts as a holiday whatever day of the week it falls on."
        ),
        "source": "derived from is_weekend and is_holiday",
    },
}

# The calendar is a dimension of its own: these columns come from no other dataset.
CALENDAR_ROWS = {
    "date_local": {
        "unit": "date",
        "attribute_type": "interval",
        "values": f"{config.STUDY_START.date()} to {(config.STUDY_END - pd.Timedelta(days=1)).date()}",
        "description": "Calendar day in Europe/Skopje. The key every daily extract joins on.",
        "source": "calendar_2023.csv",
    },
    "dow": {
        "unit": "",
        "attribute_type": "ordinal",
        "values": "0 Monday to 6 Sunday",
        "description": "Day of the week as a number, for sorting.",
        "source": "calendar_2023.csv",
    },
    "is_weekend": {
        "unit": "",
        "attribute_type": "binary",
        "values": "true, false",
        "description": "Saturday or Sunday.",
        "source": "calendar_2023.csv",
    },
    "is_holiday": {
        "unit": "",
        "attribute_type": "binary",
        "values": "true, false",
        "description": (
            "An official holiday. Only Kurban Bajram, Wed June 28 2023, falls in the window."
        ),
        "source": "Ministry of Internal Affairs 2023 holiday list",
    },
    "holiday_name": {
        "unit": "",
        "attribute_type": "nominal",
        "values": "empty, or the name of the holiday",
        "description": "Name of the holiday, empty on every other day.",
        "source": "Ministry of Internal Affairs 2023 holiday list",
    },
}

_manifest: list[dict] = []
_catalog: list[dict] = []


# --- Extracts -------------------------------------------------------------------------


def inherit_rows(
    df: pd.DataFrame, sources: list[str], extra: dict[str, dict]
) -> list[dict]:
    """Dictionary rows for an extract: a column keeps the description of the dataset it comes from.

    An extract is a copy of a dataset with its labels joined on, so restating the
    descriptions would let the two drift apart. `extra` describes the columns the
    extract adds, and wins over an inherited row of the same name.
    """
    dictionary = io.read_dictionary()
    fields = ("unit", "attribute_type", "values", "description", "source")
    known: dict[str, dict] = {}
    for dataset in sources:
        for _, row in dictionary[dictionary["dataset"] == dataset].iterrows():
            known.setdefault(row["column"], {field: row[field] for field in fields})
    rows, missing = [], []
    for column in df.columns:
        if column in extra:
            rows.append({"column": column, **extra[column]})
        elif column in known:
            rows.append({"column": column, **known[column]})
        else:
            missing.append(column)
    if missing:
        raise PipelineError(
            f"No data dictionary row for {missing} in {sources}: describe them in the "
            f"extract's own rows."
        )
    return rows


def write_extract(
    df: pd.DataFrame,
    name: str,
    grain: str,
    source: str,
    dictionary: list[dict],
    notes: str = "",
) -> Path:
    """Write one dashboard extract to config.bi_dir(), document it, and record it for T26.

    Every extract of every module goes through here, so the manifest, the dictionary
    rows, and the row counts of the run log are produced in one place. The dictionary
    rows are required: these files are published, and io.write_dictionary raises when
    they do not match the columns.
    """
    io.write_dictionary(f"processed/bi/{name}", dictionary, df, owner="visualize")
    path = config.bi_dir() / f"{name}.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, encoding="utf-8")
    io.count_rows(rows_out=len(df))
    _manifest.append(
        {
            "file": path.name,
            "grain": grain,
            "rows": len(df),
            "columns": len(df.columns),
            "column_names": ", ".join(df.columns),
            "source": source,
            "notes": notes,
        }
    )
    return path


def add_catalog(rows: list[dict]) -> None:
    """Add a module's T25 rows. Called by every module that draws something."""
    _catalog.extend(rows)


def day_type(is_weekend: pd.Series, is_holiday: pd.Series) -> pd.Series:
    """working day, weekend, or holiday. A holiday counts as a holiday whatever day it falls on."""
    out = pd.Series("working day", index=is_weekend.index, dtype="string")
    out[is_weekend.to_numpy(bool)] = "weekend"
    out[is_holiday.to_numpy(bool)] = "holiday"
    return out


def calendar() -> pd.DataFrame:
    """The date dimension of the study window: one row per day, with its labels."""
    cal = pd.read_csv(
        config.CALENDAR_CSV,
        usecols=["date", "is_weekend", "is_holiday", "holiday_name"],
        dtype={"date": str, "is_weekend": bool, "is_holiday": bool},
        true_values=["true"],
        false_values=["false"],
        keep_default_na=False,
    )
    ts = pd.to_datetime(cal["date"], format="%Y-%m-%d")
    window = (ts >= config.STUDY_START) & (ts < config.STUDY_END)
    cal, ts = cal[window].reset_index(drop=True), ts[window].reset_index(drop=True)
    cal["date_local"] = ts.dt.date
    cal["dow"] = ts.dt.dayofweek.astype("int8")
    cal["weekday"] = ts.dt.dayofweek.map(dict(enumerate(WEEKDAYS)))
    cal["week"] = ts.dt.isocalendar().week.astype("int16")
    cal["month"] = ts.dt.month_name()
    cal["day_type"] = day_type(cal["is_weekend"], cal["is_holiday"])
    columns = [
        "date_local",
        "dow",
        "weekday",
        "week",
        "month",
        "is_weekend",
        "is_holiday",
        "holiday_name",
        "day_type",
    ]
    return cal[columns]


def _label_days(
    df: pd.DataFrame, cal: pd.DataFrame, on: str = "date_local"
) -> pd.DataFrame:
    """Add weekday, week, month, and day_type from the calendar, without adding rows."""
    labels = cal[["date_local", "weekday", "week", "month", "day_type"]]
    out = df.merge(labels, how="left", left_on=on, right_on="date_local")
    if on != "date_local":
        out = out.drop(columns=["date_local"])
    if len(out) != len(df) or out["day_type"].isna().any():
        raise PipelineError(
            f"Calendar join changed the row count or left days unlabelled: "
            f"{len(df):,} in, {len(out):,} out, {int(out['day_type'].isna().sum()):,} unlabelled"
        )
    return out


def extract_vehicle_day(cal: pd.DataFrame) -> pd.DataFrame:
    df = io.read_table("vehicle_day")
    io.count_rows(rows_in=len(df))
    out = _label_days(df, cal)
    write_extract(
        out,
        "bi_vehicle_day",
        "vehicle x day",
        "processed/vehicle_day.parquet joined to the calendar",
        inherit_rows(out, ["processed/vehicle_day"], DAY_LABEL_ROWS),
        "the day type replaces the two flags, so a dashboard filters on one field",
    )
    return out


def extract_fleet_hour(cal: pd.DataFrame) -> pd.DataFrame:
    df = io.read_table("fleet_hour")
    io.count_rows(rows_in=len(df))
    df = df.copy()
    df["date_local"] = df["hour_start_local"].dt.date
    df["hour"] = df["hour_start_local"].dt.hour.astype("int8")
    out = _label_days(df, cal)
    write_extract(
        out,
        "bi_fleet_hour",
        "hour of the study window",
        "processed/fleet_hour.parquet joined to the calendar",
        inherit_rows(
            out,
            ["processed/fleet_hour", "processed/points"],
            DAY_LABEL_ROWS,
        ),
        "date and hour come from ts_local in pandas, never from a SQL date function",
    )
    return out


# Columns of the point extract. Enough to map a point and filter it, nothing more.
POINT_SAMPLE_COLUMNS = [
    "vehicle_id",
    "ts_local",
    "date_local",
    "hour",
    "tod_bucket",
    "lat",
    "lon",
    "cell_id",
    "municipality",
    "in_kosovo",
    "speed_kmh",
    "is_moving",
    "di1",
    "di2",
    "trip_id",
]


def extract_point_sample(cal: pd.DataFrame) -> pd.DataFrame:
    """A stratified sample of the final points for the dashboards' map, S01 applied.

    Drawn with the same stratified sampler the sample stage uses (every vehicle x local
    hour stratum keeps its share), then cut to BI_POINT_SAMPLE_N with SEED. The night
    positions of parked vehicles are withheld before the file is written, because this
    file is uploaded to a public dashboard service.
    """
    total = sum(
        pq.ParquetFile(path).metadata.num_rows
        for path in sorted(config.points_dir("final").glob("*.parquet"))
    )
    if not total:
        raise PipelineError(
            "No final points: run the features and trips stages before visualize."
        )
    io.count_rows(rows_in=total)
    frac = min(1.0, config.BI_POINT_SAMPLE_N / total)
    df = sample.stratified(frac, "final")
    if len(df) > config.BI_POINT_SAMPLE_N:
        rng = np.random.default_rng(config.SEED)
        keep = rng.choice(len(df), config.BI_POINT_SAMPLE_N, replace=False)
        df = df.iloc[np.sort(keep)]
    df = df[POINT_SAMPLE_COLUMNS].reset_index(drop=True)
    df = sample.withhold_overnight(df)
    withheld = int(df["coords_withheld"].sum())
    out = _label_days(df, cal)
    write_extract(
        out,
        "bi_point_sample",
        "point, a stratified sample of the final points",
        "processed/points",
        inherit_rows(
            out,
            ["processed/points", "sample/points_sample"],
            DAY_LABEL_ROWS,
        ),
        f"{frac:.4%} of {total:,} points; {withheld:,} night positions withheld (S01)",
    )
    return out


# --- F22: one variable ------------------------------------------------------------------


def _connect() -> duckdb.DuckDBPyConnection:
    files = str(config.points_dir("final") / "*.parquet")
    con = duckdb.connect()
    con.execute(
        f"CREATE VIEW p AS SELECT *, {TIME_WEIGHT} AS w FROM read_parquet('{files}')"
    )
    return con


def _value_counts(
    con: duckdb.DuckDBPyConnection, column: str, resolution: float, where: str
) -> pd.DataFrame:
    """The variable grouped into values rounded to a resolution, with points and time at each.

    28.5 million points do not fit in memory; a histogram only needs the counts, and at
    this resolution the quantiles computed from them are exact to the resolution.
    """
    return con.execute(
        f"SELECT round({column} / {resolution}) * {resolution} AS value, "
        f"count(*)::DOUBLE AS points, sum(w)::DOUBLE AS seconds "
        f"FROM p WHERE {column} IS NOT NULL AND {where} GROUP BY 1 ORDER BY 1"
    ).df()


def box_stats(
    values: np.ndarray, weights: np.ndarray, label: str
) -> tuple[dict, float]:
    """Box plot five numbers from weighted values, and the weight share beyond the fences."""
    q1, med, q3 = stats.weighted_quantile(values, weights, [0.25, 0.5, 0.75])
    lo, hi = q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)
    inside = (values >= lo) & (values <= hi)
    beyond = float(weights[~inside].sum() / weights.sum()) if weights.sum() else 0.0
    return (
        {
            "med": float(med),
            "q1": float(q1),
            "q3": float(q3),
            "whislo": float(values[inside].min()) if inside.any() else float(med),
            "whishi": float(values[inside].max()) if inside.any() else float(med),
            "fliers": [],
            "label": label,
        },
        beyond,
    )


def _histogram(ax, values, weights, bins, color, label) -> None:
    ax.hist(
        values,
        bins=bins,
        weights=weights / weights.sum(),
        histtype="step",
        linewidth=1.6,
        color=color,
        label=label,
    )


def _bins(values: np.ndarray, log: bool, resolution: float = 0.0) -> np.ndarray:
    """Bin edges: as many as the data supports, and never narrower than the resolution.

    Below the resolution of a rounded variable, log-spaced edges produce empty bins
    between full ones, and the histogram shows a comb that is an artefact of the
    rounding rather than a property of the data.
    """
    count = int(np.clip(np.sqrt(len(values)), 10, 60))
    if not log:
        return np.linspace(0, values.max(), count + 1)
    edges = np.logspace(
        np.log10(max(values.min(), 1e-3)), np.log10(values.max()), count + 1
    )
    return np.unique(np.round(edges / resolution) * resolution) if resolution else edges


def five_numbers(box: dict, fmt: str = ",.0f") -> str:
    """The box plot's five numbers as one line, for the second line of an axis label."""
    return (
        f"whisker {box['whislo']:{fmt}}, Q1 {box['q1']:{fmt}}, median {box['med']:{fmt}}, "
        f"Q3 {box['q3']:{fmt}}, whisker {box['whishi']:{fmt}}"
    )


def figure_distributions(con: duckdb.DuckDBPyConnection) -> dict[str, float]:
    """F22: a histogram and a box plot of four variables, one per row."""
    speed = _value_counts(con, "speed_kmh", 1.0, "TRUE")
    step = _value_counts(con, "dist_m", 1.0, "NOT gap_after")
    trips = io.read_table("trips")
    rides = trips[trips["trip_class"] == "ride"]
    trip_km = rides["distance_m"].to_numpy(float) / 1_000
    trip_km = trip_km[trip_km > 0]
    daily_km = io.read_table("vehicle_day")["km"].to_numpy(float)
    daily_km = daily_km[np.isfinite(daily_km)]

    fig, axes = figures.subplots(11.0, 13.0, nrows=4, ncols=2)
    beyond: dict[str, float] = {}

    # Row 1: reported speed, weighted by points and by time. The two weightings answer
    # different questions: how a reading looks, and how a second of the window looks.
    # A parked taxi reports speed 0, and that one value holds most of both weights, so
    # the count axis is logarithmic: on a linear one the zero bar hides every other.
    values = speed["value"].to_numpy(float)
    weightings = (
        (speed["points"].to_numpy(float), figures.SERIES[0], "by points"),
        (speed["seconds"].to_numpy(float), figures.SERIES[1], "by time"),
    )
    for weights, color, label in weightings:
        _histogram(axes[0, 0], values, weights, np.arange(0, 162, 2.0), color, label)
    at_zero = {
        label: float(weights[values == 0].sum() / weights.sum())
        for weights, _, label in weightings
    }
    standing = ", ".join(f"{share:.0%} {label}" for label, share in at_zero.items())
    axes[0, 0].set(
        xlabel=f"reported speed (km/h)\nstanding still (0 km/h): {standing}",
        ylabel="share of weight (log)",
        yscale="log",
    )
    axes[0, 0].set_title("Reported speed: histogram", loc="left")
    axes[0, 0].legend(frameon=False)

    boxes = []
    for weights, _, label in weightings:
        box, share = box_stats(values, weights, label)
        boxes.append(box)
        beyond[f"speed {label}"] = share
    axes[0, 1].bxp(boxes, orientation="horizontal", showfliers=False)
    axes[0, 1].set(
        xlabel="reported speed (km/h)\n"
        + "\n".join(f"{box['label']}: {five_numbers(box)}" for box in boxes)
    )
    axes[0, 1].set_title("Reported speed: box plot", loc="left")

    # Rows 2-4: one weighting each, on a log axis where the variable is skewed.
    panels = [
        (
            step["value"].to_numpy(float),
            step["points"].to_numpy(float),
            "step distance (m, log)",
            "share of steps (log)",
            "Step distance",
            True,
            1.0,
        ),
        (
            trip_km,
            np.ones_like(trip_km),
            "trip distance (km, log)",
            "share of trips",
            "Trip distance, rides only",
            True,
            0.0,
        ),
        (
            daily_km,
            np.ones_like(daily_km),
            "kilometres per vehicle-day",
            "share of vehicle-days",
            "Kilometres per vehicle-day",
            False,
            0.0,
        ),
    ]
    for row, (values, weights, xlabel, ylabel, title, log, resolution) in enumerate(
        panels, start=1
    ):
        positive = values > 0
        v, w = (values[positive], weights[positive]) if log else (values, weights)
        _histogram(
            axes[row, 0], v, w, _bins(v, log, resolution), figures.SERIES[0], None
        )
        axes[row, 0].set(xlabel=xlabel, ylabel=ylabel)
        axes[row, 0].set_title(f"{title}: histogram", loc="left")
        box, share = box_stats(v, w, "")
        beyond[title.lower()] = share
        axes[row, 1].bxp([box], orientation="horizontal", showfliers=False)
        numbers = five_numbers(box, ",.1f" if title.startswith("Trip") else ",.0f")
        axes[row, 1].set(
            xlabel=f"{xlabel}\n{numbers}\n{share:.2%} of the weight beyond the fences",
            yticks=[],
        )
        axes[row, 1].set_title(f"{title}: box plot", loc="left")
        if log:
            axes[row, 0].set_xscale("log")
            axes[row, 1].set_xscale("log")
        if ylabel.endswith("(log)"):
            axes[row, 0].set_yscale("log")
        if not log:
            axes[row, 0].xaxis.set_major_formatter(
                mticker.StrMethodFormatter("{x:,.0f}")
            )

    for ax in axes.flat:
        ax.margins(x=0.02)
    fig.suptitle(
        "One variable at a time: what the histogram shows and what the box plot summarises",
        x=0.01,
        ha="left",
    )
    figures.save_figure(fig, "f22_distributions_by_type")
    return beyond


# --- F23: time ---------------------------------------------------------------------------


def figure_time_series(cal: pd.DataFrame) -> dict[str, float]:
    """F23: the 92 days of the window, and the weekly rhythm as a heatmap."""
    day = io.read_table("vehicle_day")
    daily = (
        day.groupby("date_local")
        .agg(km=("km", "sum"), vehicles=("vehicle_id", "nunique"))
        .reset_index()
    )
    daily = daily.merge(cal, how="left", on="date_local").sort_values("date_local")
    dates = pd.to_datetime(daily["date_local"])

    fleet = io.read_table("fleet_hour")
    fleet = fleet.assign(
        dow=fleet["hour_start_local"].dt.dayofweek,
        hour=fleet["hour_start_local"].dt.hour,
    )
    grid = (
        fleet.groupby(["dow", "hour"])["n_vehicles_moving"]
        .mean()
        .unstack("hour")
        .reindex(index=range(7), columns=range(24))
    )

    fig, axes = figures.subplots(11.0, 9.0, nrows=3, ncols=1)
    axes[0].sharex(axes[1])
    axes[0].tick_params(labelbottom=False)
    axes[1].yaxis.set_major_locator(mticker.MaxNLocator(integer=True))
    holidays = daily[daily["is_holiday"]]

    for ax, column, label in (
        (axes[0], "km", "kilometres per day"),
        (axes[1], "vehicles", "vehicles reporting per day"),
    ):
        for start in dates[daily["is_weekend"].to_numpy(bool)]:
            ax.axvspan(start, start + pd.Timedelta(days=1), color=figures.GRID, lw=0)
        ax.plot(dates, daily[column], color=figures.SERIES[0], linewidth=1.4)
        ax.set(ylabel=label, ylim=(0, None))
        for _, row in holidays.iterrows():
            ax.axvline(pd.Timestamp(row["date_local"]), color=figures.SERIES[1], lw=1.2)
            ax.annotate(
                row["holiday_name"] or "holiday",
                (pd.Timestamp(row["date_local"]), ax.get_ylim()[1]),
                xytext=(4, -10),
                textcoords="offset points",
                color=figures.SERIES[1],
                fontsize=8,
            )
        ax.yaxis.set_major_formatter(mticker.StrMethodFormatter("{x:,.0f}"))
    axes[0].set_title("The 92 days of the window (weekends shaded)", loc="left")
    axes[1].set_title("Vehicles reporting per day", loc="left")
    axes[1].set(xlabel="date (Europe/Skopje)")

    mesh = axes[2].pcolormesh(
        np.arange(25),
        np.arange(8),
        grid.to_numpy(float),
        cmap=mcolors.LinearSegmentedColormap.from_list("blue", figures.SEQUENTIAL_BLUE),
        shading="flat",
    )
    axes[2].set(
        xlabel="hour of day (Europe/Skopje)",
        xticks=np.arange(24) + 0.5,
        xticklabels=[f"{h:02d}" for h in range(24)],
        yticks=np.arange(7) + 0.5,
        yticklabels=WEEKDAYS,
    )
    axes[2].invert_yaxis()
    axes[2].set_title("Hour of day against day of week", loc="left")
    fig.colorbar(mesh, ax=axes[2], label="vehicles moving (mean over the weeks)")

    fig.suptitle(
        "Time: the window day by day, and the week it repeats", x=0.01, ha="left"
    )
    figures.save_figure(fig, "f23_time_series")
    return {
        "busiest day km": float(daily["km"].max()),
        "quietest day km": float(daily["km"].min()),
    }


# --- Stage -----------------------------------------------------------------------------


def _call_modules(dev: bool) -> list[str]:
    """Run the other visualization modules. Returns the names of the ones not written yet."""
    missing = []
    for name in MODULES:
        try:
            module = importlib.import_module(name)
        except ModuleNotFoundError as exc:
            if exc.name != name:
                raise
            missing.append(name)
            continue
        run_fn = getattr(module, "run", None)
        if run_fn is None:
            missing.append(name)
            continue
        run_fn(dev)
    return missing


def run(dev: bool) -> None:
    _manifest.clear()
    _catalog.clear()
    add_catalog(CATALOG)

    cal = calendar()
    write_extract(
        cal,
        "bi_calendar",
        "day of the study window",
        str(config.CALENDAR_CSV.relative_to(config.ROOT)),
        inherit_rows(cal, ["processed/points"], CALENDAR_ROWS | DAY_LABEL_ROWS),
        "the date dimension every other extract joins to",
    )
    extract_vehicle_day(cal)
    extract_fleet_hour(cal)
    extract_point_sample(cal)

    con = _connect()
    beyond = figure_distributions(con)
    span = figure_time_series(cal)
    con.close()

    missing = _call_modules(dev)

    catalog = pd.DataFrame(_catalog)
    manifest = pd.DataFrame(_manifest).sort_values("file")
    io.write_report_table(catalog, "viz_catalog")
    io.write_report_table(manifest, "bi_extracts")
    io.count_rows(rows_out=len(catalog) + len(manifest))

    print(
        f"{len(catalog)} visualizations catalogued, "
        f"{len(manifest)} extracts ({manifest['rows'].sum():,} rows)"
    )
    for name, share in beyond.items():
        print(f"beyond the box plot fences, {name}: {share:.2%} of the weight")
    print(
        f"daily kilometres from {span['quietest day km']:,.0f} to {span['busiest day km']:,.0f}"
    )
    if missing:
        print(
            f"not written yet, their figures and extracts are missing: {', '.join(missing)}"
        )
