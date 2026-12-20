"""Two variables and many variables at once: F26, F27, F28, and the extracts of the trip workbook.

- F26: trip distance against duration, as a scatter coloured by trip class and as a hexbin
  of the same trips, both on log axes. On log axes a constant speed is a straight line, so
  the TRIP_MAX_AVG_KMH line separates the trips that need review.
- F27: parallel coordinates of the standardized vehicle-day features, grouped by day type.
- F28: star plots of the day-type medians of the same features, next to their matrix plot
  (correlations).

The features are the z-scores of the vehicle-day model table. The transform stage keeps
log1p of a feature where it lowers the skewness, and the column is then <name>_log_z, so
each feature is looked up under both names. A feature missing under both stops the stage.

Extracts:
- bi_trips: one row per trip. A trip that starts or ends in NIGHT_HOURS has that cell
  withheld (rule S01 applied to trip ends): the last trip of a night ends where the taxi
  parks, and the extract is published on a public dashboard service.
- bi_od_matrix: rides per origin and destination municipality, with the median ride
  distance of the pair.
- bi_outliers: one row per object flagged at any level of the outlier phase: points
  (O01-O04), trips (the three trip checks), vehicle-days and fleet hours (O11-O13), and
  the model rows that all four multivariate methods flag. Each row says what its score
  measures, because a speed, a robust z-score, and a count of methods are not on one
  scale. The cell-hours of O10 are left out: they are cells with too few moving minutes
  to score, and a thin cell-hour can be one taxi's position, which is why bi_cells needs
  BI_MIN_CELL_POINTS points and more than one vehicle. They stay in outliers_aggregates.
  Point rows carry no position for the same reason.
"""

import duckdb
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from taxi import PipelineError, config, figures, io, visualize

TABLEAU_URL = (
    "https://public.tableau.com/app/profile/ereza.ismajli/viz/"
    "PrishtinaTaxiMobility/PrishtinaTaxiMobility"
)
BLUE = mcolors.LinearSegmentedColormap.from_list("blue", figures.SEQUENTIAL_BLUE)
DIVERGING = mcolors.LinearSegmentedColormap.from_list("diverging", figures.DIVERGING)
DAY_COLORS = dict(zip(visualize.DAY_TYPES, figures.SERIES[:3], strict=True))
CLASS_COLORS = {"ride": figures.SERIES[0], "stationary": figures.SERIES[1]}

# Vehicle-day features drawn in F27 and F28, by base name (see the module docstring).
MODEL_FEATURES = [
    "km",
    "moving_h",
    "moving_share",
    "n_trips",
    "trip_median_distance_m",
    "trip_median_duration_s",
    "avg_speed_moving_kmh",
    "max_speed_kmh",
]
PARALLEL_SAMPLE_N = 350

CATALOG = [
    {
        "viz_id": "F26a",
        "data_type": "two variables",
        "technique": "scatter plot, log axes",
        "static_or_interactive": "static",
        "source": "processed/trips.parquet",
        "measure": "trip distance (km) and duration (min)",
        "what_it_shows": (
            "each trip as a point, coloured by trip class, with the average-speed line "
            "above which a trip needs review"
        ),
        "where": "f26_trip_relationships.png",
    },
    {
        "viz_id": "F26b",
        "data_type": "two variables",
        "technique": "hexbin, log axes",
        "static_or_interactive": "static",
        "source": "processed/trips.parquet",
        "measure": "trips per hexagon (log colour)",
        "what_it_shows": "where the trips are dense, which the overplotted scatter hides",
        "where": "f26_trip_relationships.png",
    },
    {
        "viz_id": "F27",
        "data_type": "higher-dimensional",
        "technique": "parallel coordinates",
        "static_or_interactive": "static",
        "source": "processed/model/vehicle_day_model.parquet",
        "measure": "eight standardized vehicle-day features (z)",
        "what_it_shows": (
            "a sample of vehicle-days as lines, with the median line of each day type"
        ),
        "where": "f27_parallel_coordinates.png",
    },
    {
        "viz_id": "F28a",
        "data_type": "higher-dimensional",
        "technique": "star plot",
        "static_or_interactive": "static",
        "source": "processed/model/vehicle_day_model.parquet",
        "measure": "median z of each feature per day type",
        "what_it_shows": "the typical working day, weekend day, and holiday as shapes",
        "where": "f28_star_matrix.png",
    },
    {
        "viz_id": "F28b",
        "data_type": "higher-dimensional",
        "technique": "matrix plot",
        "static_or_interactive": "static",
        "source": "processed/model/vehicle_day_model.parquet",
        "measure": "Pearson correlation of the same features",
        "what_it_shows": "which features move together and carry the same information",
        "where": "f28_star_matrix.png",
    },
    {
        "viz_id": "T-trips",
        "data_type": "two variables",
        "technique": "scatter plot coloured by trip class, with tooltips",
        "static_or_interactive": "interactive",
        "source": "processed/bi/bi_trips.csv",
        "measure": "trip distance (km) and duration (min)",
        "what_it_shows": "every trip, with its own values on hover",
        "where": f"{TABLEAU_URL} (sheet Trip distance vs duration)",
    },
    {
        "viz_id": "T-od",
        "data_type": "multidimensional (two nominal dimensions and a measure)",
        "technique": "highlight table",
        "static_or_interactive": "interactive",
        "source": "processed/bi/bi_od_matrix.csv",
        "measure": "rides per origin and destination municipality",
        "what_it_shows": "where rides start and end, by municipality",
        "where": f"{TABLEAU_URL} (sheet Origin destination matrix)",
    },
    {
        "viz_id": "T-profiles",
        "data_type": "time",
        "technique": "strip plot over the dates, coloured by day type",
        "static_or_interactive": "interactive",
        "source": "processed/bi/bi_vehicle_day.csv",
        "measure": "kilometres per vehicle-day",
        "what_it_shows": "every vehicle-day of the window, and the spread of each day",
        "where": f"{TABLEAU_URL} (sheet Vehicle-day profiles)",
    },
    {
        "viz_id": "T-outliers",
        "data_type": "time, by level of the outlier phase",
        "technique": "dot plot over the dates, coloured by class",
        "static_or_interactive": "interactive",
        "source": "processed/bi/bi_outliers.csv",
        "measure": "flagged objects and their scores",
        "what_it_shows": "when the flagged points, trips, days, and hours fall in the window",
        "where": f"{TABLEAU_URL} (sheet Outlier layer)",
    },
    {
        "viz_id": "T-mobility",
        "data_type": "two variables, time, and multidimensional",
        "technique": "dashboard of the four sheets above",
        "static_or_interactive": "interactive",
        "source": "the four extracts above",
        "measure": "trips, vehicle-days, and flagged objects",
        "what_it_shows": "the trip, origin-destination, daily, and outlier views side by side",
        "where": f"{TABLEAU_URL} (dashboard Prishtina Taxi Mobility)",
    },
]


# --- bi_trips ----------------------------------------------------------------------------


def _night(hour: pd.Series) -> np.ndarray:
    start, end = config.NIGHT_HOURS
    return ((hour >= start) & (hour < end)).to_numpy(bool)


TRIP_ROWS = {
    "duration_min": {
        "unit": "min",
        "attribute_type": "ratio",
        "values": "more than 0",
        "description": "Trip duration in minutes (duration_s / 60).",
        "source": "duration_s",
    },
    "distance_km": {
        "unit": "km",
        "attribute_type": "ratio",
        "values": "0 or more",
        "description": "Trip distance in kilometres (distance_m / 1000).",
        "source": "distance_m",
    },
    "start_cell": {
        "unit": "",
        "attribute_type": "nominal",
        "values": "<col>_<row>; NA when withheld",
        "description": (
            "Grid cell (500 m) of the first point. Withheld when the trip starts in "
            "NIGHT_HOURS (S01 applied to trip ends)."
        ),
        "source": "cell_id",
    },
    "end_cell": {
        "unit": "",
        "attribute_type": "nominal",
        "values": "<col>_<row>; NA when withheld",
        "description": (
            "Grid cell (500 m) of the last point. Withheld when the trip ends in "
            "NIGHT_HOURS (S01 applied to trip ends): the last trip of a night ends "
            "where the taxi parks."
        ),
        "source": "cell_id",
    },
    "cells_withheld": {
        "unit": "",
        "attribute_type": "nominal (binary, asymmetric)",
        "values": "true, false",
        "description": "True when the start or the end cell is withheld.",
        "source": "derived from start_ts_local and end_ts_local",
    },
    "day_type": visualize.DAY_LABEL_ROWS["day_type"],
}


def _trip_extract(trips: pd.DataFrame) -> pd.DataFrame:
    out = trips.copy()
    out["duration_min"] = out["duration_s"] / 60.0
    out["distance_km"] = out["distance_m"] / 1000.0
    out["day_type"] = visualize.day_type(out["is_weekend"], out["is_holiday"])
    night_start = _night(out["start_ts_local"].dt.hour)
    night_end = _night(out["end_ts_local"].dt.hour)
    for column, night in (("start_cell", night_start), ("end_cell", night_end)):
        out[column] = out[column].astype("string")
        out.loc[night, column] = pd.NA
    out["cells_withheld"] = night_start | night_end
    columns = [
        "trip_id",
        "vehicle_id",
        "start_ts_local",
        "end_ts_local",
        "duration_min",
        "distance_km",
        "straightness",
        "avg_speed_kmh",
        "max_speed_kmh",
        "trip_class",
        "rule",
        "start_cell",
        "end_cell",
        "cells_withheld",
        "start_municipality",
        "end_municipality",
        "tod_bucket",
        "day_type",
    ]
    return out[columns].sort_values("start_ts_local").reset_index(drop=True)


# --- F26: two variables ------------------------------------------------------------------


def _figure_relationships(trips: pd.DataFrame) -> int:
    """F26. Returns the number of plotted trips above the average-speed line."""
    plot = trips[(trips["distance_km"] > 0) & (trips["duration_min"] > 0)]
    x = plot["distance_km"].to_numpy(float)
    y = plot["duration_min"].to_numpy(float)
    fast = int((plot["avg_speed_kmh"] > config.TRIP_MAX_AVG_KMH).sum())
    # The line starts where it enters the data: below the shortest duration it says nothing.
    first = max(x.min(), y.min() * config.TRIP_MAX_AVG_KMH / 60)
    line_x = np.logspace(np.log10(first), np.log10(x.max()), 50)
    line_y = line_x / config.TRIP_MAX_AVG_KMH * 60
    line_label = f"{config.TRIP_MAX_AVG_KMH} km/h; {fast:,} trips above it need review"

    fig, axes = figures.subplots(13.0, 5.5, nrows=1, ncols=2, sharex=True, sharey=True)
    for cls, color in CLASS_COLORS.items():
        part = plot[plot["trip_class"].eq(cls)]
        axes[0].scatter(
            part["distance_km"],
            part["duration_min"],
            s=3,
            alpha=0.15,
            linewidths=0,
            color=color,
            label=f"{cls} ({len(part):,})",
            rasterized=True,
        )
    axes[0].plot(line_x, line_y, color=figures.INK, lw=1, ls="--", label=line_label)
    legend = axes[0].legend(loc="upper left", markerscale=4)
    for handle in legend.legend_handles:
        handle.set_alpha(1)
    axes[0].set(
        xscale="log",
        yscale="log",
        xlabel="trip distance (km, log)",
        ylabel="trip duration (min, log)",
    )
    axes[0].set_title(f"Scatter: each trip a point (n={len(plot):,})", loc="left")

    hexes = axes[1].hexbin(
        x, y, xscale="log", yscale="log", gridsize=50, mincnt=1, bins="log", cmap=BLUE
    )
    axes[1].plot(line_x, line_y, color=figures.INK, lw=1, ls="--")
    axes[1].set(xlabel="trip distance (km, log)")
    axes[1].set_title("Hexbin: the same trips, counted per hexagon", loc="left")
    fig.colorbar(hexes, ax=axes[1], label="trips per hexagon (log)")
    fig.suptitle("Two variables: trip distance against duration", x=0.01, ha="left")
    figures.save_figure(fig, "f26_trip_relationships")
    return fast


# --- F27, F28: many variables ------------------------------------------------------------


def _feature_columns(model: pd.DataFrame) -> list[str]:
    columns, missing = [], []
    for name in MODEL_FEATURES:
        found = [c for c in (f"{name}_log_z", f"{name}_z") if c in model]
        if found:
            columns.append(found[0])
        else:
            missing.append(name)
    if missing:
        raise PipelineError(
            f"vehicle_day_model has no z-score for {missing} (as <name>_z or <name>_log_z): "
            "run the transform and reduce stages before visualize."
        )
    return columns


def _label(column: str) -> str:
    name = column.removesuffix("_z")
    return f"{name.removesuffix('_log')} (log)" if name.endswith("_log") else name


def _model_frame() -> tuple[pd.DataFrame, list[str]]:
    model = io.read_table("model/vehicle_day_model")
    columns = _feature_columns(model)
    out = model[
        ["vehicle_id", "date_local", "is_weekend", "is_holiday", *columns]
    ].copy()
    out["day_type"] = visualize.day_type(out["is_weekend"], out["is_holiday"])
    return out, columns


def _figure_parallel(model: pd.DataFrame, columns: list[str]) -> None:
    sample = model.sample(min(PARALLEL_SAMPLE_N, len(model)), random_state=config.SEED)
    x = np.arange(len(columns))
    fig, ax = figures.subplots(13.0, 6.0)
    for day, part in sample.groupby("day_type", sort=False):
        ax.plot(
            x,
            part[columns].to_numpy(float).T,
            color=DAY_COLORS[str(day)],
            alpha=0.12,
            lw=0.6,
        )
    medians = model.groupby("day_type")[columns].median()
    counts = model["day_type"].value_counts()
    for day in visualize.DAY_TYPES:
        if day in medians.index:
            ax.plot(
                x,
                medians.loc[day].to_numpy(float),
                color=DAY_COLORS[day],
                lw=2.5,
                label=f"{day}: median of {counts[day]:,} vehicle-days",
            )
    # The axis keeps the middle 98% of the sampled values; lines beyond it are cut at the edge.
    lo, hi = np.nanpercentile(sample[columns].to_numpy(float), [1, 99])
    ax.set_ylim(lo - 0.3, hi + 0.3)
    ax.vlines(x, *ax.get_ylim(), color=figures.AXIS, lw=0.8, zorder=0)
    ax.axhline(0, color=figures.INK_MUTED, lw=0.8)
    ax.grid(axis="x", visible=False)
    ax.set_xticks(x, [_label(c) for c in columns], rotation=20, ha="right")
    ax.set(
        ylabel="standardized value (z)",
        xlim=(-0.2, len(columns) - 0.8),
    )
    ax.set_title(
        f"{len(sample):,} sampled vehicle-days as lines; 0 is the fleet mean",
        loc="left",
    )
    ax.legend(loc="upper right")
    fig.suptitle(
        "Many variables: vehicle-day profiles on parallel coordinates",
        x=0.01,
        ha="left",
    )
    figures.save_figure(fig, "f27_parallel_coordinates")


def _figure_star_matrix(model: pd.DataFrame, columns: list[str]) -> None:
    labels = [_label(c) for c in columns]
    medians = (
        model.groupby("day_type")[columns]
        .median()
        .reindex(visualize.DAY_TYPES)
        .dropna(how="all")
    )
    angles = np.linspace(0, 2 * np.pi, len(columns), endpoint=False)
    closed = np.r_[angles, angles[0]]

    figures.apply_style()
    fig = plt.figure(figsize=(14.0, 7.0), layout="constrained")
    # One subfigure per panel: a polar axes title would collide with the figure title.
    left, right = fig.subfigures(1, 2, width_ratios=[1, 1.15])
    ax = left.add_subplot(polar=True)
    ax.plot(
        closed,
        np.zeros_like(closed),
        color=figures.INK_MUTED,
        lw=0.8,
        ls="--",
        label="fleet mean (z = 0)",
    )
    for day, row in medians.iterrows():
        values = np.r_[row.to_numpy(float), row.iloc[0]]
        ax.plot(closed, values, lw=2, color=DAY_COLORS[str(day)], label=str(day))
        ax.fill(closed, values, alpha=0.08, color=DAY_COLORS[str(day)])
    ax.set_xticks(angles, labels)
    ax.tick_params(axis="y", labelsize=7)
    left.suptitle(
        "Star plot: median z per day type", x=0.02, ha="left", fontweight="bold"
    )
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=4)

    ax2 = right.add_subplot()
    corr = model[columns].corr().to_numpy(float)
    image = ax2.imshow(corr, vmin=-1, vmax=1, cmap=DIVERGING)
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax2.text(
                j,
                i,
                f"{corr[i, j]:.2f}",
                ha="center",
                va="center",
                fontsize=7,
                color="white" if abs(corr[i, j]) > 0.6 else figures.INK,
            )
    ax2.grid(False)
    for spine in ax2.spines.values():
        spine.set_visible(False)
    ax2.set_xticks(range(len(labels)), labels, rotation=35, ha="right")
    ax2.set_yticks(range(len(labels)), labels)
    right.suptitle(
        f"Matrix plot: correlation over {len(model):,} vehicle-days",
        x=0.02,
        ha="left",
        fontweight="bold",
    )
    right.colorbar(image, ax=ax2, fraction=0.046, label="Pearson correlation")
    fig.suptitle(
        "Many variables: the typical day as a shape, and how the features relate",
        x=0.01,
        ha="left",
    )
    figures.save_figure(fig, "f28_star_matrix")


# --- bi_od_matrix --------------------------------------------------------------------------

OD_ROWS = {
    "origin_municipality": {
        "unit": "",
        "attribute_type": "nominal",
        "values": "the five busiest start municipalities of the rides, then other",
        "description": "Municipality of the ride's first point, as grouped in od_matrix.csv.",
        "source": "reports/tables/od_matrix.csv",
    },
    "destination_municipality": {
        "unit": "",
        "attribute_type": "nominal",
        "values": "the same groups as origin_municipality",
        "description": "Municipality of the ride's last point, as grouped in od_matrix.csv.",
        "source": "reports/tables/od_matrix.csv",
    },
    "count": {
        "unit": "rides",
        "attribute_type": "ratio",
        "values": "0 or more",
        "description": "Rides from the origin to the destination (stationary trips are left out).",
        "source": "reports/tables/od_matrix.csv",
    },
    "median_distance_km": {
        "unit": "km",
        "attribute_type": "ratio",
        "values": "0 or more; NA when the pair has no ride",
        "description": "Median distance of the rides of the pair.",
        "source": "processed/trips.parquet",
    },
    "share": {
        "unit": "share",
        "attribute_type": "ratio",
        "values": "0 to 1",
        "description": "count over the rides of all pairs.",
        "source": "derived from count",
    },
}


def _od_extract(trips: pd.DataFrame) -> pd.DataFrame:
    path = config.tables_dir() / "od_matrix.csv"
    if not path.exists():
        raise PipelineError(f"Missing {path}: run explore-trips before visualize.")
    od = pd.read_csv(path)
    od = od[od["matrix"].eq("origin_destination")].copy()
    rides = trips[trips["trip_class"].eq("ride")]
    known = set(od["origin"]) | set(od["destination"])
    start = rides["start_municipality"].astype("string")
    end = rides["end_municipality"].astype("string")
    groups = pd.DataFrame(
        {
            "origin": start.where(start.isin(known), "other"),
            "destination": end.where(end.isin(known), "other"),
            "distance_km": rides["distance_m"].to_numpy(float) / 1000.0,
        }
    )
    medians = groups.groupby(["origin", "destination"])["distance_km"].median()
    od = od.merge(
        medians.rename("median_distance_km").reset_index(),
        how="left",
        on=["origin", "destination"],
    )
    od["share"] = od["count"] / od["count"].sum()
    od = od.rename(
        columns={
            "origin": "origin_municipality",
            "destination": "destination_municipality",
        }
    )
    return od[list(OD_ROWS)]


# --- bi_outliers ---------------------------------------------------------------------------

# Point rules: what they test, the unit of the tested measure. The score is that measure.
POINT_RULES = {
    "O01": ("spike: the position jumps away and back", "position", "km/h"),
    "O02": ("impossible step: implied speed above JUMP_KMH", "position", "km/h"),
    "O03": ("speed spike: reported speed off its neighbours", "speed_kmh", "m/s²"),
    "O04": ("parked drift: moves with the ignition off", "position", "m"),
}
POINT_MEASURES = {
    "O01": "slower of the two implied speeds (km/h)",
    "O02": "implied speed of the step (km/h)",
    "O03": "acceleration needed to reach the reported speed (m/s²)",
    "O04": "step distance (m)",
}
AGGREGATE_UNITS = {
    "km": "km",
    "moving_h": "h",
    "observed_h": "h",
    "di2_share": "share",
    "n_vehicles_moving": "vehicles",
}
OUTLIER_COLUMNS = [
    "level",
    "rule_id",
    "method",
    "variable",
    "value",
    "unit",
    "score",
    "score_measure",
    "class",
    "vehicle_id",
    "trip_id",
    "date_local",
    "hour",
]
OUTLIER_ROWS = {
    "level": {
        "unit": "",
        "attribute_type": "nominal",
        "values": "point, trip, vehicle_day, fleet_hour, vehicle_day_model, trips_model",
        "description": "The unit the detector looks at.",
        "source": "outlier phase tables",
    },
    "rule_id": {
        "unit": "",
        "attribute_type": "nominal",
        "values": "O01-O04, too_fast, over_100_km, over_3_hours, O11-O13, multivariate",
        "description": "The rule or check that flagged the object.",
        "source": "point_flags, outliers_trips.csv, outliers_aggregates.csv, outliers_multivariate.csv",
    },
    "method": {
        "unit": "",
        "attribute_type": "nominal",
        "values": "rule description, threshold, robust_z, tukey, or the multivariate methods",
        "description": "How the rule decides.",
        "source": "outlier phase tables",
    },
    "variable": {
        "unit": "",
        "attribute_type": "nominal",
        "values": "column name, position, or all model features",
        "description": "The variable the rule tests.",
        "source": "outlier phase tables",
    },
    "value": {
        "unit": "see unit",
        "attribute_type": "ratio",
        "values": "NA for the multivariate rows",
        "description": "The measured value of the variable, in unit.",
        "source": "outlier phase tables",
    },
    "unit": {
        "unit": "",
        "attribute_type": "nominal",
        "values": "km/h, m/s², m, km, h, share, vehicles, or empty",
        "description": "Unit of value.",
        "source": "derived",
    },
    "score": {
        "unit": "see score_measure",
        "attribute_type": "interval",
        "values": "on the scale named in score_measure",
        "description": (
            "The detector's score. Scores of different measures are not comparable: "
            "filter or split by score_measure before plotting them on one axis."
        ),
        "source": "outlier phase tables",
    },
    "score_measure": {
        "unit": "",
        "attribute_type": "nominal",
        "values": "the measured value, robust z-score, value on the Tukey scale, methods flagging",
        "description": "What score measures, with its unit.",
        "source": "derived",
    },
    "class": {
        "unit": "",
        "attribute_type": "nominal",
        "values": (
            "error, flag, real, low_support, review_required, descriptive, unreviewed"
        ),
        "description": (
            "error: removed or blanked by screen (point rule with reviewed precision of at "
            "least REVIEW_MIN_PRECISION), or a vehicle-day explained by error steps; flag: "
            "a point rule kept as a flag; real: unusual but possible, kept; low_support: too "
            "little data to judge; review_required: a trip faster than TRIP_MAX_AVG_KMH; "
            "descriptive: a long trip, kept and described; unreviewed: not labelled."
        ),
        "source": "outlier phase tables, config.OUTLIER_ACTIONS",
    },
    "vehicle_id": {
        "unit": "",
        "attribute_type": "nominal",
        "values": "ids between 1 and 119, with gaps; NA for fleet hours",
        "description": "Vehicle id, the raw file name.",
        "source": "outlier phase tables",
    },
    "trip_id": {
        "unit": "",
        "attribute_type": "nominal",
        "values": "<vehicle_id>-<YYYYMMDD>-<seq>; NA below trip level",
        "description": "Trip id, for trip and trips_model rows.",
        "source": "processed/trips",
    },
    "date_local": {
        "unit": "date",
        "attribute_type": "interval",
        "values": "June 1 to August 31, 2023",
        "description": "Local day of the object; a trip's start day.",
        "source": "date_local, start_ts_local",
    },
    "hour": {
        "unit": "h",
        "attribute_type": "interval, circular",
        "values": "0 to 23; NA for vehicle-days",
        "description": "Local hour of the point, the trip start, or the fleet hour.",
        "source": "hour, start_ts_local",
    },
}


def _as_date(values: pd.Series) -> pd.Series:
    return pd.to_datetime(values.astype("string"), format="%Y-%m-%d").dt.date


def _point_outliers() -> pd.DataFrame:
    """O01-O04 from point_flags, dated by the clean point each flag points to."""
    flags = io.table_path("outliers/point_flags")
    clean = config.points_dir("clean") / "*.parquet"
    con = duckdb.connect()
    df = con.execute(
        f"SELECT f.vehicle_id, f.rule_id, f.score, "
        f"strftime(p.date_local, '%Y-%m-%d') AS date_local, p.hour "
        f"FROM read_parquet('{flags}') f "
        f"JOIN read_parquet('{clean}') p USING (vehicle_id, source_row)"
    ).df()
    total = con.execute(f"SELECT count(*) FROM read_parquet('{flags}')").fetchone()[0]
    con.close()
    io.count_rows(rows_in=total)
    if len(df) != total:
        raise PipelineError(
            f"{total - len(df):,} point flags match no clean point: rerun detect."
        )
    actions = df["rule_id"].map(config.OUTLIER_ACTIONS)
    return pd.DataFrame(
        {
            "level": "point",
            "rule_id": df["rule_id"],
            "method": df["rule_id"].map(lambda r: POINT_RULES[r][0]),
            "variable": df["rule_id"].map(lambda r: POINT_RULES[r][1]),
            "value": df["score"],
            "unit": df["rule_id"].map(lambda r: POINT_RULES[r][2]),
            "score": df["score"],
            "score_measure": df["rule_id"].map(POINT_MEASURES),
            "class": np.where(actions.eq("flag"), "flag", "error"),
            "vehicle_id": df["vehicle_id"],
            "trip_id": pd.NA,
            "date_local": _as_date(df["date_local"]),
            "hour": df["hour"],
        }
    )


def _trip_outliers(trips: pd.DataFrame) -> pd.DataFrame:
    """The three trip checks of the outlier phase, on every trip, as explore-trips applies them."""
    checks = [
        (
            "too_fast",
            trips["avg_speed_kmh"] > config.TRIP_MAX_AVG_KMH,
            "avg_speed_kmh",
            trips["avg_speed_kmh"],
            "km/h",
            "review_required",
        ),
        (
            "over_100_km",
            trips["distance_m"] > config.TRIP_LONG_DISTANCE_M,
            "distance_km",
            trips["distance_m"] / 1000.0,
            "km",
            "descriptive",
        ),
        (
            "over_3_hours",
            trips["duration_s"] > config.TRIP_LONG_DURATION_S,
            "duration_h",
            trips["duration_s"] / 3600.0,
            "h",
            "descriptive",
        ),
    ]
    parts = []
    for rule, hit, variable, value, unit, cls in checks:
        part = trips[hit]
        parts.append(
            pd.DataFrame(
                {
                    "level": "trip",
                    "rule_id": rule,
                    "method": "threshold",
                    "variable": variable,
                    "value": value[hit],
                    "unit": unit,
                    "score": value[hit],
                    "score_measure": f"the measured value ({unit})",
                    "class": cls,
                    "vehicle_id": part["vehicle_id"],
                    "trip_id": part["trip_id"].astype("string"),
                    "date_local": part["start_ts_local"].dt.date,
                    "hour": part["start_ts_local"].dt.hour,
                }
            )
        )
    return pd.concat(parts, ignore_index=True)


def _aggregate_score_measure(row: pd.Series) -> str:
    log = "log1p scale" in str(row["note"])
    scale = ", log1p scale" if log else ""
    if row["method"] == "robust_z":
        return f"robust z-score within the vehicle{scale}"
    if row["method"] == "tukey":
        return f"value on the Tukey fence scale{scale}"
    if str(row["method"]).startswith("robust_z of residual"):
        return "robust z-score of the residual from the hour-of-week median"
    return f"the measured value ({AGGREGATE_UNITS.get(row['variable'], '')})"


def _aggregate_outliers() -> pd.DataFrame:
    """O11-O13 from outliers_aggregates.csv. O10 is left out (see the module docstring)."""
    path = config.tables_dir() / "outliers_aggregates.csv"
    if not path.exists():
        raise PipelineError(f"Missing {path}: run explore-aggregates before visualize.")
    table = pd.read_csv(path, dtype={"cell_id": "string", "note": "string"})
    io.count_rows(rows_in=len(table))
    table = table[table["table"].ne("cell_hour")]
    return pd.DataFrame(
        {
            "level": table["table"],
            "rule_id": table["rule_id"],
            "method": table["method"],
            "variable": table["variable"],
            "value": table["value"],
            "unit": table["variable"].map(AGGREGATE_UNITS).fillna(""),
            "score": table["score"],
            "score_measure": table.apply(_aggregate_score_measure, axis=1),
            "class": table["class"],
            "vehicle_id": table["vehicle_id"],
            "trip_id": pd.NA,
            "date_local": _as_date(table["date_local"]),
            "hour": table["hour"],
        }
    )


def _multivariate_outliers(trips: pd.DataFrame) -> pd.DataFrame:
    """The model rows all four methods flag: the case rows of outliers_multivariate.csv."""
    path = config.tables_dir() / "outliers_multivariate.csv"
    if not path.exists():
        raise PipelineError(f"Missing {path}: run explore-trips before visualize.")
    table = pd.read_csv(path, dtype={"trip_id": "string", "date_local": "string"})
    io.count_rows(rows_in=len(table))
    cases = table[table["row_type"].isna() & table["dataset"].notna()].copy()
    starts = trips.set_index(trips["trip_id"].astype("string"))["start_ts_local"]
    trip_start = pd.to_datetime(cases["trip_id"].map(starts))
    day = _as_date(cases["date_local"].fillna(trip_start.dt.strftime("%Y-%m-%d")))
    methods = "robust Mahalanobis, LOF, Isolation Forest, PCA reconstruction"
    return pd.DataFrame(
        {
            "level": cases["dataset"],
            "rule_id": "multivariate",
            "method": f"flagged by the methods: {methods}",
            "variable": "all model features",
            "value": np.nan,
            "unit": "",
            "score": cases["methods_flagged"],
            "score_measure": "number of the four methods that flag it",
            "class": cases["class"].fillna("unreviewed"),
            "vehicle_id": cases["vehicle_id"],
            "trip_id": cases["trip_id"],
            "date_local": day,
            "hour": trip_start.dt.hour,
        }
    )


def _outlier_extract(trips: pd.DataFrame) -> pd.DataFrame:
    parts = [
        _point_outliers(),
        _trip_outliers(trips),
        _aggregate_outliers(),
        _multivariate_outliers(trips),
    ]
    # One dtype per column in every part, so a column that is all NA in one part (trip_id
    # of the points) does not change the dtype of the result.
    dtypes = {
        "value": "float64",
        "score": "float64",
        "vehicle_id": "Int16",
        "trip_id": "string",
        "hour": "Int8",
    }
    parts = [p[OUTLIER_COLUMNS].astype(dtypes) for p in parts if not p.empty]
    return pd.concat(parts, ignore_index=True)


# --- Stage ---------------------------------------------------------------------------------


def run(dev: bool) -> None:
    del dev
    trips = io.read_table("trips")
    extract = _trip_extract(trips)
    visualize.write_extract(
        extract,
        "bi_trips",
        "one row per trip",
        "processed/trips.parquet",
        visualize.inherit_rows(extract, ["processed/trips"], TRIP_ROWS),
        f"{int(extract['cells_withheld'].sum()):,} trips with a night cell withheld (S01)",
    )
    fast = _figure_relationships(extract)
    model, columns = _model_frame()
    _figure_parallel(model, columns)
    _figure_star_matrix(model, columns)

    od = _od_extract(trips)
    visualize.write_extract(
        od,
        "bi_od_matrix",
        "origin and destination municipality pair",
        "reports/tables/od_matrix.csv and processed/trips.parquet",
        [{"column": c, **row} for c, row in OD_ROWS.items()],
        "the municipality groups of od_matrix.csv",
    )
    outliers = _outlier_extract(trips)
    visualize.write_extract(
        outliers,
        "bi_outliers",
        "one row per flagged object, at every level",
        "point_flags.parquet, processed/trips.parquet, outliers_aggregates.csv, "
        "outliers_multivariate.csv",
        [{"column": c, **row} for c, row in OUTLIER_ROWS.items()],
        "cell-hours of O10 left out; no positions",
    )
    visualize.add_catalog(CATALOG)
    by_level = outliers["level"].value_counts().to_dict()
    print(
        f"trips above {config.TRIP_MAX_AVG_KMH} km/h: {fast:,}; flagged objects by level: "
        + ", ".join(f"{k} {v:,}" for k, v in by_level.items())
    )
