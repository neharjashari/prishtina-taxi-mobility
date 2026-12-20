"""Relationship visualizations and dashboard extracts.

The module reads prepared trip and model tables and writes reproducible figures
and compact CSV extracts for downstream dashboards.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from taxi import config, figures, io, visualize


CATALOG = [
    {
        "viz_id": "F26a",
        "data_type": "two variables",
        "technique": "scatter plot",
        "static_or_interactive": "static",
        "source": "processed/trips.parquet",
        "measure": "trip distance (km) and duration (min)",
        "what_it_shows": "trip relationships coloured by trip class and flagged cases",
        "where": "f26_trip_relationships.png",
    },
    {
        "viz_id": "F26b",
        "data_type": "two variables",
        "technique": "hexbin",
        "static_or_interactive": "static",
        "source": "processed/trips.parquet",
        "measure": "trip distance (km) and duration (min)",
        "what_it_shows": "the dense relationship without scatter overplotting",
        "where": "f26_trip_relationships.png",
    },
    {
        "viz_id": "F27",
        "data_type": "many variables",
        "technique": "parallel coordinates",
        "static_or_interactive": "static",
        "source": "processed/model/vehicle_day_model.parquet",
        "measure": "standardized vehicle-day features",
        "what_it_shows": "profiles grouped by day type",
        "where": "f27_parallel_coordinates.png",
    },
    {
        "viz_id": "F28a",
        "data_type": "many variables",
        "technique": "star plot",
        "static_or_interactive": "static",
        "source": "processed/model/vehicle_day_model.parquet",
        "measure": "standardized vehicle-day features",
        "what_it_shows": "comparable profiles for typical day types",
        "where": "f28_star_matrix.png",
    },
    {
        "viz_id": "F28b",
        "data_type": "many variables",
        "technique": "matrix plot",
        "static_or_interactive": "static",
        "source": "processed/model/vehicle_day_model.parquet",
        "measure": "feature correlations",
        "what_it_shows": "pairwise association among the selected features",
        "where": "f28_star_matrix.png",
    },
]


def _trip_dictionary() -> list[dict]:
    descriptions = {
        "trip_id": ("identifier", "Unique trip identifier.", "trips.parquet"),
        "vehicle_id": ("identifier", "Taxi identifier.", "trips.parquet"),
        "start_ts_local": ("time", "Trip start in local time.", "trips.parquet"),
        "end_ts_local": ("time", "Trip end in local time.", "trips.parquet"),
        "duration_min": ("measure", "Trip duration in minutes.", "trips.parquet"),
        "distance_km": ("measure", "Trip distance in kilometres.", "trips.parquet"),
        "straightness": ("measure", "Straight-line distance divided by trip distance.", "trips.parquet"),
        "avg_speed_kmh": ("measure", "Average trip speed in km/h.", "trips.parquet"),
        "max_speed_kmh": ("measure", "Maximum point speed in km/h during the trip.", "trips.parquet"),
        "trip_class": ("nominal", "Ride or stationary trip class.", "trips.parquet"),
        "rule": ("nominal", "Rule that formed the trip.", "trips.parquet"),
        "start_cell": ("identifier", "500 m cell at trip start.", "trips.parquet"),
        "end_cell": ("identifier", "500 m cell at trip end.", "trips.parquet"),
        "start_municipality": ("nominal", "Municipality at trip start.", "trips.parquet"),
        "end_municipality": ("nominal", "Municipality at trip end.", "trips.parquet"),
        "tod_bucket": ("nominal", "Time-of-day bucket at trip start.", "trips.parquet"),
        "day_type": ("nominal", "Working day, weekend, or holiday.", "calendar_2023.csv"),
    }
    return [
        {
            "column": column,
            "unit": "min" if column == "duration_min" else "km" if column == "distance_km" else "",
            "attribute_type": kind,
            "values": "",
            "description": description,
            "source": source,
        }
        for column, (kind, description, source) in descriptions.items()
    ]


def _trip_extract(trips: pd.DataFrame) -> pd.DataFrame:
    out = trips.copy()
    out["start_ts_local"] = pd.to_datetime(out["start_ts_local"])
    out["end_ts_local"] = pd.to_datetime(out["end_ts_local"])
    out["duration_min"] = out["duration_s"] / 60.0
    out["distance_km"] = out["distance_m"] / 1000.0
    out["day_type"] = visualize.day_type(
        out["is_weekend"].astype(bool), out["is_holiday"].astype(bool)
    )
    columns = [
        "trip_id", "vehicle_id", "start_ts_local", "end_ts_local", "duration_min",
        "distance_km", "straightness", "avg_speed_kmh", "max_speed_kmh",
        "trip_class", "rule", "start_cell", "end_cell", "start_municipality",
        "end_municipality", "tod_bucket", "day_type",
    ]
    return out[columns].sort_values("start_ts_local").reset_index(drop=True)


def _figure_relationships(trips: pd.DataFrame) -> None:
    plot = trips[(trips["distance_km"] > 0) & (trips["duration_min"] > 0)].copy()
    x = plot["distance_km"].to_numpy(float)
    y = plot["duration_min"].to_numpy(float)
    colors = {"ride": "#2878b5", "stationary": "#888888"}
    fig, axes = figures.subplots(14, 6, nrows=1, ncols=2)
    for cls, part in plot.groupby("trip_class", observed=False):
        axes[0].scatter(
            part["distance_km"], part["duration_min"], s=3, alpha=0.12,
            label=str(cls), color=colors.get(str(cls), "#555555"), rasterized=True,
        )
    line_x = np.linspace(max(0.01, x.min()), x.max(), 200)
    axes[0].plot(line_x, line_x / config.TRIP_MAX_AVG_KMH * 60, "k--", lw=1,
                 label=f"{config.TRIP_MAX_AVG_KMH} km/h rule")
    axes[0].set(xlabel="trip distance (km)", ylabel="duration (min)",
                title=f"Trips (n={len(plot):,})")
    axes[0].legend(fontsize=7)
    hb = axes[1].hexbin(x, y, gridsize=45, mincnt=1, bins="log", cmap="viridis")
    axes[1].plot(line_x, line_x / config.TRIP_MAX_AVG_KMH * 60, "w--", lw=1)
    axes[1].set(xlabel="trip distance (km)", ylabel="duration (min)", title="Density (log count)")
    fig.colorbar(hb, ax=axes[1], label="trips per bin")
    fig.suptitle("F26. Trip distance and duration")
    figures.save_figure(fig, "f26_trip_relationships")
    plt.close(fig)


MODEL_FEATURES = [
    "km", "moving_h", "moving_share", "n_trips", "trip_median_distance_m",
    "trip_median_duration_s", "avg_speed_moving_kmh", "max_speed_kmh",
]


def _model_frame() -> tuple[pd.DataFrame, list[str]]:
    model = io.read_table("model/vehicle_day_model")
    columns = [f"{name}_z" for name in MODEL_FEATURES if f"{name}_z" in model]
    if len(columns) < 4:
        raise ValueError("vehicle_day_model needs at least four standardized features")
    out = model[["vehicle_id", "date_local", "is_weekend", "is_holiday", *columns]].copy()
    out["day_type"] = visualize.day_type(
        out["is_weekend"].astype(bool), out["is_holiday"].astype(bool)
    )
    return out, columns


def _figure_parallel(model: pd.DataFrame, columns: list[str]) -> None:
    sample = model.sample(min(350, len(model)), random_state=config.SEED)
    labels = [c.removesuffix("_z") for c in columns]
    x = np.arange(len(columns))
    fig, ax = figures.subplots(14, 7, nrows=1, ncols=1)
    palette = {"working day": "#2878b5", "weekend": "#e07a5f", "holiday": "#59a14f"}
    for _, row in sample.iterrows():
        ax.plot(x, row[columns].to_numpy(float), color=palette[str(row["day_type"])], alpha=0.06, lw=0.6)
    medians = model.groupby("day_type", observed=False)[columns].median()
    for day_type, row in medians.iterrows():
        ax.plot(x, row.to_numpy(float), color=palette[str(day_type)], lw=2.5, label=str(day_type))
    ax.axhline(0, color="black", lw=0.6)
    ax.set_xticks(x, labels, rotation=35, ha="right")
    ax.set_ylabel("standardized value (z)")
    ax.set_title(f"Vehicle-day profiles (sample n={len(sample):,}; medians highlighted)")
    ax.legend()
    figures.save_figure(fig, "f27_parallel_coordinates")
    plt.close(fig)


def _figure_star_matrix(model: pd.DataFrame, columns: list[str]) -> None:
    labels = [c.removesuffix("_z") for c in columns]
    medians = model.groupby("day_type", observed=False)[columns].median().reindex(
        ["working day", "weekend", "holiday"]
    ).dropna(how="all")
    angles = np.linspace(0, 2 * np.pi, len(columns), endpoint=False)
    angles = np.r_[angles, angles[0]]
    fig = plt.figure(figsize=(14, 7))
    grid = fig.add_gridspec(1, 2, width_ratios=[1, 1.25])
    ax = fig.add_subplot(grid[0, 0], polar=True)
    palette = {"working day": "#2878b5", "weekend": "#e07a5f", "holiday": "#59a14f"}
    for day_type, row in medians.iterrows():
        values = np.r_[row.to_numpy(float), row.iloc[0]]
        ax.plot(angles, values, lw=2, label=str(day_type), color=palette[str(day_type)])
        ax.fill(angles, values, alpha=0.08, color=palette[str(day_type)])
    ax.set_xticks(angles[:-1], labels, fontsize=8)
    ax.set_title("Standardized day profiles")
    ax.legend(loc="upper right", bbox_to_anchor=(1.35, 1.15), fontsize=8)
    ax2 = fig.add_subplot(grid[0, 1])
    corr = model[columns].corr()
    image = ax2.imshow(corr, vmin=-1, vmax=1, cmap="coolwarm")
    ax2.set_xticks(range(len(labels)), labels, rotation=45, ha="right")
    ax2.set_yticks(range(len(labels)), labels)
    ax2.set_title("Feature correlation matrix")
    fig.colorbar(image, ax=ax2, fraction=0.046, label="correlation")
    fig.suptitle("Star profiles and matrix plot")
    figures.save_figure(fig, "f28_star_matrix")
    plt.close(fig)


def _dictionary(columns: list[str], descriptions: dict[str, str]) -> list[dict]:
    return [
        {
            "column": column,
            "unit": "",
            "attribute_type": "nominal" if column not in {"count", "median_distance_km", "share", "score"} else "measure",
            "values": "",
            "description": descriptions.get(column, "Dashboard field derived from screened analysis tables."),
            "source": "reports/tables and processed tables",
        }
        for column in columns
    ]


def _od_extract(trips: pd.DataFrame) -> pd.DataFrame:
    od_path = config.tables_dir() / "od_matrix.csv"
    if not od_path.exists():
        raise FileNotFoundError(f"Missing {od_path}")
    od = pd.read_csv(od_path)
    od = od[od["matrix"].eq("origin_destination")].copy()
    rides = trips[trips["trip_class"].eq("ride")].copy()
    medians = rides.groupby(["start_municipality", "end_municipality"], dropna=False)["distance_m"].median()
    od["median_distance_km"] = [
        medians.get((row.origin, row.destination), np.nan) / 1000.0
        for row in od.itertuples()
    ]
    od["share"] = od["count"] / od["count"].sum()
    return od.rename(columns={"origin": "origin_municipality", "destination": "destination_municipality"})[
        ["origin_municipality", "destination_municipality", "count", "median_distance_km", "share"]
    ]


def _outlier_extract(trips: pd.DataFrame) -> pd.DataFrame:
    rows: list[pd.DataFrame] = []
    fast = trips[(trips["trip_class"].eq("ride")) & (trips["avg_speed_kmh"] > config.TRIP_MAX_AVG_KMH)].copy()
    if not fast.empty:
        rows.append(pd.DataFrame({
            "level": "trip", "rule_id": "too_fast", "class": "review required",
            "ts_local": fast["start_ts_local"], "date_local": fast["start_ts_local"].dt.date.astype(str),
            "cell_id": fast["start_cell"], "municipality": fast["start_municipality"],
            "score": fast["avg_speed_kmh"],
        }))
    for name, level, rule_col in [
        ("outliers_aggregates.csv", "aggregate", "rule_id"),
        ("outliers_multivariate.csv", "multivariate", "method"),
    ]:
        path = config.tables_dir() / name
        if not path.exists():
            continue
        table = pd.read_csv(path)
        if name.startswith("outliers_aggregates"):
            part = table.rename(columns={"date_local": "date_local", "class": "class"})
            part["ts_local"] = pd.NA
            part["level"] = part["table"].fillna(level)
            part["rule_id"] = part[rule_col]
            part["municipality"] = pd.NA
            part["score"] = pd.to_numeric(part.get("score"), errors="coerce")
            rows.append(part[["level", "rule_id", "class", "ts_local", "date_local", "cell_id", "municipality", "score"]])
        else:
            part = table[table["row_type"].eq("case")].copy() if "row_type" in table else table.iloc[0:0].copy()
            if part.empty:
                continue
            part["level"] = level
            part["rule_id"] = part[rule_col].fillna("multivariate")
            part["class"] = part.get("class", "unreviewed").fillna("unreviewed")
            part["ts_local"] = pd.NA
            part["cell_id"] = pd.NA
            part["municipality"] = pd.NA
            part["score"] = pd.to_numeric(part.get("lof"), errors="coerce")
            rows.append(part[["level", "rule_id", "class", "ts_local", "date_local", "cell_id", "municipality", "score"]])
    if not rows:
        return pd.DataFrame(columns=["level", "rule_id", "class", "ts_local", "date_local", "cell_id", "municipality", "score"])
    return pd.concat(rows, ignore_index=True)


def _write_extra_extracts(trips: pd.DataFrame) -> None:
    od = _od_extract(trips)
    visualize.write_extract(
        od, "bi_od_matrix", "origin and destination municipality pair", "reports/tables/od_matrix.csv",
        _dictionary(list(od.columns), {"count": "Number of trips in the pair.", "median_distance_km": "Median trip distance in kilometres.", "share": "Share of all origin-destination trips."}),
        "origin-destination dashboard extract",
    )
    outliers = _outlier_extract(trips)
    visualize.write_extract(
        outliers, "bi_outliers", "one row per flagged object", "reports/tables/outliers_*.csv and processed trips",
        _dictionary(list(outliers.columns), {"level": "Analysis level of the flagged object.", "rule_id": "Detector or method identifier.", "class": "Recorded anomaly class.", "score": "Detector score or measured value."}),
        "outlier layer for filtering by level, time, cell, and class",
    )


def run(dev: bool) -> None:
    del dev
    trips = io.read_table("trips")
    extract = _trip_extract(trips)
    visualize.write_extract(
        extract, "bi_trips", "one row per trip", "processed/trips.parquet",
        _trip_dictionary(), "trip fields used by the trip and multidimensional workbook",
    )
    _figure_relationships(extract)
    model, columns = _model_frame()
    _figure_parallel(model, columns)
    _figure_star_matrix(model, columns)
    _write_extra_extracts(trips)
    visualize.add_catalog(CATALOG)

