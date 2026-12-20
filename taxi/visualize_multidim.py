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


def run(dev: bool) -> None:
    del dev
    trips = io.read_table("trips")
    extract = _trip_extract(trips)
    visualize.write_extract(
        extract, "bi_trips", "one row per trip", "processed/trips.parquet",
        _trip_dictionary(), "trip fields used by the trip and multidimensional workbook",
    )
    _figure_relationships(extract)
    visualize.add_catalog(CATALOG)

