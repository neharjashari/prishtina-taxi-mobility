"""Spatial data and the OLAP cube: F24, F25, and the extracts of the map and the cube.

The grid is the 500 m grid of the clean stage. A cell_id is "<xi>_<yi>", the cell's column
and row in GRID_SIZE_M units of EPSG:32634, so its centre is
((xi + 0.5) * GRID_SIZE_M, (yi + 0.5) * GRID_SIZE_M) in metres, turned into longitude and
latitude with geo.to_lonlat. That centre is what lets a dashboard draw a cell on a map.

Cell measures are sums over the steps of the final points, as in the OLAP cube: observed
and moving minutes are sums of dt_s, and the average moving speed is the distance of the
moving steps with seconds at both ends over their time, recomputed in every row, never
averaged across rows. A step belongs to the cell, time of day and day type of the point
it starts at.

A cell, and a row of the cell profile, is shown only with at least BI_MIN_CELL_POINTS
points and more than one vehicle, so no map and no extract shows a stray position or
where a single taxi stands, for example at night.

Outputs:
- F24 f24_spatial_activity.png: the grid coloured by observed hours, and a smoothed
  density surface of the same cells;
- F25 f25_olap_views.png: the cube as operations: pivot, roll-up, drill-down;
- the extracts bi_cells, bi_cell_profile, bi_olap_cube, bi_municipality.
"""

import matplotlib.colors as mcolors
import numpy as np
import pandas as pd
from scipy import ndimage

from taxi import config, explore_aggregates, figures, geo, io, visualize

EXTENT_M = 15_000
TOP_MUNICIPALITIES = 8
CUBE_DIMENSIONS = ["municipality", "tod_bucket", "day_type"]
TABLEAU_URL = (
    "https://public.tableau.com/app/profile/ora.osmani/viz/"
    "Prishtinataxiswherethetaxisareandthecube/Wherethetaxisare"
)
BLUE = mcolors.LinearSegmentedColormap.from_list("blue", figures.SEQUENTIAL_BLUE)

CATALOG = [
    {
        "viz_id": "F24a",
        "data_type": "spatial",
        "technique": "grid map (choropleth of 500 m cells)",
        "static_or_interactive": "static",
        "source": "processed/points",
        "measure": "observed hours per cell",
        "what_it_shows": "where the fleet spends its observed time, cell by cell",
        "where": "f24_spatial_activity.png",
    },
    {
        "viz_id": "F24b",
        "data_type": "spatial",
        "technique": "contour plot of a smoothed surface",
        "static_or_interactive": "static",
        "source": "processed/points",
        "measure": "observed hours per cell, smoothed over about 1 km",
        "what_it_shows": "the areas of activity the single cells make up, without the cell edges",
        "where": "f24_spatial_activity.png",
    },
    {
        "viz_id": "F25a",
        "data_type": "multidimensional (OLAP cube)",
        "technique": "pivot as an annotated heatmap",
        "static_or_interactive": "static",
        "source": "reports/tables/olap_cube.csv",
        "measure": "average moving speed (km/h)",
        "what_it_shows": "municipality against time of day, day type rolled up",
        "where": "f25_olap_views.png",
    },
    {
        "viz_id": "F25b",
        "data_type": "multidimensional (OLAP cube)",
        "technique": "roll-up as a bar chart",
        "static_or_interactive": "static",
        "source": "reports/tables/olap_cube.csv",
        "measure": "average moving speed (km/h)",
        "what_it_shows": "the same measure rolled up to municipality alone",
        "where": "f25_olap_views.png",
    },
    {
        "viz_id": "F25c",
        "data_type": "multidimensional (OLAP cube)",
        "technique": "drill-down as an annotated heatmap",
        "static_or_interactive": "static",
        "source": "reports/tables/olap_cube.csv",
        "measure": "average moving speed (km/h)",
        "what_it_shows": "the busiest municipality opened by day type and time of day",
        "where": "f25_olap_views.png",
    },
    {
        "viz_id": "T-cells",
        "data_type": "spatial",
        "technique": "grid map of 500 m cells, filtered by time of day and day type",
        "static_or_interactive": "interactive",
        "source": "processed/bi/bi_cells.csv, processed/bi/bi_cell_profile.csv",
        "measure": "observed hours per cell (log scale)",
        "what_it_shows": "where the fleet spends its observed time, for any time of day and day type",
        "where": f"{TABLEAU_URL} (sheet Cell map)",
    },
    {
        "viz_id": "T-rollup",
        "data_type": "multidimensional (OLAP cube)",
        "technique": "roll-up as a sorted bar chart, filtered by time of day and day type",
        "static_or_interactive": "interactive",
        "source": "processed/bi/bi_municipality.csv",
        "measure": "observed hours per municipality",
        "what_it_shows": "how the observed time splits across municipalities",
        "where": f"{TABLEAU_URL} (sheet Municipality roll-up)",
    },
    {
        "viz_id": "T-cube",
        "data_type": "multidimensional (OLAP cube)",
        "technique": "pivot heatmap with a municipality to time-of-day drill-down and a day-type slicer",
        "static_or_interactive": "interactive",
        "source": "processed/bi/bi_olap_cube.csv",
        "measure": "average moving speed (km/h)",
        "what_it_shows": "every cell of the cube with its roll-up margins, opened and closed by drilling",
        "where": f"{TABLEAU_URL} (sheet Cube)",
    },
    {
        "viz_id": "T-dashboard",
        "data_type": "spatial and multidimensional",
        "technique": "dashboard with parameters and a filter action from the roll-up",
        "static_or_interactive": "interactive",
        "source": "the four extracts above",
        "measure": "observed hours and average moving speed",
        "what_it_shows": "picking a municipality filters the map and drills the cube into it",
        "where": f"{TABLEAU_URL} (dashboard Where the taxis are)",
    },
]

COLUMNS = {
    "cell_id": (
        "",
        "nominal",
        "<xi>_<yi>",
        "Grid cell of GRID_SIZE_M (500 m) in EPSG:32634.",
    ),
    "lon": ("deg", "interval", "", "Longitude of the cell centre (WGS84)."),
    "lat": ("deg", "interval", "", "Latitude of the cell centre (WGS84)."),
    "municipality": (
        "",
        "nominal",
        "municipality name, or outside Kosovo",
        "Municipality with the most points of the cell.",
    ),
    "tod_bucket": (
        "",
        "ordinal",
        ", ".join(config.TOD_LABELS),
        "Time of day of the point a step starts at.",
    ),
    "day_type": (
        "",
        "nominal",
        ", ".join(visualize.DAY_TYPES),
        "Day type of the point a step starts at.",
    ),
    "n_points": ("", "ratio", "", "Points in the row."),
    "points": ("", "ratio", "", "Points in the row."),
    "n_vehicles": (
        "",
        "ratio",
        "",
        "Distinct vehicles in the row; never summed across rows.",
    ),
    "observed_min": ("min", "ratio", "", "Sum of dt_s over steps without a gap."),
    "moving_min": (
        "min",
        "ratio",
        "",
        "The same over moving steps (speed_kmh at least V_MOVE_KMH).",
    ),
    "observed_h": ("h", "ratio", "", "Sum of dt_s over steps without a gap."),
    "moving_h": (
        "h",
        "ratio",
        "",
        "The same over moving steps (speed_kmh at least V_MOVE_KMH).",
    ),
    "km": ("km", "ratio", "", "Sum of dist_m over steps without a gap."),
    "avg_speed_moving_kmh": (
        "km/h",
        "ratio",
        "",
        "Distance over time of the moving steps with seconds at both ends, recomputed in the row.",
    ),
    "grouping_id": (
        "",
        "ordinal",
        "0 to 7",
        "GROUPING(municipality, tod_bucket, day_type): one bit per rolled-up dimension.",
    ),
    "rolled_up": (
        "",
        "nominal",
        "none, or the rolled-up dimensions",
        "The dimensions this row sums over; their value is all.",
    ),
    "observed_share": (
        "",
        "ratio",
        "0 to 1",
        "Share of the observed time of the same time of day and day type.",
    ),
}


def dictionary(df: pd.DataFrame, source: str) -> list[dict]:
    return [
        dict(
            zip(
                ["column", "unit", "attribute_type", "values", "description"],
                [c, *COLUMNS[c]],
            ),
            source=source,
        )
        for c in df.columns
    ]


def cell_sums() -> pd.DataFrame:
    moving = f"observed AND speed_kmh >= {config.V_MOVE_KMH}"
    speed_step = f"{moving} AND ts_has_seconds AND COALESCE(next_seconds, TRUE) AND dist_m IS NOT NULL"
    con = explore_aggregates.connect()
    df = con.execute(
        f"""SELECT cell_id, CAST(tod_bucket AS VARCHAR) AS tod_bucket,
                   {explore_aggregates.DAY_TYPE_SQL} AS day_type,
                   count(*) AS n_points,
                   count(DISTINCT vehicle_id) AS n_vehicles,
                   sum(CASE WHEN observed THEN dt_s ELSE 0 END) / 60 AS observed_min,
                   sum(CASE WHEN {moving} THEN dt_s ELSE 0 END) / 60 AS moving_min,
                   sum(CASE WHEN {speed_step} THEN dist_m ELSE 0 END) * 3.6
                       / nullif(sum(CASE WHEN {speed_step} THEN dt_s ELSE 0 END), 0)
                       AS avg_speed_moving_kmh
            FROM s WHERE cell_id IS NOT NULL
            GROUP BY GROUPING SETS ((cell_id), (cell_id, tod_bucket, day_type))
            ORDER BY cell_id, tod_bucket, day_type"""
    ).df()
    con.close()
    return df


def shown(df: pd.DataFrame) -> pd.Series:
    return (df["n_points"] >= config.BI_MIN_CELL_POINTS) & (df["n_vehicles"] > 1)


def extract_cells(sums: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    totals = sums[sums["tod_bucket"].isna()]
    cells = totals[shown(totals)].copy()
    xy = cells["cell_id"].str.split("_", expand=True).astype(int)
    cells["x_m"] = (xy[0] + 0.5) * config.GRID_SIZE_M
    cells["y_m"] = (xy[1] + 0.5) * config.GRID_SIZE_M
    cells["lon"], cells["lat"] = geo.to_lonlat(cells["x_m"], cells["y_m"])
    ch = io.read_table("cell_hour")
    municipality = ch.drop_duplicates("cell_id").set_index("cell_id")["municipality"]
    cells["municipality"] = (
        cells["cell_id"].map(municipality).astype("string").fillna("outside Kosovo")
    )
    out = cells[
        [
            "cell_id",
            "lon",
            "lat",
            "municipality",
            "n_points",
            "n_vehicles",
            "observed_min",
        ]
    ]
    share = cells["observed_min"].sum() / totals["observed_min"].sum()
    visualize.write_extract(
        out,
        "bi_cells",
        "500 m grid cell",
        "processed/points, municipality from processed/cell_hour",
        dictionary(out, "processed/points"),
        f"{len(out):,} of {len(totals):,} cells, {share:.1%} of the observed time; "
        f"cells with fewer than {config.BI_MIN_CELL_POINTS} points or one vehicle left out",
    )
    return cells, totals


def extract_cell_profile(sums: pd.DataFrame, cells: pd.DataFrame) -> pd.DataFrame:
    rows = sums[sums["tod_bucket"].notna() & sums["cell_id"].isin(cells["cell_id"])]
    out = rows[shown(rows)].reset_index(drop=True)
    visualize.write_extract(
        out,
        "bi_cell_profile",
        "cell x time of day x day type",
        "processed/points",
        dictionary(out, "processed/points"),
        f"{len(out):,} of {len(rows):,} rows of the cells in bi_cells; "
        f"rows with fewer than {config.BI_MIN_CELL_POINTS} points or one vehicle left out",
    )
    return out


def extract_cube() -> pd.DataFrame:
    cube = io.read_report_table("olap_cube")
    io.count_rows(rows_in=len(cube))
    rolled = cube[CUBE_DIMENSIONS].eq("all")
    cube["rolled_up"] = rolled.apply(lambda r: ", ".join(r.index[r]) or "none", axis=1)
    visualize.write_extract(
        cube,
        "bi_olap_cube",
        "municipality x time of day x day type, with every roll-up",
        "reports/tables/olap_cube.csv",
        dictionary(cube, "olap_cube.csv"),
        "rolled_up names the dimensions a row sums over, so a filter picks one level",
    )
    base = cube[cube["grouping_id"] == 0].drop(columns=["grouping_id", "rolled_up"])
    base["observed_share"] = base["observed_h"] / base.groupby(
        ["tod_bucket", "day_type"]
    )["observed_h"].transform("sum")
    visualize.write_extract(
        base,
        "bi_municipality",
        "municipality x time of day x day type",
        "reports/tables/olap_cube.csv",
        dictionary(base, "olap_cube.csv"),
        "the detailed level of the cube, with each municipality's share of the observed time",
    )
    return cube


def raster(
    cells: pd.DataFrame, center: tuple[float, float]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    size = config.GRID_SIZE_M
    edges_x = np.arange(center[0] - EXTENT_M, center[0] + EXTENT_M + size, size)
    edges_y = np.arange(center[1] - EXTENT_M, center[1] + EXTENT_M + size, size)
    grid, _, _ = np.histogram2d(
        cells["x_m"],
        cells["y_m"],
        bins=[edges_x, edges_y],
        weights=cells["observed_min"] / 60,
    )
    return (edges_x - center[0]) / 1000, (edges_y - center[1]) / 1000, grid.T


def figure_spatial(cells: pd.DataFrame, totals: pd.DataFrame) -> dict:
    lat, lon = config.CITY_CENTER
    cx, cy = geo.to_metric(lon, lat)
    x, y, grid = raster(cells, (float(cx), float(cy)))
    drawn = grid.sum() * 60 / totals["observed_min"].sum()
    norm = mcolors.LogNorm(grid[grid > 0].min(), grid.max())
    smooth = ndimage.gaussian_filter(grid, sigma=2)
    levels = np.geomspace(grid[grid > 0].min(), smooth.max(), 9)
    smooth = np.ma.masked_less(smooth, levels[0])

    fig, axes = figures.subplots(12.0, 6.2, ncols=2, sharex=True, sharey=True)
    mesh = axes[0].pcolormesh(x, y, np.ma.masked_equal(grid, 0), cmap=BLUE, norm=norm)
    fig.colorbar(mesh, ax=axes[0], label="observed hours per cell (log scale)")
    axes[0].set_title("500 m cells coloured by observed time", loc="left")
    centers_x, centers_y = (x[:-1] + x[1:]) / 2, (y[:-1] + y[1:]) / 2
    filled = axes[1].contourf(
        centers_x,
        centers_y,
        smooth,
        levels=levels,
        cmap=BLUE,
        norm=mcolors.LogNorm(levels[0], levels[-1]),
    )
    fig.colorbar(
        filled,
        ax=axes[1],
        format="{x:,.1f}",
        label="observed hours per cell, smoothed (log scale)",
    )
    axes[1].set_title("The same cells as a smoothed density surface", loc="left")
    for ax in axes:
        ax.set(xlabel="km east of the city centre", aspect="equal")
    axes[0].set_ylabel("km north of the city centre")
    fig.suptitle(
        f"Where the taxis are: {len(cells):,} cells with at least {config.BI_MIN_CELL_POINTS} points "
        f"and more than one vehicle; the {2 * EXTENT_M // 1000} km square shown holds {drawn:.1%} "
        f"of the observed time",
        x=0.01,
        ha="left",
    )
    figures.save_figure(fig, "f24_spatial_activity")
    return {"cells shown": len(cells), "observed time in the map": drawn}


def heatmap(ax, table: pd.DataFrame, norm: mcolors.Normalize):
    mesh = ax.imshow(table.to_numpy(float), cmap=BLUE, norm=norm, aspect="auto")
    ax.set(
        xticks=range(table.shape[1]),
        xticklabels=table.columns,
        yticks=range(table.shape[0]),
        yticklabels=table.index,
    )
    ax.grid(False)
    for (i, j), value in np.ndenumerate(table.to_numpy(float)):
        if np.isfinite(value):
            color = "white" if norm(value) > 0.6 else figures.INK
            ax.text(
                j, i, f"{value:.0f}", ha="center", va="center", fontsize=8, color=color
            )
    return mesh


def figure_olap(cube: pd.DataFrame) -> str:
    speed = "avg_speed_moving_kmh"
    by_municipality = cube[cube["grouping_id"] == 3].nlargest(
        TOP_MUNICIPALITIES, "observed_h"
    )
    order = by_municipality["municipality"].tolist()
    pivot = cube[cube["grouping_id"] == 1].pivot(
        index="municipality", columns="tod_bucket", values=speed
    )
    pivot = pivot.reindex(index=order, columns=config.TOD_LABELS)
    top = order[0]
    drill = cube[(cube["grouping_id"] == 0) & (cube["municipality"] == top)]
    drill = drill.pivot(index="day_type", columns="tod_bucket", values=speed)
    drill = drill.reindex(index=visualize.DAY_TYPES, columns=config.TOD_LABELS)
    norm = mcolors.Normalize(0, np.nanmax([pivot.max().max(), drill.max().max()]))

    fig, axes = figures.subplots(16.0, 5.0, ncols=3, width_ratios=[5, 3, 5])
    mesh = heatmap(axes[0], pivot, norm)
    axes[0].set(xlabel="time of day", ylabel="municipality")
    axes[0].set_title("Pivot: municipality x time of day", loc="left")
    axes[1].barh(order, by_municipality[speed], color=figures.SERIES[0])
    axes[1].invert_yaxis()
    axes[1].set(xlabel="average moving speed (km/h)", yticklabels=[])
    for i, value in enumerate(by_municipality[speed]):
        axes[1].text(
            value,
            i,
            f" {value:.0f}",
            va="center",
            fontsize=8,
            color=figures.INK_SECONDARY,
        )
    axes[1].set_title("Roll-up: to municipality", loc="left")
    heatmap(axes[2], drill, norm)
    axes[2].set(xlabel="time of day", ylabel="day type")
    axes[2].set_title(f"Drill-down: {top} by day type", loc="left")
    fig.colorbar(mesh, ax=axes[2], label="average moving speed (km/h)")
    fig.suptitle(
        f"The OLAP cube as operations: average moving speed, recomputed as distance over time in "
        f"every cell; the {TOP_MUNICIPALITIES} municipalities with the most observed time",
        x=0.01,
        ha="left",
    )
    figures.save_figure(fig, "f25_olap_views")
    return top


def run(dev: bool) -> None:
    visualize.add_catalog(CATALOG)
    sums = cell_sums()
    cells, totals = extract_cells(sums)
    profile = extract_cell_profile(sums, cells)
    cube = extract_cube()
    spatial = figure_spatial(cells, totals)
    top = figure_olap(cube)
    print(
        f"{spatial['cells shown']:,} cells on the map, {spatial['observed time in the map']:.1%} "
        f"of the observed time inside it; {len(profile):,} cell profile rows; drill-down into {top}"
    )
