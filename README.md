# Prishtina Taxi Mobility

Preparing and visualizing GPS traces of 85 taxis in Prishtina, June 1 to August 31, 2023.
Project for the course *Përgatitja dhe vizualizimi i të dhënave* (FIEK, Master, 2026-27),
Prof. Asst. Dr. Mërgim H. Hoti.

Team: Nehar Jashari, Ora Osmani, Erëza Ismajli.

The project runs in three phases on the same code base: data preparation (Phase I),
outlier detection and exploration (Phase II), and visualization (Phase III).
Current phase: **III**. The code and outputs submitted for the earlier phases are at the tags
`phase-1` and `phase-2`.

## Visualization (Phase III)

The `visualize` stage draws the data by type from the tables the earlier stages wrote, and
writes the extracts the dashboards read. `reports/tables/viz_catalog.csv` lists every
visualization, static or interactive, with its data type, technique, and source, and
`notebooks/07_visualization.ipynb` walks through them.

Static figures (matplotlib, in `reports/figures/`):

| Figure | Data type | Technique |
|---|---|---|
| `f22_distributions_by_type.png` | one variable | histogram and box plot, weighted by points and by time |
| `f23_time_series.png` | time | line over the 92 days; hour of day against day of week as a heatmap |
| `f24_spatial_activity.png` | spatial | map of the 500 m grid cells; smoothed density surface |
| `f25_olap_views.png` | multidimensional (OLAP cube) | pivot, roll-up, and drill-down |
| `f26_trip_relationships.png` | two variables | scatter plot and hexbin |
| `f27_parallel_coordinates.png` | higher-dimensional | parallel coordinates |
| `f28_star_matrix.png` | higher-dimensional | star plot and matrix plot |

Interactive dashboards (Tableau Public):

- [Prishtina taxis: where the taxis are, and the cube](https://public.tableau.com/app/profile/ora.osmani/viz/Prishtinataxiswherethetaxisareandthecube/Wherethetaxisare):
  the grid map, the roll-up to municipality, and the cube, with time-of-day and day-type
  parameters and a filter action from the roll-up to the map and the cube.
- [Prishtina Taxi Mobility](https://public.tableau.com/app/profile/ereza.ismajli/viz/PrishtinaTaxiMobility/PrishtinaTaxiMobility):
  trip distance against duration, the origin-destination matrix, the vehicle-day profiles,
  and the objects flagged by the outlier rules over the window.

Both are built on the CSV extracts in `data/export/phase-3/bi/`, listed with their grain,
size, and source in `reports/tables/bi_extracts.csv`. The extracts are public, so none of
them shows where a single taxi stands at night: the point sample withholds the night-time
positions of parked taxis (S01), the trip extract withholds the cells of trips that start or
end at night, the cell extracts keep only cells with at least 50 points and more than one
vehicle, and the outlier extract has no positions.

## Data

Kadri Sylejmani, *Movement of taxi vehicles in Prishtina*, Kaggle, version 1 (last updated
2025-02-24), MIT licence.
https://www.kaggle.com/datasets/kadrisylejmani/movement-of-taxi-vehicles-in-prishtina

85 CSV files, one per taxi, named by vehicle id, 2,282,173,948 bytes and 28,590,588 data
rows. `8.csv` and `27.csv` are empty. Columns: `DeviceDateTime`, `Longitute` (sic),
`Latitude`, `Speed`, `Direction`, `Di1`, `Di2`, `Di3`.

The raw files are not in this repository. `reports/tables/raw_inventory.csv` pins them with
one SHA-256 per file, and `verify-raw` checks a download against it.

### External sources

**Kosovo boundaries.** Who's On First, *Kosovo: WOF Administrative Subdivisions and Human
Settlements*, Humanitarian Data Exchange, CC BY.
https://data.humdata.org/dataset/whosonfirst-data-admin-xkx
We use `whosonfirst-data-admin-xk-country-polygon.shp` for the Kosovo boundary and
`whosonfirst-data-admin-xk-localadmin-polygon.shp` for the municipalities. Downloaded on
2026-10-21 (352,936 bytes, SHA-256
`cab2553fb014e3d6de2742c3b20a05d65b306619bd5c855769e0d13e30530141`). The files are not in
this repository; get them with:

```bash
mkdir -p data/external/kosovo_admin
curl -L -o data/external/kosovo_admin/whosonfirst-data-admin-xk-latest.zip https://data.geocode.earth/wof/dist/shapefile/whosonfirst-data-admin-xk-latest.zip
unzip data/external/kosovo_admin/whosonfirst-data-admin-xk-latest.zip -d data/external/kosovo_admin
```

**Public holidays.** Ministry of Internal Affairs of the Republic of Kosovo, *Festat zyrtare
në Republikën e Kosovës për vitin 2023* (official holidays in 2023), issued under Law
No. 03/L-064 on Official Holidays.
https://mpb.rks-gov.net/Uploads/EditorFiles/TextHtml/79/Kalendari%20festave%20zyrtare%20_%202023.pdf
Law: https://gzk.rks-gov.net/ActDocumentDetail.aspx?ActID=2539
`data/external/calendar_2023.csv` (in this repository) has one row per day from June 1 to
September 1, 2023. The only official holiday in that period is Kurban Bajram, Wednesday
June 28, 2023.

## Setup

Python 3.12.

```bash
python3.12 -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Get the data

With a Kaggle API token: create one under *Settings > API* on kaggle.com and save it as
`~/.kaggle/kaggle.json` (or set `KAGGLE_USERNAME` and `KAGGLE_KEY`). Never put the token in
this repository.

```bash
kaggle datasets download kadrisylejmani/movement-of-taxi-vehicles-in-prishtina -p data/raw --unzip
```

Without a token, the public download link gives the same zip:

```bash
curl -L -o taxi.zip https://www.kaggle.com/api/v1/datasets/download/kadrisylejmani/movement-of-taxi-vehicles-in-prishtina
unzip taxi.zip -d data/raw && rm taxi.zip
```

Then check that you have exactly the bytes the pipeline was built on:

```bash
python -m taxi.pipeline verify-raw
```

## Run

```bash
python -m taxi.pipeline run --dev                 # every stage on the 3 dev vehicles (outputs in data/dev, reports/dev)
python -m taxi.pipeline run --stage detect --dev  # one stage
python -m taxi.pipeline check --dev               # row reconciliation, planned outputs, data dictionary
python -m taxi.pipeline run                       # all 83 vehicles; takes several minutes
python -m taxi.pipeline check
```

Stages, in order:

- Phase I, preparation: `verify-raw`, `ingest`, `profile-before`, `clean`, `profile-after`.
- Phase II, outliers: `detect` (rules O01-O04 flag impossible positions, speeds, and parked
  GPS drift; nothing is changed) and `screen` (removes or blanks what the validated rules
  found, logged in `reports/tables/cleaning_log.csv`).
- Phase I, preparation, now on the screened points: `aggregate`, `sample`, `features`,
  `trips`, `transform`, `reduce`.
- Phase II, exploration: `explore-points`, `explore-aggregates`, `explore-trips`.
- Phase III, visualization and delivery: `visualize`, followed by `export`, which writes
  the dataset package to `data/export/phase-3/`.

Self-checks of the shared functions: `python -m taxi.geo`, `python -m taxi.stats`,
`python -m taxi.outliers`.

Lint and format: `ruff check . && ruff format taxi notebooks`

### Reviewing the outlier rules

A rule may remove data only if most of what it flags are errors, so every rule is checked
by the team first. `detect` draws a review sample
(`reports/tables/outlier_review_sample.csv`): 28 items per rule, flagged items and items
just below the rule's threshold, mixed so the labels are blind. Once:

```python
from taxi import outliers
outliers.start_labels()   # data/external/outlier_review_labels/team.csv
outliers.render_review()  # one plot per item in reports/dev/review_plots/
```

Fill the `label` column with `error`, `real`, or `unsure` (and an optional `note`), judging
from the plot only. The plots show positions in metres relative to the item and times in
seconds relative to it, with no map, and never leave the machine they were drawn on
(`reports/dev/` is not in git). The next `detect` run measures each rule's precision in
`reports/tables/outlier_validation.csv`.

## Layout

| Path | Content |
|---|---|
| `taxi/` | the pipeline: `config.py` (paths, thresholds, seed), `io.py`, `pipeline.py`, one module per stage |
| `notebooks/` | one narrative notebook per part of the work, executed on the outputs of the last full run |
| `notebooks/archived-phase-1/` | notebooks 01-03 as submitted for Phase I (tag `phase-1`), with the outputs of that run; kept as they are, never re-executed |
| `data/raw/` | the Kaggle CSVs, untouched (not in git) |
| `data/external/` | boundaries (not in git), `calendar_2023.csv`, and the team's review labels in `outlier_review_labels/team.csv` |
| `data/interim/`, `data/processed/`, `data/export/` | pipeline outputs (not in git); the dashboard extracts are in `data/processed/bi/` and in `bi/` of the export package |
| `data/sample/points_sample.csv` | small stratified sample for reviewers |
| `reports/tables/`, `reports/figures/` | tables and figures used in the report |
