"""Paths, study window, thresholds, and seed for the whole pipeline.

Change a value only with team agreement, and record when and why it changed.

Paths that depend on --dev are functions: the pipeline calls `set_dev(True)` before a dev
run, and every output under data/ and reports/ then moves to data/dev/ and reports/dev/.
data/raw/, data/external/ and the raw inventory are always read from their normal location.
"""

from pathlib import Path
from typing import Literal

import pandas as pd

SEED = 42

# --- Time -----------------------------------------------------------------------------

# Kosovo local time. The IANA time zone database has no zone for Kosovo; Europe/Skopje
# has the same rules: UTC+2 for the whole study window, with no clock change.
TZ_LOCAL = "Europe/Skopje"
# Clock of DeviceDateTime. The source does not say whether it is UTC or local time; the
# team treats it as local time and revisits this if new evidence appears.
DEVICE_TZ = "Europe/Skopje"
# Study window on the device clock, end exclusive.
STUDY_START = pd.Timestamp("2023-06-01 00:00")
STUDY_END = pd.Timestamp("2023-09-01 00:00")

# --- Raw files ------------------------------------------------------------------------

RAW_COLUMNS = [
    "DeviceDateTime",
    "Longitute",
    "Latitude",
    "Speed",
    "Direction",
    "Di1",
    "Di2",
    "Di3",
]
RAW_FILES_EXPECTED = 85
EMPTY_FILES_EXPECTED = [8, 27]
# DeviceDateTime formats, tried in this order. Every file uses the first. 1.csv and 100.csv
# also use the second, without seconds, for days 1-12 of each month (re-saved in a
# spreadsheet). Both are month-first.
RAW_TS_FORMAT_SECONDS = "%m/%d/%Y %I:%M:%S %p"
RAW_TS_FORMAT_MINUTES = "%m/%d/%Y %H:%M"
# Boolean text in Di1-Di3: True/False in most files, TRUE/FALSE in 1.csv and 100.csv.
# Anything else, including an empty field, becomes NA.
RAW_BOOL_VALUES = {"True": True, "False": False, "TRUE": True, "FALSE": False}
# Bounding box of the Who's On First Kosovo country polygon (lon_min, lat_min, lon_max,
# lat_max), rounded to 4 decimals. Used by the quality profile before cleaning; the
# cleaning stage tests the polygon itself.
KOSOVO_BBOX = (20.0143, 41.8576, 21.7900, 43.2680)
# Files below this size are reported by verify-raw (18, 36, 64 and 66 at download time).
SMALL_FILE_BYTES = 2_000_000
# One near the median (1), one large (56), and one small (66) vehicle. Vehicle 1 also
# has both raw timestamp formats, so dev runs exercise them.
DEV_VEHICLES = [1, 56, 66]

# --- Sampling -------------------------------------------------------------------------

SAMPLE_SIZES = [0.001, 0.005, 0.01, 0.05]
THIN_S = 60
CLUSTER_N_VEHICLES = 10

# --- Validity and missing-value rules -------------------------------------------------

SPEED_MAX_KMH = 200
MAX_DROP_SHARE = 0.01
# Vehicles whose exact duplicates (R08) are above MAX_DROP_SHARE and were reviewed by the
# team: retransmitted records, so R08 may drop them. Every other vehicle and rule keeps
# the guard.
R08_REVIEWED_VEHICLES = [3, 5, 17, 30]
GAP_S = 900
IMPUTE_MAX_DT_S = 60
IMPUTE_METHOD = "implied_speed"
V_MOVE_KMH = 5
# Steps where an implied speed (distance / time) is meaningful enough to compare with the
# reported speed: 5-60 s long and at least 10 m, so GPS jitter on short steps stays out.
SPEED_CHECK_DT_S = (5, 60)
SPEED_CHECK_MIN_DIST_M = 10
GRID_SIZE_M = 500
CRS_METRIC = "EPSG:32634"

# --- Features -------------------------------------------------------------------------

STOP_RADIUS_M = 100
STOP_MIN_S = 300
# (lat, lon) of the centre of Prishtina, with its source.
CITY_CENTER: tuple[float, float] | None = (42.66369, 21.16385)
CITY_CENTER_SOURCE = (
    "Skanderbeg Square, OpenStreetMap node 4591682869 (OpenStreetMap contributors, ODbL), "
    "https://www.openstreetmap.org/node/4591682869"
)
# Bins and buckets are left-closed, [a, b): use pd.cut(..., right=False).
SPEED_BINS_KMH = [0, 5, 20, 50, 80, float("inf")]
SPEED_BIN_LABELS = ["stopped", "slow", "urban", "fast", "highway"]
TOD_BUCKETS = [0, 6, 10, 15, 19, 24]
TOD_LABELS = ["night", "morning", "midday", "afternoon", "evening"]
NIGHT_HOURS = (0, 6)
COMPASS_LABELS = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"]
TRIP_RULES = ("stop_gap", "di2")
TRIP_RULE = "di2"
DI2_BRIDGE_S = 60
STATIONARY_MAX_M = 100
TRIP_MAX_AVG_KMH = 85
TRIP_LONG_DISTANCE_M = 100_000
TRIP_LONG_DURATION_S = 3 * 60 * 60
DI2_BRIDGE_COMPARE_S = [0, 10, 20, 30, 45, 60, 90, 120, 180, 300]
# Di3 (passenger) is unusable for a vehicle when it is true for more than this share of
# its observed ignition-off time: a passenger cannot sit in a switched-off taxi that long.
# The fleet splits with nothing in between (at most 10.8% or at least 51.4%).
DI3_STUCK_SHARE = 0.5
DISTANCE_BINS_M = [0, 2_000, 5_000, 10_000, 20_000, float("inf")]
DISTANCE_BIN_LABELS = ["under 2 km", "2-5 km", "5-10 km", "10-20 km", "20 km or more"]
N_COMPARE_BINS = 5
NEAR_CONSTANT_SHARE = 0.95
BINARY_MIN_VARIANCE = 0.05
CORR_MAX_ABS = 0.9
PCA_VARIANCE_TARGET = 0.90

# --- Outliers (Phase II) --------------------------------------------------------------

# Point and step rules O01-O04. Each threshold is a physical bound, not a share of the
# data. Agreed by the team on 2026-12-01, as used for the review of the rules: the review
# sample depends on them, so a change needs a new review.
# O01, O02: no taxi moves faster than this; the fleet's highest reported speed is 186 km/h.
JUMP_KMH = 200
# O01: a spike returns. The neighbours of the point are closer to each other than this
# share of the shorter of its two steps.
SPIKE_RETURN_SHARE = 0.25
# O03: a reported speed that would need a larger acceleration to reach from the line
# between its neighbours' speeds. Emergency braking of a car is about 8-10 m/s²; it
# accelerates far slower.
ACCEL_MAX_MS2 = 8.0
# O04: with the ignition off and speed 0 at both ends, a step this long within this time
# is GPS drift, not driving. 400 s covers the 6-minute timer of a parked device.
DRIFT_MIN_M = 100
DRIFT_MAX_DT_S = 400
# What the screen stage does with each point rule: "drop" the point, "set_na" the values
# the rule found wrong, or "flag" (count only). Set by the team from the review of the
# rules (outlier_validation.csv): only O03 reaches REVIEW_MIN_PRECISION, so only O03
# changes data; the detections of O01, O02 and O04 stay as flags in point_flags.
OUTLIER_ACTIONS = {"O01": "flag", "O02": "flag", "O03": "set_na", "O04": "flag"}
# The motorway speed limit in Kosovo. Points at or above it are possible (speeding), so
# they stay; explore-points describes how many, when, and where. Not a removal threshold.
SPEED_FAST_KMH = 130
# Validation of the rules: per rule, REVIEW_N_PER_RULE flagged items and REVIEW_NEAR_N
# near-misses are drawn and shuffled, and the team labels the first
# REVIEW_ITEMS_PER_RULE of them (112 items in all).
REVIEW_N_PER_RULE = 50
# Near-misses: items just below a rule's threshold, between this factor of it and it.
REVIEW_NEAR_N = 20
REVIEW_NEAR_FACTOR = 0.75
REVIEW_MAX_PER_VEHICLE = 5
REVIEW_ITEMS_PER_RULE = 28
# A rule removes data only when at least this share of its reviewed detections are errors.
REVIEW_MIN_PRECISION = 0.9
# Modified z-score cutoff (Iglewicz and Hoaglin).
ROBUST_Z_MAX = 3.5
LOF_K = 20
IFOREST_TREES = 200
LOF_MAX_N = 20_000
# False discovery rate for families of tests (Benjamini-Hochberg).
FDR_Q = 0.05
# Aggregate outliers (rules O10-O13). Agreed by the team on 2026-12-01.
# A cell-hour average speed is read only with at least this much moving time.
MIN_SUPPORT_MOVING_MIN = 5
# A cell-hour faster than this on average is a candidate: no city traffic averages it.
CELL_FAST_KMH = 120
# Vehicle-days observed for less than this are low coverage.
MIN_OBSERVED_H = 1
# Vehicle-days with more kilometres than this are counted before and after screening.
DAY_HIGH_KM = 600
# A step of a parked device that reports once an hour: ignition off and speed 0 at both
# ends, under DRIFT_MIN_M, and a duration in this range (the timer gives 3,500-3,507 s).
PARKED_REPORT_S = (3440, 3560)

# --- Visualization (Phase III) --------------------------------------------------------

# Rows in bi_point_sample.csv, the point extract the dashboards draw on a map. The tool
# handles far more; the file stays small enough to upload and to check by eye.
BI_POINT_SAMPLE_N = 200_000
# A grid cell appears on a map only with at least this many points, so no map ever shows
# a single stray position.
BI_MIN_CELL_POINTS = 50

# --- Paths ----------------------------------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]

RAW_DIR = ROOT / "data" / "raw"
EXTERNAL_DIR = ROOT / "data" / "external"
KOSOVO_ADMIN_DIR = EXTERNAL_DIR / "kosovo_admin"
CALENDAR_CSV = EXTERNAL_DIR / "calendar_2023.csv"
WEATHER_CSV = EXTERNAL_DIR / "weather_prishtina.csv"
# Labels of the team's outlier review, written by hand (committed). Like the other
# external inputs, not switched by --dev.
OUTLIER_LABELS_CSV = EXTERNAL_DIR / "outlier_review_labels" / "team.csv"
# The plots the team labels from. Under reports/dev/, which git ignores, so they never
# leave the machine they were drawn on; not switched by --dev.
REVIEW_PLOTS_DIR = ROOT / "reports" / "dev" / "review_plots"
# Pins the input bytes. It describes data/raw/, so it is not switched by --dev.
RAW_INVENTORY_CSV = ROOT / "reports" / "tables" / "raw_inventory.csv"

PointsStage = Literal["interim", "clean", "screened", "final"]
POINTS_SUBDIRS: dict[str, str] = {
    "interim": "interim/points",
    "clean": "processed/points_clean",
    "screened": "processed/points_screened",
    "final": "processed/points",
}

_dev = False


def set_dev(dev: bool) -> None:
    """Switch every output path to the dev locations (True) or the normal ones (False)."""
    global _dev
    _dev = dev


def is_dev() -> bool:
    return _dev


def data_dir() -> Path:
    return ROOT / "data" / "dev" if _dev else ROOT / "data"


def reports_dir() -> Path:
    return ROOT / "reports" / "dev" if _dev else ROOT / "reports"


def points_dir(stage: PointsStage) -> Path:
    return data_dir() / POINTS_SUBDIRS[stage]


def processed_dir() -> Path:
    return data_dir() / "processed"


def samples_dir() -> Path:
    return processed_dir() / "samples"


def model_dir() -> Path:
    return processed_dir() / "model"


def bi_dir() -> Path:
    """Where the visualize stage writes the dashboard extracts; export copies them."""
    return processed_dir() / "bi"


def sample_csv() -> Path:
    return data_dir() / "sample" / "points_sample.csv"


def export_dir() -> Path:
    return data_dir() / "export" / "phase-3"


def tables_dir() -> Path:
    return reports_dir() / "tables"


def figures_dir() -> Path:
    return reports_dir() / "figures"


def run_log_csv() -> Path:
    return reports_dir() / "run_log.csv"


def cleaning_log_csv() -> Path:
    return tables_dir() / "cleaning_log.csv"


def data_dictionary_csv() -> Path:
    return tables_dir() / "data_dictionary.csv"
