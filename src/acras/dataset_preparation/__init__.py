"""Turning stored observations into a training dataset on disk.

`labelling` answers the per-second question -- was a target close enough to a
station for its sound to be arriving now -- from flight data alone.
`dataset` plans and writes a dataset around those labels.

Planning is separated from building on purpose: planning reads only flight
data, which is already stored, while building fetches sonic, which is the 1 TB
side of the API. Size the download before starting it.
"""

from __future__ import annotations

from .dataset import (
    NEGATIVE_SOURCES,
    NORMALIZED_WEATHER_COLUMNS,
    QUIET_SOURCE,
    SERIES_COLUMNS,
    SERIES_WIDTHS,
    VALUES_PER_FRAME,
    WEATHER_COLUMNS,
    DatasetPlan,
    DatasetSpec,
    build_detection_dataset,
    plan_detection_dataset,
)
from .labelling import (
    LABEL_COLUMNS,
    METRES_PER_DEGREE,
    ROTORCRAFT_CATEGORY,
    ROTORCRAFT_TYPES,
    SOUND_SPEED_MS,
    LabelSpec,
    Station,
    label_at,
    label_moments,
    seconds_between,
    slant_range_m,
)

__all__ = [
    "LABEL_COLUMNS",
    "METRES_PER_DEGREE",
    "NEGATIVE_SOURCES",
    "NORMALIZED_WEATHER_COLUMNS",
    "QUIET_SOURCE",
    "ROTORCRAFT_CATEGORY",
    "ROTORCRAFT_TYPES",
    "SERIES_COLUMNS",
    "SERIES_WIDTHS",
    "SOUND_SPEED_MS",
    "VALUES_PER_FRAME",
    "WEATHER_COLUMNS",
    "DatasetPlan",
    "DatasetSpec",
    "LabelSpec",
    "Station",
    "build_detection_dataset",
    "label_at",
    "label_moments",
    "plan_detection_dataset",
    "seconds_between",
    "slant_range_m",
]
