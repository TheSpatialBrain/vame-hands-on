"""Read the pose files and convert them to the 2D format VAME expects."""

from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

FPS = 30  # video frames per second
IMU_RATE = 300  # `counter` counts samples of the head sensor, recorded at 300 Hz

KEYPOINTS = [
    "snout", "earBaseR", "earBaseL", "neck", "forePawR", "forePawL",
    "middleSpine", "tailBase", "tailMiddle", "tailTip", "hindPawR", "hindPawL",
]  # fmt: skip

SKELETON = [
    ("snout", "earBaseR"), ("snout", "earBaseL"), ("earBaseR", "neck"), ("earBaseL", "neck"),
    ("neck", "middleSpine"), ("middleSpine", "tailBase"), ("neck", "forePawR"), ("neck", "forePawL"),
    ("tailBase", "hindPawR"), ("tailBase", "hindPawL"), ("tailBase", "tailMiddle"), ("tailMiddle", "tailTip"),
]  # fmt: skip


def load_block(block: str, folder: Path, chunks_per_block: int = 0) -> pd.DataFrame:
    """Load the chunks of one recording block, in order, as a single table.

    Rows stay in the order of the files. Do not sort them by `fnum`: it is -1 on the
    placeholder rows that stand for lost camera frames.
    """
    files = sorted(folder.glob(f"{block}-*.csv"))
    if chunks_per_block:
        files = files[:chunks_per_block]
    if not files:
        raise FileNotFoundError(f"No file for block {block} in {folder}. Run notebook 01 first.")
    table = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    if not table["counter"].is_monotonic_increasing:
        raise ValueError(f"Block {block}: the frames are not in chronological order.")
    return table


def positions(table: pd.DataFrame, axes: str = "xy", keypoints: list[str] = KEYPOINTS) -> np.ndarray:
    """Coordinates as an array of shape (frames, axes, keypoints), in metres."""
    return np.stack([table[[f"{k}_{axis}" for k in keypoints]].to_numpy(float) for axis in axes], axis=1)


def scores(table: pd.DataFrame, keypoints: list[str] = KEYPOINTS) -> np.ndarray:
    """Confidence as an array of shape (frames, keypoints).

    The score is missing when no camera detected the keypoint (Anipose then interpolated its
    position). VAME would treat a missing score as a good one, so it is replaced by 0.
    """
    return table[[f"{k}_score" for k in keypoints]].fillna(0).to_numpy(float)


def to_vame_dataset(table: pd.DataFrame, rat: str) -> xr.Dataset:
    """Build the 2D dataset read by VAME with `source_software="movement"`.

    Positions are converted to millimetres, because the figures of VAME are designed for values
    of the size of pixels. This does not change the model: VAME rescales the poses by body length.
    """
    return xr.Dataset(
        data_vars={
            "position": (("time", "space", "keypoints", "individuals"), 1000 * positions(table, "xy")[..., None]),
            "confidence": (("time", "keypoints", "individuals"), scores(table)[..., None]),
            # Carried along to know which frames belong to the same 1-minute chunk.
            "chunk": ("time", table["chunk"].to_numpy()),
        },
        coords={
            "time": np.arange(len(table)) / FPS,
            "space": ["x", "y"],
            "keypoints": KEYPOINTS,
            "individuals": [rat],
        },
        attrs={"fps": FPS, "time_unit": "seconds", "source_software": "Anipose", "ds_type": "poses"},
    )
