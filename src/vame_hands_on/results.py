"""Put the results of VAME back on the time line of the recordings."""

from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr


def _segmentation_dir(config: dict, session: str, algorithm: str) -> Path:
    n = config["n_clusters"]
    return Path(config["project_path"]) / "results" / session / config["model_name"] / f"{algorithm}-{n}"


def load_processed(config: dict, session: str) -> xr.Dataset:
    """Poses of one session, with the output of every preprocessing step."""
    with xr.open_dataset(Path(config["project_path"]) / "data" / "processed" / f"{session}_processed.nc") as ds:
        return ds.load()


def frame_labels(config: dict, algorithm: str = "hmm") -> pd.DataFrame:
    """One row per video frame, with its motif (and its community once notebook 07 has run).

    VAME labels windows, not frames: label i describes frames i to i + time_window - 1. Here each
    label is given to the central frame of its window. The label is -1 when there is no valid
    window: at both ends of a session, and where the window spans the pause between two chunks.
    """
    window, n = config["time_window"], config["n_clusters"]
    tables = []
    for session in config["session_names"]:
        folder = _segmentation_dir(config, session, algorithm)
        motif_file = folder / f"{n}_{algorithm}_label_{session}.npy"
        if not motif_file.exists():
            raise FileNotFoundError(f"No {algorithm} segmentation for {session}. Run notebook 05 first.")
        chunk = load_processed(config, session)["chunk"].to_numpy()
        table = pd.DataFrame({"session": session, "frame": np.arange(len(chunk)), "chunk": chunk})

        starts = np.arange(len(chunk) - window + 1)
        valid = starts[chunk[starts] == chunk[starts + window - 1]]
        columns = {"motif": motif_file, "community": folder / "community" / f"cohort_community_label_{session}.npy"}
        for column, file in columns.items():
            # Communities older than the motifs come from a previous segmentation.
            if file.exists() and file.stat().st_mtime >= motif_file.stat().st_mtime:
                labels = np.full(len(chunk), -1)
                labels[valid + window // 2] = np.load(file)[valid]
                table[column] = labels
        tables.append(table)
    return pd.concat(tables, ignore_index=True)


def find_bouts(labels: pd.DataFrame, column: str = "motif") -> pd.DataFrame:
    """Uninterrupted runs of the same label within a chunk, with their length in frames."""
    change = (
        labels[column].ne(labels[column].shift())
        | labels["chunk"].ne(labels["chunk"].shift())
        | labels["session"].ne(labels["session"].shift())
    )
    bouts = labels.groupby(change.cumsum()).agg(
        session=("session", "first"),
        chunk=("chunk", "first"),
        label=(column, "first"),
        start=("frame", "first"),
        n_frames=("frame", "size"),
    )
    return bouts[bouts["label"] >= 0].rename(columns={"label": column}).reset_index(drop=True)


def usage(labels: pd.DataFrame, column: str = "motif", n_labels: int | None = None) -> pd.DataFrame:
    """Percentage of time spent in each motif (rows), for each session (columns)."""
    kept = labels[labels[column] >= 0]
    table = pd.crosstab(kept[column], kept["session"], normalize="columns") * 100
    return table if n_labels is None else table.reindex(range(n_labels), fill_value=0)


def transition_matrix(labels: pd.DataFrame, n_labels: int, column: str = "motif") -> np.ndarray:
    """Probability of the next label (columns) given the current one (rows), ignoring pauses."""
    bouts = find_bouts(labels, column)
    counts = np.zeros((n_labels, n_labels))
    same_chunk = (bouts["session"] == bouts["session"].shift(-1)) & (bouts["chunk"] == bouts["chunk"].shift(-1))
    contiguous = same_chunk & (bouts["start"] + bouts["n_frames"] == bouts["start"].shift(-1))
    following = bouts[column].shift(-1)[contiguous].astype(int)
    np.add.at(counts, (bouts[column][contiguous].to_numpy(), following.to_numpy()), 1)
    total = counts.sum(axis=1, keepdims=True)
    return np.divide(counts, total, out=np.zeros_like(counts), where=total > 0)
