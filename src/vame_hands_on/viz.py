"""Skeleton drawings and animations.

The dataset has no video, so motifs are shown as moving skeletons instead of VAME's motif videos.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.animation import FuncAnimation, PillowWriter

from .pose import FPS, KEYPOINTS, SKELETON
from .results import find_bouts, load_processed

RIGHT, LEFT, MIDDLE = "#D55E00", "#0072B2", "#444444"


def _color(name: str) -> str:
    return RIGHT if name.endswith("R") else LEFT if name.endswith("L") else MIDDLE


def draw_skeleton(ax, pose: np.ndarray, keypoints: list[str] = KEYPOINTS, alpha: float = 1.0) -> list:
    """Draw one pose of shape (2, keypoints). Right side in orange, left side in blue."""
    index = {k: i for i, k in enumerate(keypoints)}
    artists = []
    for a, b in SKELETON:
        if a in index and b in index:
            side = _color(b) if _color(b) != MIDDLE else _color(a)
            artists += ax.plot(*pose[:, [index[a], index[b]]], color=side, lw=1.8, alpha=alpha)
    artists.append(ax.scatter(*pose, c=[_color(k) for k in keypoints], s=12, zorder=3, alpha=alpha))
    return artists


def example_bouts(labels: pd.DataFrame, motif: int, n: int = 6, seed: int = 0) -> pd.DataFrame:
    """Pick examples of a motif at random among the longer half of its bouts."""
    bouts = find_bouts(labels)
    bouts = bouts[bouts["motif"] == motif]
    longer = bouts[bouts["n_frames"] >= bouts["n_frames"].median()]
    return longer.sample(min(n, len(longer)), random_state=seed)


def _clip(config: dict, bout, n_frames: int, keypoints: list[str]) -> tuple[np.ndarray, int]:
    """Poses around the middle of a bout, and the frame where the clip starts.

    The scene is turned once so that the rat faces up at the start; it then moves freely.
    """
    ds = load_processed(config, bout.session)
    same_chunk = np.flatnonzero(ds["chunk"].to_numpy() == bout.chunk)
    middle = bout.start + bout.n_frames // 2
    start = int(np.clip(middle - n_frames // 2, same_chunk[0], max(same_chunk[0], same_chunk[-1] + 1 - n_frames)))
    poses = ds["position_cleaned_lowconf"].isel(individuals=0).sel(keypoints=keypoints)
    poses = poses.isel(time=slice(start, min(start + n_frames, same_chunk[-1] + 1))).to_numpy()
    neck, tail = keypoints.index("neck"), keypoints.index("tailBase")
    origin = poses[0, :, tail]
    dx, dy = poses[0, :, neck] - origin
    turn = np.pi / 2 - np.arctan2(dy, dx)
    rotation = np.array([[np.cos(turn), -np.sin(turn)], [np.sin(turn), np.cos(turn)]])
    return np.einsum("ij,tjk->tik", rotation, poses - origin[None, :, None]), start


def animate_bouts(
    config: dict,
    bouts: pd.DataFrame,
    path: Path,
    titles: list[str] | None = None,
    seconds: float = 1.5,
    columns: int = 3,
    keypoints: list[str] | None = None,
) -> Path:
    """Save a GIF with one panel per bout, played at half speed. The black dot marks frames of the bout."""
    keypoints = keypoints or [k for k in KEYPOINTS if k not in ("tailMiddle", "tailTip")]
    n_frames = int(seconds * FPS)
    bouts = list(bouts.itertuples())
    clips, starts = zip(*[_clip(config, b, n_frames, keypoints) for b in bouts])
    rows = int(np.ceil(len(clips) / columns))
    fig, axes = plt.subplots(rows, columns, figsize=(2.3 * columns, 2.5 * rows), squeeze=False)
    for ax in axes.flat:
        ax.set_axis_off()
    for i, (ax, clip) in enumerate(zip(axes.flat, clips)):
        center = (np.nanmin(clip, axis=(0, 2)) + np.nanmax(clip, axis=(0, 2))) / 2
        half = max(110, np.nanmax(np.abs(clip - center[None, :, None])) * 1.05)
        ax.set(xlim=(center[0] - half, center[0] + half), ylim=(center[1] - half, center[1] + half), aspect="equal")
        ax.set_title(titles[i] if titles else bouts[i].session.split("-")[1], fontsize=9)
    drawn: list = []

    def update(t):
        while drawn:
            drawn.pop().remove()
        for ax, clip, start, bout in zip(axes.flat, clips, starts, bouts):
            t_clip = min(t, len(clip) - 1)
            drawn.extend(draw_skeleton(ax, clip[t_clip], keypoints))
            if bout.start <= start + t_clip < bout.start + bout.n_frames:
                drawn.append(ax.scatter(0.06, 0.94, color="black", s=25, transform=ax.transAxes))
        return drawn

    fig.tight_layout()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    FuncAnimation(fig, update, frames=n_frames, blit=False).save(path, writer=PillowWriter(fps=FPS // 2), dpi=70)
    plt.close(fig)
    return path
