"""Download the pose data from EBRAINS (public dataset, no account needed)."""

import hashlib
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from tqdm.auto import tqdm
from urllib3.util.retry import Retry

DATASET_DOI = "https://doi.org/10.25493/8ATR-V87"
BUCKET_URL = "https://data-proxy.ebrains.eu/api/v1/buckets/d-07cc3f2e-a924-4054-afa2-c3ca85c6f195"
CHUNKS_FOLDER = "data/3D_pose/by_chunks/"

# Example: 20211213_AM-RF010-02-001800.csv
CHUNK_NAME = re.compile(r"(?P<block>\d{8}_[AP]M-(?P<rat>RF\d{3})-\d{2})-(?P<chunk>\d{6})\.csv")


def _http() -> requests.Session:
    session = requests.Session()
    retries = Retry(total=5, backoff_factor=1, status_forcelist=(429, 500, 502, 503, 504))
    session.mount("https://", HTTPAdapter(max_retries=retries))
    return session


def list_chunks() -> pd.DataFrame:
    """List the pose files available on EBRAINS, one row per 1-minute chunk."""
    rows, marker = [], None
    with _http() as http:
        while True:
            params = {"prefix": CHUNKS_FOLDER, "limit": 1000}
            if marker:
                params["marker"] = marker
            response = http.get(BUCKET_URL, params=params, timeout=60)
            response.raise_for_status()
            objects = response.json()["objects"]
            for obj in objects:
                name = obj["name"].removeprefix(CHUNKS_FOLDER)
                match = CHUNK_NAME.fullmatch(name)
                if match:
                    rows.append(
                        {
                            "file": name,
                            "block": match["block"],
                            "rat": match["rat"],
                            "chunk": int(match["chunk"]),
                            "bytes": obj["bytes"],
                            "md5": obj["hash"],
                        }
                    )
            if len(objects) < params["limit"]:
                break
            marker = objects[-1]["name"]
    return pd.DataFrame(rows).sort_values(["block", "chunk"], ignore_index=True)


def select_chunks(chunks: pd.DataFrame, blocks: list[str], chunks_per_block: int = 0) -> pd.DataFrame:
    """Keep the first `chunks_per_block` chunks of each block (0 = all of them)."""
    unknown = sorted(set(blocks) - set(chunks["block"]))
    if unknown:
        raise ValueError(f"Unknown blocks in workshop.toml: {unknown}")
    selected = chunks[chunks["block"].isin(blocks)]
    if chunks_per_block:
        selected = selected.groupby("block").head(chunks_per_block)
    return selected.reset_index(drop=True)


def _is_complete(path: Path, md5: str) -> bool:
    return path.exists() and hashlib.md5(path.read_bytes()).hexdigest() == md5


def _download_one(file: str, md5: str, folder: Path) -> str:
    path = folder / file
    if _is_complete(path, md5):
        return "already there"
    with _http() as http:
        response = http.get(f"{BUCKET_URL}/{CHUNKS_FOLDER}{file}", timeout=120)
        response.raise_for_status()
    if hashlib.md5(response.content).hexdigest() != md5:
        raise OSError(f"{file} was corrupted during the download. Run the cell again.")
    # Write under a temporary name first, so an interruption never leaves half a file.
    partial = path.with_suffix(".part")
    partial.write_bytes(response.content)
    partial.replace(path)
    return "downloaded"


def download_chunks(chunks: pd.DataFrame, folder: Path, workers: int = 4) -> pd.Series:
    """Download the listed files and check them. Files already downloaded are skipped."""
    folder.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(workers) as pool:
        status = list(
            tqdm(
                pool.map(lambda c: _download_one(c.file, c.md5, folder), chunks.itertuples()),
                total=len(chunks),
                desc="Pose files",
            )
        )
    return pd.Series(status).value_counts()
