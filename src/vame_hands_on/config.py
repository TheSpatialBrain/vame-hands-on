"""Paths and settings shared by the notebooks."""

import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SETTINGS_FILE = ROOT / "workshop.toml"

DATA_DIR = ROOT / "data"  # ignored by Git
RAW_DIR = DATA_DIR / "ebrains" / "by_chunks"  # CSV files, exactly as downloaded
POSE_XY_DIR = DATA_DIR / "pose_xy"  # one (x, y) file per block, the input of VAME
PROJECTS_DIR = DATA_DIR / "vame_projects"  # VAME projects: models, results, figures


def load_settings() -> dict:
    """Read workshop.toml."""
    with open(SETTINGS_FILE, "rb") as f:
        return tomllib.load(f)


def load_vame_config() -> dict:
    """Read the configuration of the VAME project created in notebook 03."""
    import vame

    project_dir = PROJECTS_DIR / load_settings()["project"]["name"]
    config_file = project_dir / "config.yaml"
    if not config_file.exists():
        raise FileNotFoundError(f"No VAME project in {project_dir}. Run notebook 03 first.")
    config = vame.read_config(str(config_file))
    if Path(config["project_path"]).resolve() != project_dir.resolve():
        raise RuntimeError(
            f"This VAME project was created in {config['project_path']}, but is now in {project_dir}. "
            "VAME stores absolute paths: delete the project folder and run notebook 03 again."
        )
    return config
