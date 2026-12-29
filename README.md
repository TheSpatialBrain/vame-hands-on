# VAME hands-on

Material for a practical workshop on [VAME](https://github.com/EthoML/VAME) (Variational Animal Motion Embedding), a method that finds recurring patterns of movement, called *motifs*, in pose estimation data.

You will go from raw data to interpreted motifs, using recordings of rats exploring an open field.

| Notebook | Content | Computing time* |
|---|---|---|
| `00_check_installation` | Check that your computer is ready | 1 min |
| `01_download_data` | Download the poses from EBRAINS | 1 min |
| `02_explore_and_check` | Look at the data, check their quality, go from 3D to 2D | < 1 min |
| `03_prepare_and_preprocess` | Create the VAME project, clean and align the poses | 1 min |
| `04_train_model` | Train the model and check what it learned | 5–10 min |
| `05_find_motifs` | Split the behaviour into motifs | 2 min |
| `06_interpret_motifs` | Measure and watch the motifs, and give them names | 1 min |
| `07_communities_and_umap` | Group the motifs and map the latent space | 3 min |

\* Measured on a computer with two processor cores and no graphics card.

## Before the workshop

Please install everything **before the workshop**, on a good internet connection, and run notebook `00_check_installation`.

You need:

- **Windows 10 or 11** (64-bit), **Linux** (64-bit), or a **Mac with an Apple Silicon chip** (M1 or later) and macOS 14 or later;
- 8 GB of memory;
- free disk space: 4 GB on Windows and Mac, 12 GB on Linux (see [Linux without a graphics card](#linux-without-a-graphics-card) to use less).

You do not need to install Python: `uv`, the tool that manages this project, takes care of it. You do not need a graphics card or an EBRAINS account either.

> **Macs with an Intel processor are not supported**: VAME has no compatible version of PyTorch for them. (To check yours: Apple menu > *About This Mac*. The chip should be an Apple M1 or later.) Please use another computer or work with a neighbour.

## Installation

### 1. Install uv

<details open>
<summary><b>Windows</b></summary>

1. Open **PowerShell**: press the Windows key, type `powershell` and press Enter. You do not need administrator rights.
2. Paste this line and press Enter:

   ```powershell
   powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
   ```

3. **Close PowerShell and open it again**, then check the installation:

   ```powershell
   uv --version
   ```

</details>

<details open>
<summary><b>Mac</b></summary>

1. Open **Terminal**: press `Cmd` + `Space`, type `terminal` and press Enter.
2. Paste this line and press Enter:

   ```bash
   curl -LsSf https://astral.sh/uv/install.sh | sh
   ```

   If you use Homebrew, you can run `brew install uv` instead.
3. **Close Terminal and open it again**, then check the installation:

   ```bash
   uv --version
   ```

</details>

<details open>
<summary><b>Linux</b></summary>

1. Open a terminal.
2. Paste this line and press Enter:

   ```bash
   curl -LsSf https://astral.sh/uv/install.sh | sh
   ```

   If `curl` is missing, use `wget -qO- https://astral.sh/uv/install.sh | sh`.
3. **Close the terminal and open it again**, then check the installation:

   ```bash
   uv --version
   ```

</details>

### 2. Get this repository

**With Git:**

```bash
git clone https://github.com/TheSpatialBrain/vame-hands-on.git
cd vame-hands-on
```

**Without Git:** on the GitHub page of the repository, click **Code** > **Download ZIP**, and extract the file. Then go to the extracted folder in your terminal, for example:

```bash
cd Downloads/vame-hands-on-main
```

On Windows, *Extract all* may create a folder inside a folder: go to the one that contains `pyproject.toml`. Avoid folders synchronised by OneDrive, iCloud or Dropbox.

### 3. Install VAME and the other packages

In the `vame-hands-on` folder, on any system:

```bash
uv sync
```

This installs Python 3.12, VAME 0.15.0 and all other packages in a `.venv` folder inside the repository. Nothing else on your computer is modified. The download is about 0.6 GB on Windows and Mac, and 4 GB on Linux.

### 4. Open the notebooks

```bash
uv run jupyter lab
```

JupyterLab opens in your web browser. If it does not, copy the address starting with `http://localhost` from the terminal. In the panel on the left, open `notebooks`, then `00_check_installation.ipynb`, and run its cells with `Shift` + `Enter`.

To stop JupyterLab, press `Ctrl` + `C` twice in the terminal. To start again another day, go back to the folder and run `uv run jupyter lab`.

## During the workshop

- Run the notebooks **in order**: each one uses the results of the previous ones. Only one notebook needs to be open at a time.
- Settings shared by the notebooks are in **`workshop.toml`**: recordings to analyse, preprocessing, size of the model, length of the training. After changing them, run the notebooks again from the first one concerned. To keep the previous results, or to change the recordings, also choose a new project `name`.
- Everything that is downloaded or computed goes to the `data` folder, which Git ignores. To start from scratch, delete this folder.

## The data

> Fayat, R., & Dugué, G. P. (2025). *3D pose and head accelerometer-gyroscope data from freely moving rats* (v1) [Data set]. EBRAINS. https://doi.org/10.25493/8ATR-V87

The data are shared under the [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) licence: cite them if you use them. The companion article is https://doi.org/10.1101/2024.09.20.613901.

Four rats were filmed at 30 frames per second by five cameras. We use the 3D position of 12 body parts, from the folder `data/3D_pose/by_chunks`. By default the workshop uses 10 minutes per rat (70 MB); the whole folder contains more than 8 hours of recordings (870 MB).

### Choices made to use these data with VAME

| Choice | Reason |
|---|---|
| Only `x` and `y` are given to VAME | VAME only accepts 2D poses. The floor is close to horizontal, so this is a view from above. The height `z` is used in notebook 06 to check the motifs. |
| One VAME session per recording block, instead of one per 1-minute file | VAME estimates the size of the animal and the outliers separately for each session. One minute is too short: in our tests, the estimated body size varied by about 8 % between chunks, against 1 % between blocks. Time windows that span the pause between two chunks are left out of the analysis of the motifs. |
| Confidence threshold of 0.6 instead of 0.99 | The scores of Anipose are lower than those VAME expects. With 0.99, almost 90 % of the points would be replaced by interpolation. The authors also used 0.6. |
| Missing scores replaced by 0 | They mark positions interpolated by Anipose, which VAME would otherwise trust. |
| Alignment on `neck` and `tailBase` | Among the pairs we tried, this one gave the fewest sudden jumps in heading. |
| Tail middle and tip excluded | They are noisy and move passively. The authors excluded them too. |
| Small model and short training | So that it runs on a laptop. For a real analysis, see the comments in `workshop.toml`. |

The dataset does not contain the videos, so the functions of VAME that create motif videos cannot be used. Notebook 06 shows animated skeletons instead.

## Troubleshooting

**`uv` is not recognised / command not found.** Close the terminal and open it again. If the problem persists on Windows, restart the computer.

**`uv sync` stops during a download.** Run it again: it continues with what is missing. On a slow connection, allow more time per file:

- Windows (PowerShell): `$env:UV_HTTP_TIMEOUT = "600"; uv sync`
- Mac and Linux: `UV_HTTP_TIMEOUT=600 uv sync`

**Certificate error on a professional or university network.** The network may inspect secure connections. Use another network, or ask `uv` to rely on the certificates of your computer: `uv sync --system-certs`.

**Windows: a file cannot be created, or its path is too long.** Move the repository to a short path, such as `C:\Users\<you>\vame-hands-on`, and run `uv sync` again.

**`No module named 'vame'` in a notebook.** JupyterLab was started from another installation. Close it, go to the repository and use `uv run jupyter lab`.

**EBRAINS cannot be reached.** Check your connection and run the cell again. If the service is down, copy the folder `data/ebrains` from someone who has it to the same place in your repository, and skip notebook 01.

**Training is too slow.** Reduce `max_epochs` to 20 and `steps_per_epoch` to 50 in `workshop.toml`.

**I changed the recordings and notebook 03 stops.** Choose a new project `name` in `workshop.toml`.

## Optional: graphics card and lighter installation

A graphics card is only useful to go beyond the default settings. On **Mac**, the one in Apple Silicon chips is used automatically. On **Linux**, `uv sync` already installs what NVIDIA cards need (an up-to-date NVIDIA driver is also required).

The two procedures below replace the version of PyTorch chosen by `uv sync`. Afterwards, always start JupyterLab with `--no-sync`, otherwise `uv` restores the original version:

```bash
uv run --no-sync jupyter lab
```

### Windows with an NVIDIA card

`uv sync` installs PyTorch without support for graphics cards on Windows. Replace it with:

```powershell
uv sync
uv pip install --reinstall-package torch "torch==2.16.0" --torch-backend=auto
```

### Linux without a graphics card

To avoid downloading several gigabytes of NVIDIA libraries, use these commands **instead of** `uv sync`:

```bash
uv venv
uv pip install --torch-backend=cpu -e .
```

The versions of the other packages may then differ slightly from those tested for the workshop.

## For organisers

- The versions of all packages are fixed in `uv.lock`. `vame-py` 0.15.0 is the latest release (December 2026) and has the same code as the `main` branch of VAME at that date. To move to a later version, run `uv add "vame-py==X.Y.Z"` and check the notebooks again.
- To run all the notebooks without opening them (about 15 minutes), for example to check an update, run this in a Mac or Linux terminal. The results are saved in `data/executed`:

  ```bash
  uv run jupyter nbconvert --to notebook --execute --output-dir data/executed notebooks/*.ipynb
  ```

- Bring a copy of `data/ebrains` on a USB stick in case the network is slow.

```
vame-hands-on/
├── notebooks/            the eight notebooks
├── src/vame_hands_on/    helper functions used by the notebooks
├── workshop.toml         settings of the workshop
├── pyproject.toml        dependencies of the project
├── uv.lock               exact version of every package
└── data/                 downloads and results (created by the notebooks, ignored by Git)
```

## Licence

The code and notebooks of this repository are shared under the [MIT licence](LICENSE). The data have their own licence, CC BY 4.0 (see [The data](#the-data)), and VAME is distributed separately under the GNU GPL v3.
