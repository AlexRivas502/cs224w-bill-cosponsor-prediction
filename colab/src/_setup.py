# %% [markdown]
# ## 0. Setup
#
# Run the two cells below first. They work in Google Colab and in a local Jupyter session.
#
# **Where the code comes from** (`CODE_SOURCE`):
# - `github` (default): clones the repository into the Colab session. The parsed data (176 MB of Parquet
#   tables) is part of the repository, so nothing else is needed. If the repository is private, add a GitHub
#   token as a Colab secret named `GITHUB_TOKEN` (key icon in the left sidebar).
# - `drive`: uses a copy of the repository that you put in your Google Drive (see `colab/README.md`).
#
# **Where the data comes from** (`DATA_SOURCE`):
# - `repo` (default): the Parquet tables shipped in `data/parsed/`.
# - `drive`: a `parsed/` folder in your Drive, for example the output of notebook 01.
# - `bigquery`: downloads the tables from a BigQuery dataset (one BigQuery table per Parquet table) into the
#   session, in the same layout. Needs `BQ_PROJECT` and `BQ_DATASET`, and asks you to log in.

# %%
# @title Get the code and the data { display-mode: "form" }
CODE_SOURCE = "github"  # @param ["github", "drive"]
REPO_URL = "https://github.com/AlexRivas502/cs224w-bill-cosponsor-prediction.git"  # @param {type:"string"}
BRANCH = "arivas/final_deliverable"  # @param {type:"string"}
DRIVE_REPO = "/content/drive/MyDrive/cs224w-bill-cosponsor-prediction"  # @param {type:"string"}
DATA_SOURCE = "repo"  # @param ["repo", "drive", "bigquery"]
DRIVE_DATA = "/content/drive/MyDrive/cs224w-data/parsed"  # @param {type:"string"}
BQ_PROJECT = ""  # @param {type:"string"}
BQ_DATASET = ""  # @param {type:"string"}

import os
import subprocess
import sys
from pathlib import Path

IN_COLAB = "google.colab" in sys.modules
if IN_COLAB and (CODE_SOURCE == "drive" or DATA_SOURCE == "drive"):
    from google.colab import drive
    drive.mount("/content/drive")

if not IN_COLAB:                                   # local Jupyter: use the repository this notebook sits in
    REPO = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "notebooks" / "baselines").is_dir())
elif CODE_SOURCE == "drive":
    REPO = Path(DRIVE_REPO)
else:
    REPO = Path("/content/cs224w-bill-cosponsor-prediction")
    if not REPO.exists():
        url = REPO_URL
        try:
            from google.colab import userdata
            token = userdata.get("GITHUB_TOKEN")
            url = REPO_URL.replace("https://", f"https://{token}@")
        except Exception:
            pass                                    # no secret: public repository
        subprocess.run(["git", "clone", "--depth", "1", "--branch", BRANCH, url, str(REPO)], check=True)
assert (REPO / "notebooks" / "baselines").is_dir(), f"{REPO} is not the project repository"

PARSED = REPO / "data" / "parsed"
if DATA_SOURCE in ("drive", "bigquery"):
    target = Path(DRIVE_DATA) if DATA_SOURCE == "drive" else REPO / "data" / "parsed_bigquery"
    if DATA_SOURCE == "bigquery":
        assert BQ_PROJECT and BQ_DATASET, "set BQ_PROJECT and BQ_DATASET"
        if IN_COLAB:
            from google.colab import auth
            auth.authenticate_user()
        sys.path.insert(0, str(REPO / "data_processing"))
        from bigquery_io import download_tables
        download_tables(BQ_PROJECT, BQ_DATASET, out_dir=target)
    assert target.is_dir(), f"no data folder at {target}"
    if PARSED.is_dir() and not PARSED.is_symlink():
        PARSED.rename(REPO / "data" / "parsed_repo")    # keep the repository copy aside
    if PARSED.is_symlink():
        PARSED.unlink()
    PARSED.symlink_to(target, target_is_directory=True)

os.chdir(REPO / "notebooks")
sys.path.insert(0, str(REPO / "notebooks"))
os.environ.setdefault("BASELINES_THREADS", str(os.cpu_count()))   # use every core of this machine
n_tables = len(list(PARSED.glob("*.parquet")))
print(f"code: {REPO} | data: {PARSED.resolve()} ({n_tables} tables) | {os.cpu_count()} CPU cores")

# %%
# @title Install the tested package versions (Colab only; restarts the runtime once) { display-mode: "form" }
PINS = ["pandas==3.1.0", "numpy==2.4.6", "scipy==1.17.1", "pyarrow==26.0.1", "scikit-learn", "torch_geometric==2.8.1"]
MARKER = Path("/content/.cs224w_deps_installed")
if IN_COLAB and not MARKER.exists():
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *PINS], check=True)
    MARKER.touch()
    print("Packages installed. The runtime restarts now: then choose Runtime > Run all again.")
    os.kill(os.getpid(), 9)

import warnings
warnings.filterwarnings("ignore", category=FutureWarning, module="torch")   # torch.jit deprecation notice
import numpy, pandas, torch, torch_geometric
print(f"pandas {pandas.__version__} | numpy {numpy.__version__} | torch {torch.__version__} | "
      f"torch_geometric {torch_geometric.__version__} | GPU: {torch.cuda.is_available()}")
