# %% [markdown]
# ## Before you start: add the project folder to My Drive
#
# The notebooks read the project from `My Drive/cs224w-bill-cosponsor-prediction`. If the folder was shared with
# you, it only appears under **Shared with me**, which Colab cannot open. Add a shortcut once:
#
# 1. In Google Drive, open **Shared with me**.
# 2. Right-click `cs224w-bill-cosponsor-prediction` → **Organize** → **Add shortcut** → **My Drive**.
# 3. Keep the shortcut's name as it is.
#
# You need **Editor** access to the folder: the notebooks save caches and results in it. If you own the folder,
# skip this step.

# %% [markdown]
# ## Setup
#
# The code and the data live in a copy of the project in your Google Drive (see the README). Set `PROJECT_DIR`
# to that folder and run both cells. The second one installs the tested package versions and restarts the
# runtime once; then run all cells again.

# %%
# @title Project folder { display-mode: "form" }
PROJECT_DIR = "/content/drive/MyDrive/cs224w-bill-cosponsor-prediction"  # @param {type:"string"}

import os
import subprocess
import sys
import warnings
from pathlib import Path

IN_COLAB = "google.colab" in sys.modules
if IN_COLAB:
    from google.colab import drive
    drive.mount("/content/drive")
    REPO = Path(PROJECT_DIR)
else:                                               # local Jupyter: the repository this notebook sits in
    REPO = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "notebooks" / "baselines").is_dir())
if not (REPO / "notebooks" / "baselines").is_dir():
    raise FileNotFoundError(
        f"No project folder at {REPO}. If the folder was shared with you, add a shortcut to it in My Drive "
        "(Drive > Shared with me > right-click the folder > Organize > Add shortcut > My Drive), "
        "or set PROJECT_DIR to where it is.")

PARSED = REPO / "data" / "parsed"
os.chdir(REPO / "notebooks")
sys.path.insert(0, str(REPO / "notebooks"))
os.environ.setdefault("BASELINES_THREADS", str(os.cpu_count()))
print(f"project: {REPO} | {len(list(PARSED.glob('*.parquet')))} tables in data/parsed | {os.cpu_count()} CPU cores")

# %%
# @title Install packages (Colab only; restarts the runtime once) { display-mode: "form" }
PINS = ["pandas==3.1.0", "numpy==2.4.6", "scipy==1.17.1", "pyarrow==26.0.1", "scikit-learn", "torch_geometric==2.8.1"]
MARKER = Path("/content/.cs224w_deps_installed")
if IN_COLAB and not MARKER.exists():
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *PINS], check=True)
    MARKER.touch()
    print("Installed. The runtime restarts now: run all cells again.")
    os.kill(os.getpid(), 9)

warnings.filterwarnings("ignore", category=FutureWarning, module="torch")
import numpy, pandas, torch, torch_geometric
print(f"pandas {pandas.__version__} | numpy {numpy.__version__} | torch {torch.__version__} | torch_geometric {torch_geometric.__version__}")
