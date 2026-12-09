# Colab notebooks

Three self-contained notebooks for the final deliverable. Each one has a setup section that gets the code and the
data, so they run in a fresh Google Colab session with no local files.

| Notebook | What it does | Runtime (free Colab CPU) | Open |
|---|---|---|---|
| `01_data_parsing.ipynb` | Downloads the raw data (GovInfo BILLSTATUS bulk XML + Congress.gov API) and runs the Spark ETL into the 21 Parquet tables; can save them to Drive or upload them to BigQuery | ~10 min for one Congress; ~2 h for 108-118 (mostly the API rate limit) | [Colab](https://colab.research.google.com/github/AlexRivas502/cs224w-bill-cosponsor-prediction/blob/main/colab/01_data_parsing.ipynb) |
| `02_baselines.ipynb` | Every baseline of the report: heuristics, tabular models, HeteroSAGE, R-GCN, LightGCN-feat, PairMLP. Shows the saved 3-seed results instantly, then re-runs everything | instant (saved results); ~45-60 min full run, ~10 min `quick` | [Colab](https://colab.research.google.com/github/AlexRivas502/cs224w-bill-cosponsor-prediction/blob/main/colab/02_baselines.ipynb) |
| `03_improvements.ipynb` | A guided tour of the improvements: lineage memory + prefix training (the adopted model), the GraphGym design-space search and rank-transformed features (two instructive non-wins), and the final leaderboard. Live demos run in seconds; retraining is optional | ~1-3 min by default; retraining ~40 min per seed | [Colab](https://colab.research.google.com/github/AlexRivas502/cs224w-bill-cosponsor-prediction/blob/main/colab/03_improvements.ipynb) |

The "Open in Colab" links work once the repository is public (or see the private-repository note below).

## Where the code comes from

Pick one in the setup form (`CODE_SOURCE`).

**Option A: GitHub (recommended).** The setup cell runs `git clone --depth 1 --branch main`.
The repository already includes the parsed data (`data/parsed/`, 176 MB), so there is nothing else to upload.
- Public repository: nothing to do.
- Private repository: create a GitHub personal access token with read access to the repository
  (GitHub > Settings > Developer settings > Fine-grained tokens), then in Colab open the key icon in the left
  sidebar, add a secret named `GITHUB_TOKEN`, and enable notebook access. The setup cell uses it automatically.

**Option B: Google Drive.** Put a copy of the repository in your Drive and set `CODE_SOURCE = "drive"` and
`DRIVE_REPO` to its path (default `/content/drive/MyDrive/cs224w-bill-cosponsor-prediction`):
1. Download the repository as a zip from GitHub (Code > Download ZIP), or zip your local copy. Leave out
   `data/billstatus_bulk/`, `data/congress_api/` and `data/cache/`; they are large and not needed.
2. Upload and unzip it into `My Drive/` (or upload the folder with Google Drive for desktop).
3. Notebooks run directly from Drive. Caches and results are then written to Drive too, so they persist between
   sessions. Reading many small files from Drive is slower than from the session disk.

Either way, the setup cell puts `<repo>/notebooks` on `sys.path`, so `import baselines` and
`import improvements.<module>` work as they do locally.

## Where the data comes from

Pick one in the setup form (`DATA_SOURCE`).

| Option | When to use it | What it does |
|---|---|---|
| `repo` (default) | Always works | Uses the tables shipped in `data/parsed/` |
| `drive` | You rebuilt the tables with notebook 01 and saved them to Drive | Links `data/parsed` to `DRIVE_DATA` |
| `bigquery` | The tables are in a BigQuery dataset (one BigQuery table per Parquet table, same names) | Logs you in, downloads every table with `data_processing/bigquery_io.py`, and writes the same partitioned layout, so the code does not change |

For BigQuery, set `BQ_PROJECT` (the Google Cloud project that holds the dataset) and `BQ_DATASET`. Your Google
account needs the BigQuery Data Viewer role on the dataset and BigQuery Job User on a project. Downloading all
21 tables takes a few minutes. Notebook 01 can also upload tables to BigQuery (`DO_BIGQUERY_UPLOAD`).

**Which to recommend to the mentors:** `github` + `repo`. It needs no login, no Drive and no Google Cloud
project, and it is what the notebooks were tested with. BigQuery is a convenience for us, not a requirement.

## Packages

The second setup cell installs the tested versions (pandas 3.1.0, numpy 2.4.6, scipy 1.17.1, pyarrow 26.0.1,
torch_geometric 2.8.1, scikit-learn) and restarts the runtime once. After the restart, choose
**Runtime > Run all** again; the clone and the install are skipped the second time. Colab's preinstalled
PyTorch is used as is. A GPU is not needed: every model trains full-batch on CPU.

## What is on this branch

`main` holds only what the three notebooks need: `colab/`, the parsed tables in `data/parsed/`, the download and
ETL scripts in `data_processing/`, the `baselines` package, the cached baseline results, the four improvement
modules the tour uses (`lineage_memory`, `prefix_supervision`, `rank_map`, `colab_tour`) and their saved result
summaries. The full development version (every experiment notebook, the notebook sources and build tools, the split
analysis, the report drafts) is in the history of `final_deliverable` (commit `0bcc5ef`); the milestone version
is on the `project_milestone` branch.

## How they were tested

On a fresh copy of this branch (no caches) with Python 3.13 and the pinned
packages: notebook 02 end to end in `quick` mode; notebook 03 with its defaults and with `RUN_TRAINING` +
`QUICK`; notebook 01's download, skip-if-present and row-count steps. The Spark ETL step and the BigQuery login
could not run in the test sandbox (no local sockets, no Google credentials); the BigQuery loader was checked
against a fake client and rebuilt `bills`, `legislators` and `members` identical to the shipped tables. Run
notebook 01's ETL once on Colab before relying on it.
