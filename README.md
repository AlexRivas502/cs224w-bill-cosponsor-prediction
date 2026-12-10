# Predicting Bill Advancement and Cosponsorship with Graph Deep Learning

CS224W final project (Fall 2026), Andrew Lawlor and Alex Rivas.

We turn 20 years of U.S. Congress records (Congresses 108–118: about 154,000 bills and 1.9 million
cosponsorships) into a leak-free temporal graph, and predict two things at the moment a bill is introduced:
- **Cosponsor prediction:** who will cosponsor the bill in the next 30 days? (Recall@20)
- **Bill advancement:** will it be reported out of committee within 180 days? (AUROC)

**Result.** On cosponsor prediction, two additions take Recall@20 on the test Congress from 0.393 (best GNN
baseline) to **0.459**:
- a new edge type that links each bill to its own earlier versions;
- training on every prefix of a bill's cosponsor sequence.

On bill advancement, no model beat the strong baselines (AUROC 0.81–0.83).

## Notebooks

Run them in order in Google Colab. Each starts with the same two setup cells.

| Notebook | What it shows | Time on a free Colab CPU |
|---|---|---|
| [CS224W - 01 Data Parsing](CS224W%20-%2001%20Data%20Parsing.ipynb) | Downloads the raw data (GovInfo bulk files, Congress.gov API) and builds the 21 Parquet tables. Skips anything already in your Drive | seconds if the tables are there; ~2 h from scratch |
| [CS224W - 02 Data Exploration](CS224W%20-%2002%20Data%20Exploration.ipynb) | The charts that shaped the evaluation protocol and the baselines | a few minutes |
| [CS224W - 03 Heuristic & Graph Baselines](CS224W%20-%2003%20Heuristic%20%26%20Graph%20Baselines.ipynb) | Heuristics, tabular models, PairMLP and three GNNs on both tasks | instant (saved results); ~45–60 min to re-run, and about the same for the holdout (Congress 118) |
| [CS224W - 04 Kumo Relational](CS224W%20-%2004%20Kumo%20Relational.ipynb) *(in progress)* | The Kumo Relational foundation-model baseline | – |
| [CS224W - 05 Graph Based Improvements](CS224W%20-%2005%20Graph%20Based%20Improvements.ipynb) | The data analysis behind the new edge type, lineage edges and prefix training (adopted), and two ideas that did not help | ~1–3 min; ~30 min per seed for the holdout (Congress 118); retraining optional |

## Running in Colab

The notebooks read the code (`src/`) and the data (`data/`) from a copy of this repository in your Google Drive.

1. **Get the repository.** On GitHub, choose Code → Download ZIP and unzip it. It unpacks as
   `cs224w-bill-cosponsor-prediction-main`; rename the folder to `cs224w-bill-cosponsor-prediction`.
2. **Upload it to My Drive** as is (drag the folder into Google Drive, or New → Folder upload), so that
   `My Drive/cs224w-bill-cosponsor-prediction/` holds the five notebooks, `src/` and `data/` directly. The setup
   cell looks for `My Drive/cs224w-bill-cosponsor-prediction/src/baselines`.
3. **If the folder was shared with you**, it only appears under *Shared with me*, which Colab cannot open. In
   Google Drive, right-click it → Organize → Add shortcut → My Drive, and keep its name. You need Editor access.
4. **Open a notebook in Colab.** Open it from Drive (right-click → Open with → Google Colaboratory), then
   choose Runtime → Run all.
   - The first cell asks for permission to mount your Drive.
   - The second installs the tested package versions and restarts the runtime once. Choose Runtime → Run all
     again after the restart.

**The data parsing notebook only needs a key if data is missing.** Get a free Congress.gov API key at
<https://api.congress.gov/sign-up/> and add it as a Colab secret named `CONGRESS_API_KEY` (key icon in the left
sidebar).

**No GPU is needed:** every model trains on CPU.

**Running locally** instead: install Python 3.11+ and
`pip install pandas==3.1.0 numpy==2.4.6 scipy==1.17.1 pyarrow==26.0.1 scikit-learn torch torch_geometric==2.8.1 matplotlib jupyterlab`,
then open the notebooks from the repository. The setup cell detects that it is not in Colab and uses the local
folder.

## Repository

```
CS224W - 01 ... 05 *.ipynb   the five notebooks
data/parsed/                 the 21 Parquet tables, partitioned by Congress
src/
  baselines/                 data loading, leak-free graphs, models, training and evaluation
  baselines_results/         saved 3-seed baseline results
  exploration/               the statistics and charts of the data exploration notebook
  improvements/              lineage memory, prefix training, rank map, the tour helpers, and saved results
  data_processing/           download (bulk_bill_download.sh, fetch_congress.py) and Spark ETL (parsers.py)
```
