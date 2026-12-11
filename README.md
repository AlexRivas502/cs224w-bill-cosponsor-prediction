# Predicting Bill Advancement and Cosponsorship with Graph Deep Learning

CS224W final project (Fall 2026), Andrew Lawlor and Alex Rivas.

We turn 20 years of U.S. Congress records (Congresses 108-118) into a leak-free temporal graph and predict, on the
day a bill is introduced, (1) whether it will be reported out of committee within 180 days and (2) who will
cosponsor it in the next 30 days. The write-up is the blog post in [`medium_post.md`](medium_post.md), with exact definitions, configurations and
complete result tables in the [technical appendix (PDF)](TECHNICAL_APPENDIX.pdf).

## Notebooks

The five notebooks at the root run in Google Colab, in order. Each one shows its saved results first and can re-run
everything.

| Notebook | What it does |
|---|---|
| `CS224W - 01 Data Parsing` | Downloads the Congress.gov data and builds the Parquet tables in `data/parsed/` (skips what is already there) |
| `CS224W - 02 Data Exploration` | The data analysis behind the evaluation protocol and the baselines |
| `CS224W - 03 Heuristic & Graph Baselines` | Heuristics, tabular models, PairMLP and three GNNs on both tasks, plus the locked test (Congress 118) |
| `CS224W - 04 Kumo Relational` | The frozen Kumo Relational foundation model on the same tasks (needs a GPU runtime) |
| `CS224W - 05 Graph Based Improvements` | Lineage edges and prefix training (adopted), the ideas that did not help, and the locked test |

`local_notebooks/` holds the runs behind the numbers in the report, made on a local NVIDIA GPU: notebooks 03 and 05
with 10 seeds, and Kumo trained on our data with Kumo Engine. Their saved outputs show every result. Setup is in
[`local_notebooks/README.md`](local_notebooks/README.md). Notebooks 03 and 05 can also run all 10 seeds in Colab
(the `SEEDS` option), which takes several hours on a CPU.

## Source code

The notebooks are thin: they import everything from `src/`.

| Folder | Used by | Contents |
|---|---|---|
| `src/data_processing/` | 01 | Download scripts and the XML-to-Parquet parser |
| `src/exploration/` | 02 | Statistics and charts of the data analysis |
| `src/baselines/` | 03, and every later notebook | Data loading, labels, leak-free graphs, models, training, evaluation |
| `src/improvements/` | 05 | Lineage edges, prefix training, rank map, and their saved results |
| `src/kumo_relational/` | 04 | Day-0 tables and in-context scoring for Kumo Relational |
| `src/kumo_trained/` | local Kumo Engine notebook | Graph export, training and evaluation for Kumo Engine |
| `src/baselines_results/` | all | Saved results the notebooks display |

## Running

**In Colab:** put the whole folder in `My Drive/cs224w-bill-cosponsor-prediction` (or add a shortcut to a shared
copy), open a notebook and choose Runtime → Run all. The first cell mounts Drive, the second installs the tested
package versions and restarts once. Then choose Run all again. Notebook 01 needs a free Congress.gov API key
(Colab secret `CONGRESS_API_KEY`) only if data is missing.

**Locally:** see [`local_notebooks/README.md`](local_notebooks/README.md) for the conda environments.
