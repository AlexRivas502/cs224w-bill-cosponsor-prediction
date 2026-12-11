# Local GPU notebooks (10 seeds)

Local versions of notebooks 03 (baselines) and 05 (improvements) for a machine with an NVIDIA GPU. They are the
same as the Colab notebooks, with three differences: no Google Drive, the GPU is picked automatically, and every
model is trained with 10 seeds (0-9) instead of 3. They read the same `data/parsed/` and `src/` as the Colab
notebooks. The folder also has a Kumo Engine notebook that trains a relational GNN with Kumo (see the Kumo Engine
section below; it needs its own environment).

## Environment (conda)

Create a conda environment with Python 3.11 (the version every result in the project was produced with; 3.12 or
3.13 also work, 3.14 does not):

```bash
conda create -n cs224w python=3.11 -y
conda activate cs224w
```

Install PyTorch with CUDA **with pip inside the environment**. PyTorch no longer publishes conda packages, so use
the pip command for your CUDA version from <https://pytorch.org/get-started/locally/>, for example:

```bash
python -m pip install torch --index-url https://download.pytorch.org/whl/cu124
```

Then the rest of the packages, and register the environment as a Jupyter kernel:

```bash
python -m pip install pandas==3.1.0 numpy==2.4.6 scipy==1.17.1 pyarrow==26.0.1 scikit-learn torch_geometric==2.8.1 matplotlib jupyterlab ipykernel
python -m ipykernel install --user --name cs224w --display-name "Python 3.11 (cs224w)"
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"   # should print True and the GPU
```

No pyg-lib, torch-scatter or torch-sparse is needed. Install everything with pip after the `conda create` step:
mixing conda and pip installs of the same package (for example numpy) is the most common cause of import errors.

## Run

```bash
conda activate cs224w
jupyter lab
```

Choose the kernel **Python 3.11 (cs224w)** (Kernel → Change Kernel), then open notebooks 03 and 05 and run them **in order**: 03 first, then 05. Notebook 05's final summary
compares its 10-seed results with the 10-seed baselines that notebook 03 saves. Both also score the holdout
(Congress 118) at the end, with 10 seeds.

## Kumo Engine notebook (its own environment)

`CS224W - 04 Kumo Engine (trained GNN, local GPU).ipynb` trains a relational GNN with Kumo Engine, NVIDIA's
open-source (Apache-2.0) local runtime: no account, API key or subscription. Kumo Engine requires pandas below 3
and pyarrow below 25, so it cannot share the `cs224w` environment. Our pipeline gives identical tasks and baseline
numbers under pandas 2.3, so this one environment runs the whole notebook:

```bash
conda create -n kumo python=3.12 -y
conda activate kumo
python -m pip install torch --index-url https://download.pytorch.org/whl/cu124   # Kumo Engine needs torch >= 2.7
python -m pip install kumo-engine scipy jupyterlab ipykernel
python -m ipykernel install --user --name kumo --display-name "Python 3.12 (kumo)"
python -c "import kumo.engine as k, torch; print(k.__version__, torch.cuda.is_available())"   # 1.2.0 True
```

Do not install the `cs224w` pins (pandas 3.1, pyarrow 26) in this environment. Then open the notebook with the
**Python 3.12 (kumo)** kernel. It writes its tables and Kumo's scratch (a few GB) to `~/cs224w_kumo_engine/`,
outside the project folder, and its results to `src/baselines_results/kumo_engine_<run mode>/`.

- Kumo Engine publishes wheels for Linux x86-64, Windows and macOS. NVIDIA's own examples use Linux, which is the
  safest choice. The saved outputs come from a full run (`RUN_MODE = "best"`) on Linux with an NVIDIA RTX 4080.
  The notebook also runs end to end on macOS in quick mode. Windows is untested.
- In quick mode (1 trial of 1 epoch per task and fold) the notebook took 8 minutes on an Apple-silicon laptop. `RUN_MODE = "fast"` trains about 10 to 15 times as much, and `"normal"` about 4 times
  that again, so start with `fast`.

## Notes

- Building the graphs and features runs on the CPU and takes a few minutes per fold. Training runs on the GPU. On
  an RTX 4080, section B of notebook 03 took about 95 minutes for 10 seeds.
- GPU results can differ slightly from CPU results for the same seed: some GPU operations are not bitwise
  deterministic (the code warns about them instead of failing). Means over 10 seeds are the numbers to compare.
- `RUN = "quick"` (notebook 03) or `QUICK = True` (notebook 05) runs a 2-epoch smoke test to check the setup.
