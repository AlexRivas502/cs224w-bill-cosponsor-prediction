# Local GPU notebooks (10 seeds)

Local versions of notebooks 03 (baselines) and 05 (improvements) for a machine with an NVIDIA GPU. They are the
same as the Colab notebooks, with three differences: no Google Drive, the GPU is picked automatically, and every
model is trained with 10 seeds (0-9) instead of 3. They read the same `data/parsed/` and `src/` as the Colab
notebooks.

## Environment

Python 3.11 or newer, in a fresh virtual environment:

```bash
python -m venv .venv && source .venv/bin/activate            # Windows: .venv\Scripts\activate
# PyTorch with CUDA: pick the command for your CUDA version at https://pytorch.org/get-started/locally/
pip install torch --index-url https://download.pytorch.org/whl/cu124
pip install pandas==3.1.0 numpy==2.4.6 scipy==1.17.1 pyarrow==26.0.1 scikit-learn torch_geometric==2.8.1 matplotlib jupyterlab
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"   # should print True and the GPU
```

No pyg-lib, torch-scatter or torch-sparse is needed.

## Run

```bash
jupyter lab
```

Open the two notebooks in this folder and run them **in order**: 03 first, then 05. Notebook 05's final summary
compares its 10-seed results with the 10-seed baselines that notebook 03 saves. Both also score the holdout
(Congress 118) at the end, with 10 seeds.

## Notes

- These notebooks have not been timed on a GPU yet. Building the graphs and features runs on the CPU and takes a
  few minutes per fold; training runs on the GPU.
- GPU results can differ slightly from CPU results for the same seed: some GPU operations are not bitwise
  deterministic (the code warns about them instead of failing). Means over 10 seeds are the numbers to compare.
- `RUN = "quick"` (notebook 03) or `QUICK = True` (notebook 05) runs a 2-epoch smoke test to check the setup.
