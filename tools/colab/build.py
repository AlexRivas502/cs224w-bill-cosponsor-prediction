"""Build the Colab notebooks in colab/ from their sources in colab/src/.

  python tools/colab/build.py            # all notebooks
  python tools/colab/build.py 02         # one notebook

Source files are jupytext percent format. Two directives are expanded:
  # %% include _setup              -> the cells of colab/src/_setup.py (shared setup)
  # %% include baseline_cells [-name ...]  -> the cells of tools/baselines_notebook/cells/*.py, minus -name files
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "colab" / "src"
BASELINE_CELLS = ROOT / "tools" / "baselines_notebook" / "cells"


def parse(text: str):
    cells, kind, buf = [], None, []
    for line in text.splitlines():
        if line.startswith("# %%"):
            if kind is not None:
                cells.append((kind, buf))
            if line.startswith("# %% include"):
                cells.append(("include", [line.split("include", 1)[1].strip()]))
                kind, buf = None, []
                continue
            kind, buf = ("markdown" if "[markdown]" in line else "code"), []
        elif kind is not None:
            buf.append(line)
    if kind is not None:
        cells.append((kind, buf))
    return cells


def expand(cells):
    out = []
    for kind, lines in cells:
        if kind == "include":
            name = lines[0]
            if name == "_setup":
                out += expand(parse((SRC / "_setup.py").read_text()))
            elif name.startswith("baseline_cells"):
                skip = [w[1:] for w in name.split()[1:] if w.startswith("-")]   # e.g. "baseline_cells -95_experiments"
                files = [f for f in sorted(BASELINE_CELLS.glob("[0-9]*.py")) if f.stem not in skip]
                for i, f in enumerate(files):
                    cells_f = expand(parse(f.read_text()))
                    if i == 0 and cells_f and cells_f[0][0] == "markdown":
                        cells_f = cells_f[1:]          # the notebook's own title / how-to-run text
                    out += cells_f
            else:
                raise ValueError(f"unknown include {name}")
            continue
        if kind == "markdown":
            lines = [l[2:] if l.startswith("# ") else l.lstrip("#") for l in lines]
        src = "\n".join(lines).strip("\n")
        if src.strip():
            out.append((kind, src))
    return out


def build(src: Path) -> Path:
    cells = []
    for kind, s in expand(parse(src.read_text())):
        lines = [l + "\n" for l in s.split("\n")]
        lines[-1] = lines[-1].rstrip("\n")
        c = {"cell_type": kind, "metadata": {}, "source": lines}
        if kind == "code":
            c.update(execution_count=None, outputs=[])
        cells.append(c)
    nb = {"cells": cells, "nbformat": 4, "nbformat_minor": 5,
          "metadata": {"colab": {"provenance": [], "toc_visible": True},
                       "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                       "language_info": {"name": "python"}}}
    dst = ROOT / "colab" / f"{src.stem}.ipynb"
    dst.write_text(json.dumps(nb, indent=1) + "\n")
    print(f"wrote {dst.relative_to(ROOT)} ({len(cells)} cells)")
    return dst


if __name__ == "__main__":
    want = sys.argv[1:]
    for f in sorted(SRC.glob("[0-9]*.py")):
        if not want or any(f.name.startswith(w) for w in want):
            build(f)
