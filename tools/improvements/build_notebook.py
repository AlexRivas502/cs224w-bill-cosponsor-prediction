"""Build a .ipynb from a jupytext percent-format source file (no outputs).

  python tools/improvements/build_notebook.py notebooks/improvements/src/NN_name.py
  -> notebooks/improvements/NN_name.ipynb

`# %%` starts a code cell, `# %% [markdown]` a markdown cell whose lines start with `# `.
"""
import json
import sys
from pathlib import Path


def parse(path: Path):
    cells, kind, buf = [], None, []
    for line in path.read_text().splitlines():
        if line.startswith("# %%"):
            if kind is not None:
                cells.append((kind, buf))
            kind, buf = ("markdown" if "[markdown]" in line else "code"), []
        else:
            buf.append(line)
    if kind is not None:
        cells.append((kind, buf))
    out = []
    for kind, lines in cells:
        if kind == "markdown":
            lines = [l[2:] if l.startswith("# ") else l.lstrip("#") for l in lines]
        src = "\n".join(lines).strip("\n")
        if src.strip():
            out.append((kind, src))
    return out


def main():
    src = Path(sys.argv[1]).resolve()
    dst = src.parent.parent / (src.stem + ".ipynb")
    cells = []
    for kind, s in parse(src):
        lines = [l + "\n" for l in s.split("\n")]
        lines[-1] = lines[-1].rstrip("\n")
        c = {"cell_type": kind, "metadata": {}, "source": lines}
        if kind == "code":
            c.update(execution_count=None, outputs=[])
        cells.append(c)
    nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                       "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
    dst.write_text(json.dumps(nb, indent=1) + "\n")
    print(f"wrote {dst} ({len(cells)} cells)")


if __name__ == "__main__":
    main()
