"""Execute a notebook headlessly (no Jupyter kernel) and write the outputs back into the .ipynb.

Code cells run top to bottom in one shared namespace, from the notebook's own folder, like Jupyter would.
Each cell's stdout / stderr is stored as a stream output and a failing cell gets its traceback as an error
output; execution stops at the first error. Usage:

  python tools/improvements/run_notebook.py notebooks/improvements/<name>.ipynb [--timeout-min 90]

Exit code 0 if every cell ran, 1 otherwise. A log is written next to the notebook as <name>.run.log.
"""
import argparse
import contextlib
import io
import json
import os
import signal
import sys
import time
import traceback
from pathlib import Path


class _Tee(io.TextIOBase):
    def __init__(self, *streams):
        self.streams = streams

    def write(self, s):
        for st in self.streams:
            if not st.closed:                       # a library may keep the tee after the log is closed
                st.write(s)
        return len(s)

    def flush(self):
        for st in self.streams:
            if not st.closed:
                st.flush()


def _lines(text):
    return text.splitlines(keepends=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("notebook")
    ap.add_argument("--timeout-min", type=float, default=90.0, help="wall-clock limit for the whole notebook")
    args = ap.parse_args()
    path = Path(args.notebook).resolve()
    nb = json.loads(path.read_text())
    os.chdir(path.parent)
    sys.path.insert(0, str(path.parent))
    log_path = path.with_suffix(".run.log")
    log = open(log_path, "w")

    def on_timeout(signum, frame):
        raise TimeoutError(f"notebook exceeded {args.timeout_min} minutes")
    signal.signal(signal.SIGALRM, on_timeout)
    signal.alarm(int(args.timeout_min * 60))

    ns = {"__name__": "__main__"}
    ok, count, t_all = True, 0, time.time()
    for i, cell in enumerate(nb["cells"]):
        if cell["cell_type"] != "code":
            continue
        cell["outputs"] = []
        if not ok:
            cell["execution_count"] = None
            continue
        count += 1
        cell["execution_count"] = count
        src = "".join(cell["source"])
        out, err = io.StringIO(), io.StringIO()
        t = time.time()
        print(f"--- cell {i} (exec {count})", file=log, flush=True)
        try:
            with contextlib.redirect_stdout(_Tee(out, log)), contextlib.redirect_stderr(_Tee(err, log)):
                exec(compile(src, f"<cell {i}>", "exec"), ns)
        except BaseException as e:  # noqa: BLE001
            ok = False
            tb = traceback.format_exc()
            print(tb, file=log, flush=True)
            cell["outputs"].append({"output_type": "error", "ename": type(e).__name__, "evalue": str(e),
                                    "traceback": tb.splitlines()})
        for name, buf in (("stdout", out), ("stderr", err)):
            if buf.getvalue():
                cell["outputs"].insert(0 if name == "stdout" else len(cell["outputs"]),
                                       {"output_type": "stream", "name": name, "text": _lines(buf.getvalue())})
        print(f"--- cell {i}: {'OK' if ok else 'FAILED'} in {time.time() - t:.1f}s", file=log, flush=True)
    signal.alarm(0)
    path.write_text(json.dumps(nb, indent=1) + "\n")
    msg = f"{'OK' if ok else 'FAILED'}: {path.name}, {count} code cells, {(time.time() - t_all) / 60:.1f} min"
    print(msg, file=log)
    log.close()
    print(msg)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
