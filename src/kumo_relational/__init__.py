"""Kumo Relational (frozen, in-context learning) on exactly the tasks, bills, labels and cutoffs of our baselines.

Used by `CS224W - 04 Kumo Relational (Corrected).ipynb`. `tables` builds the day-0 relational tables, `icl` runs the
frozen model, and `tasks` builds both tasks from our pipeline and scores them with our metrics.
"""

import sys as _sys


def _hide_broken_cudf() -> None:
    """Colab preinstalls RAPIDS cudf, which fails to import under our pandas 3.1 pin. Kumo uses cudf for string
    sorting and joins whenever it can find it, so a broken install crashes every call. Marking it as absent makes
    importlib.util.find_spec("cudf") return None, and Kumo uses its Arrow code path instead."""
    if _sys.modules.get("cudf", False) is None:
        return
    try:
        import cudf  # noqa: F401
    except Exception:
        for name in [m for m in _sys.modules if m == "cudf" or m.startswith(("cudf.", "pylibcudf"))]:
            del _sys.modules[name]
        _sys.modules["cudf"] = None
        _sys.modules["pylibcudf"] = None


_hide_broken_cudf()
