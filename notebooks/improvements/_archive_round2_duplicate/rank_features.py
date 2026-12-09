"""Idea 2 of round 2, rank features: the full protocol (validation, refit, test) for the empirical-CDF -> N(0, 1)
map of the numeric node and pair features, plus the rf_helps verdict on validation only.

The transform is improvements.rank_map (pilot mode 'rm'), used UNCHANGED. Here it is called mode 'rf':
- every map (knots, column classes, zero shares, z-score moments of binary / one-hot / title_* columns) is fitted
  on FoldData.fit_congresses only;
- mid-rank u is clipped to [0.5/n, 1 - 0.5/n] and z = ndtri(u) is clipped to [-5, 5];
- constant columns become 0;
- centred zero__<name> indicators are appended to x for rank-mapped node columns with a supervision zero share
  >= 0.25. The list is frozen from the sup_val fit (109-115) and reused by the refit FoldData (109-116);
- phi uses the exact phi_moments rows (non-Excl, at most 2M, seed 0) and gets no indicators.
This module is a thin wrapper around it:

- `active(mode)`: rank_map.use_normalizer in try/finally. It asserts that the FoldData cache is empty on entry and
  on exit and that the patched train functions are restored. The cache key includes the mode (rank_map).
- `fit_eval`: one validation fit (early stopping on the fold's validation Congress) or one refit at a given E*
  (horizon max_epochs, scored on the fold's test Congress). It mirrors train.run_model (lines 536-561), so
  notebook 09 can run any registered model under 'rf' or 'z', including the 115 guard (fold 116, fit 'val').
- `ingest_pilot` reads the pilot validation rows of results/rank_map and its static validity gate.
- `run_fits` runs the resumable phases T2-val, T1-val, T2-refit and T1-refit, with the leak checks of each
  FoldData. The rf validation rows come from the pilot only if the gate holds; otherwise every rf validation fit
  is re-run here.
- `verdict` decides on validation rows only; `attach_test` adds the test numbers afterwards.

Why it stays leak-free. The map is monotone and fitted on the supervision rows only, so it adds no information.
hbill and phi values are already cutoff-safe in the raw graph. Checks: every mapper's fitted_on equals
fit_congresses, refit invariance (knots identical with and without the evaluation Congress), monotonicity, the
FORBIDDEN_PATTERNS allowlist on the appended names, and the perturbation test (bit-identical scores when
post-cutoff events move, threads = 1) on the rf refit models scored on 117. No FoldData holds a Congress
above 117.
"""
from __future__ import annotations

import contextlib
import dataclasses
import datetime as _dt
import gc
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from baselines import report, train
from baselines import config as bconfig
from baselines.config import D_TOL, T1_METRICS, T2_METRICS, fold_plan, selection_tag
from baselines.evaluate import EvalResult
from baselines.features import assert_allowed, phi_columns
from baselines.graphs import NODE_TYPES

import improvements.rank_map as RM

# --- Constants (fixed before any run) ----------------------------------------------------------------------------
SCHEMA_VERSION = 1
SLUG = "rank_features"
FOLD = 117
MODE = "rf"
RM_MODE = {"rf": "rm", "z": "z"}                   # our mode name -> rank_map mode
MODELS = {"t2": ("pair_mlp", "lightgcn", "rgcn"), "t1": ("pair_mlp", "lightgcn", "lineage_g3")}
PILOT_MODELS = {"t2": ("pair_mlp", "lightgcn", "rgcn"), "t1": ("pair_mlp", "lineage_g3")}
REPRO_JOBS = {"t2": ("pair_mlp", 0), "t1": ("pair_mlp", 0)}  # re-run on rf and compared with the pilot
PROTOCOL = {"t1": "stream", "t2": "plain"}
MAIN = {"t1": "Recall@20", "t2": "AUROC"}
METRICS = {"t1": tuple(T1_METRICS), "t2": tuple(T2_METRICS)}
CONFIG_SET = "round2"
PROVENANCE_PILOT = "pilot rank_map"
PROVENANCE_SESSION = "session (06 rank_features)"
REPRO_TOL = 1e-6                                   # |session - pilot| validation value
Z_INGEST_TOL = 1e-6                                # pilot z validation value vs cached baseline / lineage value
TAB_CACHED_TOL = 1e-4                              # pilot raw TabGBDT vs cached TabGBDT validation value
MAX_EVAL_CONGRESS = 117
IND_RANGE = (0.25, 0.95)                           # audit range of the zero-indicator shares (spec)
EXPECTED_S = {("t2", "pair_mlp", "val"): 6, ("t2", "lightgcn", "val"): 45, ("t2", "rgcn", "val"): 55,
              ("t1", "pair_mlp", "val"): 16, ("t1", "lightgcn", "val"): 70, ("t1", "lineage_g3", "val"): 115,
              ("t2", "pair_mlp", "test"): 10, ("t2", "lightgcn", "test"): 38, ("t2", "rgcn", "test"): 42,
              ("t1", "pair_mlp", "test"): 12, ("t1", "lightgcn", "test"): 68, ("t1", "lineage_g3", "test"): 100}

REPO = Path(__file__).resolve().parents[2]
IMP = REPO / "notebooks" / "improvements"
OUT_DIR = IMP / "results" / SLUG
PILOT_DIR = IMP / "results" / "rank_map"
REGISTRY_JSON = IMP / "registry.json"
REFERENCE_CSV = REPO / "notebooks" / "baselines_results" / "reference_fold117_3seeds" / "results.csv"
LINEAGE_CSV = IMP / "results" / "lineage_memory" / "results.csv"
RANK_MAP_PY = Path(RM.__file__).resolve()
PILOT_RECORD_KEY = "rm|fit 109-110-111-112-113-114-115|cong 109-110-111-112-113-114-115-116|full"
LEARNED_BASELINES = ("pair_mlp", "hetero_sage", "rgcn", "lightgcn", "TabGBDT", "TabLogReg")


# --- Small helpers ------------------------------------------------------------------------------------------------
def sha1_file(path) -> str:
    return hashlib.sha1(Path(path).read_bytes()).hexdigest()


def sha1_obj(obj) -> str:
    return hashlib.sha1(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()


def rank_map_sha1() -> str:
    """sha1 of improvements/rank_map.py (the transform code)."""
    return sha1_file(RANK_MAP_PY)


def _mtime_str(path) -> str:
    return _dt.datetime.fromtimestamp(Path(path).stat().st_mtime).isoformat(timespec="seconds")


def _now() -> str:
    return _dt.datetime.now().isoformat(timespec="seconds")


def task_cfg(cfg, task: str):
    """RunConfig restricted to one task, so a FoldData holds only what that task needs (t2: no phi)."""
    return dataclasses.replace(cfg, tasks=(task,))


def result_name(model: str, mode: str = MODE) -> str:
    """Result name '<model>__<mode>', e.g. 'rgcn__rf'."""
    return f"{model}__{mode}"


def _seed_list(cfg) -> tuple:
    return tuple(int(s) for s in cfg.seeds)


def _out(cfg, out_dir=None) -> Path:
    out = Path(out_dir) if out_dir is not None else OUT_DIR
    if cfg.quick:
        out = out / "quick"
    out.mkdir(parents=True, exist_ok=True)
    return out


# --- Registration -------------------------------------------------------------------------------------------------
def register() -> pd.DataFrame:
    """Register lineage_g3 (REGISTRY, DISPLAY, MODEL_CFG_CLASS, APRIORI = FROZEN, as notebook 02 does, through
    rank_map.register_lineage_g3) and the DISPLAY labels of the '<base>__rf' result names."""
    from baselines import models
    tab = RM.register_lineage_g3()
    for task in MODELS:
        for m in MODELS[task]:
            models.DISPLAY[result_name(m)] = f"{models.DISPLAY.get(m, m)} [rank features]"
            models.DISPLAY[result_name(m, 'z')] = f"{models.DISPLAY.get(m, m)} [z-score]"
    return tab


# --- The normaliser context ---------------------------------------------------------------------------------------
@contextlib.contextmanager
def active(mode: str = MODE):
    """Run train.fold_data / custom_fold_data / FoldData with normaliser `mode` ('rf' = rank_map 'rm', or 'z').
    The FoldData cache is cleared on entry and on exit (asserted), and the original train functions are
    restored (asserted)."""
    if mode not in RM_MODE:
        raise ValueError(f"unknown mode {mode!r}; use one of {tuple(RM_MODE)}")
    with RM.use_normalizer(RM_MODE[mode]):
        assert not train._FOLD_CACHE, "FoldData cache not empty on entry"
        assert RM.active_mode() == RM_MODE[mode]
        try:
            yield mode
        finally:
            train.clear_cache()
            gc.collect()
    assert not train._FOLD_CACHE, "FoldData cache not empty on exit"
    RM._assert_originals()
    assert RM.active_mode() is None


@contextlib.contextmanager
def _phase():
    """One FoldData at a time: clear the cache before and after a phase."""
    train.clear_cache()
    gc.collect()
    try:
        yield
    finally:
        train.clear_cache()
        gc.collect()


# --- One fit ------------------------------------------------------------------------------------------------------
@dataclasses.dataclass
class FitOutcome:
    """EvalResult of a validation fit (role 'val') or a refit (role 'test'), its E* and the FitResult."""
    result: EvalResult
    best_epoch: int
    fit: object
    seconds: float


def main_value(r: EvalResult) -> float:
    """Recall@20 (Task 1) or AUROC (Task 2) of an EvalResult."""
    return RM.main_value(r)


def fit_eval(name: str, task: str, fold: int, fit: str, seed: int, cfg, corpus, mode: str = MODE,
             stop_epoch: int | None = None, mcfg=None, tcfg=None, config_set: str = CONFIG_SET,
             rname: str | None = None, t0: int = 0) -> FitOutcome:
    """Train registered model `name` under normaliser `mode` (inside active(mode)) and score it.

    fit 'val': supervision fold_plan(fold)['sup_val'], early stopping on fold - 1, scored on fold - 1 (role 'val').
    fit 'refit': supervision fold_plan(fold)['sup_refit'], exactly `stop_epoch` epochs on a max_epochs horizon
    (train.run_model semantics), scored on `fold` (role 'test').
    mcfg / tcfg default to FROZEN. The FoldData is task-restricted (task_cfg) and cached per mode.
    The 115 guard is fold=116, fit='val' (fit 109-114, early stopping on 115)."""
    if fit not in ("val", "refit"):
        raise ValueError("fit must be 'val' or 'refit'")
    if mode not in RM_MODE:
        raise ValueError(f"unknown mode {mode!r}")
    if RM.active_mode() != RM_MODE[mode]:
        raise RuntimeError(f"fit_eval(mode={mode!r}) must run inside rank_features.active({mode!r}); "
                           f"active rank_map mode: {RM.active_mode()!r}")
    assert not getattr(cfg, "locked_118", False), "locked_118 must stay False"
    p = fold_plan(fold)
    sup = list(p["sup_val"] if fit == "val" else p["sup_refit"])
    ev = int(p["val"] if fit == "val" else p["test"])
    assert ev <= MAX_EVAL_CONGRESS, f"evaluation Congress {ev} > {MAX_EVAL_CONGRESS}"
    if fit == "refit" and stop_epoch is None:
        raise ValueError("a refit needs stop_epoch (the same seed's validation E*)")
    if mcfg is None or tcfg is None:
        m0, tr0 = bconfig.model_config(name, task, "frozen")
        mcfg = m0 if mcfg is None else mcfg
        tcfg = tr0 if tcfg is None else tcfg
    cfg_t = task_cfg(cfg, task)
    protocol = PROTOCOL[task]
    t_start = time.time()
    d = train.fold_data(corpus, fold, fit, t0, cfg_t, cfg_t.H, cfg_t.use_title, mcfg.phi_norm)
    assert getattr(d, "norm_mode", None) == RM_MODE[mode], "FoldData built under another normaliser"
    assert tuple(d.fit_congresses) == tuple(sup) and max(d.fit_congresses) < ev
    assert max(d.congresses) <= MAX_EVAL_CONGRESS, "a FoldData holds a Congress above 117"
    if fit == "val":
        f = train.fit(name, task, mcfg, tcfg, d, sup, ev, fold, protocol, seed=int(seed), log=None)
        role = "val"
    else:
        max_epochs = 2 if d.quick else tcfg.max_epochs
        f = train.fit(name, task, mcfg, tcfg, d, sup, None, fold, protocol, stop_epoch=int(stop_epoch),
                      horizon_epochs=max_epochs, seed=int(seed), log=None)
        role = "test"
    tag = selection_tag(getattr(mcfg, "tuned_on", ()), fold)
    common = dict(kind="learned_ref" if name == "pair_mlp" else "gnn", config_set=config_set, seed=int(seed),
                  sup=f"{min(sup)}-{max(sup)}", selection=tag)
    rn = rname or result_name(name, mode)
    if task == "t1":
        S = train.predict_t1(f.model, d, ev, phi_columns(protocol))
        res = train.t1_result(rn, S, d, ev, fold, role, protocol, **common)
    else:
        res = train.t2_result(rn, train.predict_t2(f.model, d, ev), d, ev, fold, role, **common)
    secs = time.time() - t_start
    res.runtime_s = secs
    res.extra = dict(best_epoch=int(f.best_epoch), val_metric=f.val_metric, val_curve=list(f.val_curve),
                     epochs_run=int(f.epochs_run), stop_epoch=None if stop_epoch is None else int(stop_epoch),
                     norm=mode, base_model=name, n_params=RM.n_params(f.model),
                     model_cfg=bconfig.config_dict(mcfg), train_cfg=bconfig.config_dict(tcfg))
    return FitOutcome(res, int(f.best_epoch), f, secs)


# --- Resumable run store (jsonl + per-run result rows; no pickles) -------------------------------------------------
def code_sig(task: str, model: str, cfg) -> str:
    """sha1 of what a finished run depends on beyond its key: rank_map.py and rank_map.job_sig (FROZEN model and
    train config, rank-map constants, H, title flag, quick flag)."""
    return sha1_obj(dict(rank_map=rank_map_sha1(), job=RM.job_sig(task, model, "rm", cfg)))


def run_key(task: str, model: str, mode: str, seed: int, fit: str, cfg, stop_epoch=None, val_source=None,
            fold: int = FOLD) -> str:
    """sha1 over task, family, canonical config, seed, supervision, evaluation Congress, role, the refit stop
    epoch and its validation source, train overrides (none) and the quick flag."""
    m, t = bconfig.model_config(model, task, "frozen")
    p = fold_plan(fold)
    sup = p["sup_val"] if fit == "val" else p["sup_refit"]
    ev = p["val"] if fit == "val" else p["test"]
    return sha1_obj(dict(task=task, family=model, model_cfg=bconfig.config_dict(m), train_cfg=bconfig.config_dict(t),
                         mode=mode, seed=int(seed), sup=list(sup), ev=int(ev), fit=fit, fold=int(fold),
                         stop_epoch=None if stop_epoch is None else int(stop_epoch), val_source=val_source,
                         overrides={}, quick=bool(cfg.quick), H=int(cfg.H), use_title=bool(cfg.use_title)))


class RunStore:
    """runs.jsonl (one record per finished fit) + run_rows.csv (its result rows in the report.Row schema plus
    run_key). A record counts as done only if its sig matches the current code and its rows exist."""

    def __init__(self, out_dir: Path):
        self.dir = Path(out_dir)
        self.jsonl = self.dir / "runs.jsonl"
        self.rows_csv = self.dir / "run_rows.csv"
        self.recs: dict = {}
        if self.jsonl.exists():
            for line in self.jsonl.read_text().splitlines():
                if line.strip():
                    r = json.loads(line)
                    self.recs[r["key"]] = r
        self.rows = pd.read_csv(self.rows_csv) if self.rows_csv.exists() else pd.DataFrame(
            columns=report.ROW_COLS + ["run_key"])

    def get(self, key: str, sig: str) -> dict | None:
        r = self.recs.get(key)
        if r is None or r.get("sig") != sig or not (self.rows.run_key == key).any():
            return None
        return r

    def rows_of(self, key: str) -> pd.DataFrame:
        return self.rows[self.rows.run_key == key].drop(columns="run_key").copy()

    def add(self, rec: dict, rows: pd.DataFrame) -> dict:
        rows = rows.copy()
        rows["run_key"] = rec["key"]
        rows = rows[report.ROW_COLS + ["run_key"]]
        rows.to_csv(self.rows_csv, mode="a", header=not self.rows_csv.exists(), index=False)
        self.rows = pd.concat([self.rows[self.rows.run_key != rec["key"]], rows], ignore_index=True)
        with open(self.jsonl, "a") as fh:
            fh.write(json.dumps(rec, default=str) + "\n")
        self.recs[rec["key"]] = rec
        return rec


class Progress:
    """One flushed line per fit, '[i/N] family base dim=value metric wall elapsed ETA', also appended to
    progress.log so it can be followed with tail -f while the cell runs."""

    def __init__(self, out_dir: Path, total: int, log=print):
        self.path = Path(out_dir) / "progress.log"
        self.total, self.i, self.t0, self.log = int(total), 0, time.time(), log
        self.exp_done, self.obs_done = 0.0, 0.0

    def note(self, msg: str) -> None:
        line = f"{_now()} {msg}"
        with open(self.path, "a") as fh:
            fh.write(line + "\n")
        if self.log:
            self.log(msg, flush=True) if self.log is print else self.log(msg)

    def fit_line(self, task, model, seed, role, value, wall, remaining_expected_s) -> None:
        self.i += 1
        self.exp_done += EXPECTED_S.get((task, model, role), 60)
        self.obs_done += wall
        ratio = min(max(self.obs_done / max(self.exp_done, 1e-9), 0.5), 3.0)
        el = time.time() - self.t0
        eta = remaining_expected_s * ratio
        self.note(f"[{self.i}/{max(self.total, self.i)}] rf {task} {model} seed={seed} {role} {MAIN[task]}={value:.4f} "
                  f"wall {wall:.0f}s elapsed {el / 60:.1f}m ETA {eta / 60:.1f}m")


class Checks:
    """checks.json: a dict of named check records, saved after every update."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self.d = json.loads(self.path.read_text()) if self.path.exists() else {}

    def has(self, name: str) -> bool:
        return name in self.d

    def set(self, name: str, value) -> None:
        self.d[name] = value
        self.path.write_text(json.dumps(self.d, indent=1, default=str))

    def get(self, name: str, default=None):
        return self.d.get(name, default)


# --- Cached z rows and the run-time reference -----------------------------------------------------------------------
def _read(path: Path) -> pd.DataFrame:
    d = pd.read_csv(path)
    return d[(d.fold == FOLD) & (d.t0 == 0)]


def cached_rows(task: str, model: str, role: str | None = None) -> pd.DataFrame:
    """Cached z-scored rows of fold 117 (baselines reference; lineage_g3 from round-1 lineage_memory), protocol
    '+stream' for t1 and 'plain' for t2. role None returns both roles."""
    src = LINEAGE_CSV if model.startswith("lineage") else REFERENCE_CSV
    d = _read(src)
    d = d[(d.task == task) & (d.model == model) & (d.protocol == PROTOCOL[task])]
    if role is not None:
        d = d[d.role == role]
    return d.copy()


def _stats(values: dict) -> dict:
    v = np.array(list(values.values()), float)
    return dict(mean=float(v.mean()) if len(v) else float("nan"),
                sd=float(v.std(ddof=1)) if len(v) > 1 else float("nan"), n=int(len(v)),
                per_seed={int(k): float(x) for k, x in values.items()})


def per_seed(rows: pd.DataFrame, task: str, metric: str | None = None) -> dict:
    """{seed: value} of one model's rows (one role) for the headline metric."""
    d = rows[rows.metric == (metric or MAIN[task])]
    assert not d.duplicated("seed").any(), "duplicate seeds"
    return {int(s): float(v) for s, v in zip(d.seed, d.value)}


def reference(task: str) -> dict:
    """The round-2 reference, read at run time: the best 3-seed VALIDATION mean among the learned baselines and
    the improvements adopted in earlier rounds (registry.json, round < 2, verdict 'adopted'). Validation only."""
    reg = json.loads(REGISTRY_JSON.read_text())
    cands = [(m, REFERENCE_CSV, "baseline") for m, v in reg["baselines"]["models"].items() if task in v["tasks"]]
    for idea in reg["ideas"]:
        verdict_txt = str(idea.get("verdict", {}).get(task, ""))
        if int(idea.get("round", 99)) >= 2 or "adopted" not in verdict_txt or "not adopted" in verdict_txt:
            continue
        for m, v in idea["models"].items():
            if v.get("primary") and task in v.get("tasks", []):
                cands.append((m, IMP / idea["results"], f"idea {idea['id']} (adopted)"))
    best = None
    for m, path, src in cands:
        d = _read(path)
        d = d[(d.task == task) & (d.model == m) & (d.role == "val") & (d.metric == MAIN[task])]
        if task == "t1":
            d = d[d.protocol == "stream"]
        if d.empty:
            continue
        st = _stats({int(s): float(v) for s, v in zip(d.seed, d.value)})
        if best is None or st["mean"] > best["mean"]:
            best = dict(model=m, source=src, **st)
    return best


def best_baseline(task: str) -> dict:
    """Best learned baseline by 3-seed validation mean (validation only)."""
    best = None
    for m in LEARNED_BASELINES:
        d = cached_rows(task, m, "val")
        d = d[d.metric == MAIN[task]]
        if d.empty:
            continue
        st = _stats({int(s): float(v) for s, v in zip(d.seed, d.value)})
        if best is None or st["mean"] > best["mean"]:
            best = dict(model=m, **st)
    return best


# --- Step 1: ingest the pilot -----------------------------------------------------------------------------------------
def ingest_pilot(cfg) -> dict:
    """Read results/rank_map (runs.jsonl, results.csv) for (t2: pair_mlp, lightgcn, rgcn; t1: pair_mlp,
    lineage_g3) x mode {rm, z} x seeds, and compute the STATIC part of the pilot validity gate:
    not quick; every record and row present; pilot sig == rank_map.job_sig under the current FROZEN configs;
    every secondary metric present; csv headline == jsonl value; rank_map.py mtime < the first ingested rm run.
    Returns dict(rf_rows, rf_recs, z_recs, static, z_ingest, sha1, ...); rf rows are renamed '<base>__rf'."""
    seeds = _seed_list(cfg)
    full = dataclasses.replace(cfg, quick=False)
    done = RM.load_done(PILOT_DIR / "runs.jsonl") if (PILOT_DIR / "runs.jsonl").exists() else {}
    res = pd.read_csv(PILOT_DIR / "results.csv") if (PILOT_DIR / "results.csv").exists() else pd.DataFrame()
    rf_rows, rf_recs, z_recs, problems, sig_bad, metric_bad, incons = [], {}, {}, [], [], [], []
    for task, mods in PILOT_MODELS.items():
        for m in mods:
            for s in seeds:
                for mode in ("rm", "z"):
                    key = RM.job_key(FOLD, task, m, mode, s)
                    rec = done.get(key)
                    if rec is None:
                        problems.append(f"no pilot record {key}")
                        continue
                    if rec.get("sig") != RM.job_sig(task, m, mode, full):
                        sig_bad.append(key)
                    rows = res[(res.fold == FOLD) & (res.task == task) & (res.role == "val")
                               & (res.model == RM.run_name(m, mode)) & (res.seed == s)] if len(res) else res
                    missing = sorted(set(METRICS[task]) - set(rows.metric if len(rows) else []))
                    if missing:
                        metric_bad.append(f"{key}: {missing}")
                        continue
                    v = float(rows[rows.metric == MAIN[task]].value.iloc[0])
                    if abs(v - float(rec["val"])) > 1e-12:
                        incons.append(f"{key}: csv {v} vs jsonl {rec['val']}")
                    if mode == "rm":
                        r = rows.copy()
                        r["model"] = result_name(m)
                        r["seed"] = r["seed"].astype(int)
                        rf_rows.append(r)
                        rf_recs[(task, m, s)] = dict(rec, provenance=PROVENANCE_PILOT,
                                                     pkl_mtime=(PILOT_DIR / rec["file"]).stat().st_mtime)
                    else:
                        z_recs[(task, m, s)] = rec
    rm_mtime = RANK_MAP_PY.stat().st_mtime
    first_rm = min((r["pkl_mtime"] for r in rf_recs.values()), default=float("inf"))
    first_file = min(rf_recs.values(), key=lambda r: r["pkl_mtime"])["file"] if rf_recs else None
    static = {
        "not_quick": dict(ok=not cfg.quick, detail="quick smoke runs never reuse full-mode pilot rows"),
        "pilot_complete": dict(ok=not problems, detail=problems[:6]),
        "pilot_sig": dict(ok=not sig_bad, detail=sig_bad[:6]),
        "secondary_metrics": dict(ok=not metric_bad, detail=metric_bad[:6]),
        "csv_matches_jsonl": dict(ok=not incons, detail=incons[:6]),
        "mtime": dict(ok=bool(rm_mtime < first_rm),
                      detail=dict(rank_map_py_mtime=_mtime_str(RANK_MAP_PY),
                                  first_ingested_rm_run=(_dt.datetime.fromtimestamp(first_rm).isoformat(timespec="seconds")
                                                         if first_rm < float("inf") else None),
                                  first_ingested_rm_file=first_file,
                                  rule="rank_map.py must be older than the first ingested pilot rm run")),
    }
    # check 9: the ingested z validation values equal the cached baseline / lineage_memory values
    zrows = []
    for (task, m, s), rec in sorted(z_recs.items()):
        c = per_seed(cached_rows(task, m, "val"), task).get(s, float("nan"))
        zrows.append(dict(task=task, model=m, seed=s, pilot_z=float(rec["val"]), cached=c, diff=float(rec["val"]) - c,
                          ok=bool(abs(float(rec["val"]) - c) <= Z_INGEST_TOL)))
    z_ingest = dict(check="pilot z validation values == cached values (|diff| <= 1e-6)", rows=zrows,
                    n=len(zrows), ok=bool(zrows) and all(r["ok"] for r in zrows))
    return dict(rf_rows=pd.concat(rf_rows, ignore_index=True) if rf_rows else pd.DataFrame(columns=report.ROW_COLS),
                rf_recs=rf_recs, z_recs=z_recs, static=static, z_ingest=z_ingest,
                rank_map_sha1=rank_map_sha1(), rank_map_mtime=_mtime_str(RANK_MAP_PY),
                pilot_dir=str(PILOT_DIR), pilot_record=_pilot_record())


def _pilot_record() -> dict | None:
    p = PILOT_DIR / "rm_columns.json"
    if not p.exists():
        return None
    return json.loads(p.read_text()).get(PILOT_RECORD_KEY)


def ingest_table(ing: dict) -> pd.DataFrame:
    """One row per ingested pilot rf run: validation value, E*, provenance."""
    rows = [dict(task=t, model=result_name(m), seed=s, val=float(r["val"]), best_epoch=int(r["best_epoch"]),
                 provenance=r["provenance"]) for (t, m, s), r in sorted(ing["rf_recs"].items())]
    return pd.DataFrame(rows)


# --- Pilot validity gate (static part from ingest_pilot, dynamic part from the session) --------------------------------
class Gate:
    """Pilot validity gate, persisted in pilot_gate.json. Static components come from ingest_pilot; dynamic ones
    (columns_t2 / columns_t1: rm_columns equal the pilot's; repro_t2 / repro_t1: the pair_mlp seed-0 rf
    validation fit reproduces the pilot within 1e-6 with the same E*) are added by run_fits and dropped if
    rank_map.py changes. valid = every recorded component ok; once invalid, every rf validation fit is re-run."""

    DYNAMIC = ("columns_t2", "repro_t2", "columns_t1", "repro_t1")

    def __init__(self, path: Path, static: dict):
        self.path = Path(path)
        old = json.loads(self.path.read_text()) if self.path.exists() else {}
        dyn = old.get("components", {}) if old.get("rank_map_sha1") == rank_map_sha1() else {}
        self.comp = {k: v for k, v in dyn.items() if k in self.DYNAMIC}
        self.comp.update(static)
        self._save()

    def set(self, name: str, ok: bool, detail) -> None:
        self.comp[name] = dict(ok=bool(ok), detail=detail)
        self._save()

    def has(self, name: str) -> bool:
        return name in self.comp

    @property
    def valid(self) -> bool:
        return all(v["ok"] for v in self.comp.values())

    @property
    def reasons(self) -> list:
        return [k for k, v in self.comp.items() if not v["ok"]]

    def summary(self) -> dict:
        return dict(valid=self.valid, decided=all(k in self.comp for k in self.DYNAMIC), reasons=self.reasons,
                    components=self.comp, rank_map_sha1=rank_map_sha1())

    def _save(self) -> None:
        self.path.write_text(json.dumps(dict(self.summary(), saved=_now()), indent=1, default=str))


# --- FoldData checks ----------------------------------------------------------------------------------------------------
def mapper_sha1(m) -> str:
    """sha1 of a RankMapper's fit: names, classes, knot tables, moments and indicators."""
    h = hashlib.sha1()
    h.update(json.dumps(dict(names=m.names, kinds=m.kinds, ind=m.ind_names, n=m.n_sample,
                             fitted_on=list(m.fitted_on))).encode())
    for a in list(m.kx) + list(m.ku) + [m.mean, m.std, np.asarray(m.ind_mean, float)]:
        h.update(np.ascontiguousarray(np.asarray(a, np.float64)).tobytes())
    return h.hexdigest()


def fd_record(d) -> dict:
    """rank_map record of a RankFoldData plus knot hashes per node type and for phi."""
    knots = {t: mapper_sha1(d.stds[t]) for t in NODE_TYPES}
    if getattr(d, "phi_mapper", None) is not None:
        knots["phi"] = mapper_sha1(d.phi_mapper)
    return dict(record=d.rm_record, knots_sha1=knots)


def compare_with_pilot(rec: dict, pilot: dict | None, with_phi: bool) -> dict:
    """Column classes, indicator lists and zero shares, row counts and output dims of a val FoldData vs the
    pilot's rm_columns.json record (the pilot stored no knot hash, so knots are compared through the
    reproducibility fit; our own hashes are saved in rm_columns.json)."""
    if pilot is None:
        return dict(ok=False, detail="pilot rm_columns.json record missing")
    diffs = []
    for k in ("fit_congresses", "congresses", "indicator_from", "quick", "t0", "H"):
        if rec.get(k) != pilot.get(k):
            diffs.append(f"{k}: {rec.get(k)} vs pilot {pilot.get(k)}")
    for t in NODE_TYPES:
        a, b = rec["node"][t], pilot["node"][t]
        for k in ("fitted_on", "n_rows", "n_sample", "classes", "indicators", "indicator_zero_share", "out_dim"):
            if a.get(k) != b.get(k):
                diffs.append(f"{t}.{k}")
    if with_phi:
        a, b = rec.get("phi") or {}, pilot.get("phi") or {}
        for k in ("fitted_on", "n_rows", "n_sample", "classes", "indicators", "out_dim"):
            if a.get(k) != b.get(k):
                diffs.append(f"phi.{k}")
    return dict(ok=not diffs, detail=diffs or "equal (classes, indicators, zero shares, rows, dims)")


def missing_audit(d) -> dict:
    """No miss__ columns are expected (features.py fills missing values with 0 and flags carry missingness);
    raw finiteness is asserted by RankFoldData. Zero-indicator shares are audited against [0.25, 0.95]."""
    names = [n for t in NODE_TYPES for n in d.stds[t].out_names]
    miss = [n for n in names if n.startswith("miss__")]
    shares = {f"{t}.{n}": round(float(p), 4) for t in NODE_TYPES
              for n, p in zip(d.stds[t].ind_names, d.stds[t].ind_mean)}
    outside = {k: v for k, v in shares.items() if not (IND_RANGE[0] <= v <= IND_RANGE[1])}
    return dict(miss_columns=miss, raw_finite="asserted by RankFoldData (x and phi)", indicator_shares=shares,
                outside_range=outside, ok=not miss)


def fd_checks(d, label: str, chk: Checks, rm_columns: dict) -> dict:
    """Checks 2, 4, 6 and 8 on one FoldData: fitted_on, monotonicity, allowlist, max Congress, plus the
    missing-value audit; stores the rm_columns record under `label`."""
    fitted = {t: list(d.stds[t].fitted_on) for t in NODE_TYPES}
    phi_fit = list(d.phi_mapper.fitted_on) if getattr(d, "phi_mapper", None) is not None else None
    fc = list(d.fit_congresses)
    out = dict(
        fitted_on=dict(node=fitted, phi=phi_fit, fit_congresses=fc,
                       ok=all(v == fc for v in fitted.values()) and phi_fit in (None, fc)),
        max_congress=dict(congresses=list(d.congresses), ok=max(d.congresses) <= MAX_EVAL_CONGRESS),
        monotonicity=RM.monotonicity_check(d),
        allowlist=RM.allowlist_check(d),
        missing_audit=missing_audit(d),
        norm_mode=d.norm_mode)
    out["ok"] = all(v["ok"] for k, v in out.items() if isinstance(v, dict))
    chk.set(f"fd:{label}", out)
    rm_columns[label] = fd_record(d)
    return out


# --- Step 2-3: the resumable phases -------------------------------------------------------------------------------------
@dataclasses.dataclass
class Cell:
    """Final state of one (task, model, seed): its rf validation and test rows and E*."""
    task: str
    model: str
    seed: int
    val_rows: pd.DataFrame
    val_value: float
    best_epoch: int
    val_provenance: str
    test_rows: pd.DataFrame | None = None
    test_value: float | None = None


def _val_source(task, model, gate: Gate) -> str:
    return "pilot" if (model in PILOT_MODELS[task] and gate.valid) else "session"


def run_fits(cfg, corpus, ing: dict, out_dir=None, timer=None, log=print) -> dict:
    """Run every missing fit, resumably, in phases: T2-val, T1-val, (T2-val again if the gate flipped in T1-val),
    T2-refit, T1-refit, each with ONE FoldData (task-restricted) inside active('rf'). Returns dict(cells, gate,
    checks, rm_columns). Every finished fit is appended to runs.jsonl / run_rows.csv and logged to progress.log."""
    assert not cfg.locked_118, "Congress 118 is locked"
    out = _out(cfg, out_dir)
    seeds = _seed_list(cfg)
    store, chk = RunStore(out), Checks(out / "checks.json")
    gate = Gate(out / "pilot_gate.json", ing["static"])
    rmc_path = out / "rm_columns.json"
    rm_columns = json.loads(rmc_path.read_text()) if rmc_path.exists() else {}
    kept: dict = {}                       # refit models of pair_mlp seed 0 (perturbation tests)
    pilot_rec = ing["pilot_record"]

    def val_key(task, m, s):
        return run_key(task, m, MODE, s, "val", cfg)

    def val_done(task, m, s):
        return store.get(val_key(task, m, s), code_sig(task, m, cfg))

    def val_info(task, m, s):
        """(E*, value, provenance, rows) of the validation source in force, or None if not yet available."""
        if _val_source(task, m, gate) == "pilot":
            r = ing["rf_recs"][(task, m, s)]
            rows = ing["rf_rows"]
            rows = rows[(rows.task == task) & (rows.model == result_name(m)) & (rows.seed == s)].copy()
            return int(r["best_epoch"]), float(r["val"]), PROVENANCE_PILOT, rows
        r = val_done(task, m, s)
        if r is None:
            return None
        return int(r["best_epoch"]), float(r["value"]), PROVENANCE_SESSION, store.rows_of(r["key"])

    def refit_key(task, m, s):
        vi = val_info(task, m, s)
        return None if vi is None else run_key(task, m, MODE, s, "refit", cfg, stop_epoch=vi[0], val_source=vi[2])

    def pending_val(task):
        jobs = []
        for m in MODELS[task]:
            for s in seeds:
                need = _val_source(task, m, gate) == "session" or (m, s) == REPRO_JOBS[task]
                if need and val_done(task, m, s) is None:
                    jobs.append((m, s))
        return jobs

    def pending_refit(task):
        out_ = []
        for m in MODELS[task]:
            for s in seeds:
                k = refit_key(task, m, s)
                if k is None or store.get(k, code_sig(task, m, cfg)) is None:
                    out_.append((m, s))
        return out_

    def remaining_s():
        tot = 0.0
        for task in ("t2", "t1"):
            tot += sum(EXPECTED_S[(task, m, "val")] for m, _ in pending_val(task))
            tot += sum(EXPECTED_S[(task, m, "test")] for m, _ in pending_refit(task))
        return tot

    total = sum(len(pending_val(t)) + len(pending_refit(t)) for t in ("t2", "t1"))
    prog = Progress(out, total, log)
    prog.note(f"start: {total} fits to run (gate {'valid' if gate.valid else 'INVALID: ' + ', '.join(gate.reasons)}); "
              f"output {out}")

    def do_val(task, m, s):
        key = val_key(task, m, s)
        fo = fit_eval(m, task, FOLD, "val", s, cfg, corpus)
        rows = report.results_frame([fo.result], corpus)
        v = main_value(fo.result)
        store.add(dict(key=key, sig=code_sig(task, m, cfg), task=task, model=m, mode=MODE, seed=int(s), fit="val",
                       role="val", fold=FOLD, metric=MAIN[task], value=v, best_epoch=fo.best_epoch,
                       epochs_run=fo.result.extra["epochs_run"], seconds=round(fo.seconds, 1),
                       n_params=fo.result.extra["n_params"], n_eval=int(len(fo.result.codes)), quick=bool(cfg.quick),
                       provenance=PROVENANCE_SESSION, finished=_now()), rows)
        prog.total = max(prog.total, prog.i + 1 + len(pending_val("t2")) + len(pending_val("t1"))
                         + len(pending_refit("t2")) + len(pending_refit("t1")))
        prog.fit_line(task, m, s, "val", v, fo.seconds, remaining_s())
        return fo

    def do_refit(task, m, s):
        e_star, _, prov, _ = val_info(task, m, s)
        key = run_key(task, m, MODE, s, "refit", cfg, stop_epoch=e_star, val_source=prov)
        fo = fit_eval(m, task, FOLD, "refit", s, cfg, corpus, stop_epoch=e_star)
        rows = report.results_frame([fo.result], corpus)
        v = main_value(fo.result)
        store.add(dict(key=key, sig=code_sig(task, m, cfg), task=task, model=m, mode=MODE, seed=int(s), fit="refit",
                       role="test", fold=FOLD, metric=MAIN[task], value=v, stop_epoch=e_star, val_source=prov,
                       seconds=round(fo.seconds, 1), n_params=fo.result.extra["n_params"],
                       n_eval=int(len(fo.result.codes)), quick=bool(cfg.quick), finished=_now()), rows)
        if m == "pair_mlp" and s == seeds[0]:
            kept[task] = fo
        prog.fit_line(task, m, s, "test", v, fo.seconds, remaining_s())
        return fo

    def repro(task):
        """Gate components repro_<task> (session pair_mlp seed-0 rf validation fit vs the pilot)."""
        m, s = REPRO_JOBS[task]
        name = f"repro_{task}"
        if gate.has(name) or s not in seeds:
            return
        r = val_done(task, m, s)
        p = ing["rf_recs"].get((task, m, s))
        if r is None:
            return
        if p is None:
            gate.set(name, False, "no pilot record")
            return
        diff = float(r["value"]) - float(p["val"])
        ok = abs(diff) <= REPRO_TOL and int(r["best_epoch"]) == int(p["best_epoch"])
        gate.set(name, ok, dict(session=float(r["value"]), pilot=float(p["val"]), diff=diff,
                                e_session=int(r["best_epoch"]), e_pilot=int(p["best_epoch"]), tol=REPRO_TOL))
        prog.note(f"reproducibility {task} pair_mlp rf seed {s}: session {float(r['value']):.6f} vs pilot "
                  f"{float(p['val']):.6f} (diff {diff:+.2e}), E* {r['best_epoch']} vs {p['best_epoch']} -> "
                  + ("ok" if ok else "FAILED: pilot rows discarded"))

    def tabular_needed() -> bool:
        return not chk.has("tabular") and not cfg.quick and not _tabular_reuse(chk)

    def val_phase(task):
        label = f"val_{task}"
        need_checks = not chk.has(f"fd:{label}") or not gate.has(f"columns_{task}")
        if not (pending_val(task) or need_checks or (task == "t2" and tabular_needed())):
            repro(task)
            return
        with _phase():
            ts = time.time()
            cfg_t = task_cfg(cfg, task)
            d = train.fold_data(corpus, FOLD, "val", 0, cfg_t)
            prog.note(f"FoldData rf {label} ready ({time.time() - ts:.0f}s; congresses {list(d.congresses)})")
            if need_checks:
                fd_checks(d, label, chk, rm_columns)
                rmc_path.write_text(json.dumps(rm_columns, indent=1, default=str))
                if not gate.has(f"columns_{task}"):
                    gate.set(f"columns_{task}", **compare_with_pilot(d.rm_record, pilot_rec, with_phi=task == "t1"))
            if task == "t2" and tabular_needed():
                chk.set("tabular", _tabular_rerun(d, corpus, out, cfg))
            m, s = REPRO_JOBS[task]
            if s in seeds and val_done(task, m, s) is None:
                do_val(task, m, s)
            repro(task)
            for m, s in pending_val(task):           # re-evaluated: the gate may have just failed
                do_val(task, m, s)
            del d

    def refit_phase(task):
        """Refits of one task. Both perturbation tests run in the T1 phase on the t1 refit FoldData: the test
        picks its cut days from the Task-1 blocks of 117, which a t2-only FoldData does not hold, and the node
        mappers (hence the graphs) of the two refit FoldData are identical (asserted through the knot hashes)."""
        label = f"refit_{task}"
        perts = [f"perturbation_{t}" for t in ("t1", "t2")] if task == "t1" else []
        inv_needed = task == "t1" and not chk.has("refit_invariance")
        if not (pending_refit(task) or not chk.has(f"fd:{label}") or any(not chk.has(p) for p in perts)
                or inv_needed):
            return
        with _phase():
            ts = time.time()
            d = train.fold_data(corpus, FOLD, "refit", 0, task_cfg(cfg, task))
            prog.note(f"FoldData rf {label} ready ({time.time() - ts:.0f}s; congresses {list(d.congresses)})")
            if not chk.has(f"fd:{label}"):
                fd_checks(d, label, chk, rm_columns)
                val_rec = rm_columns.get(f"val_{task}", {}).get("record")
                frozen = val_rec is not None and all(d.rm_record["node"][t]["indicators"]
                                                     == val_rec["node"][t]["indicators"] for t in NODE_TYPES)
                chk.set(f"indicators_frozen_{task}", dict(check="refit indicator list == sup_val indicator list",
                                                          ok=bool(frozen), indicator_from=list(d.ind_from)))
                rmc_path.write_text(json.dumps(rm_columns, indent=1, default=str))
            for m, s in pending_refit(task):
                do_refit(task, m, s)
            if inv_needed:
                ts = time.time()
                r = RM.refit_invariance_check(d, corpus)
                chk.set("refit_invariance", dict(r, seconds=round(time.time() - ts, 1), foldata=label))
            for pt in ("t1", "t2") if perts else ():
                pert = f"perturbation_{pt}"
                if chk.has(pert):
                    continue
                if pt == "t2":
                    k2 = rm_columns.get("refit_t2", {}).get("knots_sha1", {})
                    k1 = rm_columns.get("refit_t1", {}).get("knots_sha1", {})
                    assert all(k2.get(t) == k1.get(t) and k1.get(t) for t in NODE_TYPES), \
                        "t2 and t1 refit FoldData have different node mappers"
                fo = kept.get(pt)
                if fo is None:                       # resumed session: refit pair_mlp seed 0 again (deterministic)
                    e_star = val_info(pt, "pair_mlp", seeds[0])[0]
                    fo = fit_eval("pair_mlp", pt, FOLD, "refit", seeds[0], cfg, corpus, stop_epoch=e_star)
                old = torch.get_num_threads()
                torch.set_num_threads(1)
                try:
                    res = RM.perturbation_test(fo.fit.model, d, corpus, FOLD, pt, PROTOCOL[pt])
                finally:
                    torch.set_num_threads(old)
                chk.set(pert, dict(check="perturbation (threads 1)", model=result_name("pair_mlp"), task=pt,
                                   protocol=PROTOCOL[pt], congress=FOLD, role="refit 109-116, scored on 117",
                                   seed=seeds[0], days=[x["day"] for x in res], bills=int(sum(x["bills"] for x in res)),
                                   ok=bool(all(x["ok"] for x in res) and sum(x["bills"] for x in res) > 0)))
                kept.pop(pt, None)
            del d

    t_run = time.time()
    with active(MODE):
        val_phase("t2")
        val_phase("t1")
        if pending_val("t2"):                        # the gate failed only in T1-val
            prog.note("pilot gate failed in T1-val: re-running the t2 rf validation fits")
            val_phase("t2")
        assert not pending_val("t2") and not pending_val("t1")
        refit_phase("t2")
        refit_phase("t1")
    if timer is not None:
        timer.stages["fits and checks (this session)"] = timer.stages.get("fits and checks (this session)", 0.0) \
            + time.time() - t_run
    rmc_path.write_text(json.dumps(rm_columns, indent=1, default=str))

    cells = []
    for task in ("t2", "t1"):
        for m in MODELS[task]:
            for s in seeds:
                e_star, v, prov, vrows = val_info(task, m, s)
                k = refit_key(task, m, s)
                r = store.get(k, code_sig(task, m, cfg))
                assert r is not None, f"refit missing: {task} {m} {s}"
                cells.append(Cell(task, m, int(s), vrows, v, e_star, prov, store.rows_of(k), float(r["value"])))
    prog.note(f"done: {len(cells)} cells; gate {'valid (pilot rows used)' if gate.valid else 'INVALID (rf validation re-run)'}")
    return dict(cells=cells, gate=gate.summary(), checks=chk.d, rm_columns=rm_columns, out=str(out))


# --- Checks that reuse pilot files ------------------------------------------------------------------------------------
def z_bitwise_check(cfg, corpus, out_dir=None) -> dict:
    """Check 1. Reuse a z_bitwise.json whose logged rank_map sha1 equals the current one (ours, or the pilot's if
    it is newer than rank_map.py, i.e. produced by the current file); otherwise re-run
    rank_map.check_z_bitwise (quick PairMLP t1, threads 1, two quick FoldData builds). Raises if not ok."""
    out = _out(cfg, out_dir)
    path = out / "z_bitwise.json"
    sha = rank_map_sha1()
    if path.exists():
        d = json.loads(path.read_text())
        if d.get("rank_map_sha1") == sha and d.get("ok"):
            return d
    pilot = PILOT_DIR / "z_bitwise.json"
    if pilot.exists() and pilot.stat().st_mtime > RANK_MAP_PY.stat().st_mtime:
        d = dict(json.loads(pilot.read_text()), source="pilot (newer than rank_map.py)")
    else:
        why = "pilot z_bitwise.json older than rank_map.py" if pilot.exists() else "no pilot file"
        ts = time.time()
        d = dict(RM.check_z_bitwise(task_cfg(cfg, "t1"), corpus, FOLD), source=f"re-run ({why})",
                 seconds=round(time.time() - ts, 1))
    d["rank_map_sha1"] = sha
    path.write_text(json.dumps(d, indent=1, default=str))
    assert d["ok"], f"mode 'z' is not bitwise equal to unpatched code: {d}"
    return d


def _tabular_reuse(chk: Checks) -> bool:
    """Check 7 from the pilot file: tabular_check.csv newer than rank_map.py (so produced by the current
    rank_map code, whose sha1 we log), raw TabGBDT == cached TabGBDT validation within 1e-4 per seed, and
    TabGBDT raw vs rm_noind within rank_map.TAB_TOL. Stores the record and returns True when valid."""
    p = PILOT_DIR / "tabular_check.csv"
    if not p.exists() or p.stat().st_mtime <= RANK_MAP_PY.stat().st_mtime:
        return False
    tab = pd.read_csv(p)
    g = tab[tab.model == "TabGBDT"].pivot_table(index="seed", columns="x_b", values="AUROC")
    cached = _read(REFERENCE_CSV).query("task == 't2' and model == 'TabGBDT' and role == 'val' and metric == 'AUROC'")
    cv = {int(s): float(v) for s, v in zip(cached.seed, cached.value)}
    raw_diff = {int(s): float(g.loc[s, "raw"] - cv.get(int(s), np.nan)) for s in g.index}
    inv = float((g["rm_noind"] - g["raw"]).abs().max())
    ok = all(abs(v) <= TAB_CACHED_TOL for v in raw_diff.values()) and inv <= RM.TAB_TOL and len(raw_diff) >= 3
    if ok:
        chk.set("tabular", dict(check="TabGBDT invariance (raw vs rank-mapped x_b without indicators)",
                                source="pilot tabular_check.csv (newer than rank_map.py)",
                                file_mtime=_mtime_str(p), rank_map_sha1=rank_map_sha1(), raw_minus_cached=raw_diff,
                                gbdt_max_abs_diff=inv, tol=RM.TAB_TOL, ok=True))
    return ok


def _tabular_rerun(d, corpus, out: Path, cfg) -> dict:
    ts = time.time()
    _, tab = RM.tabular_check(d, corpus, FOLD, _seed_list(cfg))
    tab.to_csv(out / "tabular_check.csv", index=False)
    return dict(check="TabGBDT invariance (raw vs rank-mapped x_b without indicators)", source="re-run",
                gbdt_max_abs_diff=tab.attrs["gbdt_max_abs_diff"], tol=RM.TAB_TOL, ok=bool(tab.attrs["ok"]),
                rank_map_sha1=rank_map_sha1(), seconds=round(time.time() - ts, 1))


def finalize_checks(run: dict, ing: dict, zb: dict, cfg, out_dir=None) -> pd.DataFrame:
    """Write checks.json (adding checks 1 and 9) and return one row per check; raises if any check fails."""
    out = _out(cfg, out_dir)
    chk = Checks(out / "checks.json")
    chk.set("z_bitwise", zb)
    chk.set("z_ingest", ing["z_ingest"])
    rows = []
    for name, v in chk.d.items():
        if not isinstance(v, dict):
            continue
        detail = v.get("check", "")
        if name.startswith("fd:"):
            detail = f"fitted_on / monotonicity ({v['monotonicity']['columns']} cols) / allowlist / max Congress " \
                     f"{max(v['max_congress']['congresses'])} / miss__ none"
        rows.append(dict(check=name, ok=bool(v.get("ok")), detail=detail))
    tab = pd.DataFrame(rows)
    need = ["z_bitwise", "z_ingest", "fd:val_t2", "fd:val_t1", "fd:refit_t2", "fd:refit_t1", "refit_invariance",
            "perturbation_t1", "perturbation_t2", "indicators_frozen_t1", "indicators_frozen_t2"]
    if not cfg.quick:
        need.append("tabular")
    missing = [n for n in need if n not in chk.d]
    assert not missing, f"checks not run: {missing}"
    bad = tab[~tab.ok]
    assert bad.empty, f"failed checks: {bad.check.tolist()}"
    return tab


# --- Results, paired differences and the verdict ------------------------------------------------------------------------
def results_frame(run: dict) -> pd.DataFrame:
    """results.csv rows (report.Row schema): rf validation and test rows of the 6 models x seeds, model names
    '<base>__rf', seeds as ints. Asserts fold 117 and no Congress above 117."""
    parts = []
    for c in run["cells"]:
        parts += [c.val_rows, c.test_rows]
    df = pd.concat(parts, ignore_index=True)[report.ROW_COLS]
    df["seed"] = df["seed"].astype(int)
    assert (df.fold == FOLD).all()
    assert ((df.role == "val") | (df.role == "test")).all()
    assert not ((df.role == "val") & (df.fold - 1 > MAX_EVAL_CONGRESS)).any()
    assert not ((df.role == "test") & (df.fold > MAX_EVAL_CONGRESS)).any(), "a scored row uses Congress 118"
    assert not df.duplicated(["role", "task", "model", "seed", "metric"]).any(), "duplicate result rows"
    return df


def assert_population(df: pd.DataFrame, quick: bool) -> dict:
    """Every rf row of a (task, role) scores the same number of bills as the cached z rows (full mode)."""
    out = {}
    for (task, role), g in df.groupby(["task", "role"]):
        n = sorted(set(g.n_eval))
        assert len(n) == 1, f"{task} {role}: n_eval differs across rf rows {n}"
        nc = sorted(set(cached_rows(task, "pair_mlp", role).n_eval))
        if not quick:
            assert n == nc, f"{task} {role}: n_eval {n} != cached {nc}"
        out[f"{task} {role}"] = dict(n_eval=n[0], cached=nc)
    return out


def paired_vs_z(df_val: pd.DataFrame, run: dict) -> pd.DataFrame:
    """Per (task, model, seed): rf validation value, cached z validation value, paired difference rf - z, E* and
    provenance. Reads validation rows only."""
    assert (df_val.role == "val").all(), "paired_vs_z reads validation rows only"
    prov = {(c.task, c.model, c.seed): (c.val_provenance, c.best_epoch) for c in run["cells"]}
    rows = []
    for task in ("t2", "t1"):
        for m in MODELS[task]:
            rf = per_seed(df_val[(df_val.task == task) & (df_val.model == result_name(m))], task)
            z = per_seed(cached_rows(task, m, "val"), task)
            for s in sorted(rf):
                rows.append(dict(task=task, model=m, name=result_name(m), seed=s, metric=MAIN[task], val_rf=rf[s],
                                 val_z=z.get(s, np.nan), diff=rf[s] - z.get(s, np.nan),
                                 best_epoch_rf=prov[(task, m, s)][1], provenance_rf=prov[(task, m, s)][0],
                                 source_z="cached " + ("lineage_memory" if m.startswith("lineage") else "baselines")))
    return pd.DataFrame(rows)


def verdict(paired: pd.DataFrame, df_val: pd.DataFrame) -> dict:
    """Decisions on VALIDATION rows only. Per (task, model): rf and z 3-seed validation stats, paired rf - z
    differences, transform_helps = mean paired gain > D_TOL AND >= 2 of 3 seeds positive, gain vs the run-time
    reference and passes_vs_reference (information only: no 115 check). rf_helps[task] = any(transform_helps)."""
    assert (df_val.role == "val").all(), "the verdict reads validation rows only"
    refs = {t: reference(t) for t in ("t1", "t2")}
    bbs = {t: best_baseline(t) for t in ("t1", "t2")}
    mods = []
    for (task, m), g in paired.groupby(["task", "model"], sort=False):
        tol = D_TOL[task]
        d = g["diff"].to_numpy(float)
        n_pos = int((d > 0).sum())
        need = 2 if len(d) >= 3 else len(d)
        helps = bool(float(d.mean()) > tol and n_pos >= need)
        rf = _stats(dict(zip(g.seed.astype(int), g.val_rf)))
        z = _stats(dict(zip(g.seed.astype(int), g.val_z)))
        gain_ref = rf["mean"] - refs[task]["mean"]
        mods.append(dict(task=task, model=m, name=result_name(m), metric=MAIN[task], val_rf=rf, val_z=z,
                         paired=dict(per_seed={int(s): float(x) for s, x in zip(g.seed, g["diff"])},
                                     mean=float(d.mean()), sd=float(d.std(ddof=1)) if len(d) > 1 else float("nan"),
                                     n_pos=n_pos, n=int(len(d))),
                         transform_helps=helps, gain_vs_reference=gain_ref,
                         passes_vs_reference=bool(gain_ref > tol),
                         gain_vs_best_baseline=rf["mean"] - bbs[task]["mean"],
                         provenance=sorted(set(g.provenance_rf)), d_tol=tol))
    rf_helps = {}
    for task in ("t1", "t2"):
        src = [x["model"] for x in mods if x["task"] == task and x["transform_helps"]]
        rf_helps[task] = dict(value=bool(src), source_models=src)
    decisions = dict(rf_helps=rf_helps, models=[dict(task=x["task"], model=x["model"], helps=x["transform_helps"],
                                                     passes_vs_reference=x["passes_vs_reference"]) for x in mods])
    return dict(schema_version=SCHEMA_VERSION, fold=FOLD, mode=MODE, d_tol=dict(D_TOL), reference=refs,
                best_baseline=bbs, models=mods, rf_helps=rf_helps, decision_sha1=sha1_obj(decisions),
                rules=dict(transform_helps="mean paired val gain (rf - own z) > D_TOL[task] and >= 2 of 3 seeds positive",
                           rf_helps="any transform_helps in the task",
                           passes_vs_reference="rf val mean - reference val mean > D_TOL[task]; information only "
                                               "(rf models have no 115 check and are never labelled adopted)",
                           test="attached after the decisions (attach_test); never read by the decision code"))


def attach_test(v: dict, df: pd.DataFrame) -> dict:
    """Add the rf and cached z TEST stats to a frozen verdict (decisions and decision_sha1 unchanged)."""
    sha = v["decision_sha1"]
    for x in v["models"]:
        task, m = x["task"], x["model"]
        rf = per_seed(df[(df.role == "test") & (df.task == task) & (df.model == result_name(m))], task)
        z = per_seed(cached_rows(task, m, "test"), task)
        x["test_rf"], x["test_z"] = _stats(rf), _stats(z)
    v["test_attached"] = True
    assert v["decision_sha1"] == sha
    return v


def summary_table(v: dict) -> pd.DataFrame:
    """model | val rf | val z | paired gain (n>0) | test rf | test z | decision."""
    from baselines import models
    rows = []
    for x in v["models"]:
        def ms(s):
            return f"{s['mean']:.4f} +- {s['sd']:.4f}" if s and s.get("n", 0) > 1 else (
                f"{s['mean']:.4f}" if s and s.get("n") else "-")
        pr = x["paired"]
        dec = ("helps (gain > D_TOL)" if x["transform_helps"] else "no (gain <= D_TOL or < 2/3 seeds)")
        dec += f"; vs reference {x['gain_vs_reference']:+.4f}" + (" (> D_TOL, info only)" if x["passes_vs_reference"] else "")
        rows.append({"task": x["task"], "metric": x["metric"],
                     "model": models.DISPLAY.get(x["model"], x["model"]),
                     "val rf": ms(x["val_rf"]), "val z": ms(x["val_z"]),
                     "paired gain (n>0)": f"{pr['mean']:+.4f} ({pr['n_pos']}/{pr['n']})",
                     "test rf": ms(x.get("test_rf")), "test z": ms(x.get("test_z")),
                     "val source": ", ".join(x["provenance"]), "decision": dec})
    return pd.DataFrame(rows).set_index(["task", "metric", "model"])


def save_outputs(run: dict, ing: dict, zb: dict, cfg, corpus, timer=None, out_dir=None) -> dict:
    """Write results.csv + results_meta.json (report.save_results), paired_vs_z.csv, verdict.json. Returns
    dict(df, paired, verdict, table)."""
    out = _out(cfg, out_dir)
    df = results_frame(run)
    pop = assert_population(df, cfg.quick)
    df_val = df[df.role == "val"].copy()
    paired = paired_vs_z(df_val, run)
    paired.to_csv(out / "paired_vs_z.csv", index=False)
    v = verdict(paired, df_val)                       # decisions: validation rows only
    v = attach_test(v, df)                            # test added afterwards, decisions unchanged
    v["gate"] = run["gate"]
    v["quick"] = bool(cfg.quick)
    (out / "verdict.json").write_text(json.dumps(v, indent=1, default=str))
    meta = dict(idea="round 2, idea 2: rank features (empirical-CDF -> N(0, 1) map, rank_map mode 'rm' = 'rf')",
                fold=FOLD, seeds=list(_seed_list(cfg)), threads=cfg.threads, quick=cfg.quick,
                protocol="validation 116 (fit 109-115) -> E* -> refit 109-116 stopped at E* (horizon max_epochs) -> test 117",
                models={t: list(MODELS[t]) for t in MODELS}, config_set=CONFIG_SET,
                provenance=dict(pilot_dir=ing["pilot_dir"], pilot_models={t: list(PILOT_MODELS[t]) for t in PILOT_MODELS},
                                val_source={f"{c.task} {c.model} {c.seed}": c.val_provenance for c in run["cells"]},
                                gate=run["gate"]),
                sha1=dict(rank_map_py=rank_map_sha1(), rank_features_py=sha1_file(__file__),
                          lineage_memory_py=sha1_file(IMP / "lineage_memory.py")),
                rank_map_mtime=ing["rank_map_mtime"], population=pop, z_bitwise_source=zb.get("source"),
                reference={t: v["reference"][t]["model"] for t in ("t1", "t2")}, d_tol=dict(D_TOL),
                rf_helps=v["rf_helps"])
    report.save_results(df, out, timer, extra=meta)
    return dict(df=df, paired=paired, verdict=v, table=summary_table(v))


def load_verdict(path=None) -> dict:
    """verdict.json of notebook 06 (default results/rank_features/verdict.json)."""
    p = Path(path) if path is not None else OUT_DIR / "verdict.json"
    v = json.loads(p.read_text())
    assert v.get("schema_version") == SCHEMA_VERSION, "unexpected verdict schema"
    return v


def rf_helps(task: str, path=None) -> tuple[bool, list]:
    """(rf_helps[task], source models) from verdict.json; notebook 09 combines rf with the design pick only if
    True."""
    v = load_verdict(path)["rf_helps"][task]
    return bool(v["value"]), list(v["source_models"])
