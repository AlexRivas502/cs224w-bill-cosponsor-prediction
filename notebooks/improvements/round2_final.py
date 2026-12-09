"""Notebook 08, round-2 final: confirmation of the pre-declared candidates, the factorial combination, one test pass
and the leaderboard.

Inputs. Idea 06 (improvements.rank_map: `use_normalizer`, `run_val`, its resumable validation runs) and idea 07
(improvements.graphgym_design: `GymHGNN`, finalists.json). Nothing in baselines/ is edited: lineage_g3 and the
GraphGym finalists are registered at runtime (REGISTRY / DISPLAY / MODEL_CFG_CLASS / APRIORI / FROZEN), as 02 did.

Protocol (pre-registered; see the notebook for the plain-language version).
1. Validation decides. Phase 1 fits validation only: val 116 = fold 117 (fit 109-115, early stop on 116) and the
   guard val 115 = fold 116 (fit 109-114, early stop on 115). Every transform (rank map, z-scores, phi moments,
   TF-IDF / TitleSVD, committee 'unk') is fitted on FoldData.fit_congresses only (asserted per FoldData).
2. Seeds 0, 1, 2 for every cell; t2 adoptable cells and the R-GCN reference also seeds 3, 4 on val 116. GraphGym
   screening used seed 100 only, so no reported number comes from a seed that took part in selection.
3. The candidate set is written to candidates.json before any run and can never change afterwards (asserted).
4. The decision code only sees role == 'val' rows. SELECTION.json (decisions, statistics, winner, sha256 of the
   validation file) is written before any refit; phase 2 refuses to start unless the file exists and the hash of
   the validation results recomputed from the run store matches it.
5. Phase 2 refits on 109-116 for exactly the seed's fold-117 E* (horizon max_epochs, identical to
   train.run_model's refit) under the cell's normaliser and tests once on 117. Test enters no rule.
6. train.run_search / train._val_score are never called. locked_118 stays False and no FoldData holds a Congress
   above 117 (asserted for every FoldData built here).

Storage. Every finished (cell, fold, role, seed) is appended to results/round2_final/runs.jsonl with its per-bill
arrays in scores/<sha1>.npz (sha1 of task:cell|fold|role|seed). A re-run skips finished runs, so a timeout never
loses work. Validation runs of 06 (fold 117, seeds 0-2) are copied into the store after asserting identical config
hashes, so they are not trained twice.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from baselines import config as bconfig
from baselines import report, train
from baselines.config import D_MDE, D_TOL, fold_plan
from baselines.evaluate import EvalResult, auroc, paired_vs
from baselines.features import assert_allowed, phi_columns
from baselines.graphs import NODE_TYPES

import improvements.graphgym_design as GG
import improvements.rank_map as RM
from improvements import leaderboard as LB

# --- Pre-registered constants ------------------------------------------------------------------------------------
REPO = Path(__file__).resolve().parents[2]
IMP = REPO / "notebooks" / "improvements"
OUT_DIR = IMP / "results" / "round2_final"
RM_DIR = IMP / "results" / "rank_map"
GG_DIR = GG.OUT_DIR
README = IMP / "README.md"
CACHED_FILES = (REPO / "notebooks" / "baselines_results" / "reference_fold117_3seeds" / "results.csv",
                IMP / "results" / "lineage_memory" / "results.csv", IMP / "results" / "coalition_cascade" / "results.csv")
FOLD, GUARD_FOLD = 117, 116                 # val 116 (fit 109-115) and the guard val 115 (fit 109-114)
SEEDS = (0, 1, 2)
EXTRA_T2_SEEDS = (3, 4)                     # t2 adoptable cells and the R-GCN reference only, val 116 only
MAIN = {"t1": "Recall@20", "t2": "AUROC"}
PROTOCOL = {"t1": "stream", "t2": "plain"}
CONFIG_SET = "round2"
REPRO_WARN, REPRO_STOP = 0.002, 0.005       # in-session reference vs cached validation value, per seed
N_CANDIDATES = 5                            # adoptable cells per task (multiplicity)
MAX_EVAL = 117                              # 118 locked, 119 excluded
MAX_FAILED_PER_GROUP = 3                    # more failures in one context = a bug: stop instead of recording FAILED
REFERENCE = {"t1": "lineage_g3__z", "t2": "rgcn__z"}
CACHED_REFERENCE = {"t1": "lineage_g3", "t2": "rgcn"}
DECISIONS = ("ADOPT", "PROMISING", "NOT BETTER", "FAILED")
FP_EPS = 1e-12                              # "more than D_TOL" must not pass on float round-off of an exact tie
RULE = ("ADOPT iff d116 > D_TOL[task] AND d115 > 0 (and, for t2, the 5-seed d116 > D_TOL); PROMISING iff d116 > "
        "D_TOL but the val-115 or the 5-seed check fails; NOT BETTER otherwise; FAILED if a required run failed. "
        "d116 / d115 = mean over seeds 0-2 of (candidate - in-session reference) on val 116 / val 115, same bills. "
        "Winner = the ADOPT cell with the largest d116; cells within D_TOL of it -> fewer parameters, then the "
        "declared order (closest to the reference first). No ADOPT cell -> the reference stays.")


@dataclasses.dataclass(frozen=True)
class Cell:
    """One pre-declared cell: a registered model under a normaliser ('z' or 'rm')."""
    task: str
    name: str            # result name (results.csv model column)
    model: str           # registered model name, or TabGBDT / TabLogReg
    norm: str            # 'z' | 'rm'
    role: str            # 'reference' | 'candidate' | 'descriptive'
    idea: str
    label: str
    status: str = "declared"      # 'declared' | 'dropped' (F2 identical to F1)

    @property
    def cid(self) -> str:
        return f"{self.task}:{self.name}"

    @property
    def trained(self) -> bool:
        return not self.model.startswith("Tab")

    @property
    def adoptable(self) -> bool:
        return self.role == "candidate"

    @property
    def active(self) -> bool:
        return self.status == "declared"


@dataclasses.dataclass(frozen=True)
class Job:
    cell: Cell
    fold: int
    role: str            # 'val' | 'test'
    seed: int

    @property
    def key(self) -> str:
        return run_key(self.cell, self.fold, self.role, self.seed)

    @property
    def evaluated(self) -> int:
        return self.fold - 1 if self.role == "val" else self.fold


def run_key(cell: Cell, fold: int, role: str, seed: int) -> str:
    """sha1 of 'task:cell|fold|role|seed': the store key of one run."""
    return hashlib.sha1(f"{cell.cid}|{int(fold)}|{role}|{int(seed)}".encode()).hexdigest()


def dirs(quick: bool) -> dict:
    """Input / output folders (quick runs read 06 / 07 quick outputs and write to round2_final/quick/)."""
    q = (lambda p: p / "quick") if quick else (lambda p: p)
    return dict(out=q(OUT_DIR), rm=q(RM_DIR), gg=q(GG_DIR))


# --- Cells, registration, inputs ------------------------------------------------------------------------------------
def load_finalists(gg_dir: Path) -> dict:
    p = Path(gg_dir) / "finalists.json"
    if not p.exists():
        raise FileNotFoundError(f"{p} not found: run notebook 07 to the end first (08 depends on its finalists)")
    return json.loads(p.read_text())


def _f2_dropped(fin: dict, task: str) -> bool:
    for f in fin["tasks"].get(task, {}).get("finalists", []):
        if f["name"] == "gym_f2":
            return bool(f.get("dropped"))
    raise KeyError(f"finalists.json has no gym_f2 entry for {task}")


def declared_cells(fin: dict) -> list[Cell]:
    """The pre-declared cells in fixed order: reference, 5 candidates, descriptive cells (per task)."""
    for t in ("t1", "t2"):
        names = {f["name"] for f in fin["tasks"].get(t, {}).get("finalists", [])}
        if not {"gym_ref", "gym_f1", "gym_f2"} <= names:
            raise KeyError(f"finalists.json is missing finalists for {t}: {sorted(names)}")
    out = []
    for t in ("t1", "t2"):
        f2 = "dropped" if _f2_dropped(fin, t) else "declared"
        if t == "t1":
            out.append(Cell(t, "lineage_g3__z", "lineage_g3", "z", "reference", "02 lineage (round-1 best)",
                            "G3+lineage (in-session reference)"))
            out.append(Cell(t, "lineage_g3__rm", "lineage_g3", "rm", "candidate", "06 rank map", "G3+lineage + rank map"))
        else:
            out.append(Cell(t, "rgcn__z", "rgcn", "z", "reference", "baseline G2 (best by val)",
                            "G2 R-GCN (in-session reference)"))
            out.append(Cell(t, "rgcn__rm", "rgcn", "rm", "candidate", "06 rank map", "G2 R-GCN + rank map"))
        out += [Cell(t, f"gym_{t}_ref", "gym_ref", "z", "candidate", "07 GraphGym", "GymHGNN gym_ref"),
                Cell(t, f"gym_{t}_F1", "gym_f1", "z", "candidate", "07 GraphGym", "GymHGNN F1 (consensus)"),
                Cell(t, f"gym_{t}_F2", "gym_f2", "z", "candidate", "07 GraphGym", "GymHGNN F2 (best single)", f2),
                Cell(t, f"gym_{t}_F1__rm", "gym_f1", "rm", "candidate", "07 + 06 combination", "GymHGNN F1 + rank map")]
        out.append(Cell(t, "pair_mlp__rm", "pair_mlp", "rm", "descriptive", "06 rank map", "PairMLP + rank map"))
        if t == "t2":
            out += [Cell(t, "lightgcn__rm", "lightgcn", "rm", "descriptive", "06 rank map", "G3 LightGCN-feat + rank map"),
                    Cell(t, "TabLogReg__rm", "TabLogReg", "rm", "descriptive", "06 rank map", "TabLogReg on rank-mapped x_b"),
                    Cell(t, "TabGBDT__rm", "TabGBDT", "rm", "descriptive", "06 rank map",
                         "TabGBDT on rank-mapped x_b (invariance check)")]
    for t in ("t1", "t2"):
        assert sum(c.adoptable for c in out if c.task == t) == N_CANDIDATES
    return out


def register_all(models_mod, config_mod, cells: list[Cell], gg_dir: Path) -> pd.DataFrame:
    """Register lineage_g3 (exactly as 02 / 06) and the GraphGym finalists (gym_ref / gym_f1 / gym_f2 per task) at
    runtime, plus DISPLAY labels for every cell. Returns one row per registered (model, task)."""
    RM.register_lineage_g3()
    entries = GG.finalist_entries(Path(gg_dir) / "finalists.json")
    GG.register(models_mod, config_mod, entries)
    for c in cells:
        models_mod.DISPLAY[c.name] = c.label
    rows = []
    for c in cells:
        if not c.trained or not c.active:
            continue
        m, t = bconfig.model_config(c.model, c.task, "frozen")
        rows.append(dict(task=c.task, cell=c.name, model=c.model, norm=c.norm, role=c.role, config=type(m).__name__,
                         d=getattr(m, "d", None), dropout=getattr(m, "dropout", None), lr=t.lr,
                         tuned_on=tuple(getattr(m, "tuned_on", ())), config_hash=config_hash(c)[:10]))
    return pd.DataFrame(rows)


def config_hash(cell: Cell, H: int = 3, use_title: bool = True, quick: bool = False, mcfg=None, tcfg=None) -> str:
    """sha1 of the FROZEN model + train config, normaliser, H, title flag and quick flag of a cell."""
    if not cell.trained:
        blob = dict(model=cell.model, norm=cell.norm, settings="heuristics.t2_tabular defaults", quick=bool(quick))
    else:
        if mcfg is None:
            m, t = bconfig.model_config(cell.model, cell.task, "frozen")
            mcfg, tcfg = bconfig.config_dict(m), bconfig.config_dict(t)
        blob = dict(model=cell.model, norm=cell.norm, model_cfg=mcfg, train_cfg=tcfg, H=int(H), use_title=bool(use_title),
                    quick=bool(quick))
    return hashlib.sha1(json.dumps(blob, sort_keys=True, default=str).encode()).hexdigest()


def verify_inputs(d: dict, quick: bool = False) -> pd.DataFrame:
    """The leak checks of 06 and 07 that 08 relies on must exist and have passed: rank-map refit invariance,
    monotonicity, allowlist and the perturbation test of rank-mapped PairMLP (06); the perturbation tests of
    gym_ref and F1 (07). Raises otherwise."""
    rows = []
    p6 = Path(d["rm"]) / "checks_rm.json"
    if not p6.exists():
        raise FileNotFoundError(f"{p6} not found: run notebook 06 first")
    c6 = json.loads(p6.read_text())
    for k in ("refit_invariance", "monotonicity", "allowlist"):
        assert c6[k]["ok"], f"06 check {k} failed: {c6[k]}"
        rows.append(dict(source="06", check=c6[k]["check"], ok=True))
    for p in c6["perturbation"]:
        assert p["ok"], f"06 perturbation failed: {p}"
        rows.append(dict(source="06", check=f"perturbation {p['model']} {p['task']} (val {p['congress']})", ok=True))
    assert all(v == list(range(109, 116)) for v in c6["fitted_on"].values()), c6["fitted_on"]
    p7 = Path(d["gg"]) / "results_meta.json"
    if not p7.exists():
        raise FileNotFoundError(f"{p7} not found: run notebook 07 to the end first")
    c7 = json.loads(p7.read_text())
    pert7 = c7.get("perturbation") or []
    assert pert7, "07 recorded no perturbation test"
    for p in pert7:
        assert p["ok"], f"07 perturbation failed: {p}"
        rows.append(dict(source="07", check=f"perturbation {p['model']} {p['task']} (val {p['congress']})", ok=True))
    seen = {(p["task"], p["model"]) for p in pert7}
    fin = load_finalists(d["gg"])
    for t in ("t1", "t2"):
        f1 = next(f for f in fin["tasks"][t]["finalists"] if f["name"] == "gym_f1")
        need = {"gym_ref"} | ({"gym_f1"} if f1["design"] != GG.canon(GG.GYM_REF) else set())
        missing = [n for n in need if (t, n) not in seen]
        assert not missing, f"07 has no perturbation test for {t} {missing}"
    return pd.DataFrame(rows)


def candidates_doc(cells: list[Cell], fin: dict, gg_dir: Path) -> dict:
    fin_path = Path(gg_dir) / "finalists.json"
    doc = dict(rule=RULE, d_tol=D_TOL, seeds=list(SEEDS), extra_t2_seeds=list(EXTRA_T2_SEEDS), fold=FOLD,
               guard_fold=GUARD_FOLD, n_candidates=N_CANDIDATES,
               finalists_sha256=hashlib.sha256(fin_path.read_bytes()).hexdigest(), tasks={})
    for t in ("t1", "t2"):
        fins = {f["name"]: f for f in fin["tasks"][t]["finalists"]}
        cs = []
        for c in cells:
            if c.task != t:
                continue
            e = dict(cell=c.name, model=c.model, norm=c.norm, role=c.role, idea=c.idea, label=c.label, status=c.status,
                     config_hash=config_hash(c) if c.active else None)
            if c.model in fins:
                f = fins[c.model]
                e.update(design=f["design"], design_str=f["design_str"], d=f["d"], params_budgeted=f["params"],
                         tuned_on=f["tuned_on"])
            cs.append(e)
        doc["tasks"][t] = dict(reference=REFERENCE[t], cells=cs)
    return doc


def write_candidates(path: Path, cells: list[Cell], fin: dict, gg_dir: Path) -> dict:
    """Write candidates.json once; on later runs assert that the declared set is unchanged (nothing added)."""
    path = Path(path)
    doc = candidates_doc(cells, fin, gg_dir)
    if path.exists():
        old = json.loads(path.read_text())
        a = {k: v for k, v in old.items() if k != "written"}
        assert a == json.loads(json.dumps(doc)), \
            "candidates.json differs from the current declared cells: the candidate set is frozen once written"
        return old
    doc["written"] = time.strftime("%Y-%m-%d %H:%M:%S")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc, indent=1))
    return doc


def candidates_table(doc: dict) -> pd.DataFrame:
    rows = []
    for t, td in doc["tasks"].items():
        for c in td["cells"]:
            rows.append(dict(task=t, cell=c["cell"], role=c["role"], idea=c["idea"], model=c["model"], norm=c["norm"],
                             status=c["status"], design=c.get("design_str", ""), d=c.get("d", ""),
                             tuned_on=tuple(c.get("tuned_on", ()))))
    return pd.DataFrame(rows).set_index(["task", "cell"])


# --- Jobs ------------------------------------------------------------------------------------------------------------
def phase1_jobs(cells: list[Cell], seeds=SEEDS, extra=EXTRA_T2_SEEDS) -> list[Job]:
    """Validation jobs: val 116 (fold 117) for every active cell (t2 candidates + reference also `extra` seeds),
    val 115 (fold 116) for candidates and references. TabLogReg has no randomness: seed 0 only."""
    jobs = []
    order = {"reference": 0, "candidate": 1, "descriptive": 2}
    for c in sorted([c for c in cells if c.active], key=lambda c: order[c.role]):
        s116 = tuple(seeds) + (tuple(extra) if c.task == "t2" and c.role in ("candidate", "reference") else ())
        if c.model == "TabLogReg":
            s116 = tuple(seeds)[:1]
        jobs += [Job(c, FOLD, "val", s) for s in s116]
        if c.role in ("candidate", "reference"):
            jobs += [Job(c, GUARD_FOLD, "val", s) for s in seeds]
    return jobs


def phase2_jobs(cells: list[Cell], seeds=SEEDS) -> list[Job]:
    """Test jobs (refit 109-116, test 117) for every active pre-declared cell, seeds 0-2 (TabLogReg seed 0)."""
    order = {"reference": 0, "candidate": 1, "descriptive": 2}
    jobs = []
    for c in sorted([c for c in cells if c.active], key=lambda c: order[c.role]):
        ss = tuple(seeds)[:1] if c.model == "TabLogReg" else tuple(seeds)
        jobs += [Job(c, FOLD, "test", s) for s in ss]
    return jobs


# --- Run store (resumable, no pickles) -------------------------------------------------------------------------------
class Store:
    """runs.jsonl (one record per finished or failed run; the last record of a key wins) plus scores/<key>.npz with
    the per-bill arrays: Task 1 codes + per_bill [n, 3]; Task 2 codes + scores + y + sponsor cluster."""

    def __init__(self, out_dir: Path):
        self.dir = Path(out_dir)
        self.scores = self.dir / "scores"
        self.scores.mkdir(parents=True, exist_ok=True)
        self.log = self.dir / "runs.jsonl"
        self.recs: dict = {}
        if self.log.exists():
            for line in self.log.read_text().splitlines():
                if line.strip():
                    r = json.loads(line)
                    self.recs[r["key"]] = r

    def get(self, job: Job) -> dict | None:
        return self.recs.get(job.key)

    def ok(self, job: Job) -> bool:
        r = self.get(job)
        return bool(r) and r["status"] == "ok" and (self.dir / r["file"]).exists()

    def done(self, job: Job) -> bool:
        """Finished: ok, or failed (failed runs are retried only with R2_RETRY_FAILED=1)."""
        r = self.get(job)
        if r and r["status"] == "failed":
            return os.environ.get("R2_RETRY_FAILED", "0") in ("0", "", "false")
        return self.ok(job)

    def _append(self, rec: dict) -> None:
        with open(self.log, "a") as fh:
            fh.write(json.dumps(rec, default=float) + "\n")
            fh.flush()
            os.fsync(fh.fileno())
        self.recs[rec["key"]] = rec

    def put(self, job: Job, r: EvalResult, source: str, cfg_hash: str, quick: bool, extra: dict | None = None) -> dict:
        c = job.cell
        assert r.task == c.task and int(r.fold) == job.fold and r.role == job.role and int(r.seed) == job.seed, \
            f"result does not match its job: {r.task} {r.fold} {r.role} {r.seed} vs {job}"
        assert job.evaluated <= MAX_EVAL
        fname = f"scores/{job.key}.npz"
        arrays = dict(codes=np.asarray(r.codes).astype(np.int64))
        if r.task == "t1":
            arrays["per_bill"] = np.asarray(r.per_bill, np.float64)
        else:
            arrays.update(scores=np.asarray(r.scores, np.float64), y=r.rows.y.to_numpy(np.float64),
                          cluster=r.rows.cluster.to_numpy().astype(np.int64))
        np.savez_compressed(self.dir / fname, **arrays)
        x = r.extra or {}
        rec = dict(key=job.key, cid=c.cid, task=c.task, cell=c.name, model=c.model, norm=c.norm, cell_role=c.role,
                   fold=job.fold, role=job.role, evaluated=job.evaluated, seed=job.seed, status="ok",
                   metric=MAIN[c.task], value=main_value(r), n_eval=int(len(r.codes)),
                   best_epoch=x.get("best_epoch"), epochs_run=x.get("epochs_run"), n_params=x.get("n_params"),
                   runtime_s=float(r.runtime_s), kind=r.kind, config_set=r.config_set, selection=r.selection,
                   sup=r.sup, protocol=r.protocol, tuned_on=list(x.get("tuned_on", [])), config_hash=cfg_hash,
                   source=source, quick=bool(quick), threads=int(torch.get_num_threads()),
                   new_hits=x.get("new_hits"), file=fname, written=time.strftime("%Y-%m-%d %H:%M:%S"))
        rec.update(extra or {})
        self._append(rec)
        return rec

    def put_failed(self, job: Job, err: BaseException, quick: bool) -> dict:
        c = job.cell
        rec = dict(key=job.key, cid=c.cid, task=c.task, cell=c.name, model=c.model, norm=c.norm, cell_role=c.role,
                   fold=job.fold, role=job.role, evaluated=job.evaluated, seed=job.seed, status="failed",
                   error=f"{type(err).__name__}: {err}"[:500], quick=bool(quick), file=None,
                   written=time.strftime("%Y-%m-%d %H:%M:%S"))
        self._append(rec)
        return rec

    def result(self, job: Job) -> EvalResult | None:
        """The stored EvalResult of a finished run (None if missing or failed)."""
        if not self.ok(job):
            return None
        rec = self.get(job)
        z = np.load(self.dir / rec["file"], allow_pickle=False)
        c = job.cell
        kw = dict(kind=rec["kind"], config_set=rec["config_set"], selection=rec["selection"], sup=rec["sup"],
                  seed=rec["seed"], runtime_s=rec["runtime_s"],
                  extra=dict(best_epoch=rec.get("best_epoch"), n_params=rec.get("n_params"), cell=c.name, norm=c.norm,
                             new_hits=rec.get("new_hits")))
        if c.task == "t1":
            return EvalResult("t1", job.fold, job.role, 0, "stream", c.name, z["codes"], per_bill=z["per_bill"], **kw)
        rows = pd.DataFrame(dict(code=z["codes"], y=z["y"], cluster=z["cluster"]))
        return EvalResult("t2", job.fold, job.role, 0, "plain", c.name, z["codes"], scores=z["scores"], rows=rows, **kw)


def main_value(r: EvalResult) -> float:
    """Recall@20 (Task 1) or AUROC (Task 2)."""
    return float(r.per_bill[:, 1].mean()) if r.task == "t1" else auroc(r.scores, r.rows.y.to_numpy())


# --- Guards ----------------------------------------------------------------------------------------------------------
def guard_data(d, fold: int, fit: str, norm: str) -> dict:
    """Every FoldData built here: supervision / evaluation Congresses exactly as the fold plan says, no Congress
    above 117, the evaluation Congress never in the fit Congresses, the right normaliser, and (rank map) mappers
    fitted on the fit Congresses only with allowlisted output names."""
    p = fold_plan(fold)
    sup = p["sup_val"] if fit == "val" else p["sup_refit"]
    ev = p["val"] if fit == "val" else p["test"]
    assert tuple(d.fit_congresses) == tuple(sup), f"fit Congresses {d.fit_congresses} != {sup}"
    assert tuple(d.congresses) == tuple(sup) + (ev,), f"Congresses {d.congresses}"
    assert ev not in d.fit_congresses and max(d.congresses) <= MAX_EVAL
    assert 118 not in d.congresses and 119 not in d.congresses
    assert max(d.title.fitted_on) <= max(d.fit_congresses)
    if "t1" in d.tasks:
        assert tuple(d.phi_fitted_on) == tuple(d.fit_congresses)
    if fold == GUARD_FOLD and fit == "val":
        assert ev == 115 and max(sup) == 114 and 115 not in sup, "the guard fold must fit 109-114 and validate on 115"
    assert getattr(d, "norm_mode", None) == norm, f"FoldData normaliser {getattr(d, 'norm_mode', None)} != {norm}"
    if norm != "z":
        for t in NODE_TYPES:
            assert d.stds[t].fitted_on == d.fit_congresses, f"{t} rank map fitted on {d.stds[t].fitted_on}"
            assert_allowed(d.stds[t].out_names)
        assert tuple(d.ind_from) == tuple(p["sup_val"]), "zero indicators must be frozen from the fold's sup_val"
        if d.phi_mapper is not None:
            assert d.phi_mapper.fitted_on == d.fit_congresses
    return dict(fold=fold, fit=fit, norm=norm, fit_congresses=list(d.fit_congresses), congresses=list(d.congresses))


# --- Single runs -------------------------------------------------------------------------------------------------------
def _val_run(job: Job, cfg, corpus):
    """Validation-only fit through rank_map.run_val (FROZEN config, fit 109..fold-2, early stop on fold-1)."""
    c = job.cell
    vr = RM.run_val(c.model, c.task, job.fold, c.norm, job.seed, cfg, corpus, log=None, config_set=CONFIG_SET)
    r = vr.result
    r.model = c.name
    m, _ = bconfig.model_config(c.model, c.task, "frozen")
    r.extra["tuned_on"] = list(getattr(m, "tuned_on", ()))
    r.extra["cell"] = c.name
    if not np.isfinite(main_value(r)):
        raise FloatingPointError("non-finite validation metric")
    return r, vr.fit


def _test_run(job: Job, best_epoch: int, cfg, corpus) -> EvalResult:
    """Refit on 109-116 for exactly E* epochs on a max_epochs horizon (train.run_model's refit), test on 117."""
    c = job.cell
    task, prot = c.task, PROTOCOL[c.task]
    p = fold_plan(FOLD)
    mcfg, tcfg = bconfig.model_config(c.model, task, "frozen")
    t_start = time.time()
    dr = train.fold_data(corpus, FOLD, "refit", 0, cfg, cfg.H, cfg.use_title, mcfg.phi_norm)
    assert getattr(dr, "norm_mode", None) == c.norm and max(dr.congresses) == FOLD
    max_epochs = 2 if dr.quick else tcfg.max_epochs
    fr = train.fit(c.model, task, mcfg, tcfg, dr, p["sup_refit"], None, FOLD, prot, stop_epoch=int(best_epoch),
                   horizon_epochs=max_epochs, seed=job.seed, log=None)
    tag = bconfig.selection_tag(getattr(mcfg, "tuned_on", ()), FOLD)
    common = dict(kind="learned_ref" if c.model == "pair_mlp" else "gnn", config_set=CONFIG_SET, seed=job.seed,
                  sup=f"{min(p['sup_refit'])}-{max(p['sup_refit'])}", selection=tag)
    if task == "t1":
        S = train.predict_t1(fr.model, dr, FOLD, phi_columns(prot))
        r = train.t1_result(c.name, S, dr, FOLD, FOLD, "test", prot, **common)
    else:
        r = train.t2_result(c.name, train.predict_t2(fr.model, dr, FOLD), dr, FOLD, FOLD, "test", **common)
    r.runtime_s = time.time() - t_start
    r.extra = dict(best_epoch=int(best_epoch), stop_epoch=int(best_epoch), horizon_epochs=int(max_epochs),
                   epochs_run=int(fr.epochs_run), n_params=RM.n_params(fr.model), norm=c.norm, base_model=c.model,
                   tuned_on=list(getattr(mcfg, "tuned_on", ())), model_cfg=bconfig.config_dict(mcfg),
                   train_cfg=bconfig.config_dict(tcfg))
    if getattr(r, "new_hits", None) is not None:
        r.extra["new_hits"] = r.new_hits
    if not np.isfinite(main_value(r)):
        raise FloatingPointError("non-finite test metric")
    return r


def tab_results(data, fold: int, role: str, seed: int) -> dict:
    """TabGBDT / TabLogReg (heuristics.t2_tabular, baseline settings) on the rank-mapped x_b of `data` (incl. the zero
    indicators), fitted on data.fit_congresses, scored on its evaluation Congress. Returns {cell name: EvalResult}."""
    from baselines.models.heuristics import t2_tabular
    assert getattr(data, "norm_mode", None) == "rm"
    sup = list(data.fit_congresses)
    ev = [k for k in data.congresses if k not in sup]
    assert len(ev) == 1
    ev = ev[0]
    Xtr = np.vstack([data.graphs[k]["tbill"].x.numpy()[data.t2[k]["tb"]] for k in sup]).astype(np.float32)
    ytr = np.concatenate([data.t2[k]["y"] for k in sup])
    Xev = data.graphs[ev]["tbill"].x.numpy()[data.t2[ev]["tb"]].astype(np.float32)
    ts = time.time()
    sc = t2_tabular(Xtr, ytr, Xev, seed)
    secs = time.time() - ts
    out = {}
    for name, s in sc.items():
        r = train.t2_result(f"{name}__rm", s, data, ev, fold, role, kind="learned_ref", config_set=CONFIG_SET,
                            sup=f"{min(sup)}-{max(sup)}", seed=seed, selection="clean")
        r.runtime_s = secs
        r.extra = dict(norm="rm", base_model=name, x_dim=int(Xtr.shape[1]), tuned_on=[])
        out[f"{name}__rm"] = r
    return out


def _line(rec: dict) -> str:
    if rec["status"] != "ok":
        return f"{rec['task']} {rec['cell']:16s} fold {rec['fold']} {rec['role']:4s} seed {rec['seed']}: FAILED {rec.get('error', '')}"[:200]
    e = f"E*={rec['best_epoch']:>2}" if rec.get("best_epoch") is not None else "     "
    p = f"{rec['n_params']:>9,} params" if rec.get("n_params") else ""
    return (f"{rec['task']} {rec['cell']:16s} fold {rec['fold']} {rec['role']:4s} seed {rec['seed']}: {rec['metric']} "
            f"{rec['value']:.4f}  {e}  {p}  {rec['runtime_s']:5.0f}s  [{rec['source']}]")


# --- Reuse of 06 -----------------------------------------------------------------------------------------------------
def reuse_06(jobs: list[Job], cfg, store: Store, rm_dir: Path, log=print) -> int:
    """Copy 06's finished validation runs (fold 117, seeds 0-2, same model and normaliser) into the store after
    asserting identical config hashes (FROZEN model + train config, normaliser, H, title flag, quick flag)."""
    done06 = RM.load_done(Path(rm_dir) / "runs.jsonl")
    n = 0
    for j in jobs:
        c = j.cell
        if not c.trained or j.fold != FOLD or j.role != "val" or store.ok(j):
            continue
        rec = done06.get(RM.job_key(FOLD, c.task, c.model, c.norm, j.seed))
        if rec is None or bool(rec.get("quick")) != bool(cfg.quick):
            continue
        if rec.get("sig") != RM.job_sig(c.task, c.model, c.norm, cfg):
            continue                            # stale 06 run (config or rank-map constants changed): train again
        r = RM.load_result(rm_dir, rec)         # 06's own pickles (local, trusted)
        h06 = config_hash(c, cfg.H, cfg.use_title, bool(rec.get("quick")), r.extra["model_cfg"], r.extra["train_cfg"])
        h08 = config_hash(c, cfg.H, cfg.use_title, cfg.quick)
        assert h06 == h08, f"06 run {rec['key']} was trained with another config than 08 declares ({c.cid})"
        assert r.extra.get("norm") == c.norm and int(r.seed) == j.seed and r.role == "val" and int(r.fold) == FOLD
        r.model = c.name
        r.extra["tuned_on"] = list(r.extra.get("model_cfg", {}).get("tuned_on", []))
        out = store.put(j, r, source="06", cfg_hash=h08, quick=cfg.quick,
                        extra=dict(best_epoch=int(rec["best_epoch"]), n_params=int(rec["n_params"])))
        assert abs(out["value"] - float(rec["val"])) < 1e-12
        n += 1
    if log and n:
        log(f"reused {n} validation runs of notebook 06 (identical config hashes)")
    return n


# --- Groups --------------------------------------------------------------------------------------------------------------
def run_group(norm: str, fold: int, fit: str, jobs: list[Job], cfg, corpus, store: Store, log=print,
              on_data=None, on_refs_done=None, after=None, after_needed=None) -> dict:
    """Run the unfinished jobs of one (normaliser, fold, fit) inside one use_normalizer context and one FoldData.
    References run first; on_refs_done() is called once they are finished (the reproduction stop rule).
    after(data, fits) runs inside the context (fits: {key: FitResult} trained in this session)."""
    todo = [j for j in jobs if not store.done(j)]
    want_after = after is not None and (after_needed is None or after_needed())
    if not todo and not want_after:
        if on_refs_done:
            on_refs_done()
        return {}
    fits = {}
    with RM.use_normalizer(norm):
        t = time.time()
        data = train.fold_data(corpus, fold, fit, 0, cfg)
        info = guard_data(data, fold, fit, norm)
        if log:
            log(f"[{norm} | fold {fold} {fit}] FoldData fit {info['fit_congresses'][0]}-{info['fit_congresses'][-1]}, "
                f"evaluate {info['congresses'][-1]}: built in {time.time() - t:.0f}s; {len(todo)} runs to do")
        if on_data:
            on_data(data)
        refs_called = False
        tab_cache: dict = {}
        n_failed = 0
        for j in todo:
            if on_refs_done and not refs_called and j.cell.role != "reference":
                on_refs_done()
                refs_called = True
            c = j.cell
            try:
                fitres = None
                if not c.trained:
                    if j.seed not in tab_cache:
                        tab_cache[j.seed] = tab_results(data, j.fold, j.role, j.seed)
                    r = tab_cache[j.seed][c.name]
                elif j.role == "val":
                    r, fitres = _val_run(j, cfg, corpus)
                else:
                    E = store.get(Job(c, FOLD, "val", j.seed))
                    assert E and E["status"] == "ok", f"no fold-117 validation E* for {c.cid} seed {j.seed}"
                    r = _test_run(j, int(E["best_epoch"]), cfg, corpus)
            except (AssertionError, TimeoutError, KeyboardInterrupt):
                raise
            except Exception as e:          # noqa: BLE001 - a training failure is recorded as FAILED, never hidden
                rec = store.put_failed(j, e, cfg.quick)
                if log:
                    log(_line(rec))
                n_failed += 1
                if n_failed >= MAX_FAILED_PER_GROUP:
                    raise RuntimeError(f"{n_failed} failed runs in the ({norm}, fold {fold}, {fit}) group: this looks "
                                       f"like a bug, not a training failure; last error {rec['error']}") from e
                continue
            rec = store.put(j, r, source="session", cfg_hash=config_hash(c, cfg.H, cfg.use_title, cfg.quick),
                            quick=cfg.quick)
            if fitres is not None and j.seed == 0 and c.norm == "rm" and c.name.endswith("_F1__rm"):
                fits[j.key] = fitres              # kept for the perturbation test of the combination cells
            if log:
                log(_line(rec))
        if on_refs_done and not refs_called:
            on_refs_done()
        if want_after:
            after(data, fits)
    return fits


def perturbation_hook(cells: list[Cell], cfg, corpus, path: Path, log=print):
    """(after, needed) for the (rm, fold 117) group: the perturbation test (threads = 1, val 116) of the combination
    cells gym_t*_F1__rm, which no earlier notebook tested. Reuses the seed-0 validation fit of this session or fits
    one. Results go to checks_08.json; raises if scores change when post-cutoff events move."""
    targets = [c for c in cells if c.active and c.name.endswith("_F1__rm")]
    path = Path(path)

    def load():
        return json.loads(path.read_text()) if path.exists() else {}

    def needed():
        have = load()
        return any(f"perturbation {c.cid}" not in have for c in targets)

    def after(data, fits):
        have = load()
        p = fold_plan(FOLD)
        for c in targets:
            k = f"perturbation {c.cid}"
            if k in have:
                continue
            f = fits.get(run_key(c, FOLD, "val", 0))
            if f is None:
                mcfg, tcfg = bconfig.model_config(c.model, c.task, "frozen")
                f = train.fit(c.model, c.task, mcfg, tcfg, data, p["sup_val"], p["val"], FOLD, PROTOCOL[c.task], seed=0,
                              log=None)
            old = torch.get_num_threads()
            torch.set_num_threads(1)
            try:
                res = RM.perturbation_test(f.model, data, corpus, p["val"], c.task, PROTOCOL[c.task])
            finally:
                torch.set_num_threads(old)
            ok = bool(all(r["ok"] for r in res))
            have[k] = dict(check="perturbation", cell=c.name, task=c.task, protocol=PROTOCOL[c.task], congress=p["val"],
                           days=[r["day"] for r in res], bills=int(sum(r["bills"] for r in res)), ok=ok)
            path.write_text(json.dumps(have, indent=1))
            assert ok, f"perturbation test failed for {c.cid}"
            if log:
                log(f"perturbation test {c.cid} (val {p['val']}, threads 1): ok on {have[k]['bills']} bills")

    return after, needed


def param_counts_hook(path: Path, tasks=("t1", "t2"), names=("pair_mlp", "hetero_sage", "rgcn", "lightgcn")):
    """on_data hook: parameter counts of the cached baselines (FROZEN configs, built on the meta device)."""
    from baselines.models import build_model

    def on_data(data):
        if Path(path).exists():
            return
        out = {}
        for t in tasks:
            meta = GG.task_meta(data, t)
            out[t] = {}
            for n in names:
                try:
                    m, _ = bconfig.model_config(n, t, "frozen")
                    with torch.device("meta"):
                        out[t][n] = int(sum(p.numel() for p in build_model(n, m, meta).parameters()))
                except Exception:          # noqa: BLE001 - descriptive only
                    out[t][n] = None
        Path(path).write_text(json.dumps(out, indent=1))

    return on_data


# --- Phases ------------------------------------------------------------------------------------------------------------
def run_phase1(cells: list[Cell], cfg, corpus, store: Store, d: dict, cached: pd.DataFrame, log=print,
               seeds=SEEDS, extra=EXTRA_T2_SEEDS) -> list[Job]:
    """Phase 1 (validation only): reuse 06, then the groups (z, 117), (rm, 117), (z, 116), (rm, 116). The
    reproduction stop rule runs as soon as the fold-117 references are done."""
    assert not cfg.locked_118, "locked_118 must stay False"
    jobs = phase1_jobs(cells, seeds, extra)
    reuse_06(jobs, cfg, store, d["rm"], log)
    after, needed = perturbation_hook(cells, cfg, corpus, Path(d["out"]) / "checks_08.json", log)
    refs = [c for c in cells if c.role == "reference"]

    def repro():
        tab = reproduction_table(store, refs, cached, seeds, cfg.quick)
        check_reproduction(tab, cfg.quick)

    for norm, fold in (("z", FOLD), ("rm", FOLD), ("z", GUARD_FOLD), ("rm", GUARD_FOLD)):
        gj = [j for j in jobs if j.cell.norm == norm and j.fold == fold]
        if not gj:
            continue
        run_group(norm, fold, "val", gj, cfg, corpus, store, log,
                  on_data=param_counts_hook(Path(d["out"]) / "param_counts.json") if (norm, fold) == ("z", FOLD) else None,
                  on_refs_done=repro if (norm, fold) == ("z", FOLD) else None,
                  after=after if (norm, fold) == ("rm", FOLD) else None,
                  after_needed=needed if (norm, fold) == ("rm", FOLD) else None)
    return jobs


def run_phase2(cells: list[Cell], cfg, corpus, store: Store, d: dict, log=print, seeds=SEEDS,
               extra=EXTRA_T2_SEEDS) -> list[Job]:
    """Phase 2 (test 117, once): only after SELECTION.json exists and the validation hash matches."""
    check_selection(d["out"], store, cells, seeds, extra)
    assert not cfg.locked_118
    jobs = phase2_jobs(cells, seeds)
    for norm in ("z", "rm"):
        gj = [j for j in jobs if j.cell.norm == norm]
        if gj:
            run_group(norm, FOLD, "refit", gj, cfg, corpus, store, log)
    return jobs


# --- Cached references, reproduction, population -------------------------------------------------------------------
def cached_frame() -> pd.DataFrame:
    """Cached fold-117 rows (baselines reference + round-1 lineage_memory and coalition_cascade), val and test."""
    d = pd.concat([pd.read_csv(f) for f in CACHED_FILES if f.exists()], ignore_index=True)
    return d[(d.fold == FOLD) & (d.t0 == 0)]


def _cached(cached: pd.DataFrame, task: str, model: str, role: str) -> pd.DataFrame:
    return cached[(cached.task == task) & (cached.model == model) & (cached.role == role)
                  & (cached.metric == MAIN[task]) & (cached.protocol == PROTOCOL[task])]


def reproduction_table(store: Store, refs: list[Cell], cached: pd.DataFrame, seeds=SEEDS, quick: bool = False,
                       role: str = "val") -> pd.DataFrame:
    """In-session reference runs vs the cached values, per seed (fold 117)."""
    rows = []
    for c in refs:
        cd = _cached(cached, c.task, CACHED_REFERENCE[c.task], role)
        cv = {int(s): float(v) for s, v in zip(cd.seed, cd.value)}
        for s in seeds:
            rec = store.get(Job(c, FOLD, role, s))
            if not rec or rec["status"] != "ok":
                continue
            v, w = rec["value"], cv.get(int(s), np.nan)
            diff = v - w
            flag = "quick run" if quick else ("no cached value" if not np.isfinite(w) else
                                              ("STOP > 0.005" if abs(diff) > REPRO_STOP else
                                               ("WARN > 0.002" if abs(diff) > REPRO_WARN else "")))
            rows.append(dict(task=c.task, reference=c.name, role=role, seed=s, session=v, cached=w, diff=diff,
                             n_eval=rec["n_eval"], n_eval_cached=int(cd.n_eval.iloc[0]) if len(cd) else None,
                             source=rec["source"], flag=flag))
    return pd.DataFrame(rows)


def check_reproduction(tab: pd.DataFrame, quick: bool = False) -> None:
    """Warn if an in-session reference seed differs from its cached validation value by > 0.002; stop if > 0.005."""
    if quick or tab.empty:
        return
    for _, r in tab.iterrows():
        if r.flag.startswith("WARN"):
            print(f"warning: {r.task} {r.reference} seed {r.seed}: session {r.session:.4f} vs cached {r.cached:.4f} "
                  f"({r['diff']:+.4f} > {REPRO_WARN})")
    bad = tab[tab.flag.str.startswith("STOP")]
    if len(bad):
        raise RuntimeError(f"in-session reference differs from the cached run by more than {REPRO_STOP}: "
                           f"{bad[['task', 'reference', 'seed', 'session', 'cached', 'diff']].to_dict('records')}")


def results_of(store: Store, jobs: list[Job]) -> list[EvalResult]:
    return [r for r in (store.result(j) for j in jobs) if r is not None]


def population_check(store: Store, jobs: list[Job], cells: list[Cell], cached: pd.DataFrame,
                     quick: bool = False) -> pd.DataFrame:
    """Every result of a (task, fold, role) scores exactly the in-session reference's bills (np.array_equal, element
    by element), and on fold 117 n_eval equals the cached reference n_eval (t1 val 5391). Raises otherwise."""
    refs = {c.task: c for c in cells if c.role == "reference"}
    out = []
    units = sorted({(j.cell.task, j.fold, j.role) for j in jobs})
    for task, fold, role in units:
        ref_job = next((j for j in jobs if j.cell == refs[task] and j.fold == fold and j.role == role and store.ok(j)), None)
        if ref_job is None:
            continue
        rc = store.result(ref_job).codes
        n = 0
        for j in jobs:
            if j.cell.task == task and j.fold == fold and j.role == role and store.ok(j):
                codes = store.result(j).codes
                assert np.array_equal(codes, rc), f"evaluation population of {j.cell.cid} ({fold} {role}) differs"
                n += 1
        nc = None
        if fold == FOLD:
            cd = _cached(cached, task, CACHED_REFERENCE[task], role)
            nc = int(cd.n_eval.iloc[0]) if len(cd) else None
            if not quick and nc is not None:
                assert len(rc) == nc, f"{task} {role}: n_eval {len(rc)} != cached {nc}"
        out.append(dict(task=task, fold=fold, role=role, evaluated=fold - 1 if role == "val" else fold, results=n,
                        n_eval=len(rc), n_eval_cached=nc, identical_codes=True))
    return pd.DataFrame(out)


# --- Validation frame, decision, selection ---------------------------------------------------------------------------
VAL_COLS = ["task", "cell", "model", "norm", "cell_role", "fold", "role", "evaluated", "seed", "status", "metric",
            "value", "n_eval", "best_epoch", "n_params", "runtime_s", "selection", "tuned_on", "eval_selection",
            "config_hash", "source"]


def val_frame(store: Store, jobs: list[Job]) -> pd.DataFrame:
    """One row per phase-1 job (role == 'val'), from the store records; deterministic order and content."""
    rows = []
    for j in jobs:
        assert j.role == "val"
        rec = store.get(j)
        if rec is None:
            continue
        r = {k: rec.get(k) for k in VAL_COLS if k not in ("tuned_on", "eval_selection")}
        tuned = tuple(rec.get("tuned_on") or ())
        r["tuned_on"] = "-".join(str(x) for x in tuned)
        r["eval_selection"] = bconfig.selection_tag(tuned, j.evaluated) if rec["status"] == "ok" else ""
        rows.append(r)
    df = pd.DataFrame(rows, columns=VAL_COLS)
    return df.sort_values(["task", "cell", "fold", "seed"], kind="stable").reset_index(drop=True)


def _seed_values(v: pd.DataFrame, task: str, cell: str, fold: int) -> dict:
    g = v[(v.task == task) & (v.cell == cell) & (v.fold == fold) & (v.status == "ok")]
    return {int(s): float(x) for s, x in zip(g.seed, g.value)}


def _paired_d(a: dict, b: dict, seeds) -> float | None:
    if not all(s in a and s in b for s in seeds):
        return None
    return float(np.mean([a[s] - b[s] for s in seeds]))


def decide(val_df: pd.DataFrame, cells: list[Cell], paired_val: pd.DataFrame | None = None, seeds=SEEDS,
           extra=EXTRA_T2_SEEDS) -> dict:
    """Decision per cell from VALIDATION rows only (asserted). Returns the SELECTION dict (without the hash)."""
    assert len(val_df) and (val_df.role == "val").all(), "the decision code may only see validation rows"
    assert "test" not in set(val_df.role)
    seeds, s5 = tuple(seeds), tuple(seeds) + tuple(extra)
    out = dict(rule=RULE, d_tol=D_TOL, mde=D_MDE, seeds=list(seeds), seeds_t2_5=list(s5), n_candidates=N_CANDIDATES,
               fold=FOLD, guard_fold=GUARD_FOLD, tasks={})
    order = [c.name for c in cells]
    for task in ("t1", "t2"):
        tol = D_TOL[task]
        ref = next(c for c in cells if c.task == task and c.role == "reference")
        R116, R115 = _seed_values(val_df, task, ref.name, FOLD), _seed_values(val_df, task, ref.name, GUARD_FOLD)
        tcells = {}
        for c in [c for c in cells if c.task == task]:
            v116, v115 = _seed_values(val_df, task, c.name, FOLD), _seed_values(val_df, task, c.name, GUARD_FOLD)
            g = val_df[(val_df.task == task) & (val_df.cell == c.name)]
            failed = bool((g.status == "failed").any())
            npar = g[(g.status == "ok") & (g.fold == FOLD)].n_params.dropna()
            e = dict(cell=c.name, model=c.model, norm=c.norm, role=c.role, idea=c.idea, label=c.label, status=c.status,
                     adoptable=c.adoptable, n_params=int(npar.iloc[0]) if len(npar) else None,
                     seeds116=sorted(v116), mean116=_mean(v116, seeds), sd116=_sd(v116, seeds),
                     mean116_5seed=_mean(v116, s5) if task == "t2" else None, seeds115=sorted(v115),
                     mean115=_mean(v115, seeds), sd115=_sd(v115, seeds), ref_mean116=_mean(R116, seeds),
                     ref_mean115=_mean(R115, seeds), d116=None, d115=None, d116_5seed=None)
            if c.role != "reference":
                e["d116"] = _paired_d(v116, R116, seeds)
                e["d115"] = _paired_d(v115, R115, seeds)
                if task == "t2":
                    e["d116_5seed"] = _paired_d(v116, R116, s5)
            if paired_val is not None and len(paired_val) and c.role != "reference":
                pr = paired_val[(paired_val.task == task) & (paired_val.model == c.name) & (paired_val.vs == ref.name)]
                if len(pr):
                    e["real_val116"] = bool(pr.real.iloc[0])
                    e["real_val116_diff"] = float(pr.diff_mean.iloc[0])
            if c.role == "reference":
                e["decision"] = "reference"
            elif c.status == "dropped":
                e["decision"] = "DROPPED (identical to F1)"
            elif c.role == "descriptive":
                e["decision"] = "descriptive" if not failed else "descriptive (FAILED)"
            elif failed or e["d116"] is None or e["d115"] is None or (task == "t2" and e["d116_5seed"] is None):
                e["decision"] = "FAILED"
            else:
                g116 = e["d116"] > tol + FP_EPS
                ok115 = e["d115"] > FP_EPS
                ok5 = task != "t2" or e["d116_5seed"] > tol + FP_EPS
                e["decision"] = "ADOPT" if (g116 and ok115 and ok5) else ("PROMISING" if g116 else "NOT BETTER")
            tcells[c.name] = e
        adopt = [n for n, e in tcells.items() if e["decision"] == "ADOPT"]
        winner = None
        if adopt:
            best = max(tcells[n]["d116"] for n in adopt)
            near = [n for n in adopt if best - tcells[n]["d116"] <= tol]
            winner = min(near, key=lambda n: (tcells[n]["n_params"] or 10 ** 12, order.index(n)))
        out["tasks"][task] = dict(reference=ref.name, metric=MAIN[task], d_tol=tol, ref_mean116=_mean(R116, seeds),
                                  ref_mean116_5seed=_mean(R116, s5) if task == "t2" else None,
                                  ref_mean115=_mean(R115, seeds), n_candidates=N_CANDIDATES,
                                  n_candidates_run=sum(e["adoptable"] and e["status"] == "declared" for e in tcells.values()),
                                  cells=tcells, winner=winner,
                                  winner_note=("reference stays (no ADOPT cell)" if winner is None else
                                               f"{winner}: largest d116 among ADOPT cells (ties within D_TOL -> fewer params)"))
    return out


def _mean(v: dict, seeds) -> float | None:
    x = [v[s] for s in seeds if s in v]
    return float(np.mean(x)) if len(x) == len(tuple(seeds)) else None


def _sd(v: dict, seeds) -> float | None:
    x = [v[s] for s in seeds if s in v]
    return float(np.std(x, ddof=1)) if len(x) == len(tuple(seeds)) and len(x) > 1 else None


def _sha256(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def assert_phase1_complete(store: Store, jobs: list[Job]) -> None:
    """Every phase-1 job has a record (ok or failed) before SELECTION.json may be written: a selection frozen on a
    partial grid would mark the missing runs FAILED forever (and a later completion would break its hash)."""
    missing = [f"{j.cell.cid} fold {j.fold} seed {j.seed}" for j in jobs if j.role == "val" and store.get(j) is None]
    assert not missing, f"{len(missing)} phase-1 runs have no record; finish phase 1 before selecting: {missing[:10]}"


def freeze_selection(out_dir: Path, val_df: pd.DataFrame, selection: dict) -> dict:
    """Write val_runs.csv and SELECTION.json (decisions, statistics, winner, sha256 of val_runs.csv, timestamp) BEFORE
    any refit. If SELECTION.json already exists it is never rewritten: the validation results must hash to the
    recorded value (raises otherwise), and the frozen selection is returned."""
    out_dir = Path(out_dir)
    sel_path, val_path = out_dir / "SELECTION.json", out_dir / "val_runs.csv"
    text = val_df.to_csv(index=False)
    h = _sha256(text.encode())
    if sel_path.exists():
        old = json.loads(sel_path.read_text())
        if old["val_results_sha256"] != h:
            raise RuntimeError("SELECTION.json is frozen, but the validation results changed since it was written "
                               "(a run was added or retried). Move SELECTION.json away only if no test run exists.")
        if not val_path.exists() or _sha256(val_path.read_bytes()) != h:
            val_path.write_bytes(text.encode())
        return old
    test_recs = [r for r in Store(out_dir).recs.values() if r.get("role") == "test"]
    assert not test_recs, "test runs exist without a SELECTION.json: refusing to select after test"
    val_path.write_bytes(text.encode())
    assert _sha256(val_path.read_bytes()) == h
    sel = dict(selection, val_results_file=val_path.name, val_results_sha256=h,
               written=time.strftime("%Y-%m-%d %H:%M:%S"),
               note="written before any refit / test code ran; phase 2 asserts this file and its hash")
    sel_path.write_text(json.dumps(sel, indent=1, default=float))
    return sel


def check_selection(out_dir: Path, store: Store, cells: list[Cell], seeds=SEEDS, extra=EXTRA_T2_SEEDS) -> dict:
    """Phase-2 gate: SELECTION.json exists, val_runs.csv hashes to its recorded sha256, and the validation results
    recomputed from the run store hash to the same value."""
    out_dir = Path(out_dir)
    sel_path, val_path = out_dir / "SELECTION.json", out_dir / "val_runs.csv"
    assert sel_path.exists(), "SELECTION.json missing: phase 2 (refit / test) may only run after the selection"
    sel = json.loads(sel_path.read_text())
    assert val_path.exists() and _sha256(val_path.read_bytes()) == sel["val_results_sha256"], \
        "val_runs.csv does not match the hash recorded in SELECTION.json"
    fresh = val_frame(store, phase1_jobs(cells, seeds, extra)).to_csv(index=False)
    assert _sha256(fresh.encode()) == sel["val_results_sha256"], "the run store's validation results changed after selection"
    return sel


def selection_table(sel: dict) -> pd.DataFrame:
    rows = []
    for task, td in sel["tasks"].items():
        for n, e in td["cells"].items():
            rows.append({"task": task, "cell": n, "role": e["role"], "params": e["n_params"],
                         "val116 mean": e["mean116"], "val116 sd": e["sd116"], "d116": e["d116"],
                         "d116 5-seed": e.get("d116_5seed"), "val115 mean": e["mean115"], "d115": e["d115"],
                         "real (val116)": e.get("real_val116"), "decision": e["decision"]
                         + (" - WINNER" if td["winner"] == n else "")})
    return pd.DataFrame(rows).set_index(["task", "cell"])


# --- Paired differences -----------------------------------------------------------------------------------------------
def paired_table(store: Store, cells: list[Cell], corpus, units=(("val", FOLD), ("val", GUARD_FOLD), ("test", FOLD)),
                 seeds=SEEDS, B: int = 500) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Sponsor-clustered paired bootstrap per seed of every non-reference cell vs the in-session reference (and the
    combination F1 + rank map vs F1), aggregated over seeds with report.paired_seed_summary ('real' flag).
    Returns (summary with a role column, per-seed rows)."""
    per = []
    for task in ("t1", "t2"):
        ref = next(c for c in cells if c.task == task and c.role == "reference")
        byname = {c.name: c for c in cells if c.task == task}
        pairs = [(c, ref) for c in cells if c.task == task and c.role != "reference" and c.active]
        f1, f1rm = byname.get(f"gym_{task}_F1"), byname.get(f"gym_{task}_F1__rm")
        if f1 and f1rm and f1.active and f1rm.active:
            pairs.append((f1rm, f1))
        for role, fold in units:
            for a_c, b_c in pairs:
                for s in seeds:
                    a, b = store.result(Job(a_c, fold, role, s)), store.result(Job(b_c, fold, role, s))
                    if a is None or b is None or not np.array_equal(a.codes, b.codes):
                        continue
                    d = paired_vs(a, b, corpus, B=B)
                    real1 = abs(d["diff"]) >= D_MDE[task] and (d["ci_low"] > 0 or d["ci_high"] < 0)
                    per.append(dict(fold=fold, role=role, task=task, t0=0, protocol=PROTOCOL[task], model=a_c.name,
                                    vs=b_c.name, seed=s, metric=d["metric"], diff=d["diff"], ci_low=d["ci_low"],
                                    ci_high=d["ci_high"], mde=D_MDE[task], real=real1))
    per = pd.DataFrame(per)
    if per.empty:
        return pd.DataFrame(), per
    parts = []
    for role, g in per.groupby("role", sort=False):
        s = report.paired_seed_summary(g.drop(columns="role"))
        s.insert(1, "role", role)
        parts.append(s)
    return pd.concat(parts, ignore_index=True), per


# --- Results frame ------------------------------------------------------------------------------------------------------
def results_table(results: list[EvalResult], corpus) -> pd.DataFrame:
    """report.results_frame (baseline row schema, 95% sponsor-clustered CIs); asserts no Congress above 117."""
    df = report.results_frame(results, corpus)
    ev = np.where(df.role == "val", df.fold - 1, df.fold)
    assert (ev <= MAX_EVAL).all(), "a scored row uses Congress 118"
    assert set(df.config_set) <= {CONFIG_SET}
    return df


def compact_table(df: pd.DataFrame, cells: list[Cell], sel: dict | None) -> pd.DataFrame:
    """Per task / cell: val116 (3 seeds), val115, test117 mean +- sd of the headline metric, and the decision."""
    rows = []
    for c in cells:
        if not c.active:
            continue
        g = df[(df.task == c.task) & (df.model == c.name) & (df.metric == MAIN[c.task])]

        def cell(fold, role, seeds=SEEDS, g=g):
            x = g[(g.fold == fold) & (g.role == role) & (g.seed.isin(list(seeds)))].value
            return f"{x.mean():.4f} +- {x.std():.4f}" if len(x) > 1 else (f"{x.mean():.4f}" if len(x) else "-")

        dec = ((sel or {}).get("tasks", {}).get(c.task, {}).get("cells", {}).get(c.name, {}).get("decision", ""))
        rows.append({"task": c.task, "cell": c.label, "role": c.role, "val116 (3 seeds)": cell(FOLD, "val"),
                     "val115": cell(GUARD_FOLD, "val"), "test117": cell(FOLD, "test"), "decision": dec})
    return pd.DataFrame(rows).set_index(["task", "cell"])


# --- README section ------------------------------------------------------------------------------------------------------
R2_START, R2_END = "<!-- round2:start -->", "<!-- round2:end -->"


def gg_findings(gg_dir: Path) -> list[str]:
    """One sentence per task: the best-ranked value of every GraphGym dimension (from rank_distribution_*.csv)."""
    out = []
    for t in ("t1", "t2"):
        p = Path(gg_dir) / f"rank_distribution_{t}.csv"
        if not p.exists():
            continue
        d = pd.read_csv(p)
        d = d[d.mean_rank.notna()]
        parts = []
        for dim, g in d.groupby("dim", sort=False):
            b = g.loc[g.mean_rank.idxmin()]
            parts.append(f"{dim} {b.value} (mean rank {b.mean_rank:.2f}, rank 1 in {100 * b.share_rank1:.0f}% of "
                         f"{int(b.n_groups)} groups)")
        out.append(f"{t}: " + "; ".join(parts) + ".")
    return out


def rm_findings(rm_dir: Path) -> list[str]:
    p = Path(rm_dir) / "diagnostics.csv"
    if not p.exists():
        return []
    d = pd.read_csv(p)
    out = []
    for t, g in d.groupby("node_type", sort=False):
        r = g[g.cls == "rank"]
        out.append(f"{t}: {len(g)} columns, {len(r)} rank-mapped (mean |skew| {r.sup_skew.abs().mean():.2f}, mean "
                   f"zero share {r.sup_zero_share.mean():.2f}), {int(g.indicator.sum())} zero indicators, mean share "
                   f"of val-116 rows clipped at the supervision range {100 * r.val_clipped.mean():.2f}%.")
    return out


def readme_section(lb: dict, sel: dict, compact: pd.DataFrame, d: dict, minutes: float | None) -> str:
    """The 'Round 2' README section; every number comes from the saved files (leaderboard, SELECTION.json,
    results.csv, rank distributions, diagnostics)."""
    L = [R2_START, "## Round 2", "",
         "Two ideas from the lectures, tested with the round-1 protocol plus a stricter selection. Idea 1 (notebook 07, "
         "GraphGym design space, lecture 19) searched 9 design dimensions of a generalised heterogeneous GNN with a "
         "controlled random search on val 116, seed 100, at the parameter budget of HeteroSAGE. Idea 2 (notebook 06, "
         "rank map, lecture 16) replaced the z-scoring of numeric node and pair features with an empirical-CDF map to "
         "a normal, fitted on the supervision Congresses only. Notebook 08 confirmed 5 pre-declared candidates per "
         "task (the rank map on the reference, gym_ref, the consensus design F1, the best screened design F2, and F1 + "
         "rank map) on fresh seeds 0-2 (t2 also 3-4) against an in-session rerun of the reference (t1 lineage_g3, "
         "t2 R-GCN), added the val-115 guard (fold 116: fit 109-114), wrote SELECTION.json, and only then refitted "
         "and tested once on 117.", ""]
    L += ["### Headlines", ""] + [f"- {lb['headlines'][t]}" for t in ("t1", "t2")] + [""]
    L += ["### Decisions (validation only; test shown, never used)", "", LB.to_markdown(compact.reset_index()), ""]
    for t in ("t1", "t2"):
        td = sel["tasks"][t]
        L.append(f"- {t}: {td['n_candidates_run']} of {td['n_candidates']} declared candidates ran; winner: "
                 f"{td['winner'] or 'none, the reference stays'}.")
    L.append("")
    g = gg_findings(d["gg"])
    if g:
        L += ["### GraphGym rank distributions (07, best value per dimension)", ""] + [f"- {x}" for x in g] + [""]
    r = rm_findings(d["rm"])
    if r:
        L += ["### Rank-map diagnostics (06)", ""] + [f"- {x}" for x in r] + [""]
    L += ["Full tables: `results/round2_final/leaderboard.md` (both tasks, rules, reproduction gap, supporting tables)."
          + (f" Notebook 08 wall time: {minutes:.0f} min." if minutes else ""), "", R2_END]
    return "\n".join(L)


def write_readme(section: str, path: Path = README) -> None:
    """Replace the round-2 section of the README (between the markers) or append it."""
    text = Path(path).read_text()
    if R2_START in text and R2_END in text:
        a, rest = text.split(R2_START, 1)
        _, b = rest.split(R2_END, 1)
        text = a + section + b
    else:
        text = text.rstrip("\n") + "\n\n" + section + "\n"
    Path(path).write_text(text)


# --- Baseline test suite -------------------------------------------------------------------------------------------------
def run_test_suite(timeout_s: int = 3600) -> dict:
    """python -m pytest -q tools/baselines_notebook/tests (shows that baselines/ is untouched)."""
    t = time.time()
    try:
        p = subprocess.run([sys.executable, "-m", "pytest", "-q", "tools/baselines_notebook/tests"], cwd=REPO,
                           capture_output=True, text=True, timeout=timeout_s)
    except subprocess.TimeoutExpired:
        return dict(returncode=None, tail="timeout", seconds=round(time.time() - t), available=True)
    tail = "\n".join((p.stdout + p.stderr).strip().splitlines()[-6:])
    return dict(returncode=p.returncode, tail=tail, seconds=round(time.time() - t),
                available="No module named pytest" not in (p.stdout + p.stderr))
