"""Leaderboard of the improvement rounds: one table per task, built only from saved files.

Reads (every file is optional except the cached baselines; a missing file is skipped with a note):
- notebooks/baselines_results/reference_fold117_3seeds/results.csv (cached baselines, 3 seeds);
- notebooks/improvements/registry.json and the round-1 results.csv files it lists (ideas 01-05);
- results/round2_final/: results.csv (val 116 = fold 117, val 115 = fold 116, test 117), SELECTION.json
  (decisions, parameter counts, the paired 'real' flag on validation), paired.csv, param_counts.json;
- results/rank_map/results.csv (fallback for the rank-map rows before 08 has run) and diagnostics.csv;
- results/graphgym_design/rank_distribution_t1.csv / _t2.csv.

Writes leaderboard_t1.csv, leaderboard_t2.csv and leaderboard.md (headline sentence per task, the two tables,
the footer with the rules and the cached-vs-in-session reproduction gap, and three supporting tables: the
GraphGym rank distribution, the rank-map column diagnostics and every idea so far). Nothing here trains or loads
the corpus, so it runs in a second:

    cd notebooks && python -m improvements.leaderboard [--out DIR] [--no-write]

Validation decides. Test 117 numbers are printed for every pre-declared cell but enter no rule.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
IMP = REPO / "notebooks" / "improvements"
REF_CSV = REPO / "notebooks" / "baselines_results" / "reference_fold117_3seeds" / "results.csv"
REGISTRY = IMP / "registry.json"
R2_DIR = IMP / "results" / "round2_final"
RM_DIR = IMP / "results" / "rank_map"
GG_DIR = IMP / "results" / "graphgym_design"

D_TOL = {"t1": 0.005, "t2": 0.01}          # = baselines.config.D_TOL (copied so this module needs no torch)
D_MDE = {"t1": 0.01, "t2": 0.01}           # = baselines.config.D_MDE
MAIN = {"t1": "Recall@20", "t2": "AUROC"}
PROT = {"t1": "stream", "t2": "plain"}
SECONDARY = {"t1": ("Recall@10", "NDCG@20"), "t2": ("AP", "Recall@20", "Recall@100", "Recall@500")}
LEARNED_BASELINES = {"t1": ("pair_mlp", "hetero_sage", "rgcn", "lightgcn"),
                     "t2": ("pair_mlp", "hetero_sage", "rgcn", "lightgcn", "TabGBDT")}
BASE_LABEL = {"pair_mlp": "PairMLP", "hetero_sage": "G1 HeteroSAGE", "rgcn": "G2 R-GCN", "lightgcn": "G3 LightGCN-feat",
              "TabGBDT": "TabGBDT", "TabLogReg": "TabLogReg"}
REF_CELL = {"t1": "lineage_g3__z", "t2": "rgcn__z"}           # in-session references (08 / 06)
REF_CACHED = {"t1": "lineage_g3", "t2": "rgcn"}               # cached reference model names
REF_LABEL = {"t1": "lineage_g3", "t2": "R-GCN"}
BEST_R1_T2 = "cascade_g3"                                      # best round-1 t2 validation (not adopted)
N_CANDIDATES = 5
VAL_FOLD, GUARD_FOLD, TEST_FOLD = 117, 116, 117

# round-2 rows in fixed order: (section, cell, display label, idea, adoptable)
R2_ROWS = {
    "t1": [("C", "lineage_g3__rm", "G3+lineage + rank map", "06 rank map", True),
           ("C", "pair_mlp__rm", "PairMLP + rank map", "06 rank map", False),
           ("D", "gym_t1_ref", "GymHGNN gym_ref (+lineage counts)", "07 GraphGym", True),
           ("D", "gym_t1_F1", "GymHGNN F1 consensus", "07 GraphGym", True),
           ("D", "gym_t1_F2", "GymHGNN F2 best single", "07 GraphGym", True),
           ("E", "gym_t1_F1__rm", "GymHGNN F1 + rank map", "07 + 06", True)],
    "t2": [("C", "rgcn__rm", "G2 R-GCN + rank map", "06 rank map", True),
           ("C", "pair_mlp__rm", "PairMLP + rank map", "06 rank map", False),
           ("C", "lightgcn__rm", "G3 LightGCN-feat + rank map", "06 rank map", False),
           ("C", "TabLogReg__rm", "TabLogReg on rank-mapped x_b", "06 rank map", False),
           ("C", "TabGBDT__rm", "TabGBDT on rank-mapped x_b (invariance)", "06 rank map", False),
           ("D", "gym_t2_ref", "GymHGNN gym_ref", "07 GraphGym", True),
           ("D", "gym_t2_F1", "GymHGNN F1 consensus", "07 GraphGym", True),
           ("D", "gym_t2_F2", "GymHGNN F2 best single", "07 GraphGym", True),
           ("E", "gym_t2_F1__rm", "GymHGNN F1 + rank map", "07 + 06", True)],
}
SECTION_TITLE = {"A": "[A] Baselines (cached, 3 seeds)", "B": "[B] Best improvement so far",
                 "C": "[C] Round 2, idea 2: rank map", "D": "[D] Round 2, idea 1: GraphGym",
                 "E": "[E] Combination: F1 + rank map"}
COLS = {
    "t1": ["section", "model", "idea", "adoptable", "params", "seeds (v116/v115/test)", "val116 mean +- sd",
           "d val116 vs best baseline", "d val116 vs best improvement", "val116 5-seed d (t2)", "val115 mean +- sd",
           "d val115 vs reference", "paired 'real' (val116 / test)", "test117 mean +- sd [95% CI]",
           "d test vs best baseline", "d test vs best improvement", "secondary test (R@10, NDCG@20)",
           "runtime s/seed", "DECISION"],
    "t2": ["section", "model", "idea", "adoptable", "params", "seeds (v116/v115/test)", "val116 mean +- sd",
           "d val116 vs best baseline", "d val116 vs reference R-GCN", "val116 5-seed d (t2)", "val115 mean +- sd",
           "d val115 vs reference", "paired 'real' (val116 / test)", "test117 mean +- sd [95% CI]",
           "d test vs best baseline", "d test vs reference", "secondary test (AP, R@20/100/500)",
           "runtime s/seed", "DECISION"],
}
VAL_DELTA_COLS = ("d val116 vs best baseline", "d val116 vs best improvement", "d val116 vs reference R-GCN",
                  "val116 5-seed d (t2)")


# --- small helpers ---------------------------------------------------------------------------------------------
def _rel(path: Path) -> str:
    try:
        return str(Path(path).resolve().relative_to(REPO))
    except ValueError:
        return str(path)


def _read_csv(path: Path, notes: list, what: str) -> pd.DataFrame | None:
    if Path(path).exists():
        return pd.read_csv(path)
    notes.append(f"{what}: {_rel(path)} not found, skipped.")
    return None


def _read_json(path: Path, notes: list, what: str) -> dict | None:
    if Path(path).exists():
        return json.loads(Path(path).read_text())
    notes.append(f"{what}: {_rel(path)} not found, skipped.")
    return None


def f4(x) -> str:
    return "-" if x is None or not np.isfinite(x) else f"{x:.4f}"


def sg(x) -> str:
    return "-" if x is None or not np.isfinite(x) else f"{x:+.4f}"


def _num(x) -> float:
    try:
        return float(x)
    except (TypeError, ValueError):
        return float("nan")


def stat(df: pd.DataFrame | None, task: str, model: str, role: str, fold: int, metric: str | None = None,
         seeds=None) -> dict | None:
    """Mean / sd / per-seed values / CI means / n_eval / runtime of one model's rows (t0 = 0, task protocol)."""
    if df is None or df.empty:
        return None
    metric = metric or MAIN[task]
    d = df[(df.task == task) & (df.model == model) & (df.role == role) & (df.fold == fold) & (df.t0 == 0)
           & (df.metric == metric) & (df.protocol == PROT[task])]
    if seeds is not None:
        d = d[d.seed.isin(list(seeds))]
    if d.empty:
        return None
    per = {int(s): float(v) for s, v in zip(d.seed, d.value) if s == s}
    return dict(mean=float(d.value.mean()), sd=float(d.value.std()) if len(d) > 1 else float("nan"), n=int(len(d)),
                per_seed=per, ci_low=float(d.ci_low.mean()), ci_high=float(d.ci_high.mean()),
                n_eval=int(d.n_eval.iloc[0]), runtime=float(d.runtime_s.mean()))


def paired_mean(a: dict | None, b: dict | None) -> float:
    """Mean over shared seeds of a - b (falls back to the difference of means when seeds do not match)."""
    if not a or not b:
        return float("nan")
    common = sorted(set(a["per_seed"]) & set(b["per_seed"]))
    if common and len(common) == min(len(a["per_seed"]), len(b["per_seed"])):
        return float(np.mean([a["per_seed"][s] - b["per_seed"][s] for s in common]))
    return a["mean"] - b["mean"]


def ms(s: dict | None) -> str:
    if not s:
        return "-"
    return f4(s["mean"]) + (f" +- {s['sd']:.4f}" if np.isfinite(s.get("sd", np.nan)) else "")


def ms_ci(s: dict | None) -> str:
    if not s:
        return "-"
    return ms(s) + f" [{s['ci_low']:.4f}, {s['ci_high']:.4f}]"


def to_markdown(df: pd.DataFrame, bold=None) -> str:
    """Plain GitHub markdown table (no extra dependency). bold(row, col, text) -> bool marks cells bold."""
    cols = list(df.columns)
    out = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for _, r in df.iterrows():
        cells = []
        for c in cols:
            t = "" if r[c] is None or (isinstance(r[c], float) and not np.isfinite(r[c])) else str(r[c])
            if bold is not None and t and bold(r, c, t):
                t = f"**{t}**"
            cells.append(t.replace("|", "/"))
        out.append("| " + " | ".join(cells) + " |")
    return "\n".join(out)


# --- sources ---------------------------------------------------------------------------------------------------
def load_sources(r2_dir: Path = R2_DIR, rm_dir: Path = RM_DIR, gg_dir: Path = GG_DIR) -> dict:
    notes: list = []
    reg = json.loads(REGISTRY.read_text())
    base = pd.read_csv(REF_CSV)
    r1 = []
    for idea in reg["ideas"]:
        if idea["round"] != 1:
            continue
        d = _read_csv(IMP / idea["results"], notes, f"idea {idea['id']}")
        if d is not None:
            d = d.copy()
            d["idea"] = idea["id"]
            r1.append(d)
    cached = pd.concat([base.assign(idea="baseline")] + r1, ignore_index=True)
    src = dict(notes=notes, registry=reg, cached=cached, r2_dir=Path(r2_dir))
    src["r2"] = _read_csv(Path(r2_dir) / "results.csv", notes, "round-2 results (08)")
    src["selection"] = _read_json(Path(r2_dir) / "SELECTION.json", notes, "round-2 selection (08)")
    src["paired"] = _read_csv(Path(r2_dir) / "paired.csv", notes, "round-2 paired differences (08)")
    src["params"] = _read_json(Path(r2_dir) / "param_counts.json", notes, "parameter counts (08)")
    src["rm"] = _read_csv(Path(rm_dir) / "results.csv", notes, "rank-map validation results (06)")
    src["rm_diag"] = _read_csv(Path(rm_dir) / "diagnostics.csv", notes, "rank-map diagnostics (06)")
    src["gg"] = {t: _read_csv(Path(gg_dir) / f"rank_distribution_{t}.csv", notes, f"GraphGym rank distribution {t} (07)")
                 for t in ("t1", "t2")}
    return src


def _sel_cell(src: dict, task: str, cell: str) -> dict:
    sel = src.get("selection") or {}
    return ((sel.get("tasks") or {}).get(task) or {}).get("cells", {}).get(cell, {})


def _params(src: dict, task: str, name: str):
    c = _sel_cell(src, task, name)
    if c.get("n_params") is not None:
        return int(c["n_params"])
    p = ((src.get("params") or {}).get(task) or {}).get(name)
    if p is None and name == REF_CACHED[task] and name != "rgcn":       # cached lineage_g3 = its in-session config
        p = _sel_cell(src, task, REF_CELL[task]).get("n_params")
    return int(p) if p is not None else None


def _paired_flag(src: dict, task: str, cell: str, ref: str, role: str, fold: int):
    p = src.get("paired")
    if p is None or p.empty:
        return None
    d = p[(p.task == task) & (p.model == cell) & (p.vs == ref) & (p.role == role) & (p.fold == fold)]
    if d.empty:
        return None
    r = d.iloc[0]
    return dict(real=bool(r.real), diff=float(r.diff_mean))


def _flag_str(x) -> str:
    if x is None:
        return "-"
    return ("yes" if x["real"] else "no") + f" ({x['diff']:+.4f})"


# --- the per-task table ----------------------------------------------------------------------------------------
def task_table(src: dict, task: str) -> tuple[pd.DataFrame, dict]:
    cached, r2, rm = src["cached"], src["r2"], src["rm"]
    tol = D_TOL[task]
    ctx: dict = dict(task=task)
    # best baseline by validation (cached learned baselines)
    bvals = {m: stat(cached, task, m, "val", VAL_FOLD) for m in LEARNED_BASELINES[task]}
    best_base = max((m for m in bvals if bvals[m]), key=lambda m: bvals[m]["mean"])
    BB = dict(val=bvals[best_base], test=stat(cached, task, best_base, "test", TEST_FOLD), name=best_base)
    ctx["best_base"] = BB
    # best round-1 improvement by validation (3-seed val116 mean over every round-1 model); t1's reference
    # lineage_g3 and t2's cascade_g3 were declared as such, so a mismatch is reported instead of silently kept
    r1v = cached[(cached.idea != "baseline") & (cached.task == task) & (cached.role == "val") & (cached.fold == VAL_FOLD)
                 & (cached.t0 == 0) & (cached.metric == MAIN[task]) & (cached.protocol == PROT[task])]
    declared = REF_CACHED[task] if task == "t1" else BEST_R1_T2
    best_r1 = r1v.groupby("model").value.mean().idxmax() if len(r1v) else declared
    if best_r1 != declared:
        src["notes"].append(f"{task}: the best round-1 model by validation is {best_r1}, not the declared {declared}.")
    ctx["best_r1"] = best_r1 if task == "t2" else declared
    # reference: in-session rerun (08, else 06) and its cached value
    ref_src = "08" if stat(r2, task, REF_CELL[task], "val", VAL_FOLD) else ("06" if stat(rm, task, REF_CELL[task], "val", VAL_FOLD) else None)
    rdf = r2 if ref_src == "08" else rm
    REF = dict(val=stat(rdf, task, REF_CELL[task], "val", VAL_FOLD, seeds=(0, 1, 2)) if ref_src else None,
               val5=stat(rdf, task, REF_CELL[task], "val", VAL_FOLD) if ref_src else None,
               val115=stat(r2, task, REF_CELL[task], "val", GUARD_FOLD) if ref_src == "08" else None,
               test=stat(r2, task, REF_CELL[task], "test", TEST_FOLD) if ref_src == "08" else None,
               cached_val=stat(cached, task, REF_CACHED[task], "val", VAL_FOLD),
               cached_test=stat(cached, task, REF_CACHED[task], "test", TEST_FOLD), source=ref_src)
    ctx["ref"] = REF
    rv = REF["val"] or REF["cached_val"]          # what the deltas compare against
    rt = REF["test"] or REF["cached_test"]
    ctx["ref_is_session"] = REF["val"] is not None
    sel = src.get("selection") or {}
    tsel = (sel.get("tasks") or {}).get(task) or {}
    winner = tsel.get("winner")
    ctx["winner"], ctx["selection"] = winner, tsel

    rows = []

    def sep(letter):
        rows.append({c: "" for c in COLS[task]} | {"section": SECTION_TITLE[letter]})

    def row(letter, label, idea, adoptable, params, v, v5, v115, te, decision, real="-", runtime=None,
            d_ref_val=None, d_ref_test=None, d5=None, d115=None):
        sec = {}
        if te:
            for m in SECONDARY[task]:
                s = stat(te["_df"], task, te["_model"], "test", TEST_FOLD, metric=m) if "_df" in te else None
                sec[m] = s["mean"] if s else float("nan")
        sec_s = "-"
        if sec and task == "t1":
            sec_s = f"{f4(sec['Recall@10'])}, {f4(sec['NDCG@20'])}"
        elif sec:
            sec_s = f"{f4(sec['AP'])}, {f4(sec['Recall@20'])}/{f4(sec['Recall@100'])}/{f4(sec['Recall@500'])}"
        n116 = v5["n"] if v5 else (v["n"] if v else 0)
        seeds = f"{n116}/{v115['n'] if v115 else 0}/{te['n'] if te else 0}"
        dref_v = d_ref_val if d_ref_val is not None else (paired_mean(v, rv) if v and rv else float("nan"))
        dref_t = d_ref_test if d_ref_test is not None else (paired_mean(te, rt) if te and rt else float("nan"))
        cells = [SECTION_TITLE[letter][:3], label, idea, "y" if adoptable else "n",
                 f"{params:,}" if isinstance(params, (int, np.integer)) else "-", seeds, ms(v),
                 sg(v["mean"] - BB["val"]["mean"]) if v else "-", sg(dref_v),
                 sg(d5) if d5 is not None else "-", ms(v115), sg(d115) if d115 is not None else "-", real, ms_ci(te),
                 sg(te["mean"] - BB["test"]["mean"]) if te and BB["test"] else "-", sg(dref_t), sec_s,
                 f"{runtime:.0f}" if runtime is not None and np.isfinite(runtime) else "-", decision]
        rows.append(dict(zip(COLS[task], cells)))

    def cached_row(letter, model, label, idea, decision):
        v = stat(cached, task, model, "val", VAL_FOLD)
        te = stat(cached, task, model, "test", TEST_FOLD)
        if te:
            te["_df"], te["_model"] = cached, model
        if not v and not te:
            return
        row(letter, label, idea, False, _params(src, task, model), v, None, None, te, decision,
            runtime=(v or te)["runtime"])

    def session_row(letter, cell, label, idea, adoptable, decision_default):
        """A round-2 cell from 08 (results.csv + SELECTION.json), else its validation rows from 06."""
        use08 = stat(r2, task, cell, "val", VAL_FOLD) is not None or stat(r2, task, cell, "test", TEST_FOLD) is not None
        df = r2 if use08 else rm
        v = stat(df, task, cell, "val", VAL_FOLD, seeds=(0, 1, 2))
        v5 = stat(df, task, cell, "val", VAL_FOLD)
        v115 = stat(r2, task, cell, "val", GUARD_FOLD) if use08 else None
        te = stat(r2, task, cell, "test", TEST_FOLD) if use08 else None
        if te:
            te["_df"], te["_model"] = r2, cell
        sc = _sel_cell(src, task, cell)
        if not v and not te and not sc:
            return False
        if cell == REF_CELL[task]:
            decision = "REFERENCE"
        elif sc.get("decision"):
            decision = sc["decision"] + (" - WINNER" if winner == cell else "")
        elif not use08 and v is not None:
            decision = "pending (06 screen only)"
        else:
            decision = decision_default
        d5 = None
        if task == "t2" and v5 and v5["n"] >= 5 and REF["val5"] and REF["val5"]["n"] >= 5 and cell != REF_CELL[task]:
            d5 = paired_mean(v5, REF["val5"])
        d115 = paired_mean(v115, REF["val115"]) if v115 and REF["val115"] and cell != REF_CELL[task] else None
        real = "-"
        if cell != REF_CELL[task]:
            fv = dict(real=sc["real_val116"], diff=sc["real_val116_diff"]) if "real_val116" in sc else \
                _paired_flag(src, task, cell, REF_CELL[task], "val", VAL_FOLD)
            ft = _paired_flag(src, task, cell, REF_CELL[task], "test", TEST_FOLD)
            real = f"{_flag_str(fv)} / {_flag_str(ft)}"
        runtime = None
        if v:
            runtime = v["runtime"] + (te["runtime"] if te else 0.0)
        row(letter, label + ("" if (use08 or v is None) else " [06, val only]"), idea, adoptable,
            _params(src, task, cell), v,
            v5 if (v5 and v and v5["n"] > v["n"]) else None, v115, te, decision, real=real, runtime=runtime,
            d5=d5, d115=d115)
        return True

    # [A] baselines
    sep("A")
    heur = cached[(cached.task == task) & (cached.kind == "heuristic") & (cached.role == "val")
                  & (cached.fold == VAL_FOLD) & (cached.metric == MAIN[task]) & (cached.protocol == PROT[task])]
    if len(heur):
        hb = heur.groupby("model").value.mean().idxmax()
        cached_row("A", hb, f"Best heuristic ({hb})", "baseline", "descriptive")
    for m in LEARNED_BASELINES[task]:
        lab = BASE_LABEL[m] + (" (best baseline)" if m == best_base else "")
        cached_row("A", m, lab, "baseline", "REFERENCE (cached)" if (task == "t2" and m == "rgcn") else "descriptive")
    if task == "t2":
        session_row("A", REF_CELL[task], "G2 R-GCN (in-session rerun)", "reference", False, "REFERENCE")
    # [B] best improvement so far
    sep("B")
    if task == "t1":
        cached_row("B", "lineage_g3", "G3+lineage (02, cached)", "02 lineage memory", "REFERENCE (cached)")
        session_row("B", REF_CELL[task], "G3+lineage (in-session rerun)", "02 lineage memory", False, "REFERENCE")
    else:
        b1 = ctx["best_r1"]
        cached_row("B", b1, ("Coalition cascade on G3 (04, cached; not adopted in round 1)" if b1 == BEST_R1_T2 else
                             f"{b1} (cached; best round-1 by validation, not adopted)"),
                   "04 coalition cascade" if b1 == BEST_R1_T2 else "round 1", "descriptive (not adopted)")
    # [C]-[E] round 2
    last = None
    for letter, cell, label, idea, adoptable in R2_ROWS[task]:
        if letter != last:
            sep(letter)
            last = letter
        ok = session_row(letter, cell, label, idea, adoptable, "not run")
        if not ok:
            rows.append({c: "" for c in COLS[task]} | {"section": SECTION_TITLE[letter][:3], "model": label, "idea": idea,
                                                       "adoptable": "y" if adoptable else "n",
                                                       "DECISION": "not run yet"})
    return pd.DataFrame(rows, columns=COLS[task]), ctx


# --- headline, footer and supporting tables --------------------------------------------------------------------
def headline(src: dict, task: str, ctx: dict) -> str:
    r2, REF, BB = src["r2"], ctx["ref"], ctx["best_base"]
    m = MAIN[task]
    bbl = BASE_LABEL[BB["name"]]
    tsel = ctx["selection"]
    if not tsel:
        cv, ct = REF["cached_val"], REF["cached_test"]
        if task == "t1":
            return (f"{task} {m}: round 2 has no confirmed results yet (SELECTION.json not found); reference unchanged: "
                    f"lineage_g3 val116 {ms(cv)} / test117 {ms(ct)} (3 seeds, cached), vs best baseline {bbl} "
                    f"{f4(BB['val']['mean'])} / {f4(BB['test']['mean'])}.")
        r1 = stat(src["cached"], task, ctx.get("best_r1", BEST_R1_T2), "val", VAL_FOLD)
        r1t = stat(src["cached"], task, ctx.get("best_r1", BEST_R1_T2), "test", TEST_FOLD)
        return (f"{task} {m}: round 2 has no confirmed results yet (SELECTION.json not found); reference unchanged: "
                f"best baseline (= reference) G2 R-GCN {f4(cv['mean'])} / {f4(ct['mean'])}; best round-1 (not adopted) "
                f"{ctx.get('best_r1', BEST_R1_T2)} {f4(r1['mean']) if r1 else '-'} / {f4(r1t['mean']) if r1t else '-'}.")
    cells = tsel.get("cells", {})
    cands = {c: v for c, v in cells.items() if v.get("adoptable") and v.get("d116") is not None
             and np.isfinite(_num(v.get("d116")))}
    winner = ctx["winner"]
    best = winner or (max(cands, key=lambda c: cands[c]["d116"]) if cands else None)
    if best is None:
        return f"{task} {m}: no round-2 candidate finished; reference unchanged."
    v = stat(r2, task, best, "val", VAL_FOLD, seeds=(0, 1, 2))
    te = stat(r2, task, best, "test", TEST_FOLD)
    c = cands.get(best, cells.get(best, {}))
    rv, rt = REF["val"], REF["test"]
    dec = c.get("decision", "?")
    nc = tsel.get("n_candidates", N_CANDIDATES)
    tail = (f"ADOPT (winner of {nc} candidates)" if winner else f"{dec}; reference unchanged ({nc} candidates, none adopted)")
    if task == "t1":
        return (f"t1 Recall@20: round-2 best = {best} val116 {ms(v)} (3 seeds), {sg(c.get('d116'))} vs best improvement "
                f"lineage_g3 ({f4(rv['mean']) if rv else '-'} in-session, {f4(REF['cached_val']['mean'])} cached), "
                f"{sg(v['mean'] - BB['val']['mean']) if v else '-'} vs best baseline {bbl} ({f4(BB['val']['mean'])}); "
                f"val115 {sg(c.get('d115'))} vs lineage_g3; test117 {ms(te)} vs lineage_g3 "
                f"{f4(rt['mean']) if rt else '-'} (cached {f4(REF['cached_test']['mean'])}) and {bbl} "
                f"{f4(BB['test']['mean'])} -> {tail}.")
    r1 = stat(src["cached"], task, ctx.get("best_r1", BEST_R1_T2), "val", VAL_FOLD)
    r1t = stat(src["cached"], task, ctx.get("best_r1", BEST_R1_T2), "test", TEST_FOLD)
    return (f"t2 AUROC: round-2 best = {best} val116 {ms(v)} (3 seeds; 5-seed d {sg(c.get('d116_5seed'))}), "
            f"{sg(c.get('d116'))} vs in-session R-GCN ({f4(rv['mean']) if rv else '-'}), vs best baseline (= reference) "
            f"G2 R-GCN {f4(REF['cached_val']['mean'])} / {f4(REF['cached_test']['mean'])} (cached); best round-1 "
            f"(not adopted) {ctx.get('best_r1', BEST_R1_T2)} {f4(r1['mean']) if r1 else '-'} / {f4(r1t['mean']) if r1t else '-'}; val115 "
            f"{sg(c.get('d115'))} vs R-GCN; test117 {ms(te)} vs in-session R-GCN {f4(rt['mean']) if rt else '-'} "
            f"-> {tail}.")


def reproduction_gap(src: dict, task: str, ctx: dict) -> str:
    REF = ctx["ref"]
    parts = []
    for role, s, c in (("val116", REF["val"], REF["cached_val"]), ("test117", REF["test"], REF["cached_test"])):
        if s and c:
            common = sorted(set(s["per_seed"]) & set(c["per_seed"]))
            if common:
                diffs = [s["per_seed"][k] - c["per_seed"][k] for k in common]
                parts.append(f"{role} mean {np.mean(diffs):+.4f}, max |seed diff| {np.max(np.abs(diffs)):.4f} "
                             f"(seeds {common})")
    if not parts:
        return f"{task}: no in-session reference rerun yet, so no reproduction gap to report."
    src_name = "08" if REF["source"] == "08" else "06"
    return f"{task} in-session {REF_LABEL[task]} ({src_name}) minus cached: " + "; ".join(parts) + "."


def gg_table(src: dict) -> pd.DataFrame | None:
    parts = []
    for t in ("t1", "t2"):
        d = src["gg"].get(t)
        if d is None or d.empty:
            continue
        d = d.copy()
        d["value"] = d["value"].astype(str)
        x = d.set_index(["dim", "value"])[["mean_rank", "share_rank1", "n_groups"]]
        x = x.assign(share_rank1=(100 * x.share_rank1).round(0))
        x.columns = [f"{t} mean rank", f"{t} % rank 1", f"{t} n groups"]
        parts.append(x)
    if not parts:
        return None
    out = pd.concat(parts, axis=1).reset_index()
    for c in out.columns:
        if "mean rank" in c:
            out[c] = out[c].map(lambda v: f"{v:.2f}" if np.isfinite(v) else "-")
    return out


def rm_tables(src: dict) -> tuple[pd.DataFrame | None, pd.DataFrame | None]:
    d = src.get("rm_diag")
    if d is None or d.empty:
        return None, None
    g = d.groupby(["node_type", "cls"], sort=False).agg(columns=("column", "size"),
                                                        mean_abs_skew=("sup_skew", lambda s: s.abs().mean()),
                                                        mean_zero_share=("sup_zero_share", "mean"),
                                                        indicators=("indicator", "sum"),
                                                        pct_val_clipped=("val_clipped", "mean")).reset_index()
    g["pct_val_clipped"] = (100 * g.pct_val_clipped).round(2)
    g = g.round(3)
    r = d[d.cls == "rank"].copy()
    r["abs_skew"] = r.sup_skew.abs()
    top = r.sort_values("abs_skew", ascending=False).head(12)[
        ["node_type", "column", "cls", "sup_skew", "sup_zero_share", "indicator", "val_clipped"]].copy()
    top["pct_val_clipped"] = (100 * top.pop("val_clipped")).round(2)
    return g, top.round(3)


def ideas_table(src: dict, task: str, ctx: dict) -> pd.DataFrame:
    """Every model in registry.json with its validation and test headline metric (3 seeds) for one task."""
    cached, r2 = src["cached"], src["r2"]
    BB, rv = ctx["best_base"], ctx["ref"]["val"] or ctx["ref"]["cached_val"]
    rows = []
    for idea in src["registry"]["ideas"]:
        df = cached if idea["round"] == 1 else (r2 if idea["slug"] == "round2_final" else None)
        for name, info in idea["models"].items():
            if task not in info["tasks"] or df is None:
                continue
            v = stat(df, task, name, "val", VAL_FOLD, seeds=(0, 1, 2))
            te = stat(df, task, name, "test", TEST_FOLD)
            if not v and not te:
                continue
            verdict = idea["verdict"].get(task, "") if info.get("primary") else "ablation / secondary"
            if idea["slug"] == "round2_final":
                verdict = _sel_cell(src, task, name).get("decision", verdict)
            rows.append({"idea": idea["id"], "model": info["label"], "primary": "y" if info.get("primary") else "",
                         "val116": ms(v), "d val vs best baseline": sg(v["mean"] - BB["val"]["mean"]) if v else "-",
                         f"d val vs {REF_LABEL[task]}": sg(v["mean"] - rv["mean"]) if v and rv else "-",
                         "test117": ms(te), "d test vs best baseline": sg(te["mean"] - BB["test"]["mean"]) if te else "-",
                         "verdict": verdict})
    return pd.DataFrame(rows)


FOOTER = ("Rules. Validation decides: screening on val 116 (fold 117: fit 109-115), the confirmation guard on val 115 "
          "(fold 116: fit 109-114). ADOPT iff the 3-seed val116 mean gain over the in-session reference (t1 lineage_g3, "
          "t2 R-GCN, same bills, seeds 0-2) is > D_TOL (0.005 Recall@20 / 0.01 AUROC) AND the 3-seed val115 gain is > 0; "
          "for t2 the 5-seed (seeds 0-4) val116 gain must also stay > D_TOL. PROMISING = only the val116 rule holds. "
          "n candidates = 5 adoptable cells per task (multiplicity). GraphGym screening used seed 100 only, so no "
          "reported number comes from a seed that took part in selection. Test 117 was computed once, after "
          "SELECTION.json was written and its hash checked, and enters no rule. The 'real' flag is the project rule "
          "(|mean diff| >= MDE 0.01 and every seed's sponsor-clustered paired CI excludes 0). Congress 118 is locked "
          "and never scored; 119 is excluded. Bold = validation delta larger than D_TOL. Deltas vs the reference use "
          "the in-session rerun (paired by seed) when it exists, else the cached value. Runtime = validation fit + "
          "refit per seed (8 threads).")


def build(r2_dir: Path = R2_DIR, rm_dir: Path = RM_DIR, gg_dir: Path = GG_DIR, out_dir: Path | None = None,
          write: bool = True) -> dict:
    """Build both tables, the headlines, the footer and the supporting tables; write the CSV / markdown files to
    out_dir (default r2_dir) when `write`. Returns {"tables", "headlines", "markdown", "notes", ...}."""
    src = load_sources(r2_dir, rm_dir, gg_dir)
    tables, heads, ctxs, md = {}, {}, {}, []
    for task in ("t1", "t2"):
        tables[task], ctxs[task] = task_table(src, task)
        heads[task] = headline(src, task, ctxs[task])
    md.append("# Leaderboard: baselines, round 1 and round 2 (fold 117)\n")
    for task in ("t1", "t2"):
        title = "Task 1 cosponsor prediction (Recall@20, +stream)" if task == "t1" else \
            "Task 2 bill advancement (AUROC, plain)"
        md.append(f"## {title}\n")
        md.append(heads[task] + "\n")
        tol = D_TOL[task]

        def bold(r, c, t, tol=tol):
            return c in VAL_DELTA_COLS and np.isfinite(_num(t)) and _num(t) > tol

        md.append(to_markdown(tables[task], bold) + "\n")
    md.append("## Rules and reproduction\n")
    md.append(FOOTER + "\n")
    for task in ("t1", "t2"):
        md.append("- " + reproduction_gap(src, task, ctxs[task]))
    md.append("")
    g = gg_table(src)
    md.append("## GraphGym rank distribution per design dimension (07, screening seed 100, val 116)\n")
    md.append(to_markdown(g) + "\n" if g is not None else "Not available yet (notebook 07 has not run).\n")
    summ, top = rm_tables(src)
    md.append("## Rank-map column diagnostics (06, supervision 109-115, drift on 116)\n")
    if summ is not None:
        md.append(to_markdown(summ) + "\n")
        md.append("Most skewed rank-mapped columns:\n")
        md.append(to_markdown(top) + "\n")
    else:
        md.append("Not available yet (notebook 06 has not run).\n")
    md.append("## Every idea so far (validation decides; d vs the round-2 reference uses its in-session value when available)\n")
    for task in ("t1", "t2"):
        md.append(f"### {task} {MAIN[task]}\n")
        md.append(to_markdown(ideas_table(src, task, ctxs[task])) + "\n")
    if src["notes"]:
        md.append("## Notes\n")
        md += [f"- {n}" for n in src["notes"]]
        md.append("")
    markdown = "\n".join(md)
    if write:
        out = Path(out_dir or r2_dir)
        out.mkdir(parents=True, exist_ok=True)
        for task in ("t1", "t2"):
            tables[task].to_csv(out / f"leaderboard_{task}.csv", index=False)
        (out / "leaderboard.md").write_text(markdown)
    return dict(tables=tables, headlines=heads, markdown=markdown, notes=src["notes"], contexts=ctxs, gg=g,
                rm_summary=summ)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default=None, help="output folder (default results/round2_final)")
    ap.add_argument("--r2", default=str(R2_DIR), help="round-2 results folder (08)")
    ap.add_argument("--no-write", action="store_true")
    a = ap.parse_args(argv)
    res = build(Path(a.r2), out_dir=Path(a.out) if a.out else None, write=not a.no_write)
    sys.stdout.write(res["markdown"] + "\n")


if __name__ == "__main__":
    main()
