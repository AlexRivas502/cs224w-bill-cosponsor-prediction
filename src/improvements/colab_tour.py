"""Helpers for the guided tour notebook CS224W - 05 Graph Based Improvements.ipynb.

The notebook walks through the project's improvements: lineage memory (step A of the final model), prefix
supervision (step B), and two instructive non-wins (the GraphGym design-space search and rank-transformed
features). This module only reads the saved results of the experiment notebooks and calls the experiment modules'
own functions (lineage_memory, prefix_supervision, rank_map); it does not change any of them.

Every number shown by the notebook is loaded from a results file under src/improvements/results/ or
src/baselines_results/, or computed live by the functions below. Nothing is hard-coded.
"""
from __future__ import annotations

import contextlib
import copy
import os
import io
import json
import sys
import time
import types
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
IMP = REPO / "src" / "improvements"
RES = IMP / "results"
BASE_CSV = REPO / "src" / "baselines_results" / "reference_fold117_3seeds" / "results.csv"
FOLD, GUARD_FOLD = 117, 116                 # fold 117: val 116, test 117; fold 116 (guard): val 115
MAIN = {"t1": "Recall@20", "t2": "AUROC"}
PROT = {"t1": "stream", "t2": "plain"}
SEEDS3 = (0, 1, 2)
LABEL = {"sponsor_hist": "sponsor history (heuristic)", "eb_committee": "committee report rate (heuristic)",
         "pair_mlp": "PairMLP (no message passing)", "hetero_sage": "G1 HeteroSAGE", "rgcn": "G2 R-GCN",
         "lightgcn": "G3 LightGCN-feat", "TabGBDT": "TabGBDT (gradient-boosted trees)", "TabLogReg": "TabLogReg",
         "lineage_g3": "G3 + lineage", "lineage_pairmlp": "PairMLP + lineage counts",
         "pfx_d4_bal": "G3 + lineage + prefixes {0,7,14,30}, day 0 = half the loss",
         "pfx_d4": "G3 + lineage + prefixes {0,7,14,30}, uniform weights",
         "pfx_d7": "prefixes {0,7} (ablation)", "pfx_only7": "day-7 prefix only (ablation)",
         "pfx_d0": "prefix {0} only (identity check)"}


def setup_display() -> None:
    """Quiet warnings and wide pandas output."""
    warnings.filterwarnings("ignore", category=FutureWarning)
    warnings.filterwarnings("ignore", category=UserWarning)
    warnings.filterwarnings("ignore", message=".*deterministic.*")
    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 30)
    pd.set_option("display.max_colwidth", 90)
    try:                                            # sharp charts on high-DPI screens (Colab and Jupyter)
        from IPython import get_ipython
        if get_ipython() is not None:
            get_ipython().run_line_magic("config", "InlineBackend.figure_formats = ['retina']")
    except Exception:
        pass


def show(obj, title: str | None = None) -> None:
    """report.show (rich table in Jupyter / Colab, plain text headless)."""
    from baselines import report
    report.show(obj, title)


def _plt():
    """matplotlib.pyplot, with a non-interactive backend when no notebook kernel is running (headless runs)."""
    import matplotlib
    if "ipykernel" not in sys.modules:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


# --- Generic result access ----------------------------------------------------------------------------------------
_CSV: dict = {}


def load(path) -> pd.DataFrame:
    path = Path(path)
    if path not in _CSV:
        _CSV[path] = pd.read_csv(path)
    return _CSV[path]


def results(name: str) -> pd.DataFrame:
    """results.csv of one experiment folder ('baselines' = the cached 3-seed reference run)."""
    return load(BASE_CSV if name == "baselines" else RES / name / "results.csv")


def values(df: pd.DataFrame, model: str, task: str, fold: int = FOLD, role: str = "val", metric: str | None = None,
           seeds=SEEDS3) -> pd.Series:
    """Per-seed values (index = seed; heuristics have one row with seed -1) of one model / unit / metric."""
    d = df[(df.model == model) & (df.task == task) & (df.fold == fold) & (df.role == role) & (df.t0 == 0)
           & (df.metric == (metric or MAIN[task])) & (df.protocol == PROT[task])]
    if d.empty:
        return pd.Series(dtype=float)
    if d.seed.isna().all():
        return pd.Series([float(d.value.iloc[0])], index=[-1])
    d = d[d.seed.isin(seeds)] if seeds is not None else d
    return d.set_index(d.seed.astype(int)).value.sort_index()


def ms(v: pd.Series) -> str:
    """'mean +- sd' over seeds ('mean' for a single value, '-' if empty)."""
    if v is None or len(v) == 0:
        return "-"
    if len(v) == 1 or float(v.std()) < 1e-12:            # one value, or a deterministic model
        return f"{v.mean():.4f}"
    return f"{v.mean():.4f} +- {v.std():.4f}"


def mean(v: pd.Series) -> float:
    return float(v.mean()) if v is not None and len(v) else float("nan")


def paired(a: pd.Series, b: pd.Series) -> pd.Series:
    """Seed-paired differences a - b on the seeds both have."""
    common = a.index.intersection(b.index)
    return (a[common] - b[common]) if len(common) else pd.Series(dtype=float)


def _d(x: float) -> str:
    return "-" if x is None or not np.isfinite(x) else f"{x:+.4f}"


def best_heuristic(df: pd.DataFrame, task: str) -> str:
    """Heuristic with the best validation score (selection on validation only)."""
    d = df[(df.task == task) & (df.kind == "heuristic") & (df.role == "val") & (df.metric == MAIN[task])
           & (df.protocol == PROT[task]) & (df.fold == FOLD) & (df.t0 == 0)]
    return d.groupby("model").value.mean().idxmax()


BASELINE_MODELS = {"t1": ("pair_mlp", "hetero_sage", "rgcn", "lightgcn"),
                   "t2": ("TabLogReg", "TabGBDT", "pair_mlp", "hetero_sage", "rgcn", "lightgcn")}
GNNS = ("hetero_sage", "rgcn", "lightgcn")


def best_baseline(df: pd.DataFrame, task: str) -> str:
    """Learned baseline with the best 3-seed validation mean (the reference every idea must beat)."""
    return max(BASELINE_MODELS[task], key=lambda m: mean(values(df, m, task)))


# --- Section 1: the diagnosis -------------------------------------------------------------------------------------
def baseline_table(task: str) -> pd.DataFrame:
    """Cached baseline results (3 seeds): best heuristic and every learned baseline, val 116 and test 117."""
    df = results("baselines")
    names = [best_heuristic(df, task)] + list(BASELINE_MODELS[task])
    best = best_baseline(df, task)
    rows = []
    for m in names:
        v, t = values(df, m, task, role="val"), values(df, m, task, role="test")
        rows.append({"model": LABEL.get(m, m), "seeds": len(v) if v.index[0] >= 0 else "-",
                     f"val 116 {MAIN[task]}": ms(v), f"test 117 {MAIN[task]}": ms(t),
                     "note": "best baseline (by validation)" if m == best else ""})
    return pd.DataFrame(rows).set_index("model")


def message_passing_gap() -> pd.DataFrame:
    """PairMLP (the same model without message passing) vs each GNN, both tasks, val 116 and test 117."""
    df = results("baselines")
    rows = []
    for task in ("t1", "t2"):
        pv, pt = values(df, "pair_mlp", task), values(df, "pair_mlp", task, role="test")
        for g in GNNS:
            v, t = values(df, g, task), values(df, g, task, role="test")
            rows.append({"task": task, "metric": MAIN[task], "GNN": LABEL[g], "PairMLP val": round(mean(pv), 4),
                         "GNN val": round(mean(v), 4), "gain val": _d(mean(v) - mean(pv)),
                         "gain test": _d(mean(t) - mean(pt))})
    return pd.DataFrame(rows).set_index(["task", "metric", "GNN"])


# --- Section 2: lineage memory ------------------------------------------------------------------------------------
def lineage_demo(corpus, ks=(116, 117), fit_max: int = 116):
    """Raw (unstandardised) graphs of target Congresses `ks` and the lineage TF-IDF fitted on Congresses
    <= fit_max, exactly as the refit FoldData of fold 117 builds them (title fit <= 116). No model, no labels."""
    import improvements.lineage_memory as LM
    from baselines import features
    from baselines.graphs import build_graph
    title = features.fit_title_svd(corpus, fit_max, use_title=True)
    graphs = {int(k): build_graph(corpus, int(k), 0, 3, title) for k in ks}
    demo = types.SimpleNamespace(corpus=corpus, graphs=graphs, fit_congresses=tuple(range(109, fit_max + 1)))
    demo.key = LM.lineage_context(corpus, fit_max)
    demo.lin = {k: LM.get_lineage(g, demo.key) for k, g in graphs.items()}
    for g in graphs.values():
        LM.lineage_check(g)
    return demo


def lineage_stats(demo) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(live per-Congress statistics of the demo graphs, cached statistics of every Congress 109-117)."""
    import improvements.lineage_memory as LM
    live = LM.describe_lineage(demo, sorted(demo.graphs))
    cached = pd.read_csv(RES / "lineage_memory" / "lineage_stats.csv").set_index("congress")
    return live, cached


def _stats_view(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame({"target bills": df.tbills.astype(int),
                        "share with >= 1 predecessor": df.share_with_pred.round(3),
                        "share with an exact title match": df.share_exact.round(3),
                        "edges per bill (bills with a predecessor)": df.edges_per_pred_bill.round(2),
                        "mean cosine of an edge": df.mean_sim.round(3),
                        "share of edges with the same sponsor": df.share_same_sponsor.round(3),
                        "share of edges from Congress k-1": df.share_lag1.round(3)})
    out.index.name = "target Congress"
    return out


def show_lineage_stats(demo) -> None:
    live, cached = lineage_stats(demo)
    show(_stats_view(cached), "Lineage edges per target Congress (refit graphs of fold 117)")
    same = all(np.allclose(live.loc[k].to_numpy(float), cached.loc[k].to_numpy(float), atol=1e-6) for k in live.index)
    print(f"\nRecomputed live for Congresses {', '.join(map(str, live.index))}: "
          + ("identical to the saved table." if same else "DIFFERS from the saved table (check the data)."))


def _names(corpus) -> pd.Series:
    m = corpus.members.drop_duplicates("bioguide_id", keep="last").set_index("bioguide_id")["name"]
    return m


def _backers(corpus, code: int) -> set:
    """Sponsor plus every cosponsor (any date) of bill `code`, as legislator indices."""
    CD = corpus.CD
    s = set(CD["leg"][(CD["bill"] == code) & (CD["leg"] >= 0)].tolist())
    sp = corpus.leg_index.get_indexer([corpus.bills.sponsor_bioguide_id.iloc[code] or "?"])[0]
    if sp >= 0:
        s.add(int(sp))
    return s


def _cosponsors(corpus, code: int) -> set:
    CD = corpus.CD
    return set(CD["leg"][(CD["bill"] == code) & (CD["leg"] >= 0)].tolist())


def pick_examples(demo, k: int = 117) -> list[tuple[int, str]]:
    """Three target bills of Congress k chosen by simple, fixed rules (not at random, not by score): among
    law-capable bills with 10-80 eventual cosponsors, (1) the one with the most cosponsors whose earlier version
    has the same title and the same sponsor and was reported; (2) the one with the most cosponsors matched only by
    a similar (not identical) title from another sponsor; (3) the one with the most cosponsors with >= 3
    predecessors from >= 2 earlier Congresses. Returns [(target-bill index in the graph, rule)]."""
    corpus, g, lin = demo.corpus, demo.graphs[k], demo.lin[k]
    CD = corpus.CD
    codes = np.asarray(g.tbill_codes)
    ncosp = np.bincount(CD["bill"][(CD["bill"] >= 0) & (CD["leg"] >= 0)], minlength=len(corpus.bills))[codes]
    lawcap = corpus.bills.law_capable.to_numpy()[codes]
    ok = lawcap & (ncosp >= 10) & (ncosp <= 80)
    ptr = lin["ptr"].numpy()
    e, src = lin["eattr"].numpy(), lin["src_hbill"].numpy()
    ia = list(g.feature_names["hbill"]).index("adv_label")
    adv = g["hbill"].x[:, ia].numpy()
    hcong = g["hbill"].congress.numpy()
    rules = {1: "earlier version with the same title, same sponsor, and it was reported",
             2: "matched only by a similar title, from another sponsor",
             3: "three or more predecessors from two or more earlier Congresses"}
    cand = {1: [], 2: [], 3: []}
    for i in np.flatnonzero(ok & (ptr[1:] > ptr[:-1])):
        a, b = ptr[i], ptr[i + 1]
        ee, ss = e[a:b], src[a:b]
        if ((ee[:, 1] > 0) & (ee[:, 2] > 0) & (adv[ss] > 0)).any():
            cand[1].append(i)
        if (ee[:, 1] == 0).all() and (ee[:, 2] == 0).all():
            cand[2].append(i)
        if b - a >= 3 and len(set(hcong[ss].tolist())) >= 2:
            cand[3].append(i)
    out, used = [], set()
    for r in (1, 2, 3):
        order = sorted(cand[r], key=lambda i: (-ncosp[i], int(codes[i])))
        pick = next((i for i in order if i not in used), None)
        if pick is not None:
            used.add(pick)
            out.append((int(pick), rules[r]))
    return out


def example_table(demo, i: int, k: int = 117) -> tuple[str, pd.DataFrame]:
    """(header text, one row per predecessor) for target bill i of Congress k. The overlap column uses the new
    bill's eventual cosponsors (all dates), so it is a descriptive look at the data, not a model input."""
    corpus, g, lin = demo.corpus, demo.graphs[k], demo.lin[k]
    B, names = corpus.bills, _names(corpus)
    code = int(g.tbill_codes[i])
    ptr = lin["ptr"].numpy()
    a, b = ptr[i], ptr[i + 1]
    e, src = lin["eattr"].numpy()[a:b], lin["src_hbill"].numpy()[a:b]
    ia = list(g.feature_names["hbill"]).index("adv_label")
    adv = g["hbill"].x[:, ia].numpy()
    cos_new = _cosponsors(corpus, code)
    sp = B.sponsor_bioguide_id.iloc[code]
    head = (f"{B.bill_id.iloc[code]}  \"{corpus.titles.iloc[code]}\"\n"
            f"    sponsor {names.get(sp, sp)}, introduced {pd.Timestamp(B.introduced_date.iloc[code]).date()}, "
            f"{len(cos_new)} eventual cosponsors")
    rows = []
    for ee, s in zip(e, src):
        hc = int(g.hbill_codes[s])
        hsp = B.sponsor_bioguide_id.iloc[hc]
        back = _backers(corpus, hc)
        rows.append({"earlier bill": B.bill_id.iloc[hc], "Congress": int(B.congress.iloc[hc]),
                     "title": str(corpus.titles.iloc[hc])[:80], "cosine": round(float(ee[0]), 3),
                     "exact title": bool(ee[1]), "same sponsor": bool(ee[2]),
                     "its sponsor": names.get(hsp, hsp), "was reported": bool(adv[s] > 0),
                     "its backers": len(back),
                     "backers among the new bill's cosponsors": f"{len(back & cos_new)} of {len(cos_new)}"})
    return head, pd.DataFrame(rows)


def show_examples(demo, k: int = 117) -> None:
    for n, (i, rule) in enumerate(pick_examples(demo, k), 1):
        head, tab = example_table(demo, i, k)
        print(f"\nExample {n} ({rule}):\n{head}")
        show(tab.set_index("earlier bill"))


def backing_share(demo, k: int = 117) -> pd.DataFrame:
    """Descriptive, over every law-capable target bill of Congress k with >= 1 predecessor and >= 1 cosponsor:
    the share of its eventual cosponsors who sponsored or cosponsored one of its predecessors, next to the same
    share for the shuffled control (each bill's predecessors replaced by random same-chamber history bills, as in
    the module's degree-preserving shuffle ablation)."""
    import improvements.lineage_memory as LM
    corpus, g = demo.corpus, demo.graphs[k]
    CD = corpus.CD
    NL = corpus.NL
    codes = np.asarray(g.tbill_codes)
    lawcap = corpus.bills.law_capable.to_numpy()[codes]
    m = (CD["leg"] >= 0) & (CD["bill"] >= 0)
    pos = pd.Index(codes).get_indexer(CD["bill"][m])
    keep = pos >= 0
    cos = pd.DataFrame({"i": pos[keep], "leg": CD["leg"][m][keep]}).drop_duplicates()
    out = []
    for label, lin in (("true predecessors", demo.lin[k]),
                       ("shuffled sources (control)", LM.build_lineage(g, LM._CTX[demo.key], shuffle=True))):
        ptr = lin["inc_ptr"].numpy()
        legs, src, dst = lin["inc_leg"].numpy(), lin["src_hbill"].numpy(), lin["dst_tbill"].numpy()
        cnt = ptr[src + 1] - ptr[src]
        pi = np.repeat(dst, cnt)
        pl = legs[np.concatenate([np.arange(ptr[s], ptr[s + 1]) for s in src])] if len(src) else np.zeros(0, int)
        backed = set((pi.astype(np.int64) * NL + pl).tolist())
        has = lin["has_pred"] & lawcap
        c = cos[has[cos.i.to_numpy()]]
        hit = np.isin(c.i.to_numpy().astype(np.int64) * NL + c.leg.to_numpy(), list(backed))
        out.append({"lineage edges": label, "bills": int(c.i.nunique()), "cosponsorships": len(c),
                    "share by a backer of a predecessor": round(float(hit.mean()), 3)})
    return pd.DataFrame(out).set_index("lineage edges")


def lineage_results() -> pd.DataFrame:
    """Task 1 (+stream), fold 117, 3 seeds: the best baseline, G3, PairMLP, the two lineage models; val 116 and
    test 117 Recall@20, test Recall@10 and NDCG@20."""
    base, lm = results("baselines"), results("lineage_memory")
    rows = []
    for m, df in (("hetero_sage", base), ("pair_mlp", base), ("lineage_pairmlp", lm), ("lightgcn", base),
                  ("lineage_g3", lm)):
        rows.append({"model": LABEL[m], "val 116 Recall@20": ms(values(df, m, "t1")),
                     "test 117 Recall@20": ms(values(df, m, "t1", role="test")),
                     "test Recall@10": round(mean(values(df, m, "t1", role="test", metric="Recall@10")), 4),
                     "test NDCG@20": round(mean(values(df, m, "t1", role="test", metric="NDCG@20")), 4)})
    return pd.DataFrame(rows).set_index("model")


def lineage_t2() -> pd.DataFrame:
    """Task 2 AUROC of G3 + lineage next to R-GCN (best baseline) and G3."""
    base, lm = results("baselines"), results("lineage_memory")
    rows = []
    for m, df in (("rgcn", base), ("lightgcn", base), ("lineage_g3", lm)):
        rows.append({"model": LABEL[m], "val 116 AUROC": ms(values(df, m, "t2")),
                     "test 117 AUROC": ms(values(df, m, "t2", role="test"))})
    return pd.DataFrame(rows).set_index("model")


def ablation_2x2() -> pd.DataFrame:
    """Validation 116 Recall@20 (3 seeds): rows = message passing off / on, columns = lineage off / on."""
    a = pd.read_csv(RES / "lineage_memory" / "ablation_table.csv")
    a = a[a.task == "t1"].set_index("model")["val mean"]
    tab = pd.DataFrame({"no lineage": [a["PairMLP"], a["G3 LightGCN-feat"]],
                        "with lineage": [a["PairMLP+lineage counts"], a["G3+lineage"]]},
                       index=["PairMLP (no message passing)", "G3 LightGCN-feat (message passing)"])
    tab["lineage gain"] = tab["with lineage"] - tab["no lineage"]
    tab.loc["message-passing gain"] = tab.iloc[1] - tab.iloc[0]
    tab.loc["message-passing gain", "lineage gain"] = np.nan
    return tab.round(4)


def register_lineage() -> pd.DataFrame:
    """Register lineage_g3 and lineage_pairmlp exactly as notebook 02 does (REGISTRY, DISPLAY, configs)."""
    import improvements.lineage_memory as LM
    from baselines import config, models
    entries = LM.apriori_entries()
    for name, (cls, label) in {"lineage_g3": ("LineageG3", "G3+lineage"),
                               "lineage_pairmlp": ("LineageCountsMLP", "PairMLP+lineage counts")}.items():
        models.REGISTRY[name] = ("improvements.lineage_memory", cls)
        models.DISPLAY[name] = label
        config.MODEL_CFG_CLASS[name] = type(entries[(name, "t1")]["model"])
        for task in ("t1", "t2"):
            config.APRIORI[(name, task)] = entries[(name, task)]
            config.FROZEN[(name, task)] = copy.deepcopy(entries[(name, task)])
    return pd.DataFrame([dict(model=n, dropout=config.FROZEN[(n, "t1")]["model"].dropout,
                              lr=config.FROZEN[(n, "t1")]["train"].lr) for n in ("lineage_g3", "lineage_pairmlp")])


def fresh_frame(res: list, corpus) -> pd.DataFrame:
    from baselines import report
    return report.results_frame(res, corpus, B=200)


def fresh_vs_cached(fresh: pd.DataFrame, pairs, task: str = "t1", folds=((FOLD, "val"), (FOLD, "test"))) -> pd.DataFrame:
    """One row per (model, fold, role): fresh per-seed values next to the cached ones on the same seeds."""
    rows = []
    for m, cached_df in pairs:
        for fold, role in folds:
            f = values(fresh, m, task, fold, role, seeds=None)
            if f.empty:
                continue
            c = values(cached_df, m, task, fold, role)
            c = c[c.index.isin(f.index)]
            unit = f"val {fold - 1}" if role == "val" else f"test {fold}"
            rows.append({"model": LABEL.get(m, m), "unit": unit, "seeds": ",".join(map(str, f.index)),
                         f"fresh {MAIN[task]}": ms(f), f"cached {MAIN[task]} (same seeds)": ms(c),
                         "fresh - cached": _d(mean(f) - mean(c))})
    return pd.DataFrame(rows).set_index(["model", "unit"])


def retrain_lineage(cfg, corpus, with_counts: bool = True) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Retrain G3 + lineage (and PairMLP + lineage counts) on Task 1 +stream with the module's own run function
    (lineage_memory.run_seeds -> train.run_model: fit 109-115, early stop on 116, refit 109-116, test 117)."""
    import improvements.lineage_memory as LM
    register_lineage()
    res = []
    for name in ("lineage_g3",) + (("lineage_pairmlp",) if with_counts else ()):
        for s in cfg.seeds:
            t = time.time()
            with quiet():                              # run_seeds prints the smoothed early-stopping metric
                r = LM.run_seeds(name, "t1", cfg, corpus, (int(s),), FOLD, "stream")[0]
            res += r
            print(f"{name} seed {s}: val 116 {r[0].per_bill[:, 1].mean():.4f}, test 117 "
                  f"{r[1].per_bill[:, 1].mean():.4f}, {time.time() - t:.0f}s")
    fresh = fresh_frame(res, corpus)
    lm = results("lineage_memory")
    return fresh, fresh_vs_cached(fresh, [("lineage_g3", lm), ("lineage_pairmlp", lm)])


# --- Section 3: prefix supervision --------------------------------------------------------------------------------
def prefix_stats() -> pd.DataFrame:
    s = pd.read_csv(RES / "prefix_supervision" / "prefix_stats.csv").set_index("prefix_day")
    out = pd.DataFrame({"training examples (109-115)": s["kept bills N_t"].astype(int),
                        "relative to day 0": s["N_t / N_0"].round(2),
                        "positives per example": s["positives / bill"].round(2),
                        "already joined (removed from pool)": s["already joined (in pool) / bill"].round(2),
                        "eligible pool": s["eligible pool / bill"].round(0).astype(int),
                        "weight (balanced)": s["w balanced"].round(3)})
    out.index.name = "prefix day t"
    n0 = int(out.iloc[0, 0])
    out.attrs["total_ratio"] = float(out.iloc[:, 0].sum() / n0)
    out.attrs["day0_share"] = float(s["w balanced"].iloc[0] * n0 / (s["w balanced"] * s["kept bills N_t"]).sum())
    return out


def _runs() -> pd.DataFrame:
    rows = [json.loads(l) for l in (RES / "prefix_supervision" / "runs.jsonl").read_text().splitlines() if l.strip()]
    return pd.DataFrame(rows)


def prefix_comparison() -> pd.DataFrame:
    """Every round-3 row on val 116, val 115 and test 117 (3 seeds), with seed-paired deltas vs lineage_g3."""
    df = results("prefix_supervision")
    base = results("baselines")
    ref = {u: values(df, "lineage_g3", "t1", f, r) for u, (f, r) in
           {"v116": (FOLD, "val"), "v115": (GUARD_FOLD, "val"), "t117": (FOLD, "test")}.items()}
    rows = [{"model": LABEL["hetero_sage"] + " (best baseline)", "val 116": ms(values(base, "hetero_sage", "t1")),
             "val 115": "-", "test 117": ms(values(base, "hetero_sage", "t1", role="test")),
             "d val 116": "-", "d val 115": "-", "d test": "-"}]
    for m in ("lineage_g3", "pfx_d4_bal", "pfx_d4", "pfx_d7", "pfx_only7"):
        v = {u: values(df, m, "t1", f, r) for u, (f, r) in
             {"v116": (FOLD, "val"), "v115": (GUARD_FOLD, "val"), "t117": (FOLD, "test")}.items()}
        rows.append({"model": LABEL[m] + (" (reference)" if m == "lineage_g3" else ""),
                     "val 116": ms(v["v116"]), "val 115": ms(v["v115"]), "test 117": ms(v["t117"]),
                     **{c: (_d(mean(paired(v[u], ref[u]))) if len(v[u]) else "-")
                        for c, u in (("d val 116", "v116"), ("d val 115", "v115"), ("d test", "t117"))}})
    return pd.DataFrame(rows).set_index("model")


def prefix_seed_pairs(variant: str = "pfx_d4_bal") -> pd.DataFrame:
    """Seed-paired Recall@20 differences (variant - lineage_g3) on identical bills, per seed and evaluation."""
    df = results("prefix_supervision")
    rows = {}
    for unit, (f, r) in {"val 116": (FOLD, "val"), "val 115": (GUARD_FOLD, "val"), "test 117": (FOLD, "test")}.items():
        rows[unit] = paired(values(df, variant, "t1", f, r), values(df, "lineage_g3", "t1", f, r))
    tab = pd.DataFrame(rows).T
    tab.columns = [f"seed {s}" for s in tab.columns]
    tab["mean"] = tab.mean(1)
    tab.index.name = "evaluation"
    return tab.round(4)


def prefix_ci() -> str:
    """The paired bootstrap interval on val 116 saved by notebook 09 (comparison.csv)."""
    c = pd.read_csv(RES / "prefix_supervision" / "comparison.csv")
    row = c[c.model.str.startswith("pfx_d4_bal")].iloc[0]
    return str(row["paired val116 vs lineage"])


def prefix_runtime() -> pd.DataFrame:
    """Measured seconds per run (8 threads, laptop) of the reference and the adopted variant, from runs.jsonl."""
    r = _runs()
    r = r[(r.status == "ok") & r.variant.isin(["lineage_g3", "pfx_d4_bal"])]
    r["unit"] = np.where(r.role == "val", "val " + (r.fold - 1).astype(str), "test " + r.fold.astype(str))
    tab = r.groupby(["variant", "unit"]).agg(seeds=("seed", "nunique"), threads=("threads", "first"),
                                             mean_s=("runtime_s", "mean"), max_s=("runtime_s", "max"))
    return tab.round(0).astype(int)


def register_prefix() -> pd.DataFrame:
    import improvements.prefix_supervision as PS
    from baselines import config, models
    return PS.register(models, config)


def retrain_prefix(cfg, corpus, lineage_fresh: pd.DataFrame | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Retrain pfx_d4_bal on fold 117 with the module API: prefix_supervision.val_run (fit 109-115 with prefix
    examples, early stop on day-0 val 116) then prefix_supervision.test_run (refit 109-116 for E* epochs, test 117).
    The prefix graphs are released after each phase to keep memory low."""
    import improvements.prefix_supervision as PS
    from baselines import train
    register_prefix()
    res = []
    for s in cfg.seeds:
        t = time.time()
        rv, fr = PS.val_run("pfx_d4_bal", FOLD, int(s), cfg, corpus)
        PS.release_prefix_data(train.fold_data(corpus, FOLD, "val", 0, cfg))
        rt = PS.test_run("pfx_d4_bal", int(s), int(fr.best_epoch), cfg, corpus)
        PS.release_prefix_data(train.fold_data(corpus, FOLD, "refit", 0, cfg))
        res += [rv, rt]
        print(f"pfx_d4_bal seed {s}: E* = {fr.best_epoch}, val 116 {rv.per_bill[:, 1].mean():.4f}, "
              f"test 117 {rt.per_bill[:, 1].mean():.4f}, {time.time() - t:.0f}s")
    fresh = fresh_frame(res, corpus)
    tab = fresh_vs_cached(fresh, [("pfx_d4_bal", results("prefix_supervision"))])
    if lineage_fresh is not None and len(lineage_fresh):
        rows = []
        for f_, r_ in ((FOLD, "val"), (FOLD, "test")):
            d = paired(values(fresh, "pfx_d4_bal", "t1", f_, r_, seeds=None),
                       values(lineage_fresh, "lineage_g3", "t1", f_, r_, seeds=None))
            rows.append({"unit": f"val {f_ - 1}" if r_ == "val" else f"test {f_}",
                         "seed-paired d vs fresh lineage_g3": " ".join(f"{x:+.4f}" for x in d)})
        tab = tab.join(pd.DataFrame(rows).set_index("unit"), on="unit")
    return fresh, tab


# --- Section 4: GraphGym design space -----------------------------------------------------------------------------
DIM_LABEL = {"norm": "normalization", "dropout": "dropout", "act": "activation", "aggr": "aggregation",
             "layers": "message-passing layers", "pre": "pre-process layers", "post": "post-process layers",
             "conn": "connectivity", "lr": "learning rate"}


def gym_ranks() -> dict:
    return {t: pd.read_csv(RES / "graphgym_design" / f"rank_distribution_{t}.csv") for t in ("t1", "t2")}


def gym_rank_table() -> pd.DataFrame:
    """Per design dimension and task: the value with the best mean rank inside its (base, dimension) groups (1 =
    best of the values tried), and the worst one."""
    rows = []
    for t, d in gym_ranks().items():
        for dim, g in d.groupby("dim", sort=False):
            g = g.sort_values(["mean_rank", "mean_gap_to_best"], ascending=[True, False])
            rows.append({"dimension": DIM_LABEL.get(dim, dim), "task": t,
                         "best value (mean rank)": f"{g.value.iloc[0]} ({g.mean_rank.iloc[0]:.2f})",
                         "worst value (mean rank)": f"{g.value.iloc[-1]} ({g.mean_rank.iloc[-1]:.2f})",
                         "values tried": ", ".join(map(str, g.sort_index().value))})
    tab = pd.DataFrame(rows).pivot(index="dimension", columns="task",
                                   values=["best value (mean rank)", "worst value (mean rank)"])
    tab = tab.reindex([DIM_LABEL[k] for k in DIM_LABEL])
    tab.columns = [f"{a} {b}" for a, b in tab.columns]
    return tab


def gym_search_summary() -> pd.DataFrame:
    """Size of the screening search per task (from search_runs.jsonl and finalists.json)."""
    fin = json.loads((RES / "graphgym_design" / "finalists.json").read_text())
    runs = [json.loads(l) for l in (RES / "graphgym_design" / "search_runs.jsonl").read_text().splitlines() if l.strip()]
    rows = []
    for t in ("t1", "t2"):
        r = [x for x in runs if x.get("task") == t and x.get("phase") == "screen"]
        ft = fin["tasks"][t]
        rows.append({"task": t, "base designs": ft["complete_bases"], "screening runs": len(r),
                     "successful": sum(x.get("status") == "ok" for x in r), "screening seed": ft["screen_seed"],
                     "validation Congress": ft["val"],
                     "mean minutes per run (8 threads)": round(np.mean([x.get("wall_s") or 0 for x in r]) / 60, 1),
                     "parameter budget (HeteroSAGE)": ft["finalists"][0]["ref_params"],
                     "finalists": ", ".join(f["name"] for f in ft["finalists"])})
    return pd.DataFrame(rows).set_index("task")


def gym_rank_plot(dims=("aggr", "act", "dropout", "norm", "conn", "layers")) -> None:
    """Mean rank (lower is better) of every value of a few dimensions, both tasks side by side."""
    try:
        plt = _plt()
    except ImportError:
        print("matplotlib is not installed: skipping the chart (the table above has the same numbers)")
        return
    R = gym_ranks()
    fig, axes = plt.subplots(1, len(dims), figsize=(2.6 * len(dims), 3.0), sharey=True)
    for ax, dim in zip(axes, dims):
        a = R["t1"][R["t1"].dim == dim].reset_index(drop=True)
        b = R["t2"][R["t2"].dim == dim].set_index("value").reindex(a.value).reset_index()
        x = np.arange(len(a))
        ax.bar(x - 0.2, a.mean_rank, 0.4, label="cosponsor (t1)", color="#4C72B0")
        ax.bar(x + 0.2, b.mean_rank, 0.4, label="advancement (t2)", color="#DD8452")
        ax.set_xticks(x)
        ax.set_xticklabels([str(v) for v in a.value], fontsize=8)
        ax.set_title(DIM_LABEL[dim], fontsize=9)
        ax.invert_yaxis()
    axes[0].set_ylabel("mean rank (1 = best)")
    axes[0].legend(fontsize=7, loc="lower left")
    fig.suptitle("GraphGym controlled random search: rank of each value inside its group (2 base designs)", fontsize=10)
    fig.tight_layout()
    plt.show()
    plt.close(fig)


GYM_CELLS = {"t1": [("lineage_g3__z", "G3 + lineage (reference)"), ("lineage_g3__rm", "G3 + lineage + rank map"),
                    ("gym_t1_ref", "GymHGNN gym_ref (a-priori design)"), ("gym_t1_F1", "GymHGNN F1 (consensus design)"),
                    ("gym_t1_F2", "GymHGNN F2 (best screened design)"), ("gym_t1_F1__rm", "GymHGNN F1 + rank map")],
             "t2": [("rgcn__z", "G2 R-GCN (reference)"), ("rgcn__rm", "G2 R-GCN + rank map"),
                    ("gym_t2_ref", "GymHGNN gym_ref (a-priori design)"), ("gym_t2_F1", "GymHGNN F1 (consensus design)"),
                    ("gym_t2_F2", "GymHGNN F2 (best screened design)"), ("gym_t2_F1__rm", "GymHGNN F1 + rank map")]}


def gym_confirmation(task: str) -> pd.DataFrame:
    """Notebook 08: the 5 pre-declared candidates against the in-session reference, seeds 0-2, on val 116, val 115
    and test 117 (seed-paired deltas), with the round-2 decision and the decision under the tightened rule."""
    from baselines.config import D_TOL
    df = results("round2_final")
    sel = json.loads((RES / "round2_final" / "SELECTION.json").read_text())["tasks"][task]
    ref = GYM_CELLS[task][0][0]
    units = {"val 116": (FOLD, "val"), "val 115": (GUARD_FOLD, "val"), "test 117": (FOLD, "test")}
    rv = {u: values(df, ref, task, f, r) for u, (f, r) in units.items()}
    tol = D_TOL[task]
    rows = []
    for cell, label in GYM_CELLS[task]:
        v = {u: values(df, cell, task, f, r) for u, (f, r) in units.items()}
        d = {u: mean(paired(v[u], rv[u])) for u in units}
        row = {"model": label, **{u: ms(v[u]) for u in units}, **{f"d {u}": _d(d[u]) for u in units}}
        if cell == ref:
            row.update({"round-2 rule": "reference", "tightened rule": "reference"})
        else:
            row["round-2 rule"] = sel["cells"][cell]["decision"]
            row["tightened rule"] = "ADOPT" if (d["val 116"] > tol and d["val 115"] > tol) else "not adopted"
        rows.append(row)
    return pd.DataFrame(rows).set_index("model")


def winners_curse() -> dict:
    """Numbers of the Task-1 winner's curse: GymHGNN F1 + rank map vs lineage_g3 (seed-paired, 3 seeds)."""
    df = results("round2_final")
    out = {}
    for u, (f, r) in {"val 116": (FOLD, "val"), "val 115": (GUARD_FOLD, "val"), "test 117": (FOLD, "test")}.items():
        out[u] = mean(paired(values(df, "gym_t1_F1__rm", "t1", f, r), values(df, "lineage_g3__z", "t1", f, r)))
    return out


# --- Section 5: rank-transformed features -------------------------------------------------------------------------
def rank_map_demo(corpus, n_cols: int = 8) -> pd.DataFrame:
    """Fit the module's RankMapper on the raw target-bill and legislator features of the supervision Congresses
    109-115 (as the fold-117 validation fit does) and transform Congress 116. For the most skewed rank-mapped
    columns: zero share, skew and largest |value| after z-scoring (z-scoring does not change the shape) and after
    the rank map."""
    import improvements.rank_map as RM
    from baselines import features
    from baselines.graphs import build_graph
    sup, ev = list(range(109, 116)), 116
    title = features.fit_title_svd(corpus, max(sup), use_title=True)
    raw = {k: build_graph(corpus, k, 0, 3, title) for k in sup + [ev]}
    rows = []
    for nt in ("tbill", "leg"):
        names = list(raw[sup[0]].feature_names[nt])
        m = RM.RankMapper(indicators=True).fit([raw[k][nt].x.numpy() for k in sup], sup, names)
        Xv = raw[ev][nt].x.numpy().astype(np.float64)
        Zr = m.transform(Xv)
        for j, n in enumerate(names):
            if m.kinds[j] != "rank":
                continue
            x = Xv[:, j]
            z = (x - m.mean[j]) / m.std[j]
            rows.append({"node": nt, "feature": n, "share of zeros": round(float((x == 0).mean()), 3),
                         "skew (raw = z-scored)": RM._skew(x), "max |z| (z-score)": float(np.abs(z).max()),
                         "skew (rank map)": RM._skew(Zr[:, j]), "max |z| (rank map)": float(np.abs(Zr[:, j]).max()),
                         "zero indicator added": n in m.ind_names})
    tab = pd.DataFrame(rows)
    tab = tab.reindex(tab["skew (raw = z-scored)"].abs().sort_values(ascending=False).index).head(n_cols)
    return tab.set_index(["node", "feature"]).round(3)


def rank_map_hist(corpus, feature: str = "sp_eb_rate", node: str = "tbill") -> None:
    """Histogram of one feature of Congress 116 after z-scoring and after the rank map (fit on 109-115)."""
    try:
        plt = _plt()
    except ImportError:
        print("matplotlib is not installed: skipping the chart")
        return
    import improvements.rank_map as RM
    from baselines import features
    from baselines.graphs import build_graph
    sup = list(range(109, 116))
    title = features.fit_title_svd(corpus, max(sup), use_title=True)
    raw = {k: build_graph(corpus, k, 0, 3, title) for k in sup + [116]}
    names = list(raw[sup[0]].feature_names[node])
    j = names.index(feature)
    m = RM.RankMapper(indicators=False).fit([raw[k][node].x.numpy() for k in sup], sup, names)
    x = raw[116][node].x.numpy()[:, j].astype(np.float64)
    fig, ax = plt.subplots(1, 2, figsize=(9, 2.8))
    ax[0].hist((x - m.mean[j]) / m.std[j], bins=60, color="#4C72B0")
    ax[0].set_title(f"{feature}: z-score", fontsize=9)
    ax[1].hist(m.map_column(x, j), bins=60, color="#55A868")
    ax[1].set_title(f"{feature}: rank map", fontsize=9)
    fig.tight_layout()
    plt.show()
    plt.close(fig)


def rank_map_results() -> pd.DataFrame:
    """Notebook 06, validation 116 (3 seeds): each model with z-scoring vs the rank map, paired difference."""
    v = pd.read_csv(RES / "rank_map" / "val_table.csv")
    z = v[v.normaliser == "z"].set_index(["task", "model"])
    rm = v[v.normaliser == "rm"].set_index(["task", "model"])
    tab = pd.DataFrame({"z-score val 116": z["val mean"], "rank map val 116": rm["val mean"],
                        "paired d (3 seeds)": rm["d vs own z (paired)"],
                        "seeds better than z": rm["seeds better than z"].astype(int)}).dropna()
    tab = tab.rename(index=lambda m: LABEL.get(m, m), level="model")
    return tab.round(4)


def gbdt_invariance() -> pd.DataFrame:
    """TabGBDT validation AUROC per seed on raw vs rank-mapped bill features (must be identical: trees only use
    the order of the values, and the rank map keeps the order)."""
    t = pd.read_csv(RES / "rank_map" / "tabular_check.csv")
    t = t[t.model == "TabGBDT"].pivot(index="seed", columns="x_b", values="AUROC")
    t = t.rename(columns={"raw": "raw features", "rm": "rank map + indicators", "rm_noind": "rank map only"})
    t["identical"] = t.nunique(axis=1) == 1
    return t.round(6)


def retrain_rank_map(corpus, seeds, quick: bool, threads: int) -> pd.DataFrame:
    """Retrain R-GCN on Task 2 with the rank map (validation fit only, as notebook 06 does) through
    rank_map.run_val, and compare with the cached z-score and rank-map runs on the same seeds."""
    import improvements.rank_map as RM
    from baselines import config
    cfg = config.RunConfig(mode="simple", tasks=("t2",), seeds=tuple(seeds), threads=threads, quick=quick,
                           device=os.environ.get("BASELINES_DEVICE", "cpu"))
    rows = []
    cached = results("rank_map")
    for s in seeds:
        t = time.time()
        vr = RM.run_val("rgcn", "t2", FOLD, "rm", int(s), cfg, corpus)
        z = values(cached, "rgcn__z", "t2").get(int(s), np.nan)
        c = values(cached, "rgcn__rm", "t2").get(int(s), np.nan)
        rows.append({"seed": int(s), "E*": int(vr.best_epoch), "fresh R-GCN + rank map": RM.main_value(vr.result),
                     "cached R-GCN + rank map": c, "cached R-GCN z-score": z, "seconds": round(time.time() - t)})
    return pd.DataFrame(rows).set_index("seed").round(4)


def rank_map_runtime() -> float:
    """Mean measured seconds (8 threads) of one R-GCN rank-map validation run in notebook 06."""
    rows = [json.loads(l) for l in (RES / "rank_map" / "runs.jsonl").read_text().splitlines() if l.strip()]
    s = [r["seconds"] for r in rows if r.get("task") == "t2" and r.get("model") == "rgcn" and r.get("mode") == "rm"]
    return float(np.mean(s)) if s else float("nan")


# --- Section 6: final leaderboard ---------------------------------------------------------------------------------
def leaderboard(task: str) -> pd.DataFrame:
    """One row per stage of the story: best heuristic, PairMLP, best baseline, lineage, lineage + prefix (Task 1),
    GraphGym best, rank-map candidate. Seeds 0-2 (heuristics are deterministic), test deltas vs the best baseline."""
    base, lm, pf, r2 = results("baselines"), results("lineage_memory"), results("prefix_supervision"), results("round2_final")
    bb = best_baseline(base, task)
    bh = best_heuristic(base, task)
    if task == "t1":
        items = [(LABEL[bh], base, bh, None, "-"), (LABEL["pair_mlp"], base, "pair_mlp", None, "-"),
                 (LABEL[bb] + " (best baseline)", base, bb, None, "reference"),
                 ("G3 + lineage (step A)", lm, "lineage_g3", (pf, "lineage_g3"), "yes (round 1)"),
                 ("G3 + lineage + prefix training (final model)", pf, "pfx_d4_bal", (pf, "pfx_d4_bal"),
                  "yes (round 3, final)"),
                 ("GraphGym best: GymHGNN F1 + rank map", r2, "gym_t1_F1__rm", (r2, "gym_t1_F1__rm"),
                  "no (fails on val 115)"),
                 ("Rank map: G3 + lineage + rank map", r2, "lineage_g3__rm", (r2, "lineage_g3__rm"), "no")]
    else:
        items = [(LABEL[bh], base, bh, None, "-"), (LABEL["pair_mlp"], base, "pair_mlp", None, "-"),
                 (LABEL["TabGBDT"], base, "TabGBDT", None, "-"),
                 (LABEL[bb] + " (best baseline)", base, bb, (r2, "rgcn__z"), "reference (unchanged)"),
                 ("G3 + lineage", lm, "lineage_g3", None, "no"),
                 ("GraphGym best: GymHGNN F1 + rank map", r2, "gym_t2_F1__rm", (r2, "gym_t2_F1__rm"), "no"),
                 ("Rank map: R-GCN + rank map", r2, "rgcn__rm", (r2, "rgcn__rm"), "no")]
    bt = mean(values(base, bb, task, role="test"))
    rows = []
    for label, df, m, g115, adopted in items:
        v, t = values(df, m, task), values(df, m, task, role="test")
        v115 = values(g115[0], g115[1], task, GUARD_FOLD, "val") if g115 else pd.Series(dtype=float)
        rows.append({"model": label, "val 116": ms(v), "val 115": ms(v115), "test 117": ms(t),
                     "d test vs best baseline": _d(mean(t) - bt) if m != bb else "0", "adopted?": adopted})
    return pd.DataFrame(rows).set_index("model")


# --- Runtime summary ------------------------------------------------------------------------------------------------
def training_runtime() -> pd.DataFrame:
    """Measured seconds per seed (laptop, 8 threads) of each RUN_TRAINING step, from the saved results."""
    lm = results("lineage_memory")
    r = _runs()
    r = r[(r.status == "ok") & (r.variant == "pfx_d4_bal") & (r.fold == FOLD)]
    rows = []
    for m, label in (("lineage_g3", "2. G3 + lineage (val fit + refit + test)"),
                     ("lineage_pairmlp", "2. PairMLP + lineage counts (optional)")):
        x = lm[(lm.model == m) & (lm.task == "t1") & (lm.role == "val") & (lm.metric == "Recall@20")].runtime_s
        rows.append({"step": label, "seconds per seed (8 threads)": float(x.mean())})
    rows.append({"step": "3. prefix training pfx_d4_bal (val fit + refit + test)",
                 "seconds per seed (8 threads)": float(r.groupby("seed").runtime_s.sum().mean())})
    rows.append({"step": "5. R-GCN + rank map, Task 2 (val fit only)", "seconds per seed (8 threads)": rank_map_runtime()})
    tab = pd.DataFrame(rows).set_index("step")
    tab.loc["total"] = tab.sum()
    tab["minutes per seed"] = (tab.iloc[:, 0] / 60).map("{:.1f}".format)
    col = "seconds per seed (8 threads)"
    tab[col] = tab[col].round(0).astype(int)
    return tab


@contextlib.contextmanager
def quiet():
    """Silence stdout (data-building chatter) inside a block."""
    with contextlib.redirect_stdout(io.StringIO()):
        yield
