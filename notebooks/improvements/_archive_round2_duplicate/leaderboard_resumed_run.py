"""Leaderboard of every improvement round: one table per task, built only from saved result files.

Discovery (nothing is hard-coded per round; a later round only appends slugs to results/registry.json):
- every results/<slug>/results.csv (slug = directory name);
- the cached baselines (registry 'baselines.results', notebooks/baselines_results/reference_fold117_3seeds);
- results/registry.json (schema 1): labels, rounds, idea ids, status (active | superseded), hidden models, and
  stored adoption flags. An idea may name a decision file ('selection' = notebooks 07/08 selection.json,
  'rf_verdict' = notebook 06 verdict.json, 'recipe' = notebook 09 recipe.json). Its flags are read when build()
  runs; a missing decision file is skipped with a note.

Filtering: fold 117, t0 0; t1 protocol 'stream' (heuristics: 'stream', else 'plain', marked); t2 'plain'. Rows of
fold 116 (the 115 guard) never enter the tables. Stats per (role, metric) over seeds: mean, sd (ddof 1), n and the
95% t interval. Test 117 is reported only: no rule here or in the decision files reads it.

References: BEST BASELINE = the learned baseline with the highest val mean (heuristics excluded). REFERENCE of round r
= the best val mean among the learned baselines and the improvements adopted in rounds < r. The tables show deltas vs
the reference of the latest round (the bar its rows had to clear). A slug without a stored decision is labelled by
'val gain vs the reference of its round > config.D_TOL' and marked '(computed)'.

    cd notebooks && python -m improvements.leaderboard [--all] [--no-write]

No training, no corpus, no torch: it reads small CSV / JSON files and writes results/LEADERBOARD.md (< 1 s).
The pilot leaderboard (round-2 pilot notebook 08_round2_final) is kept as improvements.leaderboard_pilot_round2;
names that only the pilot defines are forwarded to it, so the superseded pilot notebook still imports.
"""
from __future__ import annotations

import argparse
import datetime as _dt
import json
import math
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
NOTEBOOKS = REPO / "notebooks"
IMP = NOTEBOOKS / "improvements"
RESULTS_DIR = IMP / "results"
REGISTRY_PATH = RESULTS_DIR / "registry.json"
OLD_REGISTRY = IMP / "registry.json"
OUT_MD = "LEADERBOARD.md"
SCHEMA = 1

if str(NOTEBOOKS) not in sys.path:                     # `baselines.config` is stdlib-only (no torch)
    sys.path.insert(0, str(NOTEBOOKS))
from baselines import config as _bconfig               # noqa: E402

D_TOL = dict(_bconfig.D_TOL)
FOLD = 117
TASKS = ("t1", "t2")
MAIN = {"t1": "Recall@20", "t2": "AUROC"}
PROTOCOL = {"t1": "stream", "t2": "plain"}
SECONDARY = {"t1": ("Recall@10", "NDCG@20"), "t2": ("AP", "Recall@20", "Recall@100", "Recall@500")}
BASELINE_ORDER = ("pair_mlp", "hetero_sage", "rgcn", "lightgcn", "TabGBDT")
T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228,
        15: 2.131, 20: 2.086, 30: 2.042}
ARROW = "-> "


# --- small helpers -----------------------------------------------------------------------------------------------
def t975(df: int) -> float:
    """t_{0.975, df} (table, scipy if available for other df)."""
    if df in T975:
        return T975[df]
    try:
        from scipy.stats import t as _t
        return float(_t.ppf(0.975, df))
    except ImportError:
        return 1.96


def stats(values: dict) -> dict | None:
    """{seed: value} -> mean, sd (ddof 1), n, 95% t interval, per_seed. None if empty."""
    if not values:
        return None
    v = np.array(list(values.values()), float)
    n = len(v)
    m = float(v.mean())
    sd = float(v.std(ddof=1)) if n > 1 else float("nan")
    h = t975(n - 1) * sd / math.sqrt(n) if n > 1 else float("nan")
    return dict(mean=m, sd=sd, n=n, lo=m - h, hi=m + h, per_seed={int(k): float(x) for k, x in values.items()})


def f4(x, sign: bool = False) -> str:
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "-"
    return f"{x:+.4f}" if sign else f"{x:.4f}"


def ms(s: dict | None) -> str:
    if not s:
        return "-"
    return f"{s['mean']:.4f}" if s["n"] < 2 else f"{s['mean']:.4f} +- {s['sd']:.4f}"


def ms_ci(s: dict | None) -> str:
    if not s:
        return "-"
    if s["n"] < 2:
        return f"{s['mean']:.4f} [-]"
    return f"{s['mean']:.4f} +- {s['sd']:.4f} [{s['lo']:.4f}, {s['hi']:.4f}]"


def _rel(p: Path) -> str:
    try:
        return str(Path(p).resolve().relative_to(REPO))
    except ValueError:
        return str(p)


def to_markdown(df: pd.DataFrame) -> str:
    """pandas to_markdown if tabulate is installed, else a plain pipe-table writer."""
    try:
        return df.to_markdown(index=False)
    except ImportError:
        cols = [str(c) for c in df.columns]
        esc = [[str(x).replace("|", "\\|") for x in row] for row in df.astype(str).values.tolist()]
        out = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
        out += ["| " + " | ".join(r) + " |" for r in esc]
        return "\n".join(out)


# --- reading -------------------------------------------------------------------------------------------------------
def load_registry(path=None) -> dict:
    """results/registry.json, schema 1 (raises otherwise)."""
    p = Path(path) if path is not None else REGISTRY_PATH
    if not p.exists():
        raise FileNotFoundError(f"registry not found: {p}")
    reg = json.loads(p.read_text())
    if reg.get("schema") != SCHEMA or not isinstance(reg.get("ideas"), dict) or "baselines" not in reg:
        raise ValueError(f"{p}: expected schema {SCHEMA} with 'baselines' and an 'ideas' dict")
    for slug, idea in reg["ideas"].items():
        for k in ("round", "id", "title", "status", "models"):
            if k not in idea:
                raise ValueError(f"registry idea {slug!r} lacks {k!r}")
        if idea["status"] not in ("active", "superseded"):
            raise ValueError(f"registry idea {slug!r}: status must be active | superseded")
    reg["_path"] = str(p)
    return reg


def read_results(path: Path) -> pd.DataFrame:
    """A results.csv with seeds normalised: '0.0' -> 0, blank -> -1 (a heuristic, n = 1)."""
    d = pd.read_csv(path)
    s = pd.to_numeric(d["seed"], errors="coerce")
    d["seed"] = s.fillna(-1).astype(int)
    d["fold"] = d["fold"].astype(int)
    d["t0"] = d["t0"].astype(int)
    return d


def _sup_max(s) -> int | None:
    try:
        return int(str(s).split("-")[-1])
    except (TypeError, ValueError):
        return None


def guard_rows(d: pd.DataFrame, src: str) -> dict:
    """Raise if any row has fold 118 (or above 117), a test row is not on Congress 117, or a supervision range reaches
    the scored Congress. Returns counts for the checks table."""
    if (d.fold >= 118).any():
        raise AssertionError(f"{src}: rows with fold >= 118 (Congress 118 is locked)")
    bad_test = d[(d.role == "test") & (d.fold != FOLD)]
    if len(bad_test):
        raise AssertionError(f"{src}: {len(bad_test)} test rows on a Congress other than {FOLD}")
    sm = d["sup"].map(_sup_max)
    scored = np.where(d.role == "test", d.fold, d.fold - 1)
    leak = sm.notna() & (sm.fillna(0).astype(int) >= scored)
    if leak.any():
        raise AssertionError(f"{src}: supervision reaches the scored Congress in {int(leak.sum())} rows")
    if ((d.role == "val") & (d.fold - 1 > FOLD)).any():
        raise AssertionError(f"{src}: validation row above Congress {FOLD}")
    return dict(rows=int(len(d)), fold116_rows=int((d.fold == FOLD - 1).sum()), fold118_rows=0)


def task_rows(d: pd.DataFrame, task: str, heuristic: bool = False) -> tuple[pd.DataFrame, str]:
    """Rows of one task at fold 117, t0 0 and the task protocol (heuristics on t1: stream, else plain)."""
    x = d[(d.task == task) & (d.fold == FOLD) & (d.t0 == 0)]
    prot = PROTOCOL[task]
    y = x[x.protocol == prot]
    if heuristic and task == "t1" and y.empty:
        y, prot = x[x.protocol == "plain"], "plain"
    return y, prot


def model_stats(rows: pd.DataFrame, task: str) -> dict:
    """{(role, metric): stats} of one model's task rows."""
    out = {}
    for metric in (MAIN[task],) + SECONDARY[task]:
        for role in ("val", "test"):
            r = rows[(rows.role == role) & (rows.metric == metric)]
            if r.duplicated("seed").any():
                raise AssertionError(f"duplicate seeds in {rows.model.iloc[0]} {task} {role} {metric}")
            out[(role, metric)] = stats({int(s): float(v) for s, v in zip(r.seed, r.value)})
    return out


# --- decision files ---------------------------------------------------------------------------------------------------
def _read_json(p: Path, notes: list, what: str) -> dict | None:
    if not p.exists():
        notes.append(f"{what}: {_rel(p)} not found (skipped)")
        return None
    return json.loads(p.read_text())


def decisions(reg: dict, results_dir: Path, notes: list) -> dict:
    """Adoption flags, 115-check strings and tags filled from each idea's decision file.
    Returns dict(adopted={(slug, model, task): (bool, source)}, check115={...: str}, tags={...: str}, sel={task: doc},
    recipe=doc | None, files={name: path})."""
    out = dict(adopted={}, check115={}, tags={}, sel={}, recipe=None, files={})
    for slug, idea in reg["ideas"].items():
        dec = idea.get("decision")
        if not dec:
            continue
        p = results_dir / dec["path"]
        doc = _read_json(p, notes, f"{slug} decision ({dec['kind']})")
        if doc is None:
            continue
        out["files"][f"{slug}/{Path(dec['path']).name}"] = p
        kind = dec["kind"]
        if kind == "selection":
            if doc.get("schema_version") != 1:
                raise ValueError(f"{p}: selection.json schema_version must be 1")
            task = doc["task"]
            out["sel"][task] = doc
            w = doc.get("winner") or {}
            for fam, e in doc.get("families", {}).items():
                mname = e.get("model_name")
                if not mname or e.get("pick") is None:
                    continue
                key = (slug, mname, task)
                won = w.get("family") == fam
                out["adopted"][key] = (bool(won and w.get("adopted")), f"{dec['path']} winner"
                                       if won else f"{dec['path']} (not the winner)")
                if e.get("gain115") is not None:
                    out["check115"][key] = (f"{e['gain115']:+.4f} {'pass' if e.get('passed_115') else 'fail'}"
                                            f" ({e.get('wins115')}/3)")
                else:
                    out["check115"][key] = "incomplete"
        elif kind == "rf_verdict":
            if doc.get("schema_version") != 1:
                raise ValueError(f"{p}: verdict.json schema_version must be 1")
            for m in doc.get("models", []):
                out["adopted"][(slug, m["name"], m["task"])] = (False, "rule: rf models have no 115 check")
        elif kind == "recipe":
            if doc.get("schema_version") != 1:
                raise ValueError(f"{p}: recipe.json schema_version must be 1")
            out["recipe"] = doc
            for task, r in doc.get("tasks", {}).items():
                cf = r.get("copied_from")
                lab = "adopted" if r.get("adopted") else "not adopted"
                if cf:
                    out["tags"][(cf["slug"], cf["model"], task)] = f"round-2 final ({task}, {lab})"
                elif r.get("retrained"):
                    key = (slug, r["model"], task)
                    out["adopted"][key] = (bool(r.get("adopted")), dec["path"])
                    c = r.get("check115") or {}
                    if c.get("gain115") is not None:
                        out["check115"][key] = (f"{c['gain115']:+.4f} {'pass' if c.get('passed_115') else 'fail'}"
                                                f" ({c.get('wins')}/3)")
                    out["tags"][key] = f"round-2 final ({task}, {lab})"
        else:
            raise ValueError(f"unknown decision kind {kind!r} for {slug}")
    return out


# --- entries --------------------------------------------------------------------------------------------------------
def collect(results_dir=None, registry=None, include_superseded: bool = False) -> dict:
    """Read every source and return dict(entries, notes, warnings, sources, checks, dec, reg, footnotes)."""
    results_dir = Path(results_dir) if results_dir is not None else RESULTS_DIR
    reg = registry if isinstance(registry, dict) else load_registry(registry or results_dir / "registry.json")
    reg_dir = Path(reg["_path"]).parent
    notes, warns, sources, checks, foot = [], [], [], [], dict(superseded=[], hidden=[], unregistered=[])
    entries = []

    # baselines
    b = reg["baselines"]
    bpath = (reg_dir / b["results"]).resolve()
    if not bpath.exists():
        raise FileNotFoundError(f"cached baselines not found: {bpath}")
    bd = read_results(bpath)
    checks.append(dict(source="baselines", **guard_rows(bd, _rel(bpath))))
    sources.append(dict(source="baselines", file=_rel(bpath), rows=len(bd)))
    excl = set(b.get("exclude_kinds", []))
    heur_kinds = set(b.get("heuristic_kinds", ["heuristic"]))
    for task in TASKS:
        for m in BASELINE_ORDER:
            info = b["models"].get(m)
            if not info or task not in info["tasks"]:
                continue
            rows, prot = task_rows(bd[bd.model == m], task)
            if rows.empty:
                continue
            entries.append(dict(task=task, slug="baselines", model=m, label=info["label"], group="baseline",
                                round=0, id="", order=BASELINE_ORDER.index(m), status="active", hidden=False,
                                protocol=prot, stats=model_stats(rows, task), adopted=None, adopted_src=None,
                                check115="-", tag=""))
        hd = bd[bd.kind.isin(heur_kinds) & ~bd.kind.isin(excl)]
        for m in sorted(set(hd.model)):
            rows, prot = task_rows(hd[hd.model == m], task, heuristic=True)
            if rows.empty:
                continue
            lab = m + ("" if prot == PROTOCOL[task] else f" ({prot})")
            entries.append(dict(task=task, slug="baselines", model=m, label=lab, group="heuristic", round=0, id="",
                                order=0, status="active", hidden=False, protocol=prot, stats=model_stats(rows, task),
                                adopted=None, adopted_src=None, check115="-", tag=""))

    # decisions of round-2+ slugs
    dec = decisions(reg, results_dir, notes)

    # improvement slugs
    found = {p.parent.name: p for p in sorted(results_dir.glob("*/results.csv"))}
    ideas = reg["ideas"]
    max_round = max([int(i["round"]) for i in ideas.values()] + [0])
    for slug, idea in ideas.items():
        p = results_dir / idea.get("results", f"{slug}/results.csv")
        if slug not in found and not p.exists() and idea["status"] == "active":
            notes.append(f"{slug} (round {idea['round']}, idea {idea['id']}): no results.csv yet (skipped)")
    order_of = {s: i for i, s in enumerate(ideas)}
    for slug, p in found.items():
        d = read_results(p)
        checks.append(dict(source=slug, **guard_rows(d, _rel(p))))
        sources.append(dict(source=slug, file=_rel(p), rows=len(d)))
        idea = ideas.get(slug)
        if idea is None:
            warns.append(f"slug {slug!r} has a results.csv but is not in registry.json; shown as '{slug}/<model>' "
                         f"with round {max_round + 1}")
            idea = dict(round=max_round + 1, id="?", title=slug, status="active", models={})
            foot["unregistered"].append(slug)
        if idea["status"] == "superseded":
            foot["superseded"].append(f"{slug} ({idea['title']}; {len(d)} rows)")
            if not include_superseded:
                continue
        reg_models = list(idea["models"])
        present = list(dict.fromkeys(d.model))
        for m in reg_models + [x for x in present if x not in idea["models"]]:
            info = idea["models"].get(m)
            if m not in present:
                continue
            if info is None:
                if slug not in foot["unregistered"]:
                    warns.append(f"model {slug}/{m} is not in registry.json")
                info = dict(label=f"{slug}/{m}", tasks=list(TASKS), primary=False, hidden=False,
                            adopted={"t1": None, "t2": None}, adopted_source=None)
            if info.get("hidden"):
                foot["hidden"].append(f"{slug}/{m}")
                if not include_superseded:
                    continue
            for task in TASKS:
                if task not in info.get("tasks", TASKS):
                    continue
                rows, prot = task_rows(d[d.model == m], task)
                if rows.empty:
                    continue
                key = (slug, m, task)
                stored = (info.get("adopted") or {}).get(task)
                src = info.get("adopted_source")
                if key in dec["adopted"]:
                    stored, src = dec["adopted"][key]
                entries.append(dict(task=task, slug=slug, model=m, label=info["label"], group="idea",
                                    round=int(idea["round"]), id=str(idea["id"]), order=order_of.get(slug, 999),
                                    morder=reg_models.index(m) if m in reg_models else 999, status=idea["status"],
                                    hidden=bool(info.get("hidden")), protocol=prot, stats=model_stats(rows, task),
                                    adopted=stored, adopted_src=src, check115=dec["check115"].get(key, "-"),
                                    tag=dec["tags"].get(key, "")))
                sv, st = entries[-1]["stats"][("val", MAIN[task])], entries[-1]["stats"][("test", MAIN[task])]
                nv, nt = (sv["n"] if sv else 0), (st["n"] if st else 0)
                if nv != nt:
                    warns.append(f"{slug}/{m} {task}: val seeds {nv} != test seeds {nt}"
                                 + (" (validation only)" if nt == 0 else ""))
    for k, tag in dec["tags"].items():
        if not any((e["slug"], e["model"], e["task"]) == k for e in entries):
            notes.append(f"recipe tag {tag} points at {k[0]}/{k[1]}, which has no fold-117 rows in the tables")
    cur_round = max([int(i["round"]) for i in ideas.values() if i["status"] == "active"] + [1])
    return dict(entries=entries, notes=notes, warnings=warns, sources=sources, checks=checks, dec=dec, reg=reg,
                footnotes=foot, results_dir=results_dir, cur_round=cur_round)


def _val(e, task):
    s = e["stats"][("val", MAIN[task])]
    return s["mean"] if s else float("nan")


def _test(e, task):
    s = e["stats"][("test", MAIN[task])]
    return s["mean"] if s else float("nan")


def best_baseline(entries: list, task: str) -> dict:
    """Learned baseline with the highest val mean (heuristics excluded)."""
    b = [e for e in entries if e["task"] == task and e["group"] == "baseline"]
    return max(b, key=lambda e: _val(e, task))


def resolve_adoption(entries: list, task: str) -> None:
    """Fill adopted = None of idea rows round by round: val gain vs the reference of the row's round > D_TOL,
    marked computed. Validation only."""
    ideas = [e for e in entries if e["task"] == task and e["group"] == "idea"]
    for r in sorted({e["round"] for e in ideas}):
        ref = reference_entry(entries, task, r)
        for e in ideas:
            if e["round"] == r and e["adopted"] is None:
                e["adopted"] = bool(_val(e, task) - _val(ref, task) > D_TOL[task])
                e["adopted_src"] = "computed"


def reference_entry(entries: list, task: str, rnd: int) -> dict:
    """Reference of round `rnd`: best val mean among the learned baselines and the improvements adopted in rounds
    < rnd (stored flag True; a None flag counts only if already resolved). Validation only."""
    pool = [e for e in entries if e["task"] == task and e["group"] == "baseline"]
    pool += [e for e in entries if e["task"] == task and e["group"] == "idea" and e["round"] < rnd
             and e["adopted"] is True and e["status"] == "active"]
    return max(pool, key=lambda e: _val(e, task))


def reference(task: str, rnd: int = 2, results_dir=None, registry=None) -> dict:
    """The adoption reference of round `rnd` (validation only) for other notebooks (09): dict(model, slug, label,
    val {mean, sd, n, per_seed}, test (reported only), best_baseline {...}, pool [...])."""
    c = collect(results_dir, registry, include_superseded=False)
    resolve_adoption(c["entries"], task)
    ref = reference_entry(c["entries"], task, rnd)
    bb = best_baseline(c["entries"], task)
    pool = [e for e in c["entries"] if e["task"] == task and (e["group"] == "baseline" or (
        e["group"] == "idea" and e["round"] < rnd and e["adopted"] is True))]

    def pack(e):
        return dict(model=e["model"], slug=e["slug"], label=e["label"], val=e["stats"][("val", MAIN[task])],
                    test=e["stats"][("test", MAIN[task])])
    return dict(pack(ref), task=task, round=rnd, metric=MAIN[task], best_baseline=pack(bb),
                pool=[dict(model=e["model"], slug=e["slug"], val_mean=_val(e, task)) for e in pool])


# --- tables ---------------------------------------------------------------------------------------------------------
def ordered(entries: list, task: str) -> list:
    """Best heuristic, PairMLP, G1, G2, G3, TabGBDT (t2), then active improvements by round, idea id, registry order."""
    t = [e for e in entries if e["task"] == task]
    heur = [e for e in t if e["group"] == "heuristic"]
    out = [max(heur, key=lambda e: _val(e, task))] if heur else []
    out += sorted([e for e in t if e["group"] == "baseline"], key=lambda e: e["order"])
    out += sorted([e for e in t if e["group"] == "idea"],
                  key=lambda e: (e["round"], e["id"], e["order"], e.get("morder", 0)))
    return out


def task_table(entries: list, task: str, cur_round: int) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """(display table, numeric table, context) of one task; deltas vs the reference of round `cur_round` (the
    latest active round of the registry)."""
    resolve_adoption(entries, task)
    rows_e = ordered(entries, task)
    bb = best_baseline(entries, task)
    ref = reference_entry(entries, task, cur_round)
    cands = [e for e in rows_e if e["group"] in ("baseline", "idea")]
    best_now = max(cands, key=lambda e: _val(e, task))
    disp, num = [], []
    for e in rows_e:
        v, t = e["stats"][("val", MAIN[task])], e["stats"][("test", MAIN[task])]
        is_bb, is_ref, is_best = e is bb, e is ref, e is best_now
        label = e["label"] + (f" [{e['tag']}]" if e["tag"] else "")
        if is_bb or is_ref:
            label = f"**{label}**"
        if is_best:
            label = ARROW + label
        dvb = None if is_bb else _val(e, task) - _val(bb, task)
        dtb = None if is_bb else _test(e, task) - _test(bb, task)
        dvr = None if is_ref else _val(e, task) - _val(ref, task)
        dtr = None if is_ref else _test(e, task) - _test(ref, task)
        if e["group"] == "idea":
            ad = e["adopted"]
            adopted = ("yes" if ad else "no") + (" (computed)" if e["adopted_src"] == "computed" else "")
            ri = f"R{e['round']}/{e['id']}"
        else:
            adopted, ri = "-", ("heuristic" if e["group"] == "heuristic" else "baseline")
        row = {"Model": label, "Round/idea": ri, f"Val {MAIN[task]}": ms(v), f"Test {MAIN[task]} [95% CI]": ms_ci(t),
               "Seeds (val/test)": f"{v['n'] if v else 0}/{t['n'] if t else 0}",
               "dVal vs best baseline": f4(dvb, True), "dTest vs best baseline": f4(dtb, True),
               "dVal vs reference": f4(dvr, True), "dTest vs reference": f4(dtr, True),
               "115 check": e["check115"], "Adopted?": adopted}
        for m in SECONDARY[task]:
            sv, st = e["stats"][("val", m)], e["stats"][("test", m)]
            row[f"{m} val / test"] = f"{f4(sv['mean'] if sv else None)} / {f4(st['mean'] if st else None)}"
        disp.append(row)
        num.append(dict(slug=e["slug"], model=e["model"], label=e["label"], group=e["group"], round=e["round"],
                        id=e["id"], protocol=e["protocol"], val_mean=_val(e, task), val_sd=v["sd"] if v else np.nan,
                        val_n=v["n"] if v else 0, test_mean=_test(e, task), test_sd=t["sd"] if t else np.nan,
                        test_n=t["n"] if t else 0, test_lo=t["lo"] if t else np.nan, test_hi=t["hi"] if t else np.nan,
                        d_val_best_baseline=dvb, d_test_best_baseline=dtb, d_val_reference=dvr,
                        d_test_reference=dtr, check115=e["check115"], adopted=e["adopted"],
                        adopted_source=e["adopted_src"], tag=e["tag"], best_baseline=is_bb, reference=is_ref,
                        best_now=is_best))
    ctx = dict(bb=bb, ref=ref, best=best_now, round=cur_round)
    return pd.DataFrame(disp), pd.DataFrame(num), ctx


def headline(task: str, ctx: dict) -> str:
    """The headline block of a task (validation decides; test reported)."""
    bb, ref, best = ctx["bb"], ctx["ref"], ctx["best"]
    m, tol = MAIN[task], D_TOL[task]

    def vt(e):
        return f"val {f4(_val(e, task))} / test {f4(_test(e, task))}"
    lines = [f"### {task}: {m} (fold 117, val 116 decides, test 117 reported)",
             f"- Best baseline: {bb['label']} ({vt(bb)})",
             f"- Current reference before round {ctx['round']}: {ref['label']} ({vt(ref)}; "
             f"val {f4(_val(ref, task) - _val(bb, task), True)} vs best baseline)"]
    adopted = "-" if best["group"] != "idea" else ("yes" if best["adopted"] else "no") + (
        " (computed)" if best.get("adopted_src") == "computed" else "")
    lines.append(f"- Best model now by val: {best['label']} ({vt(best)}; val {f4(_val(best, task) - _val(bb, task), True)}"
                 f" vs best baseline, {f4(_val(best, task) - _val(ref, task), True)} vs reference; 115 check "
                 f"{best['check115']}; adopted {adopted})")
    if best is ref:
        lines.append(f"- No model beats the reference {ref['label']} on validation (D_TOL {tol}): the reference stays.")
    else:
        gain = _val(best, task) - _val(ref, task)
        lab = "adopted" if (best["group"] == "idea" and best["adopted"]) else "not adopted"
        lines.append(f"- {best['label']} beats the reference by {gain:+.4f} on validation (D_TOL {tol}): {lab}.")
    lines.append(f"- D_TOL used: {tol} {m} (config.D_TOL['{task}']).")
    return "\n".join(lines)


def selection_notes(dec: dict) -> list[str]:
    """The 115-guard summaries of the round-2 picks (fold-116 rows; never in the tables)."""
    out = []
    for task, sel in sorted(dec["sel"].items()):
        ref = sel.get("reference", {})
        v115 = (ref.get("val115") or [None])[0]
        out.append(f"- {task}: reference {ref.get('model')} val115 {f4(v115)}")
        for fam, e in sel.get("families", {}).items():
            if e.get("pick") is None:
                out.append(f"  - {fam} {e.get('model_name')}: no pick (gate {'open' if e['gate']['open'] else 'closed'})")
                continue
            out.append(f"  - {fam} {e['model_name']}: val115 {f4((e.get('val115') or [None])[0])}, gain115 "
                       f"{f4(e.get('gain115'), True)} ({e.get('wins115')}/3 seeds), passed_115 {e.get('passed_115')}, "
                       f"strict_115 {e.get('strict_115')}")
    r = dec.get("recipe")
    if r:
        for task, x in sorted(r.get("tasks", {}).items()):
            out.append(f"- {task} recipe (09): {x.get('model')} from {x.get('source')}, label "
                       f"{'adopted' if x.get('adopted') else 'not adopted'}")
    return out


# --- build -----------------------------------------------------------------------------------------------------------
def build(results_dir=None, registry=None, include_superseded: bool = False, write: bool = True,
          log=print) -> dict:
    """Build both task tables. Returns {'t1': display DataFrame, 't2': ..., 'numeric': {task: DataFrame},
    'headline': {task: str}, 'notes', 'warnings', 'checks' DataFrame, 'sources' DataFrame, 'markdown', 'path'}.
    Writes results/LEADERBOARD.md if write. Raises on a fold-118 row or a test row not on Congress 117."""
    c = collect(results_dir, registry, include_superseded)
    out = dict(numeric={}, headline={}, notes=c["notes"], warnings=c["warnings"],
               checks=pd.DataFrame(c["checks"]), sources=pd.DataFrame(c["sources"]), path=None)
    for w in c["warnings"]:
        warnings.warn(w, stacklevel=2)
    for task in TASKS:
        disp, num, ctx = task_table(c["entries"], task, c["cur_round"])
        out[task], out["numeric"][task], out["headline"][task] = disp, num, headline(task, ctx)
    out["fold116_excluded"] = int(out["checks"].fold116_rows.sum())
    out["footnotes"] = c["footnotes"]
    out["selection_notes"] = selection_notes(c["dec"])
    md = render(out, c, include_superseded)
    out["markdown"] = md
    if write:
        p = Path(c["results_dir"]) / OUT_MD
        p.write_text(md)
        out["path"] = p
    if log:
        for task in TASKS:
            log(out["headline"][task])
            log("")
            log(to_markdown(out[task]))
            log("")
        for n in out["notes"]:
            log(f"note: {n}")
        if out["path"]:
            log(f"wrote {_rel(out['path'])}")
    return out


def render(out: dict, c: dict, include_superseded: bool) -> str:
    L = ["# Leaderboard: baselines and improvement rounds (fold 117)", "",
         f"Generated {_dt.datetime.now().isoformat(timespec='seconds')} by `improvements.leaderboard` "
         f"(registry `{_rel(Path(c['reg']['_path']))}`" + (", --all" if include_superseded else "") + ").", "",
         "Test 117 is reported only and never used for selection. Adoption is judged on validation 116 against the "
         "reference of the round (the best learned baseline or earlier adopted improvement), by more than "
         "config.D_TOL, and for round-2 picks also requires the 115 guard (positive mean gain on validation 115 and "
         "at least 2 of 3 seeds). Bold rows: best baseline and current reference; `->` marks the best model by "
         "validation now.", "", "## Sources", ""]
    src = out["sources"].copy()
    L += [to_markdown(src), ""]
    for f, p in c["dec"]["files"].items():
        L.append(f"- decision file {f}: `{_rel(p)}`")
    L.append("")
    for task in TASKS:
        L += [out["headline"][task], "", to_markdown(out[task]), ""]
    L += ["## Selection notes (115 guard, fold-116 rows; not in the tables)", ""]
    L += out["selection_notes"] or ["- no selection.json or recipe.json yet"]
    L += ["", f"{out['fold116_excluded']} fold-116 rows (115 guard) are excluded from the tables.", "", "## Footnotes", ""]
    fn = out["footnotes"]
    if fn["superseded"]:
        L.append("- Superseded slugs" + (" (shown, --all)" if include_superseded else " (excluded; --all shows them)")
                 + ": " + "; ".join(fn["superseded"]))
    if fn["hidden"]:
        L.append("- Hidden models (115-guard references, fold 116 only): " + ", ".join(sorted(set(fn["hidden"]))))
    if fn["unregistered"]:
        L.append("- Unregistered slugs (shown as slug/model, round = max known round + 1): " + ", ".join(fn["unregistered"]))
    L.append(f"- `{_rel(OLD_REGISTRY)}` (round-1 / pilot schema) is superseded by `results/registry.json` and left "
             "untouched; rank_features and design_space still read it for their run-time reference.")
    L.append("- 95% CI = mean +- t(0.975, n-1) * sd / sqrt(n) over seeds; n = 1 shows [-]. Heuristics have one "
             "deterministic run. t1 rows use the '+stream' protocol; a heuristic without a stream run shows "
             "'(plain)'.")
    for n in out["notes"]:
        L.append(f"- note: {n}")
    for w in out["warnings"]:
        L.append(f"- WARNING: {w}")
    return "\n".join(L) + "\n"


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="Build results/LEADERBOARD.md from the saved result files.")
    ap.add_argument("--all", action="store_true", help="include superseded slugs and hidden models")
    ap.add_argument("--no-write", action="store_true", help="print only, do not write LEADERBOARD.md")
    ap.add_argument("--results-dir", default=None)
    a = ap.parse_args(argv)
    build(a.results_dir, None, include_superseded=a.all, write=not a.no_write)


def __getattr__(name):
    """Names only the pilot leaderboard defines (e.g. FOOTER, load_sources, reproduction_gap) are forwarded to
    improvements.leaderboard_pilot_round2, so the superseded pilot notebook 08_round2_final still imports."""
    if name.startswith("__"):
        raise AttributeError(name)
    import importlib
    pilot = importlib.import_module("improvements.leaderboard_pilot_round2")
    try:
        return getattr(pilot, name)
    except AttributeError:
        raise AttributeError(f"module 'improvements.leaderboard' has no attribute {name!r}") from None


if __name__ == "__main__":
    main()
