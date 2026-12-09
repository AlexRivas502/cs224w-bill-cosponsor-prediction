"""Round 2, notebook 09: the combined recipe per task, decided at run time from the files of notebooks 06-08.

What it does. For each task it reads the design-search winners (results/design_search_t1|t2/selection.json, notebooks
07 / 08), the rank-features verdict (results/rank_features/verdict.json, notebook 06), the cached baselines, the round-1
results and results/registry.json, and decides on VALIDATION rows only:
1. reference = the best 3-seed val-116 mean among the learned baselines and the improvements adopted in earlier rounds
   (registry adopted[task] true, or, if null, val gain > D_TOL vs the best baseline). Expected: lineage_g3 (t1), rgcn
   (t2). The 115-guard reference rows (<ref>_ref115, fold 116) written by 07 / 08 must be the same model.
2. design = the family pick with the highest val-116 mean (= the 07 / 08 selection.json winner; flagged if it failed
   the 115 guard, which is pass / fail only and never selects among picks);
   design_passes = val-116 gain vs reference > D_TOL and passed_115.
3. rf_on = verdict.rf_helps[task].
   - rf_on: the design pick's exact model and train config is retrained inside rank_features.active('rf') as
     combined_<task>: 3 seeds of validation 116 (fit 109-115), refit 109-116 at the same-seed E* (horizon max_epochs)
     and test 117, plus 3 seeds on validation 115 (fit 109-114). It must pass the adoption rule itself.
   - not rf_on: the recipe is the design pick (or, if it does not pass, the best-validation round-2 candidate: an 06 rf
     model or a 07 / 08 pick). Nothing is retrained; only seed 0 of the recipe's validation fit is re-run and must equal
     the source value within 1e-6 (and the same E*). recipe.json records copied_from = {slug, model}; no rows are
     duplicated (the leaderboard tags the source row 'round-2 final').
Label: adopted iff val-116 gain vs reference > D_TOL[task] and passed_115 (positive mean gain on 115 and >= 2 of 3
seeds above the reference 3-seed mean). strict_115, the max-of-candidates selection bias and the test delta are
reported. Test rows are loaded only after every decision is frozen (decision_sha1), and never change a label.

Why it stays leak-free. No new model and no new feature: the combination is a registered round-2 family under the
round-2 rank map (monotone, fitted on the supervision Congresses only). Every FoldData is guarded (nothing above 117,
fit Congresses as planned), every node feature name passes features.assert_allowed, and checks.perturbation_test (one
thread) runs on a trained model of each task. Congress 118 is never built and 119 is never loaded.
"""
from __future__ import annotations

import dataclasses
import gc
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from baselines import checks as bchecks
from baselines import config as bconfig
from baselines import report as breport
from baselines import train as btrain
from baselines.config import D_TOL
from baselines.features import assert_allowed
from baselines.graphs import NODE_TYPES

import improvements.design_space as DS
import improvements.leaderboard as LB
import improvements.rank_features as RF

SCHEMA_VERSION = 1
SLUG = "combined"
REPO = Path(__file__).resolve().parents[2]
IMP = REPO / "notebooks" / "improvements"
RESULTS = IMP / "results"
OUT_DIR = RESULTS / SLUG
BASELINE_CSV = REPO / "notebooks" / "baselines_results" / "reference_fold117_3seeds" / "results.csv"
LINEAGE_CSV = RESULTS / "lineage_memory" / "results.csv"
REGISTRY_JSON = RESULTS / "registry.json"
SEL_JSON = {t: RESULTS / DS.SLUG[t] / "selection.json" for t in ("t1", "t2")}
DS_CSV = {t: RESULTS / DS.SLUG[t] / "results.csv" for t in ("t1", "t2")}
RF_DIR = RESULTS / "rank_features"
VERDICT_JSON = RF_DIR / "verdict.json"
RF_CSV = RF_DIR / "results.csv"
FOLD, VAL, VAL2, MAX_CONGRESS = 117, 116, 115, 117
SEEDS = (0, 1, 2)
MAIN = {"t1": "Recall@20", "t2": "AUROC"}
PROTOCOL = {"t1": "stream", "t2": "plain"}
LEARNED_BASELINES = {"t1": ("pair_mlp", "hetero_sage", "rgcn", "lightgcn"),
                     "t2": ("pair_mlp", "hetero_sage", "rgcn", "lightgcn", "TabGBDT")}
EXPECTED_REF = {"t1": "lineage_g3", "t2": "rgcn"}
REPRO_TOL = 1e-6
FP_EPS = 1e-12
CHECK_TOL = 1e-9
DISPLAY = {"combined_t1": "09 Combined t1 (design pick + rank features)",
           "combined_t2": "09 Combined t2 (design pick + rank features)"}


def sha1_obj(obj) -> str:
    return hashlib.sha1(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()


def _norm(obj):
    """JSON round trip (tuples -> lists), for config comparisons."""
    return json.loads(json.dumps(obj, sort_keys=True, default=str))


def _msn(vals: dict) -> dict:
    v = np.array(list(vals.values()), float)
    return dict(mean=float(v.mean()) if len(v) else None, sd=float(v.std(ddof=1)) if len(v) > 1 else None,
                n=int(len(v)), per_seed={int(k): float(x) for k, x in vals.items()})


def out_dir(cfg) -> Path:
    out = OUT_DIR / "quick" if cfg.quick else OUT_DIR
    out.mkdir(parents=True, exist_ok=True)
    return out


def register(models_mod, config_mod) -> pd.DataFrame:
    """lineage_g3 (rank_features) and the round-2 families (design_space), plus the combined_<task> labels."""
    RF.register()
    tab = DS.register(models_mod, config_mod)
    for k, v in DISPLAY.items():
        models_mod.DISPLAY[k] = v
    return tab


# --- 1. Inputs ---------------------------------------------------------------------------------------------------------
def _read_csv(p: Path) -> pd.DataFrame:
    d = pd.read_csv(p)
    d["seed"] = pd.to_numeric(d["seed"], errors="coerce").fillna(-1).astype(int)
    d["fold"] = d["fold"].astype(int)
    d["t0"] = d["t0"].astype(int)
    assert not (d.fold >= 118).any(), f"{p}: fold-118 rows"
    return d


def load_inputs() -> dict:
    """Read and validate every input file. Raises (listing all of them) if any is missing or has the wrong schema.
    Result frames are kept whole here; decision code only sees decision_frame() (role 'val')."""
    need = dict(selection_t1=SEL_JSON["t1"], selection_t2=SEL_JSON["t2"], verdict=VERDICT_JSON,
                baselines=BASELINE_CSV, lineage=LINEAGE_CSV, registry=REGISTRY_JSON, results_t1=DS_CSV["t1"],
                results_t2=DS_CSV["t2"], results_rf=RF_CSV)
    missing = [f"{k}: {v}" for k, v in need.items() if not Path(v).exists()]
    if missing:
        raise FileNotFoundError("notebook 09 needs the outputs of 06, 07 and 08; missing:\n  " + "\n  ".join(missing))
    sel = {}
    for t in ("t1", "t2"):
        s = json.loads(SEL_JSON[t].read_text())
        if s.get("schema_version") != 1 or s.get("task") != t or "families" not in s or "reference" not in s:
            raise ValueError(f"{SEL_JSON[t]}: expected selection.json schema_version 1 for task {t}")
        sel[t] = s
    v = json.loads(VERDICT_JSON.read_text())
    if v.get("schema_version") != 1 or set(v.get("rf_helps", {})) < {"t1", "t2"} or "models" not in v:
        raise ValueError(f"{VERDICT_JSON}: expected verdict.json schema_version 1 with rf_helps t1 / t2")
    reg = LB.load_registry(REGISTRY_JSON)
    frames = dict(baselines=_read_csv(BASELINE_CSV), rank_features=_read_csv(RF_CSV),
                  design_search_t1=_read_csv(DS_CSV["t1"]), design_search_t2=_read_csv(DS_CSV["t2"]))
    for slug, idea in reg["ideas"].items():
        p = RESULTS / idea.get("results", f"{slug}/results.csv")
        if int(idea["round"]) < 2 and idea["status"] == "active" and p.exists():
            frames[slug] = _read_csv(p)
    assert "lineage_memory" in frames, "results/lineage_memory/results.csv is not registered as a round-1 idea"
    files = {k: dict(path=str(v), sha1=hashlib.sha1(Path(v).read_bytes()).hexdigest()) for k, v in need.items()}
    return dict(sel=sel, verdict=v, registry=reg, frames=frames, files=files)


def decision_frame(inp: dict) -> pd.DataFrame:
    """Every VALIDATION row (fold 117 = val 116, fold 116 = val 115) of the inputs, with a slug column. The decision
    code reads only this frame; test rows are not in it (asserted)."""
    parts = []
    for slug, d in inp["frames"].items():
        x = d[d.role == "val"].copy()
        x["slug"] = slug
        parts.append(x)
    f = pd.concat(parts, ignore_index=True)
    assert (f.role == "val").all(), "the decision frame must hold validation rows only"
    return f


def test_frame(inp: dict) -> pd.DataFrame:
    """The test rows (Congress 117), loaded only after the decisions are frozen; reported, never decisive."""
    parts = []
    for slug, d in inp["frames"].items():
        x = d[d.role == "test"].copy()
        x["slug"] = slug
        parts.append(x)
    f = pd.concat(parts, ignore_index=True)
    assert (f.fold == FOLD).all(), "test rows must be on Congress 117"
    return f


def seeds_of(frame: pd.DataFrame, slug: str, model: str, task: str, fold: int, metric: str | None = None) -> dict:
    d = frame[(frame.slug == slug) & (frame.model == model) & (frame.task == task) & (frame.fold == fold)
              & (frame.t0 == 0) & (frame.protocol == PROTOCOL[task]) & (frame.metric == (metric or MAIN[task]))]
    assert not d.duplicated("seed").any(), f"duplicate seeds: {slug}/{model} {task} fold {fold}"
    return {int(s): float(v) for s, v in zip(d.seed, d.value)}


# --- 2. Decisions (validation only) ------------------------------------------------------------------------------------
def reference(task: str, inp: dict, frame: pd.DataFrame) -> dict:
    """Best 3-seed val-116 mean among the learned baselines and the earlier-round improvements adopted for the task
    (registry adopted[task] true, or null and val gain > D_TOL vs the best baseline). Validation rows only."""
    assert (frame.role == "val").all()
    pool = []
    for m in LEARNED_BASELINES[task]:
        s = seeds_of(frame, "baselines", m, task, FOLD)
        if s:
            pool.append(dict(slug="baselines", model=m, val=_msn(s), how="learned baseline"))
    bb = max(pool, key=lambda r: r["val"]["mean"])
    for slug, idea in inp["registry"]["ideas"].items():
        if int(idea["round"]) >= 2 or idea["status"] != "active" or slug not in inp["frames"]:
            continue
        for m, info in idea["models"].items():
            if task not in info.get("tasks", []) or info.get("hidden"):
                continue
            s = seeds_of(frame, slug, m, task, FOLD)
            if not s:
                continue
            flag = (info.get("adopted") or {}).get(task)
            st = _msn(s)
            if flag is None:
                flag, how = bool(st["mean"] - bb["val"]["mean"] > D_TOL[task]), "recomputed (gain vs best baseline)"
            else:
                how = "registry adopted"
            if flag:
                pool.append(dict(slug=slug, model=m, val=st, how=how))
    ref = max(pool, key=lambda r: r["val"]["mean"])
    return dict(ref, task=task, best_baseline=bb, pool=[dict(slug=p["slug"], model=p["model"],
                                                            val_mean=p["val"]["mean"]) for p in pool])


def ref115(task: str, ref: dict, inp: dict, frame: pd.DataFrame) -> dict:
    """The reference's val-115 seeds from the <ref>_ref115 rows of notebook 07 / 08 (must be the same model)."""
    sel = inp["sel"][task]
    if sel["reference"]["model"] != ref["model"]:
        raise AssertionError(f"{task}: selection.json reference {sel['reference']['model']!r} != run-time reference "
                             f"{ref['model']!r}; the 115 rows would belong to another model")
    name = f"{ref['model']}_ref115"
    s = seeds_of(frame, DS.SLUG[task], name, task, VAL)
    if len(s) != len(SEEDS):
        raise AssertionError(f"{task}: {name} has {len(s)} fold-116 rows in {DS_CSV[task]}, expected {len(SEEDS)}")
    return dict(model=name, **_msn(s))


def exact_configs(task: str, fam: str, cand: dict, stage: str) -> tuple:
    """(registered, model config, TrainConfig) of a pick at a stage; GH uses the pick's recorded width. The confirm116
    configs must equal the candidate's model_cfg / train_cfg in selection.json (asserted)."""
    d = cand["model_cfg"].get("d") if fam == "GH" else None
    name, m, t = DS.family_configs(task, fam, cand["design"], DS.stage_tuned_on(task, fam, stage), d)
    if stage == "confirm116":
        a, b = _norm(bconfig.config_dict(m)), _norm(cand["model_cfg"])
        if a != b:
            diff = {k: (a.get(k), b.get(k)) for k in set(a) | set(b) if a.get(k) != b.get(k)}
            raise AssertionError(f"{task} {fam} {cand['id']}: rebuilt model config differs from selection.json: {diff}")
        if _norm(bconfig.config_dict(t)) != _norm(cand["train_cfg"]):
            raise AssertionError(f"{task} {fam} {cand['id']}: rebuilt train config differs from selection.json")
    return name, m, t


def design_decision(task: str, ref: dict, r115: dict, inp: dict, frame: pd.DataFrame) -> dict:
    """Family picks of 07 / 08 with val116 / val115 recomputed from the result rows (cross-checked with
    selection.json); design = the pick with the best val116 mean (= selection.json winner; 115 never selects)."""
    sel, slug = inp["sel"][task], DS.SLUG[task]
    picks = []
    for fam, e in sel["families"].items():
        if e.get("pick") is None:
            continue
        cand = next(c for c in e["candidates"] if c["id"] == e["pick"])
        v116 = seeds_of(frame, slug, e["model_name"], task, FOLD)
        v115 = seeds_of(frame, slug, e["model_name"], task, VAL)
        if len(v116) != len(SEEDS):
            raise AssertionError(f"{task} {fam}: {len(v116)} val-116 rows for {e['model_name']}")
        st = _msn(v116)
        if abs(st["mean"] - e["pick_val116"][0]) > CHECK_TOL:
            raise AssertionError(f"{task} {fam}: val116 mean {st['mean']} != selection.json {e['pick_val116'][0]}")
        for s, v in cand.get("val116_seeds", {}).items():
            assert abs(v116[int(s)] - float(v)) <= CHECK_TOL, f"{task} {fam} seed {s}: results.csv != selection.json"
        rule = DS.check115_rule(v115, r115["per_seed"], task)
        if rule["passed_115"] != bool(e["passed_115"]):
            raise AssertionError(f"{task} {fam}: recomputed passed_115 {rule['passed_115']} != selection.json")
        exact_configs(task, fam, cand, "confirm116")
        gain = st["mean"] - ref["val"]["mean"]
        picks.append(dict(slug=slug, family=fam, model=e["model_name"], cand_id=cand["id"], design=cand["design"],
                          design_str=cand.get("design_str"), cand=cand, val116=st, val115=_msn(v115),
                          gain116=gain, gain_vs_best_baseline=st["mean"] - ref["best_baseline"]["val"]["mean"],
                          gain115=rule["gain115"], wins115=rule["wins"], passed_115=rule["passed_115"],
                          strict_115=rule["strict_115"],
                          passes=bool(gain - D_TOL[task] > FP_EPS and rule["passed_115"]),
                          E_star={int(k): int(v) for k, v in cand["E_star_seeds"].items()},
                          bias=float((e.get("winners_curse_note") or {}).get("expected_bias") or 0.0)))
    # design = the pick with the highest val-116 mean (= the selection.json winner of 07 / 08). The 115 guard is
    # pass / fail only and never selects among the family picks (as in 07 / 08: "115 never selects"); selecting the
    # best PASSING pick would use 115 as a selector and then reuse the same 115 fits as the confirmation.
    design = max(picks, key=lambda p: p["val116"]["mean"]) if picks else None
    w = (sel.get("winner") or {}).get("family")
    if design is not None and w is not None and design["family"] != w:
        raise AssertionError(f"{task}: design pick {design['family']} != selection.json winner {w}")
    return dict(picks=picks, design=design, flagged_no_pass=bool(design is not None and not design["passed_115"]),
                design_passes=bool(design and design["passes"]))


def rf_decision(task: str, inp: dict, frame: pd.DataFrame) -> dict:
    """rf_on = verdict.rf_helps[task]; the rf candidates (06 models of the task) with val116 from the result rows."""
    v = inp["verdict"]
    h = v["rf_helps"][task]
    cands = []
    for m in v["models"]:
        if m["task"] != task:
            continue
        s = seeds_of(frame, "rank_features", m["name"], task, FOLD)
        if not s:
            raise AssertionError(f"{task}: verdict model {m['name']} has no validation rows in {RF_CSV}")
        st = _msn(s)
        assert abs(st["mean"] - m["val_rf"]["mean"]) <= CHECK_TOL, f"{m['name']}: results.csv != verdict.json"
        cands.append(dict(slug="rank_features", model=m["name"], base=m["model"], val116=st,
                          paired_gain=m["paired"]["mean"], n_pos=m["paired"]["n_pos"],
                          transform_helps=bool(m["transform_helps"])))
    return dict(rf_on=bool(h["value"]), source_models=list(h["source_models"]), candidates=cands)


def plan(task: str, inp: dict, frame: pd.DataFrame) -> dict:
    """The validation-only decision of a task before any fit: reference, design, rf_on and the action
    ('retrain' = combined_<task> under rf, or 'copy' = recipe copied from its source, with a seed-0 repro fit)."""
    assert (frame.role == "val").all(), "decisions read validation rows only"
    ref = reference(task, inp, frame)
    if ref["model"] != EXPECTED_REF[task]:
        print(f"note: {task} reference is {ref['model']} (expected {EXPECTED_REF[task]})")
    r115 = ref115(task, ref, inp, frame)
    des = design_decision(task, ref, r115, inp, frame)
    rf = rf_decision(task, inp, frame)
    reasons = []
    if des["design"] is None:
        reasons.append("no confirmed design pick in selection.json")
    elif des["flagged_no_pass"]:
        reasons.append("the highest-val116 family pick failed the 115 guard (flagged; 115 never selects)")
    if rf["rf_on"] and des["design"] is not None:
        action, src = "retrain", None
        reasons.append(f"rf_helps[{task}] (source {', '.join(rf['source_models'])}): retrain the design pick under rf")
    else:
        action = "copy"
        if rf["rf_on"]:
            reasons.append("rf_helps but no design pick to combine with")
        if des["design_passes"]:
            src = _src_of_pick(des["design"])
            reasons.append("design pick passes the adoption rule; recipe = design pick, not retrained")
        else:
            src = best_round2(des, rf, None)
            reasons.append("nothing passes; recipe = best-validation round-2 candidate (not adopted)")
    p = dict(task=task, reference=ref, ref115=r115, design=des, rf=rf, action=action, source=src, reasons=reasons)
    p["decision_sha1"] = sha1_obj(_decision_core(p))
    return p


def _src_of_pick(p: dict) -> dict:
    return dict(kind="design", slug=p["slug"], model=p["model"], family=p["family"], val116=p["val116"],
                val115=p["val115"], gain115=p["gain115"], wins115=p["wins115"], passed_115=p["passed_115"],
                strict_115=p["strict_115"], bias=p["bias"])


def best_round2(des: dict, rf: dict, combined: dict | None) -> dict:
    """Best val116 mean among the round-2 candidates of a task: 07 / 08 picks, 06 rf models and (if trained) the
    combination. Never a baseline or an incumbent."""
    pool = [_src_of_pick(p) for p in des["picks"]]
    pool += [dict(kind="rf", slug=c["slug"], model=c["model"], base=c["base"], val116=c["val116"], val115=None,
                  gain115=None, wins115=None, passed_115=False, strict_115=False, bias=0.0) for c in rf["candidates"]]
    if combined is not None:
        pool.append(combined)
    if not pool:
        raise AssertionError("no round-2 candidate for this task")
    return max(pool, key=lambda r: r["val116"]["mean"])


def _decision_core(p: dict) -> dict:
    d = p["design"]["design"]
    return dict(task=p["task"], ref=p["reference"]["model"], ref_val=p["reference"]["val"]["mean"],
                design=None if d is None else [d["family"], d["model"], d["val116"]["mean"], d["passed_115"]],
                design_passes=p["design"]["design_passes"], rf_on=p["rf"]["rf_on"], action=p["action"],
                source=None if p["source"] is None else [p["source"]["slug"], p["source"]["model"]])


# --- 3. Fits ----------------------------------------------------------------------------------------------------------
class PickSession(DS.Session):
    """design_space.Session whose configs for the pick's family are the pick's exact configs (GH keeps the recorded
    width, so a rank-mapped FoldData with extra indicator columns does not re-solve it)."""

    def __init__(self, task, corpus, cfg, out_dir, printer, pick: dict):
        super().__init__(task, corpus, cfg, out_dir=out_dir, printer=printer)
        self.pick = pick

    def configs(self, fam, design, stage="confirm", tuned_on=None):
        if fam != self.pick["family"]:
            return super().configs(fam, design, stage, tuned_on)
        name, m, t = exact_configs(self.task, fam, self.pick["cand"], stage)
        if tuned_on is not None:
            m = dataclasses.replace(m, tuned_on=tuple(sorted(int(x) for x in tuned_on)))
        return name, m, t, DS.FAMILIES[(self.task, fam)]["model"]


def _quiet(msg, **kw):
    print(msg, flush=True)


def _feature_check(d, label: str) -> dict:
    """features.assert_allowed on every node feature name (incl. zero__ indicators) and max Congress <= 117."""
    assert max(d.congresses) <= MAX_CONGRESS and 118 not in d.congresses and 119 not in d.congresses
    names = set()
    for g in d.graphs.values():
        fn = getattr(g, "feature_names", {}) or {}
        for t in NODE_TYPES:
            names |= set(map(str, fn.get(t, [])))
    assert_allowed(sorted(names))
    ind = sorted(n for n in names if n.startswith("zero__"))
    return dict(fd=label, n_names=len(names), indicators=ind, max_congress=int(max(d.congresses)),
                fit=list(d.fit_congresses), norm=getattr(d, "norm_mode", "z"))


def _perturbation(model, d, corpus, k: int, task: str) -> dict:
    """checks.perturbation_test (threads 1) on Congress k; raises if a score moves or no bill is touched."""
    dd = d if (task == "t1" or d.blocks.get(k)) else DS._PertData(d, k, corpus)
    if hasattr(model, "prepare"):
        model.prepare(d, [k])
    model.eval()
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        res = bchecks.perturbation_test(model, dd, corpus, k, task, PROTOCOL[task])
    finally:
        torch.set_num_threads(old)
    row = dict(task=task, congress=k, days=[r["day"] for r in res], bills=int(sum(r["bills"] for r in res)),
               ok=bool(all(r["ok"] for r in res)))
    assert row["ok"] and row["bills"] > 0, f"perturbation test failed or touched no bill: {row}"
    return row


def _load_model(sess, rec: dict, data):
    from baselines.models import build_model
    name, mcfg, _, _ = sess.configs(rec["family"], rec["design"], rec["stage"])
    m = build_model(name, mcfg, sess.meta(data))
    m.load_state_dict(torch.load(rec["model_file"], map_location="cpu", weights_only=True))
    return m


def _release() -> None:
    """Drop cached FoldData (one task-restricted FoldData at a time)."""
    btrain.clear_cache()
    gc.collect()


def repro_fit(p: dict, cfg, corpus, out: Path, log=_quiet) -> dict:
    """Seed-0 validation re-run of a copied recipe (not rf_on): |session - source| <= 1e-6 and the same E*, then the
    perturbation test on that model (Congress 116) and the feature allowlist. A design pick is fitted through
    design_space.confirm_fit (resumable; state dict saved); an 06 rf model through rank_features.fit_eval in
    active('rf')."""
    task, src = p["task"], p["source"]
    source_val = src["val116"]["per_seed"][0]
    if src["kind"] == "design":
        pick = next(x for x in p["design"]["picks"] if x["model"] == src["model"])
        sess = PickSession(task, corpus, RF.task_cfg(cfg, task), out, log, pick)
        sess.ref = dict(model=p["reference"]["model"])
        rec = DS.confirm_fit(sess, pick["family"], pick["design"], 0, VAL, stage="confirm116", cand_id=pick["cand_id"],
                             result_name=pick["model"], variant="repro09")
        if rec.get("status") != "ok":
            raise RuntimeError(f"{task} repro fit failed: {rec.get('status')} {rec.get('error')}")
        data = sess.data("val")
        mfile = out / "models" / f"repro_{task}_{pick['model']}_seed0.pt"
        if rec.get("_model") is not None:
            mfile.parent.mkdir(parents=True, exist_ok=True)
            torch.save(rec["_model"].state_dict(), mfile)
            model = rec["_model"]
        else:
            if not mfile.exists():
                raise FileNotFoundError(f"{mfile} missing for a resumed repro fit; delete the repro09 record of {task} "
                                        f"from {out / 'confirm_runs.jsonl'} and re-run")
            model = _load_model(sess, dict(rec, model_file=str(mfile)), data)
        session_val, e_star, e_src = float(rec["val"]), int(rec["best_epoch"]), pick["E_star"].get(0)
        fchk = _feature_check(data, f"val {task}")
        pert = _perturbation(model, data, corpus, VAL, task)
        del model, data, sess
        _release()
    else:
        btrain.clear_cache()
        with RF.active("rf"):
            o = RF.fit_eval(src["base"], task, FOLD, "val", 0, cfg, corpus, mode="rf", rname=src["model"])
            m0, _ = bconfig.model_config(src["base"], task, "frozen")
            ct = RF.task_cfg(cfg, task)
            data = btrain.fold_data(corpus, FOLD, "val", 0, ct, ct.H, ct.use_title, m0.phi_norm)
            session_val, e_star = RF.main_value(o.result), int(o.best_epoch)
            pv = RF_DIR / "paired_vs_z.csv"
            e_src = None
            if pv.exists():
                q = pd.read_csv(pv)
                q = q[(q.task == task) & (q.name == src["model"]) & (q.seed == 0)]
                e_src = int(q.best_epoch_rf.iloc[0]) if len(q) else None
            fchk = _feature_check(data, f"val {task} rf")
            pert = _perturbation(o.fit.model, data, corpus, VAL, task)
            del o, data
            _release()
    diff = session_val - source_val
    rep = dict(task=task, model=src["model"], slug=src["slug"], seed=0, source_val=source_val, session_val=session_val,
               diff=diff, E_star_session=e_star, E_star_source=e_src, tol=REPRO_TOL, quick=bool(cfg.quick),
               feature_check=fchk, perturbation=pert)
    if not cfg.quick:
        assert abs(diff) <= REPRO_TOL, f"{task} {src['model']}: seed-0 val {session_val} != source {source_val}"
        assert e_src is None or e_star == e_src, f"{task} {src['model']}: E* {e_star} != source {e_src}"
    rep["ok"] = bool(cfg.quick or abs(diff) <= REPRO_TOL)
    log(f"[repro {task}] {src['model']} seed 0 val {MAIN[task]} {session_val:.6f} vs source {source_val:.6f} "
        f"(diff {diff:+.1e}, E* {e_star}/{e_src}); perturbation {pert['bills']} bills ok")
    return rep


def combined_fits(p: dict, cfg, corpus, out: Path, log=_quiet) -> dict:
    """rf_on: the design pick's exact configs inside rank_features.active('rf') as combined_<task>: val 116 x 3 seeds
    (fit 109-115), val 115 x 3 seeds (fit 109-114), refit 109-116 at the same-seed E* and test 117. Resumable
    (design_space store; variant 'rf-<rank_map sha1>'). Leak checks on every FoldData and the seed-0 refit model."""
    task = p["task"]
    pick = p["design"]["design"]
    rname = f"combined_{task}"
    variant = f"rf-{RF.rank_map_sha1()[:12]}"
    fam, design = pick["family"], pick["design"]
    btrain.clear_cache()
    recs = dict(val={}, val115={}, refit={})
    fchk, pert = [], None
    with RF.active("rf"):
        sess = PickSession(task, corpus, RF.task_cfg(cfg, task), out, log, pick)
        sess.ref = dict(model=p["reference"]["model"])
        jobs = [("val", s) for s in SEEDS] + [("val115", s) for s in SEEDS] + [("refit", s) for s in SEEDS]
        t_start = time.time()
        for i, (kind, s) in enumerate(jobs):
            if kind == "val":
                r = DS.confirm_fit(sess, fam, design, s, VAL, stage="combined116", cand_id=pick["cand_id"],
                                   result_name=rname, variant=variant)
                val_txt = f"val116 {r.get('val', float('nan')):.4f} E*={r.get('best_epoch')}"
            elif kind == "val115":
                r = DS.confirm_fit(sess, fam, design, s, VAL2, stage="combined115", cand_id=pick["cand_id"],
                                   result_name=rname, variant=variant)
                val_txt = f"val115 {r.get('val', float('nan')):.4f}"
            else:
                r = DS.final_refit(sess, fam, design, s, recs["val"][s]["best_epoch"], result_name=rname,
                                   save_model=(s == SEEDS[0]), variant=variant)
                val_txt = f"refit@E*={r.get('stop_epoch')} test117 (reported) {r.get('test', float('nan')):.4f}"
            if r.get("status") != "ok":
                raise RuntimeError(f"{rname} {kind} seed {s}: {r.get('status')} {r.get('error')}")
            recs[kind][s] = r
            sess.line(f"[{i + 1}/{len(jobs)}] {rname} seed={s} {val_txt} "
                      f"({'new' if r.get('_fresh') else 'resumed'}, {time.time() - t_start:.0f}s)")
        for kind in ("val", "val115", "refit"):
            d = sess.data(kind)
            assert getattr(d, "norm_mode", None) == "rm", f"{kind} FoldData is not rank-mapped"
            fchk.append(_feature_check(d, f"{kind} {task} rf"))
        rd = sess.data("refit")
        r0 = recs["refit"][SEEDS[0]]
        model = sess.models.get((fam, SEEDS[0], variant))
        if model is None:
            model = _load_model(sess, r0, rd)
        pert = _perturbation(model, rd, corpus, FOLD, task)
        keys = [r["key"] for k in ("val", "val115", "refit") for r in recs[k].values()]
        rows = sess.runs.rows(keys)
        del model, rd, sess
        _release()
    rows = rows[breport.ROW_COLS].copy()
    rows["seed"] = rows["seed"].astype(int)
    v116 = {s: float(r["val"]) for s, r in recs["val"].items()}
    v115 = {s: float(r["val"]) for s, r in recs["val115"].items()}
    return dict(model=rname, variant=variant, val116=v116, val115=v115,
                E_star={s: int(r["best_epoch"]) for s, r in recs["val"].items()},
                test_keys=[r["key"] for r in recs["refit"].values()], rows=rows, feature_checks=fchk,
                perturbation=pert)


# --- 4. Final decision, outputs ------------------------------------------------------------------------------------------
def finalize(p: dict, comb: dict | None) -> dict:
    """The recipe and its label from validation only (combined val116 / val115 if retrained). Freezes decision_sha1."""
    task, ref, r115 = p["task"], p["reference"], p["ref115"]
    tol = D_TOL[task]
    des, rf = p["design"], p["rf"]
    reasons = list(p["reasons"])
    combo = None
    if comb is not None:
        st, s115 = _msn(comb["val116"]), _msn(comb["val115"])
        rule = DS.check115_rule(comb["val115"], r115["per_seed"], task)
        gain = st["mean"] - ref["val"]["mean"]
        npool = 2 if des["design"] is not None else 1
        combo = dict(kind="combined", slug=SLUG, model=comb["model"], val116=st, val115=s115, gain115=rule["gain115"],
                     wins115=rule["wins"], passed_115=rule["passed_115"], strict_115=rule["strict_115"],
                     bias=float(st["sd"] / math.sqrt(math.pi)) if (npool >= 2 and st["sd"]) else 0.0,
                     passes=bool(gain - tol > FP_EPS and rule["passed_115"]), E_star=comb["E_star"])
        dp = des["design"]
        if combo["passes"] and (not des["design_passes"] or st["mean"] > dp["val116"]["mean"] + FP_EPS):
            src = combo
            reasons.append("combined passes the adoption rule" + (" and beats the design pick on val116"
                                                                    if des["design_passes"] else ""))
        elif des["design_passes"]:
            src = _src_of_pick(dp)
            reasons.append("combined does not beat the passing design pick on validation; recipe = design pick")
        else:
            src = best_round2(des, rf, combo)
            reasons.append("neither the combination nor the design passes; recipe = best-validation round-2 candidate")
    else:
        src = p["source"]
    gain = src["val116"]["mean"] - ref["val"]["mean"]
    adopted = bool(src["kind"] != "rf" and gain - tol > FP_EPS and src.get("passed_115"))
    if src["kind"] == "rf":
        reasons.append("rf models alone have no 115 check and are never labelled adopted")
    dec = dict(task=task, recipe_kind=src["kind"], slug=src["slug"], model=src["model"], val116=src["val116"],
               val115=src.get("val115"), gain_val116_vs_ref=gain,
               gain_val116_vs_best_baseline=src["val116"]["mean"] - ref["best_baseline"]["val"]["mean"],
               gain115=src.get("gain115"), wins115=src.get("wins115"), passed_115=bool(src.get("passed_115")),
               strict_115=bool(src.get("strict_115")), selection_bias=float(src.get("bias") or 0.0), adopted=adopted,
               label="adopted" if adopted else "not adopted", retrained=src["kind"] == "combined",
               copied_from=None if src["kind"] == "combined" else dict(slug=src["slug"], model=src["model"]),
               combined=combo, reasons=reasons)
    dec["decision_sha1"] = sha1_obj({k: dec[k] for k in ("task", "slug", "model", "adopted", "retrained")}
                                    | dict(val=src["val116"]["mean"], plan=p["decision_sha1"]))
    return dec


def attach_test(dec: dict, p: dict, inp: dict, comb: dict | None) -> dict:
    """Test-117 stats of the recipe and the reference (reported only); decision_sha1 must not change."""
    sha = dec["decision_sha1"]
    task = dec["task"]
    tf = test_frame(inp)
    if comb is not None:
        extra = comb["rows"][comb["rows"].role == "test"].copy()
        extra["slug"] = SLUG
        tf = pd.concat([tf, extra], ignore_index=True)
    tf["seed"] = pd.to_numeric(tf["seed"], errors="coerce").fillna(-1).astype(int)

    def test_of(slug, model):
        d = tf[(tf.slug == slug) & (tf.model == model) & (tf.task == task) & (tf.fold == FOLD) & (tf.t0 == 0)
               & (tf.protocol == PROTOCOL[task]) & (tf.metric == MAIN[task])]
        return _msn({int(s): float(v) for s, v in zip(d.seed, d.value)})
    ref = p["reference"]
    dec["test117"] = test_of(dec["slug"], dec["model"])
    dec["reference_test117"] = test_of(ref["slug"], ref["model"])
    bb = ref["best_baseline"]
    dec["best_baseline_test117"] = test_of(bb["slug"], bb["model"])
    t, r = dec["test117"]["mean"], dec["reference_test117"]["mean"]
    dec["delta_test117_vs_ref_info"] = None if (t is None or r is None) else t - r
    assert dec["decision_sha1"] == sha, "a test number changed a decision"
    return dec


def recipe_doc(plans: dict, decs: dict, reps: dict, cfg) -> dict:
    """recipe.json (schema_version 1)."""
    tasks = {}
    for task, p in plans.items():
        d = decs[task]
        des = p["design"]
        tasks[task] = dict(
            model=d["model"], source=d["slug"], recipe_kind=d["recipe_kind"], retrained=d["retrained"],
            copied_from=d["copied_from"], adopted=d["adopted"], label=d["label"], reasons=d["reasons"],
            reference=dict(model=p["reference"]["model"], slug=p["reference"]["slug"], how=p["reference"]["how"],
                           val116=p["reference"]["val"], val115=dict(model=p["ref115"]["model"],
                                                                     mean=p["ref115"]["mean"], sd=p["ref115"]["sd"],
                                                                     per_seed=p["ref115"]["per_seed"]),
                           test117_reported=d.get("reference_test117"), pool=p["reference"]["pool"]),
            best_baseline=dict(model=p["reference"]["best_baseline"]["model"],
                               val116=p["reference"]["best_baseline"]["val"],
                               test117_reported=d.get("best_baseline_test117")),
            design=None if des["design"] is None else dict(
                family=des["design"]["family"], model=des["design"]["model"], slug=des["design"]["slug"],
                cand_id=des["design"]["cand_id"], design=des["design"]["design"],
                design_str=des["design"]["design_str"], val116=des["design"]["val116"],
                val115=des["design"]["val115"], gain116=des["design"]["gain116"], gain115=des["design"]["gain115"],
                passed_115=des["design"]["passed_115"], design_passes=des["design_passes"],
                flagged_no_pass=des["flagged_no_pass"]),
            design_picks=[dict(family=x["family"], model=x["model"], val116=x["val116"]["mean"],
                               gain116=x["gain116"], gain115=x["gain115"], passed_115=x["passed_115"])
                          for x in des["picks"]],
            rf_on=p["rf"]["rf_on"], rf_evidence=dict(source_models=p["rf"]["source_models"],
                                                     models=[{k: c[k] for k in ("model", "paired_gain", "n_pos",
                                                                                "transform_helps")}
                                                             for c in p["rf"]["candidates"]]),
            val116=d["val116"], val115=d["val115"], test117_reported=d.get("test117"),
            deltas=dict(val116_vs_ref=d["gain_val116_vs_ref"], val116_vs_best_baseline=d["gain_val116_vs_best_baseline"],
                        test117_vs_ref_info_only=d.get("delta_test117_vs_ref_info")),
            check115=dict(gain115=d["gain115"], wins=d["wins115"], passed_115=d["passed_115"],
                          strict_115=d["strict_115"]),
            selection_bias=d["selection_bias"], combined=d["combined"], repro=reps.get(task),
            decision_sha1=d["decision_sha1"], plan_sha1=p["decision_sha1"], d_tol=D_TOL[task])
    return dict(schema_version=SCHEMA_VERSION, slug=SLUG, fold=FOLD, quick=bool(cfg.quick), tasks=tasks,
                rules=("reference = best val116 mean among learned baselines and earlier adopted improvements; design = "
                       "family pick with the best val116 mean (= selection.json winner; 115 never selects); rf_on = verdict.rf_helps; "
                       "adopted = val116 gain vs reference > D_TOL and passed_115 (mean gain on 115 > 0 and >= 2 of 3 "
                       "seeds above the reference mean); rf models alone are never adopted; test 117 reported only"),
                recommendation=("before any write-up of a round-2 win, confirm on rolling folds: validate 115 / test "
                                "116, and validate 114 / test 115"))


def summary_table(plans: dict, decs: dict) -> pd.DataFrame:
    """Two rows per task: the reference and the recipe (validation decides, test reported)."""
    rows = []
    for task, p in plans.items():
        d, ref = decs[task], p["reference"]

        def f(s):
            return "-" if not s or s.get("mean") is None else (
                f"{s['mean']:.4f}" + (f" +- {s['sd']:.4f}" if s.get("sd") is not None else ""))
        rows.append({"task": task, "row": "reference", "model": f"{ref['model']} ({ref['slug']})",
                     f"val116": f(ref["val"]), "val115": f(p["ref115"]), "test117 (reported)": f(d.get("reference_test117")),
                     "d val vs ref": "-", "d val vs best baseline": f"{ref['val']['mean'] - ref['best_baseline']['val']['mean']:+.4f}",
                     "115 check": "-", "d test vs ref (info)": "-", "label": "reference"})
        rows.append({"task": task, "row": "recipe", "model": f"{d['model']} ({d['slug']}"
                     + (", retrained)" if d["retrained"] else ", copied)"),
                     "val116": f(d["val116"]), "val115": f(d["val115"]), "test117 (reported)": f(d.get("test117")),
                     "d val vs ref": f"{d['gain_val116_vs_ref']:+.4f}",
                     "d val vs best baseline": f"{d['gain_val116_vs_best_baseline']:+.4f}",
                     "115 check": "-" if d["gain115"] is None else
                     f"{d['gain115']:+.4f} ({d['wins115']}/3) {'pass' if d['passed_115'] else 'fail'}"
                     + (" strict" if d["strict_115"] else ""),
                     "d test vs ref (info)": "-" if d.get("delta_test117_vs_ref_info") is None
                     else f"{d['delta_test117_vs_ref_info']:+.4f}",
                     "label": d["label"] + (f" (bias ~{d['selection_bias']:.4f})" if d["selection_bias"] else "")})
    return pd.DataFrame(rows).set_index(["task", "row"])


def save(plans: dict, decs: dict, reps: dict, combs: dict, inp: dict, cfg, out: Path, timer=None) -> dict:
    """recipe.json, results_meta.json and (only if retrained) results.csv. Asserts no fold-118 rows and no test row
    off Congress 117."""
    doc = recipe_doc(plans, decs, reps, cfg)
    (out / "recipe.json").write_text(json.dumps(doc, indent=1, default=DS._json_default))
    parts = [c["rows"] for c in combs.values() if c is not None]
    meta = dict(notebook="09", slug=SLUG, fold=FOLD, seeds=list(SEEDS), quick=bool(cfg.quick), threads=cfg.threads,
                inputs=inp["files"], rank_map_sha1=RF.rank_map_sha1(),
                retrained={t: c is not None for t, c in combs.items()},
                recipes={t: dict(model=d["model"], slug=d["slug"], label=d["label"]) for t, d in decs.items()},
                d_tol=dict(D_TOL))
    res_path = None
    if parts:
        df = pd.concat(parts, ignore_index=True)[breport.ROW_COLS]
        df["seed"] = df["seed"].astype(int)
        assert not (df.fold >= 118).any(), "fold-118 rows"
        assert not ((df.role == "test") & (df.fold != FOLD)).any(), "test rows off Congress 117"
        assert set(df.fold) <= {FOLD, VAL} and not ((df.fold == VAL) & (df.role != "val")).any()
        assert not df.duplicated(["fold", "role", "task", "model", "seed", "metric"]).any()
        res_path = breport.save_results(df, out, timer, extra=meta)
    else:
        if (out / "results.csv").exists():
            print(f"WARNING: {out / 'results.csv'} exists from an earlier retrained run but nothing was retrained now; "
                  "the leaderboard will still read it. Move it away if it is stale.")
        if timer is not None:
            meta["timing_s"] = {k: round(v, 2) for k, v in timer.stages.items()}
        (out / "results_meta.json").write_text(json.dumps(meta, indent=1, default=str))
    return dict(recipe=out / "recipe.json", results=res_path, meta=out / "results_meta.json", doc=doc)
