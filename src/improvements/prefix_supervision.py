"""Idea 09 (round 3), prefix supervision: train lineage_g3 on several prefixes of each bill's cosponsor sequence.

What it is. GraphRNN (You et al. 2018; lecture 18) generates a graph as a sequence of steps and trains on EVERY
prefix of the sequence with teacher forcing: at step i the model sees the true sequence up to i and is scored on
step i+1. A bill's cosponsor list is a sequence in time. The baselines train on one prefix per bill (t0 = 0:
given the day-0 cosponsors, who joins in days 1-30). Here every supervision bill also gives prefix examples at
t in a pre-declared set T: "given everything known at day t (graph, x_b and stream phi at cutoff intro + t), rank
the eligible same-chamber legislators by who joins in (t, t+30]". Eligibility excludes the sponsor, every in-pool
member who joined with lag <= t (teacher forcing: the true prefix is given, and it is never a target), and anyone
out of office in pool month pm{t}. A prefix example is kept only if it is uncensored at t and has >= 1 positive
(the unchanged data.t1_blocks rules).

The model is lineage_g3 unchanged (`PrefixLineageG3` subclasses `LineageG3` and adds no parameter). Only the
training examples change. Evaluation is t0 = 0 only, on the same bills and with the same metrics as the
baselines, through the inherited forward.

Step-matched schedule. Every epoch has exactly lineage_g3's steps_per_epoch: it consumes N_0 examples (the day-0
supervision count), in batches of 256, drawn from a stream of fresh permutations of the union of prefix examples.
Horizon, warmup, validation cadence, patience, val_smooth, max_epochs and the refit E* semantics are identical to
lineage_g3, so only the composition of the examples changes. With T = {0} the sampler reproduces
train.make_steps(mix=True) step for step and `fit_prefix` reproduces train.fit (check C0).

Why it stays leak-free. Prefix examples come only from the supervision Congresses of the FoldData in use (never
the validation or test Congress; asserted). Each is built by the audited baselines code at its own cutoff:
build_graph(k, t) (target edges dated <= intro + t), t1_blocks(k, t) (positives in (t, t+30], already-joined
members excluded) and block_phi (stream pair features exact to the day of intro + t). The roster / pool columns
sm{t} / pm{t} and the censoring flags for t = 14, 30 are computed at runtime with an exact port of
data.py's loop (checked bit-for-bit against data.py for t = 0, 7); data.py is never edited. Per-example asserts
(check_prefix_data) re-verify cutoffs, censoring, eligibility, the label window inside Congress k, an independent
pandas recount of x_b, and stream exactness. No new feature exists (the names in PFX_NAMES are bookkeeping only).
Legislator / committee states of a prefix graph equal those of the day-0 graph of the same Congress (they read
history only; asserted with torch.equal), so they are shared.

Rejected before running. (1) Event-based prefixes ("after the m-th cosponsor joined") need a per-bill cutoff;
build_graph, tbill_features, T1Block.cut and pair_features take one scalar t0 per block, and a re-implementation
carries leak risk that cannot be audited within the round. (2) Full-pass epochs (one epoch = every prefix
example) give about 3.3x the steps per epoch; they stretch validation cadence, patience, smoothing and the cosine
horizon, so data and schedule would change together (E* not comparable), and they do not fit the budget.
"""
from __future__ import annotations

import copy
import dataclasses
import gc
import hashlib
import json
import math
import os
import time
import traceback
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from baselines import checks
from baselines import config as bconfig
from baselines import report, train
from baselines import counts as bcounts
from baselines import data as bdata
from baselines import features as bfeatures
from baselines.data import CONGRESSES, IN_PROGRESS, INTMAX, ROSTER_REF_DAY, WINDOW_DAYS, congress_end, mstart_day, t1_blocks
from baselines.evaluate import EvalResult, paired_vs
from baselines.features import FORBIDDEN_PATTERNS, _PHI_MEM, assert_allowed, block_phi, pair_features, phi_columns
from baselines.graphs import HIST_RELS, REV_RELS, TARGET_RELS, _GRAPH_CACHE, build_graph, check_graph, standardized
from baselines.models import DISPLAY, REGISTRY, build_model
from baselines.models.lightgcn import LazyRows

import improvements.lineage_memory as LM

# --- 2.1 Constants ------------------------------------------------------------------------------------------------
REPO = Path(__file__).resolve().parents[2]
IMP = REPO / "src" / "improvements"
OUT_DIR = IMP / "results" / "prefix_supervision"
R2_DIR = IMP / "results" / "round2_final"
BASE_RESULTS = REPO / "src" / "baselines_results" / "reference_fold117_3seeds" / "results.csv"
FOLD, GUARD_FOLD = 117, 116
SEEDS = (0, 1, 2)
PROTOCOL = "stream"
CONFIG_SET = "round3"
MAX_EVAL = 117
MAX_FIT = 116           # highest Congress a PrefixData may train on; only improvements.holdout raises it to 117
REF_NAME = "lineage_g3"
R2_REF_CELL = "lineage_g3__z"
R2_CANDIDATE = "gym_t1_F1__rm"
BEST_BASELINE = "hetero_sage"
REPRO_STOP = 0.002          # C0 vs in-session train.fit (same code, same session)
XSESSION_WARN = 0.003       # in-session reference vs the round-2 cache
FP_EPS = 1e-12
D_TOL = bconfig.D_TOL["t1"]
MDE = bconfig.D_MDE["t1"]
CODE_VERSION = "1"
N_PARAMS = 498261           # lineage_g3 Task 1 (round-2 runs.jsonl)
MAX_FAILED_PER_GROUP = 3
PFX_NAMES = ("prefix_day", "prefix_weight", "prefix_examples", "prefix_set")
assert_allowed(PFX_NAMES)


@dataclass(frozen=True)
class Variant:
    """One pre-declared round-3 variant (the model is always lineage_g3; only the training examples change)."""
    name: str
    prefixes: tuple
    weighting: str          # "uniform" | "balanced"
    role: str               # "candidate" | "ablation" | "check"
    label: str
    why: str


VARIANTS = (
    Variant("pfx_d0", (0,), "uniform", "check", "R3 prefix {0} (check)",
            "fit_prefix + the step-matched sampler with T={0} must reproduce train.fit lineage_g3 (identity check)"),
    Variant("pfx_d4_bal", (0, 7, 14, 30), "balanced", "candidate", "R3 prefixes {0,7,14,30}, day 0 = half the loss",
            "PRIMARY: weekly steps 7, 14 inside the first window and 30 = the next window; day 0 keeps half the "
            "expected loss mass to protect the evaluation distribution"),
    Variant("pfx_d4", (0, 7, 14, 30), "uniform", "candidate", "R3 prefixes {0,7,14,30}, uniform",
            "GraphRNN analogue (unweighted sum over teacher-forced steps); the pre-declared weighting ablation"),
    Variant("pfx_d7", (0, 7), "uniform", "ablation", "R3 prefixes {0,7} (ablation)",
            "minimal-shift prefix set (data.py-native day 7)"),
    Variant("pfx_only7", (7,), "uniform", "ablation", "R3 day-7 prefix only (ablation)",
            "transfer gap between the day-7 prefix distribution and day-0 evaluation"),
)
VARIANT_BY_NAME = {v.name: v for v in VARIANTS}
CANDIDATES = ("pfx_d4_bal", "pfx_d4")
ABLATIONS = ("pfx_d7", "pfx_only7")
RULE = ("ADOPT iff d116 > D_TOL and d115 > D_TOL, where dXXX = mean over seeds 0-2 of the seed-paired difference "
        "(variant - lineage_g3) in Recall@20 on val XXX, on identical bills (lineage_g3 = the in-session "
        "reference). NOT ADOPTED (val 115) if only d116 passes; NOT ADOPTED (val 116) if only d115 passes; NOT "
        "BETTER if neither passes; FAILED if a required run is missing or failed. Winner = the ADOPT candidate with "
        "the largest d116; if both ADOPT and are within D_TOL of each other, the declared order wins (pfx_d4_bal). "
        "No ADOPT -> lineage_g3 stays. Test 117 is reported, never used.")
# a-priori runtime estimates in seconds (spec section 4) used by the budget gate until a run of the same kind is measured
APRIORI_EST_S = {("lineage_g3", 117, "val"): 90, ("lineage_g3", 116, "val"): 70, ("lineage_g3", 117, "test"): 70,
                 ("pfx_d0", 117, "val"): 90,
                 ("pfx_d4_bal", 117, "val"): 177, ("pfx_d4_bal", 116, "val"): 138, ("pfx_d4_bal", 117, "test"): 141,
                 ("pfx_d4", 117, "val"): 177, ("pfx_d4", 116, "val"): 138, ("pfx_d4", 117, "test"): 141,
                 ("pfx_d7", 117, "val"): 148, ("pfx_only7", 117, "val"): 138}


def _passes(d) -> bool:
    return d is not None and np.isfinite(d) and (d - D_TOL) > FP_EPS


# --- 2.2 Config, registration, hashes -----------------------------------------------------------------------------
@dataclass
class PrefixLineageConfig(LM.LineageConfig):
    """lineage_g3's model config plus the prefix set and the prefix weighting (no model field is added)."""
    prefixes: tuple = (0,)
    weighting: str = "uniform"


def apriori_entries() -> dict:
    """APRIORI entries (model config, TrainConfig) of every round-3 variant: lineage_g3's Task-1 config plus the
    variant's prefixes and weighting. A priori (tuned_on = ()), Task 1 only."""
    base = LM.apriori_entries()[("lineage_g3", "t1")]
    out = {}
    for v in VARIANTS:
        m = PrefixLineageConfig(**dataclasses.asdict(base["model"]))
        m = dataclasses.replace(m, prefixes=tuple(v.prefixes), weighting=v.weighting, tuned_on=())
        out[(v.name, "t1")] = dict(model=m, train=copy.deepcopy(base["train"]))
    return out


def register(models_mod, config_mod) -> pd.DataFrame:
    """Register lineage_g3 exactly as src/02_lineage_memory.py does and every round-3 variant (REGISTRY, DISPLAY,
    MODEL_CFG_CLASS, APRIORI, FROZEN = deepcopy). Idempotent. Returns one row per registered name."""
    ent = LM.apriori_entries()
    models_mod.REGISTRY["lineage_g3"] = ("improvements.lineage_memory", "LineageG3")
    models_mod.DISPLAY["lineage_g3"] = "G3+lineage"
    config_mod.MODEL_CFG_CLASS["lineage_g3"] = type(ent[("lineage_g3", "t1")]["model"])
    for task in ("t1", "t2"):
        config_mod.APRIORI[("lineage_g3", task)] = ent[("lineage_g3", task)]
        config_mod.FROZEN[("lineage_g3", task)] = copy.deepcopy(ent[("lineage_g3", task)])
    pe = apriori_entries()
    for v in VARIANTS:
        models_mod.REGISTRY[v.name] = ("improvements.prefix_supervision", "PrefixLineageG3")
        models_mod.DISPLAY[v.name] = v.label
        config_mod.MODEL_CFG_CLASS[v.name] = PrefixLineageConfig
        config_mod.APRIORI[(v.name, "t1")] = pe[(v.name, "t1")]
        config_mod.FROZEN[(v.name, "t1")] = copy.deepcopy(pe[(v.name, "t1")])
    rows = []
    for name, role in [("lineage_g3", "reference")] + [(v.name, v.role) for v in VARIANTS]:
        m, t = config_mod.model_config(name, "t1", "frozen")
        rows.append(dict(name=name, role=role, prefixes=tuple(getattr(m, "prefixes", (0,))),
                         weighting=getattr(m, "weighting", "-"), dropout=m.dropout, lr=t.lr, batch=t.batch_bills,
                         tuned_on=tuple(m.tuned_on), config_hash=_hash_blob(name, m, t)[:10]))
    return pd.DataFrame(rows)


def _hash_blob(name: str, m, t, H: int = 3, use_title: bool = True, quick: bool = False) -> str:
    blob = dict(model=name, model_cfg=bconfig.config_dict(m), train_cfg=bconfig.config_dict(t), H=int(H),
                use_title=bool(use_title), quick=bool(quick), schedule="step_matched", code=CODE_VERSION)
    return hashlib.sha1(json.dumps(blob, sort_keys=True, default=str).encode()).hexdigest()


def config_hash(name: str, cfg) -> str:
    """sha1 of the FROZEN model + train config, H, title flag, quick flag, schedule and code version of `name`
    (a variant or the reference lineage_g3)."""
    m, t = bconfig.model_config(name, "t1", "frozen")
    return _hash_blob(name, m, t, cfg.H, cfg.use_title, cfg.quick)


def r2_reference_hash(cfg=None) -> str:
    """The round-2 config hash of lineage_g3__z (round2_final.config_hash formula), for the cross-check only."""
    m, t = bconfig.model_config("lineage_g3", "t1", "frozen")
    blob = dict(model="lineage_g3", norm="z", model_cfg=bconfig.config_dict(m), train_cfg=bconfig.config_dict(t),
                H=3, use_title=True, quick=False)
    return hashlib.sha1(json.dumps(blob, sort_keys=True, default=str).encode()).hexdigest()


def declare(out_dir: Path, cfg) -> dict:
    """Write declared.json (variants, prefixes, weightings, schedule, rule, seeds, D_TOL, config hashes) on the first
    run; afterwards assert that its sha256 is unchanged (the declaration can never change)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    content = dict(variants=[dataclasses.asdict(v) for v in VARIANTS], candidates=list(CANDIDATES),
                   ablations=list(ABLATIONS), rule=RULE, seeds=list(SEEDS), d_tol=D_TOL, mde=MDE,
                   schedule="step_matched", fold=FOLD, guard_fold=GUARD_FOLD, code_version=CODE_VERSION,
                   reference=REF_NAME,
                   config_hashes={n: config_hash(n, cfg) for n in [REF_NAME] + [v.name for v in VARIANTS]})
    sha = hashlib.sha256(json.dumps(content, sort_keys=True, default=str).encode()).hexdigest()
    path = out_dir / "declared.json"
    if path.exists():
        old = json.loads(path.read_text())
        assert old.get("sha256") == sha, f"declared.json changed (stored {old.get('sha256')}, now {sha}): the " \
                                         "pre-declared variants may never change"
        return old
    doc = dict(sha256=sha, written=time.strftime("%Y-%m-%d %H:%M:%S"), **content)
    path.write_text(json.dumps(doc, indent=1, default=str))
    return doc


# --- 2.3 Corpus columns for new prefixes (runtime only; data.py is never touched) ----------------------------------
def _prefix_cols(BL: pd.DataFrame, t: int) -> tuple[np.ndarray, np.ndarray]:
    """(sm{t}, pm{t}) exactly as data._engine computes them (data.py:426-429)."""
    ref = BL.introduced_date + pd.Timedelta(days=t)
    sm = mstart_day(ref)
    pm = mstart_day(ref.clip(upper=BL.congress.map(congress_end) - pd.Timedelta(days=ROSTER_REF_DAY + 5)))
    return sm, pm


def _prefix_cens(corpus, t: int) -> pd.Series:
    """cens[t] exactly as data._engine computes it (data.py:432-434)."""
    b = corpus.bills
    lc = b[b.law_capable & b.congress.isin(CONGRESSES + [IN_PROGRESS])]
    return pd.Series((lc.introduced_date + pd.Timedelta(days=t + WINDOW_DAYS) > lc.congress.map(congress_end)).to_numpy(),
                     index=corpus.billix.get_indexer(lc.bill_id), name="censored")


def ensure_prefix_columns(corpus, t: int) -> None:
    """Add BL[sm{t}], BL[pm{t}] and cens[t] for a new prefix day t (existing columns / keys are never
    overwritten). mstart_day returns arrays, so the assignment is positional; set_index('code') did not reorder
    rows, so this equals data.py's pre-set_index computation row for row (check_prefix_port asserts it for 0, 7)."""
    assert isinstance(t, (int, np.integer)) and 0 < int(t) <= 60, f"prefix day {t!r} must be an int in (0, 60]"
    t = int(t)
    BL = corpus.BL
    if f"sm{t}" not in BL.columns:
        assert f"pm{t}" not in BL.columns
        sm, pm = _prefix_cols(BL, t)
        BL[f"sm{t}"] = sm
        BL[f"pm{t}"] = pm
    if t not in corpus.cens:
        corpus.cens[t] = _prefix_cens(corpus, t)


def check_prefix_port(corpus) -> dict:
    """Recompute sm / pm / cens for t = 0, 7 with the same helpers and assert bit-equality with data.py's columns."""
    BL = corpus.BL
    for t in (0, 7):
        sm, pm = _prefix_cols(BL, t)
        assert np.array_equal(sm, BL[f"sm{t}"].to_numpy()), f"sm{t} port differs from data.py"
        assert np.array_equal(pm, BL[f"pm{t}"].to_numpy()), f"pm{t} port differs from data.py"
        c, ref = _prefix_cens(corpus, t), corpus.cens[t]
        assert c.equals(ref) and c.index.equals(ref.index) and c.name == ref.name, f"cens[{t}] port differs"
    return dict(check="prefix_port", t=[0, 7], rows=int(len(BL)), ok=True)


# --- cache hygiene --------------------------------------------------------------------------------------------------
def purge_caches(corpus, prefix_graphs_of=None) -> int:
    """Drop cache entries of modified corpora (token != corpus.token) from the baselines' token-keyed caches, and
    (prefix_graphs_of = iterable of (k, t)) the raw prefix graphs of the main corpus. Returns entries dropped."""
    n = 0
    tok = corpus.token
    for cache in (_GRAPH_CACHE, bfeatures._PC_CACHE, bfeatures._CAU_CACHE, bcounts._EV_CACHE, bdata._BLOCK_CACHE):
        for key in list(cache):
            kt = key[0] if isinstance(key, tuple) else key
            if kt != tok:
                cache.pop(key, None)
                n += 1
    for key in list(bfeatures._STATES):
        if key != tok:
            bfeatures._STATES.pop(key, None)
            n += 1
    for key in list(_PHI_MEM):
        if key[0] != tok:
            _PHI_MEM.pop(key, None)
            n += 1
    if prefix_graphs_of:
        want = {(int(k), int(t)) for k, t in prefix_graphs_of}
        for key in list(_GRAPH_CACHE):
            if key[0] == tok and (int(key[1]), int(key[2])) in want and int(key[2]) > 0:
                _GRAPH_CACHE.pop(key, None)
                n += 1
    gc.collect()
    return n


# --- 2.4 PrefixData -----------------------------------------------------------------------------------------------
def _end_day(k: int) -> int:
    return int((congress_end(k) - pd.Timestamp("1970-01-01")).days)


class PrefixData:
    """Prefix examples at day t of the SUPERVISION Congresses of one t0 = 0 FoldData (data0).

    Graphs are built by build_graph(k, t) and standardised with data0's (day-0) standardisers and committee map;
    blocks are t1_blocks(k, t); phi is block_phi at cutoff intro + t, standardised with data0's supervision
    moments. The leg / hbill / comm features and history edges are asserted equal to data0's and aliased."""

    def __init__(self, data0, t: int, check: bool = True):
        assert int(t) > 0 and data0.t0 == 0 and data0.phi_norm == "global" and "t1" in data0.tasks
        corpus = data0.corpus
        t = int(t)
        ensure_prefix_columns(corpus, t)
        self.corpus, self.t, self.t0, self.H = corpus, t, t, data0.H
        self.device, self.quick, self.title = data0.device, data0.quick, data0.title
        self.phi_mu, self.phi_sd = data0.phi_mu, data0.phi_sd
        self.phi_norm = "global"
        self.fit_congresses = tuple(data0.fit_congresses)
        ev = set(data0.congresses) - set(data0.fit_congresses)
        assert max(self.fit_congresses) <= MAX_FIT and not {118, 119} & set(self.fit_congresses)
        assert ev and max(self.fit_congresses) < min(ev)
        self.graphs, self.blocks, self.tpos, self.phi, self.checks = {}, {}, {}, {}, {}
        self.checked, self.released = bool(check), False
        for k in self.fit_congresses:
            raw = build_graph(corpus, k, t, data0.H, data0.title)
            bl = t1_blocks(corpus, k, t)
            if data0.quick:
                bl = [b for b in bl if b.chamber == "Senate"]
            if check:
                cg = check_graph(raw, corpus, k, t, bl)
                self.checks[k] = dict(_check_examples(corpus, k, t, raw, bl, data0), graph_pos_edges=cg["pos_edges"])
            g = train._to_device(standardized(raw, data0.stds, data0.comm_seen), data0.device)
            g._hom = None                          # G3 never uses the homogeneous view; do not keep a copy
            g0 = data0.graphs[k]
            assert np.array_equal(g.tbill_codes, g0.tbill_codes) and np.array_equal(g.hbill_codes, g0.hbill_codes)
            for nt in ("leg", "hbill", "comm"):
                assert torch.equal(g[nt].x, g0[nt].x), f"{nt} features differ between day {t} and day 0 ({k})"
            assert torch.equal(g["leg"].state_idx, g0["leg"].state_idx)
            assert torch.equal(g["comm"].emb_idx, g0["comm"].emb_idx)
            for rel in list(HIST_RELS) + list(REV_RELS):
                assert torch.equal(g[rel].edge_index, g0[rel].edge_index), f"history edges {rel} differ ({k}, t={t})"
            assert g.feature_names == g0.feature_names, "prefix graph feature names differ from day 0"
            for nt in ("leg", "hbill", "comm"):
                g[nt].x = g0[nt].x
            for rel in list(HIST_RELS) + list(REV_RELS):
                g[rel].edge_index = g0[rel].edge_index
            for key in list(_GRAPH_CACHE):
                if key[0] == corpus.token and key[1] == k and key[2] == t and key[4] == data0.title.max_congress:
                    _GRAPH_CACHE.pop(key, None)
            self.graphs[k] = g
            self.blocks[k] = bl
            self.tpos[k] = pd.Index(raw.tbill_codes)
            self.phi[k] = [block_phi(corpus, b, data0.H) for b in bl]
            del raw

    def phi_stats(self, k: int):
        """The day-0 supervision moments of data0 (never this prefix's own)."""
        return self.phi_mu, self.phi_sd

    # identical to FoldData.t1_part (blocks / phi / tpos of this object, phi standardised with phi_stats)
    t1_part = train.FoldData.t1_part

    def n_examples(self, sup) -> int:
        return int(sum(b.nb for k in sup for b in self.blocks[k]))


_PFX: dict = {}


def _pfx_key(data0, t: int) -> tuple:
    return (data0.corpus.token, tuple(data0.fit_congresses), tuple(data0.congresses), data0.title.max_congress,
            int(data0.H), int(t), bool(data0.quick))


def prefix_data(data0, t: int, check: bool = True) -> PrefixData:
    """Cached PrefixData of data0 at day t (rebuilt if released, or if checks are requested and were skipped)."""
    key = _pfx_key(data0, t)
    p = _PFX.get(key)
    if p is None or p.released or (check and not p.checked):
        _PFX.pop(key, None)
        p = _PFX[key] = PrefixData(data0, t, check=check)
    assert p.phi_mu is data0.phi_mu and p.phi_sd is data0.phi_sd
    return p


def release_prefix_data(data0) -> int:
    """Drop the prefix graphs / blocks of data0's PrefixData (phi stays in _PHI_MEM on purpose, R8)."""
    n = 0
    for key in list(_PFX):
        if key[:5] == _pfx_key(data0, 1)[:5] and key[6] == bool(data0.quick):
            p = _PFX.pop(key)
            p.graphs.clear()
            p.blocks.clear()
            p.phi.clear()
            p.released = True
            n += 1
    gc.collect()
    return n


# --- 2.5 Per-example leak asserts ---------------------------------------------------------------------------------
def _check_examples(corpus, k: int, t: int, raw, bl, data0) -> dict:
    """Asserts b, c, d, f of spec 2.5 for one (Congress k, prefix t) on the raw prefix graph and its blocks."""
    BL = corpus.BL
    end = _end_day(k)
    n_seen = 0
    for b in bl:
        assert b.t0 == t and b.congress == k
        assert np.array_equal(b.cut, b.day + t)
        assert not corpus.cens[t].reindex(b.codes).fillna(True).to_numpy(bool).any(), "censored prefix example kept"
        assert np.array_equal(b.sm, BL[f"sm{t}"].reindex(b.codes).to_numpy()), "block sm differs from BL"
        assert int((b.day + t + WINDOW_DAYS).max()) <= end, "prefix label window ends after its Congress"
        ce = checks.check_eligibility(corpus, [b])          # sponsor + lag <= t excluded; Pos = (t, t+30] in pool
        n_seen += ce["seen_excluded"]
    # c. graph: cutoffs of the target edges
    e = raw["leg", "cosp_t", "tbill"]
    assert bool((e.edge_lag <= t).all()), "cosp_t edge with lag > t"
    for rel in TARGET_RELS:
        e = raw[rel]
        assert bool((e.edge_day <= e.cut_day).all()), f"{rel} edge dated after its cutoff"
        dst = e.edge_index[1].cpu().numpy()
        assert np.array_equal(e.cut_day.cpu().numpy(), raw.tbill_day[dst] + t), f"{rel} cut_day != intro + t"
    # d. independent pandas recount of x_b
    names = list(raw.feature_names["tbill"])
    x = raw["tbill"].x.cpu().numpy()
    tc = np.asarray(raw.tbill_codes)
    c = corpus.cosp
    m = (c.lag_days <= t).to_numpy() & (corpus.leg_index.get_indexer(c.bioguide_id) >= 0)
    n = c[m].groupby("bill_id").size().reindex(corpus.billix[tc]).fillna(0).to_numpy(float)
    assert np.allclose(x[:, names.index("log_cosp_t0")], np.log1p(n), atol=1e-5), "log_cosp_t0 recount differs"
    ref = corpus.referrals
    rc = ref[ref.code.isin(tc)]
    cut = BL.day.reindex(rc.code.to_numpy()).to_numpy() + t
    nr = rc[rc.day.to_numpy() <= cut].groupby("code").size().reindex(tc).fillna(0).to_numpy()
    assert np.array_equal(x[:, names.index("has_referral_t0")] > 0.5, nr > 0), "has_referral_t0 recount differs"
    raw0 = build_graph(corpus, k, 0, data0.H, data0.title)          # cached day-0 raw graph of the FoldData
    assert np.array_equal(np.asarray(raw0.tbill_codes), tc)
    assert bool((x[:, names.index("log_cosp_t0")] >= raw0["tbill"].x.cpu().numpy()[:, names.index("log_cosp_t0")]).all())
    # f. names
    for nt, nm in raw.feature_names.items():
        assert_allowed(nm)
        assert list(nm) == list(raw0.feature_names[nt]), f"{nt} feature names differ from day 0"
    return dict(k=int(k), t=int(t), blocks=len(bl), bills=int(sum(b.nb for b in bl)),
                positives=int(sum(b.Pos.sum() for b in bl)), seen_excluded=int(n_seen))


def check_prefix_data(pdata: PrefixData, data0, corpus) -> dict:
    """Assert a (fit Congresses only, evaluation Congress excluded and later) and e (stream exactness of the cached
    phi at cutoff t) plus the per-Congress asserts b, c, d, f run at construction. Raises on failure."""
    assert pdata.checked and not pdata.released, "PrefixData was built without checks (or released)"
    ev = set(data0.congresses) - set(data0.fit_congresses)
    assert set(pdata.blocks) == set(data0.fit_congresses) and not ev & set(pdata.blocks)
    assert max(pdata.blocks) < min(ev)
    assert set(pdata.checks) == set(pdata.blocks)
    k = max(data0.fit_congresses)
    n_e = 0
    for bi, b in enumerate(pdata.blocks[k]):
        r = np.arange(min(32, b.nb))
        dbg = {}
        pf, names = pair_features(corpus, b.subset(r), "stream", pdata.H, debug=dbg)
        assert_allowed(names)
        assert dbg["max_stream_day_minus_cut"] <= 0, "stream pair features read an event after the cutoff"
        assert np.array_equal(pf, pdata.phi[k][bi][r]), "cached phi differs from the phi recomputed at cutoff t"
        n_e += len(r)
    per = list(pdata.checks.values())
    return dict(check="prefix_examples", fit=f"{min(pdata.blocks)}-{max(pdata.blocks)}", t=int(pdata.t),
                congresses=len(per), blocks=int(sum(p["blocks"] for p in per)), bills=int(sum(p["bills"] for p in per)),
                positives=int(sum(p["positives"] for p in per)),
                seen_excluded=int(sum(p["seen_excluded"] for p in per)), stream_rows_checked=n_e, ok=True)


def run_truncation(corpus, data0, ks=(115,), ts=(7, 14, 30)) -> list[dict]:
    """checks.truncation_test at every prefix day (x_b, phi and target edges unchanged when events after the
    cutoff are deleted). Afterwards drop modified-corpus cache entries and the rebuilt prefix graphs."""
    out = []
    for k in ks:
        for t in ts:
            ensure_prefix_columns(corpus, t)
            days = checks.pick_cut_days(t1_blocks(corpus, k, t), 1)
            res = checks.truncation_test(corpus, k=k, t0=t, H=data0.H, days=days, title=data0.title)
            out.append(dict(check="truncation", k=int(k), t=int(t), days=[r["day"] for r in res],
                            bills=int(sum(r["n_phi_bills"] for r in res)), ok=all(r["ok"] for r in res)))
            assert out[-1]["ok"]
    purge_caches(corpus, prefix_graphs_of=[(k, t) for k in ks for t in ts])
    return out


class ChecksLog:
    """checks_09.json: one entry per check key (resumable: an ok entry is not recomputed)."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self.d = json.loads(self.path.read_text()) if self.path.exists() else {}

    def ok(self, key: str) -> bool:
        e = self.d.get(key)
        return bool(e) and bool(e.get("ok", all(x.get("ok") for x in e.get("items", [{}]))))

    def put(self, key: str, entry) -> None:
        self.d[key] = entry if isinstance(entry, dict) else dict(items=entry, ok=all(x.get("ok") for x in entry))
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self.d, indent=1, default=_json_default))


def prefix_check_key(data0, t: int) -> str:
    return f"prefix|fit {min(data0.fit_congresses)}-{max(data0.fit_congresses)}|t{int(t)}|v{CODE_VERSION}"


def ensure_checked_prefix(data0, t: int, log: ChecksLog) -> PrefixData:
    """prefix_data(data0, t) with check_prefix_data run (and recorded) unless an ok entry already exists."""
    key = prefix_check_key(data0, t)
    if log.ok(key):
        return prefix_data(data0, t, check=False)
    p = prefix_data(data0, t, check=True)
    log.put(key, check_prefix_data(p, data0, data0.corpus))
    return p


# --- 2.6 Descriptive table ------------------------------------------------------------------------------------------
def _balanced(N: dict) -> dict:
    T = sorted(N)
    if T == [0]:
        return {0: 1.0}
    assert 0 in T and len(T) > 1
    raw = {t: (1.0 if t == 0 else N[0] / ((len(T) - 1) * N[t])) for t in T}
    c = sum(N.values()) / sum(raw[t] * N[t] for t in T)
    return {t: c * raw[t] for t in T}


def prefix_stats(data0, pdatas: dict) -> pd.DataFrame:
    """One row per prefix day: kept bills N_t over the fit Congresses, N_t / N_0, positives / already-joined in-pool
    / eligible pool per bill, share of bills also kept at day 0, uniform and balanced weights (mean 1)."""
    corpus = data0.corpus
    CD = corpus.CD
    sup = list(data0.fit_congresses)
    src = {0: data0.blocks}
    src.update({int(t): p.blocks for t, p in sorted(pdatas.items())})
    codes0 = np.concatenate([b.codes for k in sup for b in data0.blocks[k]])
    N = {t: int(sum(b.nb for k in sup for b in bl[k])) for t, bl in src.items()}
    wb = _balanced(N)
    rows = []
    for t, bl in src.items():
        blocks = [b for k in sup for b in bl[k]]
        nb = max(N[t], 1)
        seen = 0
        for b in blocks:
            rp = pd.Index(b.codes).get_indexer(CD["bill"])
            m = (rp >= 0) & (CD["lag"] <= t)
            seen += int(np.isin(CD["leg"][m], b.cand).sum())
        codes = np.concatenate([b.codes for b in blocks]) if blocks else np.zeros(0, int)
        rows.append({"prefix_day": t, "congresses": f"{min(sup)}-{max(sup)}", "kept bills N_t": N[t],
                     "N_t / N_0": N[t] / max(N[0], 1),
                     "positives / bill": sum(int(b.Pos.sum()) for b in blocks) / nb,
                     "already joined (in pool) / bill": seen / nb,
                     "eligible pool / bill": sum(float((~b.Excl).sum()) for b in blocks) / nb,
                     "share also kept at day 0": float(np.isin(codes, codes0).mean()) if len(codes) else np.nan,
                     "w uniform": 1.0, "w balanced": wb[t]})
    return pd.DataFrame(rows).set_index("prefix_day")


# --- 2.7 Weights ---------------------------------------------------------------------------------------------------
def prefix_weights(mcfg, data0, pdatas: dict, sup) -> tuple[dict, dict]:
    """({t: w_t}, {t: N_t}). T = (0,) -> {0: 1.0} exactly (no arithmetic). uniform -> all 1. balanced -> day 0 holds
    half of the expected loss mass, the later prefixes share the rest equally, mean weight 1 over all examples."""
    T = tuple(int(t) for t in mcfg.prefixes)
    N = {t: (int(sum(b.nb for k in sup for b in data0.blocks[k])) if t == 0 else pdatas[t].n_examples(sup)) for t in T}
    if T == (0,):
        return {0: 1.0}, N
    if mcfg.weighting == "uniform" or 0 not in T:
        return {t: 1.0 for t in T}, N
    if mcfg.weighting != "balanced":
        raise ValueError(f"unknown weighting {mcfg.weighting!r}")
    w = _balanced(N)
    tot = sum(N.values())
    assert abs(sum(w[t] * N[t] for t in T) / tot - 1.0) < 1e-9
    assert abs(w[0] * N[0] / sum(w[t] * N[t] for t in T) - 0.5) < 1e-9
    return w, N


# --- 2.8 Model --------------------------------------------------------------------------------------------------------
class PrefixLineageG3(LM.LineageG3):
    """lineage_g3 with a prefix forward for training (no new parameters; evaluation uses the inherited forward)."""

    def prepare_prefix(self, data0, pdatas: dict, sup) -> None:
        """Attach the day-0 lineage relation (t-independent) to every prefix graph, check it, and diffuse it."""
        for t, p in sorted(pdatas.items()):
            first = True
            for k in sup:
                g0, g = data0.graphs[k], p.graphs[k]
                lin = self.lineage(g0)
                assert lin["n_tbill"] == int(g["tbill"].num_nodes) and lin["n_hbill"] == int(g["hbill"].num_nodes)
                assert np.array_equal(g.tbill_codes, g0.tbill_codes) and np.array_equal(g.hbill_codes, g0.hbill_codes)
                g._lin = lin
                assert self.lineage(g) is lin
                LM.lineage_check(g)
                bl = self.blocks(g)
                if first:
                    b0 = self.blocks(g0)
                    for nt in ("leg", "comm"):
                        assert len(bl[nt]) == len(b0[nt]) and all(torch.equal(a, b) for a, b in zip(bl[nt], b0[nt])), \
                            f"diffused {nt} blocks differ between day {t} and day 0 ({k})"
                    first = False

    def forward_prefix(self, graph_t, trunk: dict) -> dict:
        """Embeddings of a prefix graph: leg / comm states shared with the day-0 trunk of the same Congress (exact,
        asserted in prepare_prefix), target-bill rows encoded lazily from the prefix graph."""
        bl = self.blocks(graph_t)
        lin = self.lineage(graph_t)
        view = LM._LinView(self, graph_t, bl, lin, precompute=False)
        nb = int(graph_t["tbill"].num_nodes)
        return {"leg": trunk["leg"], "comm": trunk["comm"], "tbill": LazyRows(lambda idx: view.rows(idx)[0], nb, self.d),
                "_lin": view}


def n_params(model) -> int:
    return int(sum(p.numel() for p in model.parameters()))


# --- 2.9 Step-matched sampler ---------------------------------------------------------------------------------------
class PrefixSampler:
    """Epochs of exactly ceil(N_0 / batch) steps over a stream of fresh permutations of the union of prefix examples.
    Each step maps Congress k -> [(t, block index, sorted rows)]. With prefixes (0,) every epoch draws exactly one
    permutation of the day-0 items, which is train.make_steps(mix=True) step for step."""

    def __init__(self, data0, pdatas: dict, sup, prefixes, batch: int, rng: np.random.Generator):
        items = []
        for k in sup:
            for t in prefixes:
                bl = data0.blocks[k] if int(t) == 0 else pdatas[int(t)].blocks[k]
                for bi, b in enumerate(bl):
                    items.append(np.c_[np.full(b.nb, k), np.full(b.nb, int(t)), np.full(b.nb, bi), np.arange(b.nb)])
        self.items = np.vstack(items).astype(np.int64) if items else np.zeros((0, 4), np.int64)
        self.n0 = int(sum(b.nb for k in sup for b in data0.blocks[k]))
        self.batch, self.rng = int(batch), rng
        self.buf = np.zeros((0, 4), np.int64)
        assert len(self.items) > 0 and self.n0 > 0

    @property
    def steps_per_epoch(self) -> int:
        return int(math.ceil(self.n0 / self.batch))

    def epoch(self) -> list[dict]:
        while len(self.buf) < self.n0:
            self.buf = np.vstack([self.buf, self.items[self.rng.permutation(len(self.items))]])
        ex, self.buf = self.buf[:self.n0], self.buf[self.n0:]
        steps = []
        for i in range(0, len(ex), self.batch):
            ch = ex[i:i + self.batch]
            st: dict = {}
            for k in np.unique(ch[:, 0]):
                ck = ch[ch[:, 0] == k]
                parts = []
                for t, bi in np.unique(ck[:, 1:3], axis=0):
                    rows = np.sort(ck[(ck[:, 1] == t) & (ck[:, 2] == bi), 3])
                    parts.append((int(t), int(bi), rows))
                st[int(k)] = parts
            steps.append(st)
        return steps


# --- 2.10 fit_prefix ------------------------------------------------------------------------------------------------
def fit_prefix(name: str, mcfg, tcfg, data0, pdatas: dict, sup, val, test_congress: int, stop_epoch=None,
               horizon_epochs=None, seed: int = 0):
    """train.fit for Task 1 (+stream) with prefix examples in every step (step-matched). Returns (FitResult, info)."""
    sup = [int(k) for k in sup]
    if any(k >= test_congress for k in sup) or (val is not None and val >= test_congress):
        raise ValueError(f"supervision {sup} / validation {val} must precede the test Congress {test_congress}")
    if val is not None and val in sup:
        raise ValueError("validation Congress inside the supervision set")
    assert set(sup) <= set(data0.fit_congresses), "supervision Congresses must be the FoldData fit Congresses"
    T = tuple(int(t) for t in mcfg.prefixes)
    assert set(pdatas) == set(T) - {0}, f"PrefixData {sorted(pdatas)} do not match prefixes {T}"
    for p in pdatas.values():
        assert tuple(p.fit_congresses) == tuple(data0.fit_congresses) and not p.released
        assert val is None or val not in p.blocks
        assert p.phi_mu is data0.phi_mu
    if not tcfg.mix_congresses:
        raise ValueError("prefix supervision needs mix_congresses=True (lineage_g3's schedule)")
    t_start = time.time()
    train.set_seed(seed)
    cols = phi_columns(PROTOCOL)
    meta = dict(data0.meta, phi_dim=len(cols), task="t1", protocol=PROTOCOL)
    model = build_model(name, mcfg, meta).to(data0.device)
    model.prepare(data0, sup + ([val] if val is not None else []))
    model.prepare_prefix(data0, pdatas, sup)
    npar = n_params(model)
    if not data0.quick:
        assert npar == N_PARAMS, f"{name} has {npar} parameters, lineage_g3 has {N_PARAMS}"
    max_epochs = 2 if data0.quick else tcfg.max_epochs
    spe = train.steps_per_epoch(data0, "t1", sup, tcfg.batch_bills, True)
    horizon = (horizon_epochs or max_epochs) * spe
    opt, sched = train.build_optimizer(model, tcfg, horizon)
    wk = train.sup_weights(sup, tcfg.sup_half_life, train.sup_counts(data0, "t1", sup))
    wt, N = prefix_weights(mcfg, data0, pdatas, sup)
    rng = np.random.default_rng(seed)
    sampler = PrefixSampler(data0, pdatas, sup, T, tcfg.batch_bills, rng)
    assert sampler.steps_per_epoch == spe, (sampler.steps_per_epoch, spe)
    n_epochs = max_epochs if stop_epoch is None else min(int(stop_epoch), max_epochs)
    curve, smooth, losses = [], [], []
    aw = int(getattr(tcfg, "avg_window", 0) or 0)
    tail, eval_model = [], None
    best, best_state, best_epoch, bad = -np.inf, None, 0, 0
    patience = 10 ** 9 if data0.quick else tcfg.patience
    rows_ep1: dict = {}
    ep = 0
    for ep in range(1, n_epochs + 1):
        model.train()
        tot, nb = 0.0, 0
        for st in sampler.epoch():
            opt.zero_grad(set_to_none=True)
            num, den = 0.0, 0.0
            for k, parts in st.items():
                trunk = model(data0.graphs[k])
                embs: dict = {}
                for t, bi, rows in parts:
                    if t == 0:
                        emb = trunk
                        p = data0.t1_part(k, bi, rows, cols, wk[k])          # weight exactly wk[k] (as train.fit)
                    else:
                        if t not in embs:
                            embs[t] = model.forward_prefix(pdatas[t].graphs[k], trunk)
                        emb = embs[t]
                        p = pdatas[t].t1_part(k, bi, rows, cols, wk[k] * wt[t])
                    lb = train.t1_loss(model.score_t1(emb, p), p, tcfg.loss)
                    num = num + p.w * lb.sum()
                    den += len(rows)
                    if ep == 1:
                        rows_ep1[t] = rows_ep1.get(t, 0) + int(len(rows))
            loss = num / max(den, 1e-12)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), tcfg.clip)
            opt.step()
            sched.step()
            tot += float(loss.detach()) * den
            nb += den
        losses.append(tot / max(nb, 1e-12))
        if not np.isfinite(losses[-1]):
            raise FloatingPointError(f"non-finite training loss in epoch {ep}")
        if aw > 1:
            tail = (tail + [{n: x.detach().clone() for n, x in model.state_dict().items()}])[-aw:]
        if val is None:
            continue
        if aw > 1:
            if eval_model is None:
                eval_model = copy.deepcopy(model)
            avg_state = train.average_states(tail)
            eval_model.load_state_dict(avg_state)
            m = train.evaluate_val(eval_model, data0, "t1", val, cols)
        else:
            m = train.evaluate_val(model, data0, "t1", val, cols)
        curve.append(m)
        s = float(np.mean(curve[-tcfg.val_smooth:]))
        smooth.append(s)
        if s > best + 1e-6:
            best, best_epoch, bad = s, ep, 0
            best_state = avg_state if aw > 1 else copy.deepcopy(model.state_dict())
        else:
            bad += 1
        if bad >= patience:
            break
    if val is not None and best_state is not None:
        model.load_state_dict(best_state)
    else:
        best_epoch = n_epochs
        if aw > 1 and tail:
            model.load_state_dict(train.average_states(tail))
    fr = train.FitResult(model, best_epoch, curve, float(best) if val is not None else float("nan"),
                         time.time() - t_start, horizon, losses, ep)
    info = dict(prefixes=list(T), weighting=mcfg.weighting, weights={int(t): float(w) for t, w in wt.items()},
                n_examples={int(t): int(n) for t, n in N.items()}, steps_per_epoch=int(spe), n_params=npar,
                rows_by_prefix_epoch1={int(t): int(n) for t, n in sorted(rows_ep1.items())})
    return fr, info


# --- 2.11 Single runs ------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Job:
    variant: str            # a round-3 variant or "lineage_g3" (in-session reference)
    fold: int
    role: str               # "val" | "test"
    seed: int

    @property
    def key(self) -> str:
        return run_key(self.variant, self.fold, self.role, self.seed)

    @property
    def evaluated(self) -> int:
        return self.fold - 1 if self.role == "val" else self.fold

    @property
    def role_in_round(self) -> str:
        return "reference" if self.variant == REF_NAME else VARIANT_BY_NAME[self.variant].role

    def __str__(self) -> str:
        return f"{self.variant} {'val ' + str(self.evaluated) if self.role == 'val' else 'test ' + str(self.fold)} seed {self.seed}"


def run_key(variant: str, fold: int, role: str, seed: int) -> str:
    return hashlib.sha1(f"t1:{variant}|{int(fold)}|{role}|{int(seed)}".encode()).hexdigest()


def _rng_str(sup) -> str:
    return f"{min(sup)}-{max(sup)}"


def guard_data(d, fold: int, fit: str) -> dict:
    """Fit / evaluation Congresses exactly as the fold plan says; nothing above 117; title and phi moments fitted on
    the fit Congresses only; the guard fold fits 109-114 and validates on 115."""
    p = bconfig.fold_plan(fold)
    sup = p["sup_val"] if fit == "val" else p["sup_refit"]
    ev = p["val"] if fit == "val" else p["test"]
    assert tuple(d.fit_congresses) == tuple(sup), f"fit Congresses {d.fit_congresses} != {sup}"
    assert tuple(d.congresses) == tuple(sup) + (ev,), f"Congresses {d.congresses}"
    assert ev not in d.fit_congresses and max(d.congresses) <= MAX_EVAL
    assert 118 not in d.congresses and 119 not in d.congresses
    assert max(d.title.fitted_on) <= max(d.fit_congresses)
    assert tuple(d.phi_fitted_on) == tuple(d.fit_congresses)
    assert d.t0 == 0 and d.phi_norm == "global"
    if fold == GUARD_FOLD and fit == "val":
        assert ev == 115 and max(sup) == 114 and 115 not in sup
    return dict(fold=fold, fit=fit, fit_congresses=list(d.fit_congresses), congresses=list(d.congresses))


def assert_no_118(cfg, datas=(), results=(), pdatas=()) -> dict:
    """Congress 118 is never built into a FoldData or PrefixData, never trained on, never scored."""
    assert not cfg.locked_118 and cfg.mode == "simple"
    for d in datas:
        assert not {118, 119} & set(d.congresses), f"FoldData holds {d.congresses}"
    for p in pdatas:
        assert not {118, 119} & set(p.fit_congresses)
    for r in results:
        ev = r.fold - 1 if r.role == "val" else r.fold
        assert r.fold <= MAX_EVAL and ev <= MAX_EVAL, f"result scores Congress {ev}"
    return dict(datas=len(datas), results=len(results), pdatas=len(pdatas), ok=True)


def _common(fold: int, sup, seed: int) -> dict:
    return dict(sup=_rng_str(sup), selection=bconfig.selection_tag((), fold), kind="gnn", config_set=CONFIG_SET,
                seed=int(seed))


def _finish(r: EvalResult, fr, t_start: float, info: dict | None = None, **extra) -> EvalResult:
    r.runtime_s = time.time() - t_start
    r.extra = dict(best_epoch=int(fr.best_epoch), epochs_run=int(fr.epochs_run), val_curve=list(fr.val_curve),
                   **(info or {}), **extra)
    if getattr(r, "new_hits", None) is not None:
        r.extra["new_hits"] = r.new_hits
    v = float(r.per_bill[:, 1].mean())
    if not np.isfinite(v):
        raise FloatingPointError("non-finite Recall@20")
    return r


def ref_val_run(fold: int, seed: int, cfg, corpus):
    """In-session lineage_g3 through the audited train.fit (fit 109..fold-2, early stop on fold-1)."""
    t_start = time.time()
    p = bconfig.fold_plan(fold)
    d = train.fold_data(corpus, fold, "val", 0, cfg)
    guard_data(d, fold, "val")
    m, t = bconfig.model_config(REF_NAME, "t1", "frozen")
    fr = train.fit(REF_NAME, "t1", m, t, d, p["sup_val"], p["val"], fold, PROTOCOL, seed=seed, log=None)
    cols = phi_columns(PROTOCOL)
    r = train.t1_result(REF_NAME, train.predict_t1(fr.model, d, p["val"], cols), d, p["val"], fold, "val", PROTOCOL,
                        **_common(fold, p["sup_val"], seed))
    return _finish(r, fr, t_start, dict(n_params=n_params(fr.model))), fr


def ref_test_run(seed: int, e_star: int, cfg, corpus) -> EvalResult:
    """In-session lineage_g3 refit on 109-116 for exactly E* epochs on the max_epochs horizon, test on 117."""
    t_start = time.time()
    p = bconfig.fold_plan(FOLD)
    d = train.fold_data(corpus, FOLD, "refit", 0, cfg)
    guard_data(d, FOLD, "refit")
    m, t = bconfig.model_config(REF_NAME, "t1", "frozen")
    max_epochs = 2 if d.quick else t.max_epochs
    fr = train.fit(REF_NAME, "t1", m, t, d, p["sup_refit"], None, FOLD, PROTOCOL, stop_epoch=int(e_star),
                   horizon_epochs=max_epochs, seed=seed, log=None)
    cols = phi_columns(PROTOCOL)
    r = train.t1_result(REF_NAME, train.predict_t1(fr.model, d, FOLD, cols), d, FOLD, FOLD, "test", PROTOCOL,
                        **_common(FOLD, p["sup_refit"], seed))
    return _finish(r, fr, t_start, dict(n_params=n_params(fr.model)), e_star_used=int(e_star))


def _pdatas_for(data0, prefixes, log: ChecksLog | None) -> dict:
    out = {}
    for t in prefixes:
        if int(t) > 0:
            out[int(t)] = ensure_checked_prefix(data0, int(t), log) if log is not None else prefix_data(data0, int(t))
    return out


def val_run(variant: str, fold: int, seed: int, cfg, corpus, log: ChecksLog | None = None):
    """Validation fit of a variant with prefix examples (fit 109..fold-2, early stop on day-0 val fold-1)."""
    t_start = time.time()
    p = bconfig.fold_plan(fold)
    d = train.fold_data(corpus, fold, "val", 0, cfg)
    guard_data(d, fold, "val")
    mcfg, tcfg = bconfig.model_config(variant, "t1", "frozen")
    pdatas = _pdatas_for(d, mcfg.prefixes, log)
    fr, info = fit_prefix(variant, mcfg, tcfg, d, pdatas, p["sup_val"], p["val"], fold, seed=seed)
    cols = phi_columns(PROTOCOL)
    r = train.t1_result(variant, train.predict_t1(fr.model, d, p["val"], cols), d, p["val"], fold, "val", PROTOCOL,
                        **_common(fold, p["sup_val"], seed))
    return _finish(r, fr, t_start, info), fr


def test_run(variant: str, seed: int, e_star: int, cfg, corpus, log: ChecksLog | None = None) -> EvalResult:
    """Refit on 109-116 (prefix examples of 109-116) for exactly E* epochs on the max_epochs horizon, test on 117."""
    t_start = time.time()
    p = bconfig.fold_plan(FOLD)
    d = train.fold_data(corpus, FOLD, "refit", 0, cfg)
    guard_data(d, FOLD, "refit")
    mcfg, tcfg = bconfig.model_config(variant, "t1", "frozen")
    pdatas = _pdatas_for(d, mcfg.prefixes, log)
    max_epochs = 2 if d.quick else tcfg.max_epochs
    fr, info = fit_prefix(variant, mcfg, tcfg, d, pdatas, p["sup_refit"], None, FOLD, stop_epoch=int(e_star),
                          horizon_epochs=max_epochs, seed=seed)
    cols = phi_columns(PROTOCOL)
    r = train.t1_result(variant, train.predict_t1(fr.model, d, FOLD, cols), d, FOLD, FOLD, "test", PROTOCOL,
                        **_common(FOLD, p["sup_refit"], seed))
    return _finish(r, fr, t_start, info, e_star_used=int(e_star))


# --- 2.12 RunStore --------------------------------------------------------------------------------------------------
def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.ndarray, tuple, set)):
        return list(o)
    if isinstance(o, Path):
        return str(o)
    return str(o)


class RunStore:
    """runs.jsonl (append + fsync; the last record per key wins), scores/<key>.npz (codes int64, per_bill float64)
    and models/<key>.pt (the perturbation model only)."""

    def __init__(self, out_dir: Path):
        self.dir = Path(out_dir)
        (self.dir / "scores").mkdir(parents=True, exist_ok=True)
        (self.dir / "models").mkdir(parents=True, exist_ok=True)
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
        return bool(r) and r.get("status") == "ok" and bool(r.get("file")) and (self.dir / r["file"]).exists()

    def current(self, job: Job, cfg, quiet: bool = False) -> bool:
        """ok and up to date: same config hash; for test runs also the E*, key and hash of the current val record."""
        if not self.ok(job):
            return False
        r = self.get(job)
        why = None
        if r.get("config_hash") != config_hash(job.variant, cfg):
            why = "config hash changed"
        elif job.role == "test":
            vj = Job(job.variant, FOLD, "val", job.seed)
            v = self.get(vj)
            if not self.current(vj, cfg, quiet=True):
                why = "its validation run is missing or stale"
            elif (r.get("e_star_used") != v.get("best_epoch") or r.get("val_key") != vj.key
                  or r.get("val_config_hash") != v.get("config_hash")):
                why = "E* / validation record changed"
        if why and not quiet:
            print(f"stale run {job}: {why}; it will be re-run")
        return why is None

    def done(self, job: Job, cfg) -> bool:
        r = self.get(job)
        if r and r.get("status") == "failed":
            return os.environ.get("R3_RETRY_FAILED", "0") in ("0", "", "false")
        return self.current(job, cfg)

    def _append(self, rec: dict) -> None:
        with open(self.log, "a") as fh:
            fh.write(json.dumps(rec, default=_json_default) + "\n")
            fh.flush()
            os.fsync(fh.fileno())
        self.recs[rec["key"]] = rec

    def put(self, job: Job, r: EvalResult, cfg, extra: dict | None = None) -> dict:
        assert r.task == "t1" and int(r.fold) == job.fold and r.role == job.role and int(r.seed) == job.seed
        assert job.evaluated <= MAX_EVAL and r.model == job.variant
        fname = f"scores/{job.key}.npz"
        np.savez_compressed(self.dir / fname, codes=np.asarray(r.codes).astype(np.int64),
                            per_bill=np.asarray(r.per_bill, np.float64))
        x = r.extra or {}
        rec = {"key": job.key, "variant": job.variant, "role_in_round": job.role_in_round, "fold": job.fold,
               "role": job.role, "evaluated": job.evaluated, "seed": job.seed, "status": "ok",
               "Recall@20": float(r.per_bill[:, 1].mean()), "n_eval": int(len(r.codes)),
               "best_epoch": x.get("best_epoch"), "epochs_run": x.get("epochs_run"), "n_params": x.get("n_params"),
               "weights": x.get("weights"), "n_examples": x.get("n_examples"),
               "steps_per_epoch": x.get("steps_per_epoch"), "rows_by_prefix_epoch1": x.get("rows_by_prefix_epoch1"),
               "val_curve": x.get("val_curve"), "runtime_s": float(r.runtime_s), "sup": r.sup,
               "selection": r.selection, "config_hash": config_hash(job.variant, cfg), "quick": bool(cfg.quick),
               "threads": int(torch.get_num_threads()), "new_hits": x.get("new_hits"), "file": fname,
               "written": time.strftime("%Y-%m-%d %H:%M:%S")}
        if job.role == "test":
            vj = Job(job.variant, FOLD, "val", job.seed)
            v = self.get(vj) or {}
            rec.update(e_star_used=x.get("e_star_used"), val_key=vj.key, val_config_hash=v.get("config_hash"))
        rec.update(extra or {})
        self._append(rec)
        return rec

    def put_failed(self, job: Job, err: BaseException, cfg) -> dict:
        rec = {"key": job.key, "variant": job.variant, "role_in_round": job.role_in_round, "fold": job.fold,
               "role": job.role, "evaluated": job.evaluated, "seed": job.seed, "status": "failed",
               "error": f"{type(err).__name__}: {err}"[:500], "traceback": traceback.format_exc()[-4000:],
               "quick": bool(cfg.quick), "file": None, "written": time.strftime("%Y-%m-%d %H:%M:%S")}
        self._append(rec)
        return rec

    def result(self, job: Job) -> EvalResult | None:
        if not self.ok(job):
            return None
        rec = self.get(job)
        z = np.load(self.dir / rec["file"], allow_pickle=False)
        return EvalResult("t1", job.fold, job.role, 0, PROTOCOL, job.variant, z["codes"], per_bill=z["per_bill"],
                          kind="gnn", config_set=CONFIG_SET, selection=rec.get("selection", "clean"),
                          sup=rec.get("sup", ""), seed=int(rec["seed"]), runtime_s=float(rec.get("runtime_s", np.nan)),
                          extra=dict(best_epoch=rec.get("best_epoch"), n_params=rec.get("n_params"),
                                     new_hits=rec.get("new_hits")))

    def model_path(self, job: Job) -> Path:
        return self.dir / "models" / f"{job.key}.pt"

    def runtimes(self, variant: str, fold: int, role: str) -> list[float]:
        return [float(r["runtime_s"]) for r in self.recs.values() if r.get("status") == "ok" and
                r.get("variant") == variant and r.get("fold") == fold and r.get("role") == role]


# --- 2.13 Reference handling -----------------------------------------------------------------------------------------
def ref_jobs(units=((FOLD, "val"), (GUARD_FOLD, "val"), (FOLD, "test")), seeds=SEEDS) -> list[Job]:
    return [Job(REF_NAME, f, r, s) for f, r in units for s in seeds]


def _r2_frame() -> pd.DataFrame:
    df = pd.read_csv(R2_DIR / "results.csv")
    return df.drop_duplicates(["fold", "role", "task", "t0", "protocol", "model", "seed", "metric"])


def load_r2_cell(cell: str, model_name: str | None = None) -> dict:
    """{(fold, role, seed): EvalResult} of a round-2 t1 cell from runs.jsonl + scores/ (status ok, last per key)."""
    path = R2_DIR / "runs.jsonl"
    out = {}
    if not path.exists():
        return out
    recs = {}
    for line in path.read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            recs[r["key"]] = r
    for r in recs.values():
        if r.get("cell") != cell or r.get("status") != "ok" or not r.get("file"):
            continue
        f = R2_DIR / r["file"]
        if not f.exists():
            continue
        z = np.load(f, allow_pickle=False)
        out[(int(r["fold"]), r["role"], int(r["seed"]))] = EvalResult(
            "t1", int(r["fold"]), r["role"], 0, PROTOCOL, model_name or cell, z["codes"], per_bill=z["per_bill"],
            kind="gnn", config_set="round2", selection=r.get("selection", "clean"), sup=r.get("sup", ""),
            seed=int(r["seed"]), runtime_s=float(r.get("runtime_s", np.nan)),
            extra=dict(best_epoch=r.get("best_epoch"), config_hash=r.get("config_hash")))
    return out


def load_r2_reference(cfg) -> tuple[dict | None, str]:
    """The round-2 lineage_g3__z runs (9 = 3 units x seeds 0-2), validated by config hash and against
    round2_final/results.csv. Returns (dict or None, reason)."""
    if cfg.quick:
        return None, "quick mode"
    try:
        runs = load_r2_cell(R2_REF_CELL, REF_NAME)
    except Exception as e:      # noqa: BLE001 - a missing / unreadable cache only disables the cross-check
        return None, f"unreadable round-2 cache ({type(e).__name__})"
    want = [(f, r, s) for f, r in ((FOLD, "val"), (GUARD_FOLD, "val"), (FOLD, "test")) for s in SEEDS]
    if any(w not in runs for w in want):
        return None, "round-2 cache incomplete"
    h = r2_reference_hash(cfg)
    if any(runs[w].extra.get("config_hash") != h for w in want):
        return None, "round-2 config hash differs"
    df = _r2_frame()
    for f, role in ((FOLD, "val"), (GUARD_FOLD, "val"), (FOLD, "test")):
        x = df[(df.model == R2_REF_CELL) & (df.fold == f) & (df.role == role) & (df.metric == "Recall@20")]
        m = np.mean([runs[(f, role, s)].per_bill[:, 1].mean() for s in SEEDS])
        if len(x) != len(SEEDS) or abs(float(x.value.mean()) - m) > 1e-9:
            return None, f"round-2 results.csv differs from runs.jsonl ({f} {role})"
    return {w: runs[w] for w in want}, "ok"


def reference_source(cfg, reuse: bool) -> str:
    """'round2' if REUSE_R2_REFERENCE and the cache validates, else 'session' (one printed line on fallback)."""
    if not reuse:
        return "session"
    r2, why = load_r2_reference(cfg)
    if r2 is None:
        print(f"REUSE_R2_REFERENCE: cache not usable ({why}); falling back to the in-session reference")
        return "session"
    return "round2"


def reference_results(cfg, store: RunStore, source: str) -> dict:
    """{(fold, role, seed): EvalResult} of the reference used by the decisions (missing units are absent)."""
    if source == "round2":
        return load_r2_reference(cfg)[0]
    out = {}
    for j in ref_jobs(seeds=tuple(cfg.seeds)):
        if store.current(j, cfg, quiet=True):
            out[(j.fold, j.role, j.seed)] = store.result(j)
    return out


def xsession_table(ref: dict, r2: dict | None) -> pd.DataFrame:
    """In-session vs round-2 cached lineage_g3 Recall@20 per (unit, seed); one warning line if a unit's mean gap
    exceeds XSESSION_WARN. Descriptive."""
    if not r2:
        return pd.DataFrame()
    rows = []
    for (f, role, s), r in sorted(ref.items()):
        c = r2.get((f, role, s))
        if c is None:
            continue
        a, b = float(r.per_bill[:, 1].mean()), float(c.per_bill[:, 1].mean())
        rows.append(dict(unit=_unit(f, role), seed=s, in_session=a, round2_cache=b, diff=a - b,
                         same_bills=bool(np.array_equal(r.codes, c.codes))))
    df = pd.DataFrame(rows)
    if len(df):
        g = df.groupby("unit")["diff"].mean()
        bad = g[g.abs() > XSESSION_WARN]
        if len(bad):
            print("warning: in-session lineage_g3 differs from the round-2 cache by more than "
                  f"{XSESSION_WARN} on {', '.join(f'{u} ({v:+.4f})' for u, v in bad.items())}")
    return df


def _unit(fold: int, role: str) -> str:
    return f"val{fold - 1}" if role == "val" else f"test{fold}"


def reproduction_table(store: RunStore, ref: dict, cfg, source: str = "session") -> pd.DataFrame:
    """C0 (pfx_d0, seed 0, val 116) vs the reference seed-0 val-116 run: identical bills (asserted), max per-bill
    difference, dR@20, E*. Raises if |dR@20| > REPRO_STOP (in-session reference; XSESSION_WARN against the
    round-2 cache) or |dE*| > 1."""
    j = Job("pfx_d0", FOLD, "val", 0)
    c0, rec = store.result(j), store.get(j)
    r = ref.get((FOLD, "val", 0))
    assert c0 is not None, "C0 (pfx_d0 seed 0 val 116) has no result"
    assert r is not None, "no reference seed-0 val-116 run"
    assert np.array_equal(c0.codes, r.codes), "C0 and the reference score different bills"
    in_session = source == "session"
    e_ref = store.get(Job(REF_NAME, FOLD, "val", 0))["best_epoch"] if in_session else r.extra.get("best_epoch")
    a, b = c0.per_bill[:, 1], r.per_bill[:, 1]
    dR = float(a.mean() - b.mean())
    dE = int(rec["best_epoch"]) - int(e_ref)
    if not cfg.quick:
        assert rec.get("n_params") == N_PARAMS, f"C0 has {rec.get('n_params')} parameters"
    tol = REPRO_STOP if in_session else XSESSION_WARN
    identical = bool(np.array_equal(c0.per_bill, r.per_bill)) and dE == 0
    tab = pd.DataFrame([dict(check="C0 pfx_d0 vs lineage_g3 (seed 0, val 116)",
                             reference="in-session train.fit" if in_session else "round-2 cache",
                             recall20_c0=float(a.mean()), recall20_ref=float(b.mean()), d_recall20=dR,
                             max_abs_per_bill_diff=float(np.abs(c0.per_bill - r.per_bill).max()),
                             e_star_c0=int(rec["best_epoch"]), e_star_ref=int(e_ref), bit_identical=identical)])
    if abs(dR) > tol or abs(dE) > 1:
        raise AssertionError(f"C0 does not reproduce lineage_g3: dR@20 {dR:+.5f} (tol {tol}), dE* {dE}")
    print("C0 reproduction: bit-identical to train.fit" if identical else
          f"warning: C0 is within tolerance but not bit-identical (dR@20 {dR:+.5f}, dE* {dE})")
    return tab


# --- 2.14 Groups, phases and the budget gate --------------------------------------------------------------------------
class Budget:
    """Wall-clock gate: required jobs always run; optional jobs only if they fit; a clean stop if the remaining
    required jobs cannot fit (re-run the notebook to continue)."""

    def __init__(self, budget_min: float, t_start: float | None = None):
        self.budget_min, self.t_start = float(budget_min), t_start or time.time()
        self.stopped = False
        self.skipped: list[str] = []

    def elapsed_min(self) -> float:
        return (time.time() - self.t_start) / 60

    def est_s(self, job: Job, store: RunStore) -> float:
        meas = store.runtimes(job.variant, job.fold, job.role)
        if meas:
            return float(np.median(meas))
        base = APRIORI_EST_S.get((job.variant, job.fold, job.role), 180.0)
        m116 = store.runtimes(job.variant, FOLD, "val")
        a116 = APRIORI_EST_S.get((job.variant, FOLD, "val"))
        if m116 and a116:                      # scale by the measured / a-priori ratio of the same variant
            base *= float(np.median(m116)) / a116
        return float(base)

    def allow_optional(self, job: Job, store: RunStore) -> bool:
        ok = self.elapsed_min() + self.est_s(job, store) / 60 <= self.budget_min - 5
        if not ok:
            self.skipped.append(str(job))
        return ok

    def check_required(self, jobs: list[Job], store: RunStore, cfg) -> bool:
        todo = [j for j in jobs if not store.done(j, cfg)]
        need = sum(self.est_s(j, store) for j in todo) / 60
        if self.elapsed_min() + need > self.budget_min:
            self.stopped = True
            print(f"budget: {len(todo)} required runs need about {need:.0f} min more after {self.elapsed_min():.0f} min "
                  f"(cap {self.budget_min:.0f}); stopping cleanly. Re-run the notebook to continue (it is resumable).")
        return not self.stopped


def _line(rec: dict, job: Job) -> str:
    if rec.get("status") != "ok":
        return f"  {job}: FAILED ({rec.get('error', '')[:120]})"
    return (f"  {job}: R@20 {rec['Recall@20']:.4f}, E* {rec.get('best_epoch')}, "
            f"{rec['runtime_s'] / 60:.1f} min")


def run_group(fold: int, fit: str, jobs: list[Job], cfg, corpus, store: RunStore, budget: Budget | None,
              checks_log: ChecksLog, optional=(), release: bool = True, after=None, log=print) -> int:
    """Run the unfinished jobs of one (fold, fit) in declared order: day-0 FoldData (cached) + guard, the prefix data
    the jobs need (checked once per (fold, fit, t)), one compact line per finished run. `optional` jobs are
    budget-gated. after(data0) runs before the prefix data is released. Returns the number of runs done."""
    if budget is not None and budget.stopped:
        print(f"[fold {fold} {fit}] skipped: stopped by the budget gate (re-run to continue)")
        return 0
    todo = []
    for j in jobs:
        if store.done(j, cfg):
            continue
        if j in optional and budget is not None and not budget.allow_optional(j, store):
            print(f"  {j}: skipped (budget)")
            continue
        todo.append(j)
    if not todo and after is None:
        return 0
    data0 = train.fold_data(corpus, fold, fit, 0, cfg)
    guard_data(data0, fold, fit)
    assert_no_118(cfg, datas=[data0])
    need = sorted({int(t) for j in todo if j.variant != REF_NAME for t in VARIANT_BY_NAME[j.variant].prefixes} - {0})
    pds = {t: ensure_checked_prefix(data0, t, checks_log) for t in need}
    assert_no_118(cfg, pdatas=list(pds.values()))
    n_failed, n_done = 0, 0
    for j in todo:
        try:
            if j.role == "val":
                if j.variant == REF_NAME:
                    r, fr = ref_val_run(j.fold, j.seed, cfg, corpus)
                else:
                    r, fr = val_run(j.variant, j.fold, j.seed, cfg, corpus, checks_log)
                if j.variant == "pfx_d4_bal" and j.fold == FOLD and j.seed == 0:
                    torch.save(fr.model.state_dict(), store.model_path(j))
                del fr
            else:
                vj = Job(j.variant, FOLD, "val", j.seed)
                assert store.current(vj, cfg, quiet=True), f"no current fold-117 validation run (E*) for {j}"
                e_star = int(store.get(vj)["best_epoch"])
                r = (ref_test_run(j.seed, e_star, cfg, corpus) if j.variant == REF_NAME
                     else test_run(j.variant, j.seed, e_star, cfg, corpus, checks_log))
            assert_no_118(cfg, results=[r])
            rec = store.put(j, r, cfg)
            n_done += 1
        except (AssertionError, KeyboardInterrupt) as e:
            if isinstance(e, AssertionError):
                store.put_failed(j, e, cfg)
            raise
        except Exception as e:          # noqa: BLE001 - a training failure is recorded, never hidden
            rec = store.put_failed(j, e, cfg)
            n_failed += 1
            if n_failed >= MAX_FAILED_PER_GROUP:
                raise RuntimeError(f"{n_failed} failed runs in the (fold {fold}, {fit}) group: this looks like a bug; "
                                   f"last error {rec['error']}") from e
        if log:
            log(_line(rec, j))
    if after is not None:
        after(data0)
    if release:
        release_prefix_data(data0)
    return n_done


def load_model(variant: str, data0, path: Path, congresses):
    """Rebuild a variant's model on data0 (prepare on `congresses`) and load a saved state_dict."""
    mcfg, _ = bconfig.model_config(variant, "t1", "frozen")
    cols = phi_columns(PROTOCOL)
    model = build_model(variant, mcfg, dict(data0.meta, phi_dim=len(cols), task="t1", protocol=PROTOCOL))
    model.prepare(data0, list(congresses))
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    model.eval()
    return model


def prefix_perturbation_test(model, data0, corpus, k: int = 115, t: int = 14) -> dict:
    """Training-path leak check: shift Congress-k events after day D by +1000 days, rebuild the day-t prefix graph,
    the day-0 graph (the leg / comm trunk that forward_prefix shares) and phi from the modified corpus, and assert
    that forward_prefix + score_t1 are bit-identical for the prefix examples with cut == D (threads 1)."""
    pdata = prefix_data(data0, t, check=False)
    model.prepare_prefix(data0, {t: pdata}, [k])
    cols = phi_columns(PROTOCOL)
    D = checks.pick_cut_days(pdata.blocks[k], 1)[0]
    pc = checks.modified_corpus(corpus, k, D, "shift")
    ensure_prefix_columns(pc, t)                         # shares BL / cens with corpus: a no-op
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    n = 0
    try:
        gp = standardized(build_graph(pc, k, t, data0.H, data0.title), data0.stds, data0.comm_seen)
        assert np.array_equal(gp.tbill_codes, pdata.graphs[k].tbill_codes)
        gp0 = standardized(build_graph(pc, k, 0, data0.H, data0.title), data0.stds, data0.comm_seen)
        assert np.array_equal(gp0.tbill_codes, data0.graphs[k].tbill_codes)
        model.lineage(gp)
        model.eval()
        mu, sd = data0.phi_mu, data0.phi_sd
        with torch.no_grad():
            trunk0 = model(data0.graphs[k])
            trunk1 = model(gp0)                          # leg / comm states of the perturbed corpus (not shared)
            e0 = model.forward_prefix(pdata.graphs[k], trunk0)
            e1 = model.forward_prefix(gp, trunk1)
            for bi, b in enumerate(pdata.blocks[k]):
                r = np.flatnonzero(b.cut == D)
                if not len(r):
                    continue
                p0 = pdata.t1_part(k, bi, r, cols)
                phi1, _ = pair_features(pc, b.subset(r), "stream", data0.H)
                p1 = dataclasses.replace(p0, phi=torch.from_numpy((phi1[..., cols].astype(np.float32) - mu[cols]) / sd[cols]))
                assert torch.equal(model.score_t1(e0, p0), model.score_t1(e1, p1)), \
                    f"prefix-path scores change when post-cutoff events move (k {k}, t {t}, day {D})"
                n += len(r)
    finally:
        torch.set_num_threads(old)
        purge_caches(corpus)
    assert n > 0, "no prefix example at the perturbation day"
    return dict(check="prefix_perturbation", k=int(k), t=int(t), day=int(D), bills=int(n), ok=True)


def perturbation_hooks(store: RunStore, checks_log: ChecksLog, corpus, log=print):
    """after(data0) for the (117, val) candidate group: (i) checks.perturbation_test (eval path, val 116) and (ii) the
    prefix-path perturbation test on the pfx_d4_bal seed-0 model (reloaded from models/<key>.pt). Threads 1."""
    def after(data0):
        need_i = not checks_log.ok("perturbation_eval")
        need_ii = not checks_log.ok("perturbation_prefix")
        if not (need_i or need_ii):
            return
        j = Job("pfx_d4_bal", FOLD, "val", 0)
        path = store.model_path(j)
        assert path.exists(), f"saved model {path} missing (pfx_d4_bal seed-0 val run)"
        model = load_model("pfx_d4_bal", data0, path, [FOLD - 1])
        if need_i:
            old = torch.get_num_threads()
            torch.set_num_threads(1)
            try:
                res = checks.perturbation_test(model, data0, corpus, FOLD - 1, "t1", PROTOCOL)
            finally:
                torch.set_num_threads(old)
                purge_caches(corpus)
            e = dict(check="perturbation_eval", model="pfx_d4_bal", congress=FOLD - 1, days=[r["day"] for r in res],
                     bills=int(sum(r["bills"] for r in res)), ok=all(r["ok"] for r in res))
            checks_log.put("perturbation_eval", e)
            assert e["ok"]
            if log:
                log(f"perturbation test (eval path, val {FOLD - 1}, threads 1): ok on {e['bills']} bills")
        if need_ii:
            e = prefix_perturbation_test(model, data0, corpus, k=115, t=14)
            checks_log.put("perturbation_prefix", e)
            if log:
                log(f"perturbation test (training path, Congress 115, day-14 prefixes, threads 1): ok on {e['bills']} bills")
    return after


def jobs_for(variants, units, seeds) -> list[Job]:
    return [Job(v, f, r, s) for v in variants for f, r in units for s in seeds]


def phase0(cfg, corpus, store, budget, checks_log, source: str) -> pd.DataFrame:
    """Reference val 116 (in-session unless the round-2 cache is used) and C0; returns the reproduction table."""
    seeds = tuple(cfg.seeds)
    jobs = ([] if source == "round2" else jobs_for([REF_NAME], [(FOLD, "val")], seeds))
    jobs += [Job("pfx_d0", FOLD, "val", 0)]
    run_group(FOLD, "val", jobs, cfg, corpus, store, budget, checks_log, release=False)
    ref = reference_results(cfg, store, source)
    return reproduction_table(store, ref, cfg, source)


def phase1_val116(cfg, corpus, store, budget, checks_log, source: str, keep_prefix: bool) -> None:
    """Candidates on val 116, then the two perturbation hooks; afterwards the budget check of the remaining
    required runs (val 115 and test 117 of the candidates and, in-session, of the reference)."""
    seeds = tuple(cfg.seeds)
    jobs = jobs_for(CANDIDATES, [(FOLD, "val")], seeds)
    run_group(FOLD, "val", jobs, cfg, corpus, store, budget, checks_log, release=not keep_prefix,
              after=perturbation_hooks(store, checks_log, corpus))
    if budget is not None and not budget.stopped:
        units = [(GUARD_FOLD, "val"), (FOLD, "test")]
        rest = jobs_for(CANDIDATES, units, seeds) + ([] if source == "round2" else ref_jobs(units, seeds))
        budget.check_required(rest, store, cfg)


def phase1_val115(cfg, corpus, store, budget, checks_log, source: str) -> None:
    seeds = tuple(cfg.seeds)
    jobs = ([] if source == "round2" else jobs_for([REF_NAME], [(GUARD_FOLD, "val")], seeds))
    jobs += jobs_for(CANDIDATES, [(GUARD_FOLD, "val")], seeds)
    run_group(GUARD_FOLD, "val", jobs, cfg, corpus, store, budget, checks_log, release=True)


def phase2_test(cfg, corpus, store, budget, checks_log, source: str, selection_ok: bool) -> None:
    if not selection_ok:
        print("phase 2 skipped: no frozen selection (finish phase 1 first)")
        return
    seeds = tuple(cfg.seeds)
    jobs = ([] if source == "round2" else jobs_for([REF_NAME], [(FOLD, "test")], seeds))
    jobs += jobs_for(CANDIDATES, [(FOLD, "test")], seeds)
    run_group(FOLD, "refit", jobs, cfg, corpus, store, budget, checks_log, release=True)


def phase3_ablations(cfg, corpus, store, budget, checks_log, run: bool) -> None:
    if not run:
        print("ablations: switched off (RUN_ABLATIONS = False)")
        return
    jobs = jobs_for(ABLATIONS, [(FOLD, "val")], tuple(cfg.seeds))
    run_group(FOLD, "val", jobs, cfg, corpus, store, budget, checks_log, optional=tuple(jobs), release=True)
    if budget is not None and budget.skipped:
        print(f"ablations skipped by the budget gate: {len(budget.skipped)} runs")


# --- decisions ---------------------------------------------------------------------------------------------------
def _seed_results(store: RunStore, variant: str, fold: int, role: str, seeds, cfg=None) -> dict:
    """{seed: EvalResult} of finished runs; with cfg only CURRENT runs (same config hash; the filter of
    results_frame), so decisions, paired tests and the results table always read the same records."""
    out = {}
    for s in seeds:
        j = Job(variant, fold, role, s)
        if (store.current(j, cfg, quiet=True) if cfg is not None else store.ok(j)):
            out[s] = store.result(j)
    return out


def _paired_d(cand: dict, ref: dict, seeds) -> float | None:
    if not all(s in cand for s in seeds) or not all(s in ref for s in seeds):
        return None
    ds = []
    for s in seeds:
        assert np.array_equal(cand[s].codes, ref[s].codes), "seed-paired difference needs identical bills"
        ds.append(float(cand[s].per_bill[:, 1].mean() - ref[s].per_bill[:, 1].mean()))
    return float(np.mean(ds))


def decide(store: RunStore, ref: dict, seeds=SEEDS, cfg=None) -> pd.DataFrame:
    """Validation-only decisions of the two candidates under RULE (role == 'val' records only; with cfg, current
    records only, as in results_frame)."""
    seeds = tuple(seeds)
    rows = []
    refs = {f: {s: ref[(f, "val", s)] for s in seeds if (f, "val", s) in ref} for f in (FOLD, GUARD_FOLD)}
    for name in CANDIDATES:
        row = dict(variant=name, label=VARIANT_BY_NAME[name].label)
        ds = {}
        for f in (FOLD, GUARD_FOLD):
            c = _seed_results(store, name, f, "val", seeds, cfg)
            vals = [float(c[s].per_bill[:, 1].mean()) for s in seeds if s in c]
            u = _unit(f, "val")
            for s in seeds:
                row[f"{u} seed {s}"] = float(c[s].per_bill[:, 1].mean()) if s in c else np.nan
            row[f"{u} mean"] = float(np.mean(vals)) if vals else np.nan
            row[f"{u} sd"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else np.nan
            ref_vals = [float(refs[f][s].per_bill[:, 1].mean()) for s in seeds if s in refs[f]]
            row[f"lineage {u} mean"] = float(np.mean(ref_vals)) if ref_vals else np.nan
            ds[f] = _paired_d(c, refs[f], seeds)
            row[f"d{f - 1}"] = ds[f] if ds[f] is not None else np.nan
        failed = any(store.get(Job(name, f, "val", s)) is not None and store.get(Job(name, f, "val", s)).get("status") == "failed"
                     for f in (FOLD, GUARD_FOLD) for s in seeds)
        if ds[FOLD] is None or ds[GUARD_FOLD] is None or failed:
            dec = "FAILED"
        else:
            p116, p115 = _passes(ds[FOLD]), _passes(ds[GUARD_FOLD])
            dec = ("ADOPT" if p116 and p115 else "NOT ADOPTED (val 115)" if p116 else
                   "NOT ADOPTED (val 116)" if p115 else "NOT BETTER")
        row["decision"] = dec
        rows.append(row)
    df = pd.DataFrame(rows)
    adopt = df[df.decision == "ADOPT"]
    winner = None
    if len(adopt):
        top = float(adopt.d116.max())
        close = [n for n in CANDIDATES if n in set(adopt.variant) and top - float(adopt.set_index("variant").d116[n]) <= D_TOL]
        winner = close[0]
    df["winner"] = df.variant == winner
    df.attrs["winner"] = winner
    return df


def _val_records_digest(store: RunStore, ref_source: str, cfg, seeds) -> str:
    rows = []
    for name in CANDIDATES:
        for f in (FOLD, GUARD_FOLD):
            for s in seeds:
                r = store.get(Job(name, f, "val", s)) or {}
                rows.append([name, f, s, r.get("status"), r.get("Recall@20"), r.get("best_epoch"), r.get("config_hash")])
    if ref_source == "session":
        for f in (FOLD, GUARD_FOLD):
            for s in seeds:
                r = store.get(Job(REF_NAME, f, "val", s)) or {}
                rows.append([REF_NAME, f, s, r.get("status"), r.get("Recall@20"), r.get("best_epoch"), r.get("config_hash")])
    else:
        ref = load_r2_reference(cfg)[0] or {}
        for (f, role, s), r in sorted(ref.items()):
            if role == "val":
                rows.append([REF_NAME + "__r2", f, s, "ok", float(r.per_bill[:, 1].mean()), r.extra.get("best_epoch"),
                             r.extra.get("config_hash")])
    rows.sort(key=lambda x: json.dumps(x, default=str))
    return hashlib.sha256(json.dumps(rows, default=str).encode()).hexdigest()


def freeze_selection(out_dir: Path, val_df: pd.DataFrame, store: RunStore, ref_source: str, cfg) -> dict | None:
    """SELECTION.json (decisions, d's, winner, rule, reference source, sha256 of the validation records). Written
    only when every candidate and reference validation run is current (no FAILED-for-missing decision can be
    frozen). Write-once: an existing file is
    kept and returned when the validation records still hash to its val_sha256; if they changed, the file is
    rewritten only while no candidate / reference test run exists, otherwise this raises (the selection may never
    move after test 117 has been scored; delete SELECTION.json by hand to override, and report it)."""
    seeds = tuple(cfg.seeds)
    units = [(FOLD, "val"), (GUARD_FOLD, "val")]
    missing = [str(j) for j in jobs_for(CANDIDATES, units, seeds) if not store.current(j, cfg, quiet=True)]
    # the reference validation runs too: a selection frozen with FAILED decisions for a missing reference could
    # never be corrected once test 117 had been scored
    if ref_source == "session":
        missing += [str(j) for j in ref_jobs(units, seeds) if not store.current(j, cfg, quiet=True)]
    elif load_r2_reference(cfg)[0] is None:
        missing.append("round-2 lineage_g3 reference")
    if missing:
        print(f"selection not frozen: {len(missing)} validation runs missing (re-run the notebook)")
        return None
    path = Path(out_dir) / "SELECTION.json"
    digest = _val_records_digest(store, ref_source, cfg, seeds)
    if path.exists():
        old = json.loads(path.read_text())
        if old.get("val_sha256") == digest and old.get("reference_source") == ref_source:
            return old
        tested = [str(j) for j in jobs_for(CANDIDATES + (REF_NAME,), [(FOLD, "test")], seeds) if store.ok(j)]
        if tested:
            raise AssertionError(f"validation records (or the reference source) changed after SELECTION.json was "
                                 f"frozen and {len(tested)} test-117 runs exist; the selection cannot move after test")
        print("SELECTION.json re-frozen: validation records changed before any test run")
    sel = dict(rule=RULE, d_tol=D_TOL, seeds=list(seeds), reference_source=ref_source,
               decisions={r.variant: r.decision for r in val_df.itertuples()},
               d116={r.variant: float(r.d116) for r in val_df.itertuples()},
               d115={r.variant: float(r.d115) for r in val_df.itertuples()},
               winner=val_df.attrs.get("winner"), val_sha256=digest,
               written=time.strftime("%Y-%m-%d %H:%M:%S"))
    path.write_text(json.dumps(sel, indent=1, default=_json_default))
    return sel


def check_selection(out_dir: Path, store: RunStore, ref_source: str, cfg) -> dict:
    """SELECTION.json must exist and its validation hash must match the store (raises otherwise)."""
    p = Path(out_dir) / "SELECTION.json"
    if not p.exists():
        raise FileNotFoundError(f"{p} missing: phase 2 needs a frozen selection")
    sel = json.loads(p.read_text())
    h = _val_records_digest(store, ref_source, cfg, tuple(cfg.seeds))
    assert sel["val_sha256"] == h, "validation records changed after SELECTION.json was written"
    assert sel["reference_source"] == ref_source
    return sel


# --- 2.15 Tables ----------------------------------------------------------------------------------------------------
def _paired_rows(cands: dict, refs: dict, corpus, model: str, vs: str, fold: int = FOLD) -> pd.DataFrame:
    rows = []
    for s in sorted(set(cands) & set(refs)):
        d = paired_vs(cands[s], refs[s], corpus)
        rows.append(dict(fold=fold, task="t1", t0=0, protocol=PROTOCOL, model=model, vs=vs, seed=s,
                         metric="Recall@20", diff=d["diff"], ci_low=d["ci_low"], ci_high=d["ci_high"], mde=MDE,
                         real=abs(d["diff"]) >= MDE and (d["ci_low"] > 0 or d["ci_high"] < 0)))
    return pd.DataFrame(rows)


def paired_val116(store: RunStore, ref: dict, corpus, names, seeds=SEEDS, cfg=None) -> pd.DataFrame:
    """Per-seed paired cluster-bootstrap differences (variant - lineage_g3) on val 116, summarised over seeds."""
    refs = {s: ref[(FOLD, "val", s)] for s in seeds if (FOLD, "val", s) in ref}
    parts = [_paired_rows(_seed_results(store, n, FOLD, "val", seeds, cfg), refs, corpus, n, REF_NAME) for n in names]
    per = pd.concat([p for p in parts if len(p)], ignore_index=True) if any(len(p) for p in parts) else pd.DataFrame()
    return report.paired_seed_summary(per)


def results_frame(store: RunStore, corpus, ref_source: str, cfg) -> tuple[pd.DataFrame, list]:
    """report.results_frame of every finished round-3 EvalResult (variants and the lineage_g3 reference)."""
    res = []
    for rec in store.recs.values():
        if rec.get("status") != "ok":
            continue
        if ref_source == "round2" and rec["variant"] == REF_NAME:
            continue                    # one reference source only (in-session runs would share the model name)
        j = Job(rec["variant"], int(rec["fold"]), rec["role"], int(rec["seed"]))
        if store.current(j, cfg, quiet=True):
            res.append(store.result(j))
    if ref_source == "round2":
        res += list((load_r2_reference(cfg)[0] or {}).values())
    res.sort(key=lambda r: (r.model, r.fold, r.role, r.seed))
    return report.results_frame(res, corpus), res


def _vals(df: pd.DataFrame, model: str, fold: int, role: str, metric: str = "Recall@20") -> dict:
    x = df[(df.model == model) & (df.fold == fold) & (df.role == role) & (df.metric == metric) & (df.task == "t1")
           & (df.t0 == 0) & (df.protocol == PROTOCOL)]
    x = x.drop_duplicates("seed")
    return {int(s): float(v) for s, v in zip(x.seed, x.value) if pd.notna(s)}


def _ci(df: pd.DataFrame, model: str) -> tuple:
    x = df[(df.model == model) & (df.fold == FOLD) & (df.role == "test") & (df.metric == "Recall@20") & (df.task == "t1")
           & (df.t0 == 0) & (df.protocol == PROTOCOL)].drop_duplicates("seed")
    return (float(x.ci_low.mean()), float(x.ci_high.mean())) if len(x) else (None, None)


def _ms(v: dict, ci=None) -> str:
    if not v:
        return "-"
    a = np.array(list(v.values()))
    s = f"{a.mean():.4f}" + (f" +- {a.std(ddof=1):.4f}" if len(a) > 1 else "")
    if ci is not None and ci[0] is not None:
        s += f" [{ci[0]:.4f}, {ci[1]:.4f}]"
    return s


def _mean(v: dict):
    return float(np.mean(list(v.values()))) if v else None


def _dpair(a: dict, b: dict):
    s = sorted(set(a) & set(b))
    return float(np.mean([a[x] - b[x] for x in s])) if s and a and b else None


def _dmean(a: dict, b: dict):
    return (_mean(a) - _mean(b)) if a and b else None


def _fd(x) -> str:
    return "-" if x is None or not np.isfinite(x) else f"{x:+.4f}"


def _paired_str(summary: pd.DataFrame, model: str) -> str:
    if summary is None or not len(summary):
        return "-"
    x = summary[summary.model == model]
    if not len(x):
        return "-"
    r = x.iloc[0]
    return (f"{r.diff_mean:+.4f} [{r.ci_low_min:+.4f}, {r.ci_high_max:+.4f}] "
            f"{'real' if r.real else 'not real'} ({int(r.seeds)} seeds)")


def comparison_table(df3: pd.DataFrame, store: RunStore, ref: dict, corpus, val_df: pd.DataFrame | None,
                     ref_source: str, cfg) -> pd.DataFrame:
    """ONE table: best baseline, lineage_g3 (reference and round-2 cache), round-2 GymHGNN F1 + rank map (not
    adopted) and every round-3 variant, with validation / test means, differences, paired val-116 CI and DECISION."""
    seeds = tuple(cfg.seeds)
    base = pd.read_csv(BASE_RESULTS) if BASE_RESULTS.exists() else pd.DataFrame(columns=report.ROW_COLS)
    r2 = _r2_frame() if (R2_DIR / "results.csv").exists() else pd.DataFrame(columns=report.ROW_COLS)
    U = ((FOLD, "val"), (GUARD_FOLD, "val"), (FOLD, "test"))
    L = {u: _vals(df3, REF_NAME, *u) for u in U}
    G1 = {u: _vals(base, BEST_BASELINE, *u) for u in U}
    G1[(GUARD_FOLD, "val")] = {}
    LC = {u: _vals(r2, R2_REF_CELL, *u) for u in U}
    GF = {u: _vals(r2, R2_CANDIDATE, *u) for u in U}
    psum = paired_val116(store, ref, corpus, [v.name for v in VARIANTS], seeds, cfg)
    # round-2 candidate vs the round-2 lineage cache, paired on val 116 (from the round-2 npz if present)
    r2_paired = "-"
    try:
        a, b = load_r2_cell(R2_CANDIDATE), load_r2_cell(R2_REF_CELL)
        ca = {s: a[(FOLD, "val", s)] for s in SEEDS if (FOLD, "val", s) in a}
        cb = {s: b[(FOLD, "val", s)] for s in SEEDS if (FOLD, "val", s) in b}
        if ca and cb:
            r2_paired = _paired_str(report.paired_seed_summary(_paired_rows(ca, cb, corpus, R2_CANDIDATE, R2_REF_CELL)),
                                    R2_CANDIDATE)
    except Exception:           # noqa: BLE001 - descriptive row only
        r2_paired = "-"
    dec = {} if val_df is None or not len(val_df) else dict(zip(val_df.variant, val_df.decision))

    def row(label, role, V, ci, sec_df, sec_model, Lref, dec_s, paired="-", g1=True):
        r10 = _vals(sec_df, sec_model, FOLD, "test", "Recall@10") if sec_df is not None else {}
        nd = _vals(sec_df, sec_model, FOLD, "test", "NDCG@20") if sec_df is not None else {}
        n_seeds = max([len(v) for v in V.values()] + [0])
        return {"model": label, "role": role, "seeds": n_seeds if n_seeds else "-",
                "val116 mean +- sd": _ms(V[(FOLD, "val")]), "val115 mean +- sd": _ms(V[(GUARD_FOLD, "val")]),
                "test117 mean +- sd [CI]": _ms(V[(FOLD, "test")], ci),
                "d val116 vs lineage": _fd(_dpair(V[(FOLD, "val")], Lref[(FOLD, "val")])),
                "d val115 vs lineage": _fd(_dpair(V[(GUARD_FOLD, "val")], Lref[(GUARD_FOLD, "val")])),
                "d test vs lineage": _fd(_dpair(V[(FOLD, "test")], Lref[(FOLD, "test")])),
                "d val116 vs G1": _fd(_dmean(V[(FOLD, "val")], G1[(FOLD, "val")])) if g1 else "-",
                "d test vs G1": _fd(_dmean(V[(FOLD, "test")], G1[(FOLD, "test")])) if g1 else "-",
                "paired val116 vs lineage": paired,
                "Recall@10 test": f"{_mean(r10):.4f}" if r10 else "-", "NDCG@20 test": f"{_mean(nd):.4f}" if nd else "-",
                "DECISION": dec_s}

    rows = []
    rows.append(row("G1 HeteroSAGE (best baseline)", "baseline", G1, _ci(base, BEST_BASELINE), base, BEST_BASELINE, L,
                    "baseline", g1=False))
    lab = "lineage_g3 (reference, this session)" if ref_source == "session" else "lineage_g3 (reference, round-2 cache)"
    rows.append(row(lab, "reference", L, _ci(df3, REF_NAME), df3, REF_NAME, L, "reference"))
    rows.append(row("lineage_g3 (round-2 cache, cross-check)", "cross-check", LC, _ci(r2, R2_REF_CELL), r2, R2_REF_CELL,
                    L, "cross-check"))
    d115 = _dpair(GF[(GUARD_FOLD, "val")], LC[(GUARD_FOLD, "val")])
    r2row = row("GymHGNN F1 + rank map (round 2, not adopted)", "round 2", GF, _ci(r2, R2_CANDIDATE), r2, R2_CANDIDATE,
                LC, f"NOT ADOPTED (round 2: val 115 {_fd(d115)})", paired=r2_paired)
    rows.append(r2row)
    for v in [VARIANT_BY_NAME[n] for n in CANDIDATES + ABLATIONS + ("pfx_d0",)]:
        V = {u: _vals(df3, v.name, *u) for u in U}
        d = dec.get(v.name, "FAILED (no decision)") if v.role == "candidate" else (
            "descriptive" if v.role == "ablation" else "check")
        rows.append(row(f"{v.name}: {v.label}", v.role, V, _ci(df3, v.name), df3, v.name, L, d,
                        paired=_paired_str(psum, v.name)))
    tab = pd.DataFrame(rows).set_index("model")
    tab.attrs["footnote"] = ("d columns of the round-2 rows are computed against the round-2 lineage_g3 cache; every "
                             "other d is seed-paired against the reference row. 'd vs G1' uses seed means (no G1 "
                             "per-bill arrays), so it has no paired CI.")
    return tab


def headline(cmp: pd.DataFrame, val_df: pd.DataFrame | None, df3: pd.DataFrame, repro: pd.DataFrame | None,
             xs: pd.DataFrame | None, t_start: float) -> list[str]:
    """4-6 plain lines: best candidate (val 116) with d116 / d115 and the decision, its test (reported, not used),
    weighting and prefix-set contrasts, reproduction / cross-session gaps and the wall time."""
    out = []
    L = {u: _vals(df3, REF_NAME, *u) for u in ((FOLD, "val"), (GUARD_FOLD, "val"), (FOLD, "test"))}
    base = pd.read_csv(BASE_RESULTS) if BASE_RESULTS.exists() else pd.DataFrame(columns=report.ROW_COLS)
    g1t = _vals(base, BEST_BASELINE, FOLD, "test")
    if val_df is not None and len(val_df) and val_df.d116.notna().any():
        b = val_df.sort_values("d116", ascending=False).iloc[0]
        out.append(f"Best round-3 candidate by val 116: {b.variant} ({b.label}): d116 {_fd(b.d116)}, d115 "
                   f"{_fd(b.d115)} vs lineage_g3 (D_TOL {D_TOL}) -> {b.decision}. Winner: "
                   f"{val_df.attrs.get('winner') or 'none, lineage_g3 stays the reference'}.")
        t = _vals(df3, b.variant, FOLD, "test")
        if t:
            out.append(f"Its test 117 (reported, not used): {_mean(t):.4f}, {_fd(_dpair(t, L[(FOLD, 'test')]))} vs "
                       f"lineage_g3 and {_fd(_dmean(t, g1t))} vs G1 HeteroSAGE.")
    v3 = {u: _vals(df3, "pfx_d4_bal", *u) for u in ((FOLD, "val"), (GUARD_FOLD, "val"))}
    v2 = {u: _vals(df3, "pfx_d4", *u) for u in ((FOLD, "val"), (GUARD_FOLD, "val"))}
    if v3[(FOLD, "val")] and v2[(FOLD, "val")]:
        out.append(f"Weighting contrast (balanced - uniform): val 116 {_fd(_dpair(v3[(FOLD, 'val')], v2[(FOLD, 'val')]))}, "
                   f"val 115 {_fd(_dpair(v3[(GUARD_FOLD, 'val')], v2[(GUARD_FOLD, 'val')]))}.")
    a0, a1 = _vals(df3, "pfx_d7", FOLD, "val"), _vals(df3, "pfx_only7", FOLD, "val")
    parts = []
    if a0 and v3[(FOLD, "val")]:
        parts.append(f"prefix set pfx_d4_bal - pfx_d7 on val 116 {_fd(_dpair(v3[(FOLD, 'val')], a0))}")
    if a1:
        parts.append(f"transfer gap pfx_only7 - lineage_g3 on val 116 {_fd(_dpair(a1, L[(FOLD, 'val')]))}")
    if parts:
        out.append("Ablations: " + "; ".join(parts) + ".")
    gaps = []
    if repro is not None and len(repro):
        r = repro.iloc[0]
        gaps.append(f"C0 vs train.fit dR@20 {r.d_recall20:+.5f} ({'bit-identical' if r.bit_identical else 'not bit-identical'})")
    if xs is not None and len(xs):
        gaps.append("in-session vs round-2 cache " + ", ".join(f"{u} {g:+.4f}" for u, g in xs.groupby("unit")["diff"].mean().items()))
    if gaps:
        out.append("Reproduction: " + "; ".join(gaps) + ".")
    out.append(f"Wall time of this session: {(time.time() - t_start) / 60:.1f} min.")
    return out[:6]
