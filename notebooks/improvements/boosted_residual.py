"""Idea 01: GBDT-anchored residual GNN with Congress-cross-fitted offsets (boosting meets message passing).

What it is. A gradient-boosted tree model on the tabular inputs gives a fixed logit offset o for every scored
item (Task 2: a target bill; Task 1: an eligible (bill, candidate) pair). The neural model only learns the
residual: logit = offset_scale * o + head(...). Its last head layer is zero-initialised, so training starts
exactly at the GBDT and every gradient goes into what the trees missed. `BoostedResidualG3` uses the G3
LightGCN-feat encoder (models/lightgcn.py); `BoostedResidualPair` uses no message passing (PairMLP), which is
the ablation that isolates message passing beyond the trees.

Where it comes from. BGNN (Ivanov & Prokhorenkova, ICLR 2021: GBDT + GNN trained together), stacking with
cross-fitting / double ML (Chernozhukov et al. 2018: out-of-fold nuisance predictions so no row's offset saw
its own label), and residual learning-to-rank on a LambdaMART prior.

Offsets (computed once per FoldData and task, reused for every seed, cached on disk):
- Task 2: HistGradientBoostingClassifier with exactly the hyperparameters and seed of TabGBDT
  (models/heuristics.t2_tabular) on x_b = features.tbill_features(corpus, k, 0, H, title of the fold).
  Supervision Congress k gets the logit of a GBDT fit on sup minus {k} (leave-one-Congress-out); the
  evaluation Congress gets the GBDT fit on all of sup (for the refit role this is TabGBDT itself).
- Task 1: a pointwise HistGradientBoostingClassifier (max_iter 300, lr 0.1, 31 leaves, l2 1.0, no early
  stopping, random_state 0) on [22 raw phi columns ; candidate leg features ; 5 sponsor columns of x_b].
  Rows: all positives plus 5% uniformly sampled eligible negatives (rng seed 0) with sample weight 20, so the
  logit stays calibrated. Cross-fit by Congress parity: odd supervision Congresses get the GBDT fit on the even
  ones and vice versa; the evaluation Congress gets the GBDT fit on all of sup. Excluded pairs get 0.

Why it stays leak-free. The GBDT inputs are the allowlisted x_b, phi (+stream, exact to the day) and leg
features that the baselines already use (truncation-tested). Supervision offsets are out-of-fold (k is never
in the training set of its own offset), and the evaluation Congress's GBDT is trained on supervision Congresses
only (asserted: max(training Congress) < scored Congress). Target bills still never send messages: the encoders
are the unchanged G3 / PairMLP ones. `offset_perturbation_check` re-derives the evaluation offsets from a corpus
where every post-cutoff event is moved +1000 days and asserts they are bit-identical.
"""
from __future__ import annotations

import hashlib
import json
import pickle
import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from baselines import checks, config
from baselines.config import HeteroSAGEConfig, LightGCNConfig
from baselines.features import (FEATURE_VERSION, PHI_ALL, assert_allowed, leg_features, pair_features,
                                tbill_features)
from baselines.models.heads import GraphModel
from baselines.models.lightgcn import LightGCNFeat

OFFSET_VERSION = "1"
OFFSET_NAME = "gbdt_offset"                    # model name of the GBDT-offset-alone zero point
# TabGBDT, verbatim from heuristics.t2_tabular (random_state = its default seed 0)
T2_GBDT = dict(max_iter=300, learning_rate=0.05, max_leaf_nodes=31, early_stopping=True, validation_fraction=0.1,
               random_state=0)
# Task-1 pointwise GBDT, a priori (sklearn defaults otherwise)
T1_GBDT = dict(max_iter=300, learning_rate=0.1, max_leaf_nodes=31, l2_regularization=1.0, early_stopping=False,
               random_state=0)
T1_NEG_RATE = 0.05
T1_NEG_WEIGHT = 1.0 / T1_NEG_RATE              # 20: inverse sampling rate keeps the logit calibrated
T1_SAMPLE_SEED = 0
T1_CHUNK = 500                                 # bills per prediction chunk
SP_COLS = ("sp_majority", "sp_tenure_win", "sp_eb_rate", "sp_log_sponsored_pc", "sp_new")


# --- Configs ------------------------------------------------------------------------------------------
@dataclass
class BoostedG3Config(LightGCNConfig):
    """G3 LightGCN-feat residual on top of the GBDT offset."""
    offset_scale: float = 1.0


@dataclass
class BoostedPairConfig(HeteroSAGEConfig):
    """PairMLP (0 message-passing layers) residual on top of the GBDT offset."""
    layers: int = 0
    drop_edge: float = 0.0
    offset_scale: float = 1.0


def _gbdt(params: dict):
    from sklearn.ensemble import HistGradientBoostingClassifier
    return HistGradientBoostingClassifier(**params)


def _span(cs) -> str:
    cs = sorted(int(c) for c in cs)
    return f"{cs[0]}-{cs[-1]}" if len(cs) > 1 else str(cs[0])


# --- Offsets container ----------------------------------------------------------------------------------
@dataclass
class Offsets:
    """GBDT logit offsets of one FoldData and one task.

    t2[k]: float32 [n_tbill(k)] (every target bill of k, in graph order); t1[k]: list of float32 [nb, M] per
    Task-1 block (Excl entries 0). trained_on[k]: Congresses the GBDT that produced k's offsets was fit on.
    models: {k: fitted GBDT} for the evaluation Congresses (used by offset_perturbation_check)."""
    task: str
    sup: tuple
    ev: tuple
    trained_on: dict
    t2: dict = field(default_factory=dict)
    t1: dict = field(default_factory=dict)
    models: dict = field(default_factory=dict)
    codes: dict = field(default_factory=dict)      # k -> tbill codes (graph order) the offsets refer to
    maps: dict = field(default_factory=dict)       # k -> (block index [n_tbill], row in block [n_tbill]) (Task 1)
    seconds: float = 0.0
    from_cache: bool = False
    path: str = ""

    def view(self, graph) -> "_GraphOffsets":
        """Offset accessor for one graph (any graph of a Congress covered here, e.g. a perturbed copy)."""
        k = int(graph.k)
        if k not in self.codes:
            raise KeyError(f"no {self.task} offsets for Congress {k} (have {sorted(self.codes)})")
        tc = graph.tbill_codes
        if tc is not self.codes[k] and not np.array_equal(tc, self.codes[k]):
            raise AssertionError(f"graph of Congress {k} has different target bills than the offsets")
        return _GraphOffsets(self, k)


class _GraphOffsets:
    """emb["_off"]: maps a Part's target-bill indices to their offsets."""

    def __init__(self, off: Offsets, k: int):
        self.off, self.k = off, k

    def t2(self, tb: torch.Tensor) -> torch.Tensor:
        """Offsets [n] of target-bill indices tb."""
        if self.off.task != "t2":
            raise RuntimeError("Task-2 offsets requested from a Task-1 model")
        return torch.from_numpy(self.off.t2[self.k][tb.cpu().numpy()]).to(tb.device)

    def t1(self, tb: torch.Tensor) -> torch.Tensor:
        """Offsets [nb, M] of the rows tb of one Task-1 part (all rows of a part sit in one block)."""
        if self.off.task != "t1":
            raise RuntimeError("Task-1 offsets requested from a Task-2 model")
        blk, row = self.off.maps[self.k]
        t = tb.cpu().numpy()
        bi = blk[t]
        if bi[0] < 0 or not (bi == bi[0]).all():
            raise AssertionError("a Task-1 part spans several blocks or holds a bill without a block")
        return torch.from_numpy(self.off.t1[self.k][int(bi[0])][row[t]]).to(tb.device)


# --- Provenance checks ----------------------------------------------------------------------------------
def assert_provenance(off: Offsets) -> dict:
    """Leak rules of the offsets: every supervision Congress k's GBDT excluded k (Task 1: was fit on the other
    parity only); every evaluation Congress's GBDT was fit on exactly the supervision Congresses, all earlier
    than the scored Congress; the locked Congress 118 is never involved."""
    sup = set(off.sup)
    for k in off.sup:
        tr = set(off.trained_on[k])
        assert tr and k not in tr and tr <= sup, f"offset of supervision Congress {k} came from a GBDT fit on {sorted(tr)}"
        if off.task == "t1":
            assert all(kk % 2 != k % 2 for kk in tr), f"t1 cross-fit of {k} is not by parity: {sorted(tr)}"
    for k in off.ev:
        tr = set(off.trained_on[k])
        assert tr == sup, f"evaluation Congress {k}: GBDT fit on {sorted(tr)}, expected {sorted(sup)}"
        assert max(tr) < k, f"evaluation Congress {k}: GBDT saw Congress {max(tr)} >= {k}"
    allk = set(off.sup) | set(off.ev) | {c for v in off.trained_on.values() for c in v}
    assert config.LOCKED_FOLD not in allk, "Congress 118 is locked and must never be used"
    return dict(task=off.task, sup=_span(off.sup), ev=list(off.ev), ok=True)


# --- Cache ----------------------------------------------------------------------------------------------
def _cache_path(data, task: str):
    h = hashlib.sha1()
    params = T2_GBDT if task == "t2" else dict(T1_GBDT, neg=T1_NEG_RATE, w=T1_NEG_WEIGHT, seed=T1_SAMPLE_SEED,
                                              cols=list(PHI_ALL) + list(SP_COLS))
    meta = dict(v=OFFSET_VERSION, fv=FEATURE_VERSION, task=task, data_key=data.corpus.info.get("data_key"),
                fit=list(data.fit_congresses), cong=list(data.congresses), t0=data.t0, H=data.H,
                title=[int(data.title.max_congress), float(np.abs(data.title.emb[:5]).sum())], quick=bool(data.quick),
                params=params)
    h.update(json.dumps(meta, sort_keys=True, default=str).encode())
    for k in data.congresses:
        h.update(np.asarray(data.tpos[k]).tobytes())
        if task == "t2":
            h.update(np.asarray(data.t2[k]["tb"]).tobytes())
        else:
            for b in data.blocks[k]:
                h.update(b.codes.tobytes() + b.cand.tobytes())
    ev = [k for k in data.congresses if k not in data.fit_congresses]
    d = data.corpus.cache_dir / "improvements"
    d.mkdir(parents=True, exist_ok=True)
    name = f"boosted_{task}_ev{'-'.join(map(str, ev))}_sup{_span(data.fit_congresses)}_{h.hexdigest()[:10]}"
    return d / (name + ".npz"), d / (name + ".pkl")


def _save(off: Offsets, npz, pkl) -> None:
    arrs = {"prov": np.array(json.dumps({str(k): list(v) for k, v in off.trained_on.items()}))}
    for k, v in off.t2.items():
        arrs[f"t2_{k}"] = v
    for k, bl in off.t1.items():
        for bi, a in enumerate(bl):
            arrs[f"t1_{k}_{bi}"] = a
    np.savez(npz, **arrs)
    with open(pkl, "wb") as f:
        pickle.dump(off.models, f)


def _load(data, task: str, npz, pkl) -> Offsets:
    z = np.load(npz)
    prov = {int(k): tuple(v) for k, v in json.loads(str(z["prov"])).items()}
    sup = tuple(data.fit_congresses)
    ev = tuple(k for k in data.congresses if k not in sup)
    off = Offsets(task, sup, ev, prov, from_cache=True, path=str(npz))
    for k in data.congresses:
        if task == "t2":
            off.t2[k] = z[f"t2_{k}"]
        else:
            off.t1[k] = [z[f"t1_{k}_{bi}"] for bi in range(len(data.blocks[k]))]
    if pkl.exists():
        # our own cache file, written by _save in this repo's local data/cache folder (never downloaded)
        with open(pkl, "rb") as f:
            off.models = pickle.load(f)
    return off


# --- Task 2 ---------------------------------------------------------------------------------------------
def _t2_design(data) -> tuple[dict, list]:
    """x_b of every target bill of every Congress of the FoldData (TabGBDT's feature builder, same title fit)."""
    X, names = {}, None
    for k in data.congresses:
        Xk, names, codes = tbill_features(data.corpus, k, data.t0, data.H, data.title)
        assert np.array_equal(codes, np.asarray(data.tpos[k])), "tbill_features rows differ from the graph's target bills"
        X[k] = Xk
    assert_allowed(names)
    return X, names


def _build_t2(data, log=print) -> Offsets:
    sup = tuple(data.fit_congresses)
    ev = tuple(k for k in data.congresses if k not in sup)
    if len(sup) < 2:
        raise ValueError("leave-one-Congress-out offsets need at least two supervision Congresses")
    X, _ = _t2_design(data)
    off = Offsets("t2", sup, ev, {})

    def fit_on(train):
        Xt = np.vstack([X[k][data.t2[k]["tb"]] for k in train])
        yt = np.concatenate([data.t2[k]["y"] for k in train])
        return _gbdt(T2_GBDT).fit(Xt, yt)

    for k in sup:
        tr = tuple(kk for kk in sup if kk != k)
        off.t2[k] = fit_on(tr).decision_function(X[k]).astype(np.float32)
        off.trained_on[k] = tr
        if log:
            log(f"    t2 offset {k}: GBDT fit on {_span(tr)}")
    full = fit_on(sup)
    for k in ev:
        off.t2[k] = full.decision_function(X[k]).astype(np.float32)
        off.trained_on[k] = sup
        off.models[k] = full
    return off


# --- Task 1 ---------------------------------------------------------------------------------------------
def t1_feature_names(data) -> list[str]:
    """Column names of the Task-1 GBDT design (phi, candidate leg features, sponsor columns of x_b)."""
    g = data.graphs[data.congresses[0]]
    return list(PHI_ALL) + [f"cand_{n}" for n in g.feature_names["leg"]] + [f"spx_{n}" for n in SP_COLS]


def _t1_inputs(data, k: int, legx: np.ndarray | None = None, tbx: np.ndarray | None = None):
    """(standardised leg x [NL, F_leg], sponsor columns of x_b [n_tbill, 5]) of Congress k."""
    g = data.graphs[k]
    names = list(g.feature_names["tbill"])
    idx = [names.index(c) for c in SP_COLS]
    legx = g["leg"].x.cpu().numpy() if legx is None else legx
    tbx = g["tbill"].x.cpu().numpy() if tbx is None else tbx
    return np.asarray(legx, np.float32), np.asarray(tbx, np.float32)[:, idx]


def _pairs(phi: np.ndarray, legc: np.ndarray, spx: np.ndarray, r: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Design rows of the (bill r, candidate column c) pairs."""
    return np.hstack([phi[r, c].astype(np.float32), legc[c], spx[r]])


def _dense(phi: np.ndarray, legc: np.ndarray, spx: np.ndarray) -> np.ndarray:
    """Design rows of every pair of a chunk of bills (row-major [nb * M, F])."""
    nb, M = phi.shape[:2]
    return np.hstack([phi.reshape(nb * M, -1).astype(np.float32), np.tile(legc, (nb, 1)), np.repeat(spx, M, 0)])


def _predict_block(model, phi, legc, spx, excl) -> np.ndarray:
    nb, M = phi.shape[:2]
    out = np.zeros((nb, M), np.float32)
    for i in range(0, nb, T1_CHUNK):
        j = min(i + T1_CHUNK, nb)
        out[i:j] = model.decision_function(_dense(phi[i:j], legc, spx[i:j])).reshape(j - i, M)
    out[excl] = 0.0
    return out


def _block_rows(data, k: int) -> list[np.ndarray]:
    return [np.asarray(data.tpos[k].get_indexer(b.codes)) for b in data.blocks[k]]


def _build_t1(data, log=print) -> Offsets:
    sup = tuple(data.fit_congresses)
    ev = tuple(k for k in data.congresses if k not in sup)
    odd, even = tuple(k for k in sup if k % 2), tuple(k for k in sup if not k % 2)
    if not odd or not even:
        raise ValueError("parity cross-fitting needs odd and even supervision Congresses")
    off = Offsets("t1", sup, ev, {})
    rng = np.random.default_rng(T1_SAMPLE_SEED)
    Xs, ys, ws, ks = [], [], [], []
    for k in sup:
        legx, spall = _t1_inputs(data, k)
        rows = _block_rows(data, k)
        for bi, b in enumerate(data.blocks[k]):
            phi = data.phi[k][bi]
            legc, spx = legx[b.cand], spall[rows[bi]]
            u = rng.random(b.Pos.shape)
            neg = (u < T1_NEG_RATE) & ~b.Pos & ~b.Excl
            r, c = np.nonzero(b.Pos | neg)
            Xs.append(_pairs(phi, legc, spx, r, c))
            y = b.Pos[r, c]
            ys.append(y.astype(np.int8))
            ws.append(np.where(y, 1.0, T1_NEG_WEIGHT))
            ks.append(np.full(len(r), k, np.int16))
    X, y, w, kk = np.vstack(Xs), np.concatenate(ys), np.concatenate(ws), np.concatenate(ks)
    del Xs
    if log:
        log(f"    t1 GBDT design: {len(y):,} rows ({int(y.sum()):,} positives), {X.shape[1]} columns")

    def fit_on(train):
        m = np.isin(kk, list(train))
        return _gbdt(T1_GBDT).fit(X[m], y[m], sample_weight=w[m])

    fits = {}
    for name, tr in (("odd", odd), ("even", even), ("all", sup)):
        t = time.time()
        fits[name] = fit_on(tr)
        if log:
            log(f"    t1 GBDT on {name} Congresses {list(tr)}: {time.time() - t:.0f}s")
    del X
    for k in data.congresses:
        if k in sup:
            m = fits["even"] if k % 2 else fits["odd"]
            off.trained_on[k] = even if k % 2 else odd
        else:
            m = fits["all"]
            off.trained_on[k] = sup
            off.models[k] = m
        legx, spall = _t1_inputs(data, k)
        rows = _block_rows(data, k)
        off.t1[k] = [_predict_block(m, data.phi[k][bi], legx[b.cand], spall[rows[bi]], b.Excl)
                     for bi, b in enumerate(data.blocks[k])]
    return off


def _attach_maps(off: Offsets, data) -> None:
    for k in data.congresses:
        off.codes[k] = data.graphs[k].tbill_codes
        if off.task == "t2":
            assert len(off.t2[k]) == len(data.tpos[k])
            continue
        n = len(data.tpos[k])
        blk, row = np.full(n, -1, np.int64), np.full(n, -1, np.int64)
        for bi, (b, r) in enumerate(zip(data.blocks[k], _block_rows(data, k))):
            assert (r >= 0).all() and (blk[r] == -1).all(), "a bill sits in two blocks"
            assert off.t1[k][bi].shape == (b.nb, b.M)
            blk[r], row[r] = bi, np.arange(b.nb)
        off.maps[k] = (blk, row)


def get_offsets(data, task: str, protocol: str = "stream", log=print) -> Offsets:
    """Offsets of one FoldData and task: from memory, else the disk cache, else built (and cached)."""
    if task == "t1" and protocol != "stream":
        raise ValueError("the Task-1 offsets use the +stream phi columns; protocol 'plain' would leak them")
    assert config.LOCKED_FOLD not in data.congresses, "Congress 118 is locked"
    mem = data.__dict__.setdefault("_boosted_offsets", {})
    if task in mem:
        return mem[task]
    npz, pkl = _cache_path(data, task)
    t = time.time()
    if npz.exists():
        off = _load(data, task, npz, pkl)
    else:
        if log:
            log(f"  building {task} GBDT offsets (sup {_span(data.fit_congresses)}, eval "
                f"{[k for k in data.congresses if k not in data.fit_congresses]})")
        off = _build_t2(data, log) if task == "t2" else _build_t1(data, log)
        _save(off, npz, pkl)
        off.path = str(npz)
    off.seconds = time.time() - t
    _attach_maps(off, data)
    assert_provenance(off)
    mem[task] = off
    return off


# --- Models ---------------------------------------------------------------------------------------------
class _Residual:
    """Mixin: logit = offset_scale * GBDT offset + the base model's head; zero-initialised last head layers."""

    def _init_residual(self, cfg) -> None:
        self.offset_scale = float(getattr(cfg, "offset_scale", 1.0))
        self.offsets = None
        for lin in (self.node.net[-1], self.link.g[-1]):     # start exactly at the GBDT
            assert isinstance(lin, nn.Linear)
            nn.init.zeros_(lin.weight)
            nn.init.zeros_(lin.bias)

    def prepare(self, data, congresses) -> None:
        """Base-model precomputation (G3 diffusion) plus the offsets of this FoldData and task."""
        parent = getattr(super(), "prepare", None)
        if parent is not None:
            parent(data, congresses)
        self.offsets = get_offsets(data, self.meta["task"], self.meta.get("protocol", "stream"))

    def forward(self, graph) -> dict:
        if self.offsets is None:
            raise RuntimeError("call prepare(data, congresses) before the forward pass")
        emb = super().forward(graph)
        emb["_off"] = self.offsets.view(graph)
        return emb

    def score_t1(self, emb: dict, part) -> torch.Tensor:
        return super().score_t1(emb, part) + self.offset_scale * emb["_off"].t1(part.tb)

    def score_t2(self, emb: dict, part) -> torch.Tensor:
        return super().score_t2(emb, part) + self.offset_scale * emb["_off"].t2(part.tb)


class BoostedResidualG3(_Residual, LightGCNFeat):
    """G3 LightGCN-feat learning the residual of the cross-fitted GBDT logit."""

    def __init__(self, cfg, meta: dict):
        super().__init__(cfg, meta)
        self._init_residual(cfg)


class BoostedResidualPair(_Residual, GraphModel):
    """PairMLP (no message passing) learning the residual of the cross-fitted GBDT logit (the ablation)."""

    def __init__(self, cfg, meta: dict):
        super().__init__(cfg, meta)
        self._init_residual(cfg)


# --- Notebook helpers -----------------------------------------------------------------------------------
def offset_results(corpus, cfg, fold: int = config.SIMPLE_FOLD, log=print) -> tuple[list, pd.DataFrame]:
    """GBDT-offset-alone EvalResults (the zero point) on val c-1 (fit sup 109..c-2) and test c (fit 109..c-1),
    for every task of cfg; also builds / loads the offsets the residual models reuse. Returns (results, timing)."""
    from baselines import train
    p = config.fold_plan(fold)
    out, times = [], []
    for task in cfg.tasks:
        for role, fit_name, k in (("val", "val", p["val"]), ("test", "refit", p["test"])):
            t = time.time()
            d = train.fold_data(corpus, fold, fit_name, 0, cfg)
            t_data = time.time() - t
            off = get_offsets(d, task, "stream" if task == "t1" else "plain", log=log)
            kw = dict(kind="learned_ref", config_set="apriori", sup=_span(d.fit_congresses), seed=0)
            if task == "t1":
                r = train.t1_result(OFFSET_NAME, off.t1[k], d, k, fold, role, "stream", **kw)
            else:
                r = train.t2_result(OFFSET_NAME, off.t2[k][d.t2[k]["tb"]], d, k, fold, role, **kw)
            r.runtime_s = off.seconds
            if getattr(r, "new_hits", None) is not None:
                r.extra["new_hits"] = r.new_hits
            out.append(r)
            times.append(dict(task=task, role=role, sup=_span(d.fit_congresses), scored=k,
                              fold_data_s=round(t_data, 1), offsets_s=round(off.seconds, 1),
                              from_cache=off.from_cache, file=off.path.split("/")[-1]))
    return out, pd.DataFrame(times)


def brief_log(msg: str) -> None:
    """Print only the one-line summary of each run_model call (E*, val, test, seconds)."""
    if "E* =" in msg and "val" in msg:
        print(msg)


def run_all(names, cfg, corpus, fold: int = config.SIMPLE_FOLD, keep_seed: int = 0, log=brief_log):
    """train.run_model over models x tasks x seeds (same protocol as train.run_models in simple mode).
    Returns (EvalResults, {(name, task): seed-`keep_seed` validation-fit model} for the leak checks)."""
    from baselines import train
    res, keep = [], {}
    for name in names:
        for task in cfg.tasks:
            prot = "stream" if task == "t1" else "plain"
            for seed in cfg.seeds:
                r = train.run_model(name, task, fold, cfg, corpus, 0, prot, seed=seed, log=log)
                res += [r["val"], r["test"]]
                if seed == keep_seed:
                    keep[(name, task)] = r["fit_val"].model
    return res, keep


def offset_perturbation_check(data, corpus, k: int, task: str, days=None) -> list[dict]:
    """Recompute the evaluation-Congress offsets of the bills with cut == D from a corpus where every
    Congress-k event dated after D is moved +1000 days (checks.modified_corpus), with the same fitted GBDT and
    standardisation: they must be bit-identical to the stored offsets."""
    off = get_offsets(data, task, "stream" if task == "t1" else "plain")
    assert k in off.ev, f"{k} is not an evaluation Congress of this FoldData"
    gb = off.models.get(k)
    assert gb is not None, "fitted evaluation GBDT not available (delete the offset cache and rebuild)"
    blocks = data.blocks[k]
    days = days or checks.pick_cut_days(blocks, 2)
    out = []
    for D in days:
        pc = checks.modified_corpus(corpus, k, D, "shift")
        Xt, _, codes = tbill_features(pc, k, data.t0, data.H, data.title)
        assert np.array_equal(codes, np.asarray(data.tpos[k]))
        n = 0
        if task == "t2":
            sel = corpus.BL.day.reindex(codes).to_numpy() + data.t0 == D
            s1 = gb.decision_function(Xt[sel]).astype(np.float32)
            assert np.array_equal(s1, off.t2[k][sel]), f"t2 offsets change when post-cutoff events move (day {D})"
            n = int(sel.sum())
        else:
            legx = data.stds["leg"].transform(leg_features(pc, k, data.H)[0])
            tbx = data.stds["tbill"].transform(Xt)
            legx, spall = _t1_inputs(data, k, legx, tbx)
            rows = _block_rows(data, k)
            for bi, b in enumerate(blocks):
                r = np.flatnonzero(b.cut == D)
                if not len(r):
                    continue
                phi1, _ = pair_features(pc, b.subset(r), "stream", data.H)
                s1 = _predict_block(gb, phi1, legx[b.cand], spall[rows[bi][r]], b.Excl[r])
                assert np.array_equal(s1, off.t1[k][bi][r]), f"t1 offsets change when post-cutoff events move (day {D})"
                n += len(r)
        assert n > 0, f"no bills with cutoff day {D}"
        out.append(dict(task=task, day=D, bills=n, ok=True))
    return out


def assert_no_locked(results, datas=()) -> None:
    """No scored role and no FoldData of this notebook touches the locked Congress 118."""
    for r in results:
        scored = r.fold - 1 if r.role == "val" else r.fold
        assert r.fold != config.LOCKED_FOLD and scored != config.LOCKED_FOLD, f"{r.model} scored Congress 118"
    for d in datas:
        assert config.LOCKED_FOLD not in d.congresses, "a FoldData holds Congress 118"


def offset_table(df: pd.DataFrame) -> pd.DataFrame:
    """Zero-point metrics (role x metric) per task from a results frame of the offset EvalResults."""
    d = df[df.model == OFFSET_NAME]
    order = list(config.T1_METRICS) + ["AUROC", "AP", "Recall@20", "Recall@100", "Recall@500"]
    tab = d.pivot_table(index=["task", "role", "sup"], columns="metric", values="value", aggfunc="mean")
    return tab[[m for m in order if m in tab.columns]].round(4)


MAIN = {"t1": "Recall@20", "t2": "AUROC"}


def seed_stats(df: pd.DataFrame, task: str, model: str, role: str, metric: str | None = None) -> tuple[float, float, int]:
    """(mean, sd, n seeds) of a model's metric on one role (t1: +stream protocol)."""
    metric = metric or MAIN[task]
    d = df[(df.task == task) & (df.model == model) & (df.role == role) & (df.metric == metric) & (df.t0 == 0)]
    if task == "t1":
        d = d[d.protocol == "stream"]
    v = d.value.to_numpy(float)
    return (float(v.mean()) if len(v) else np.nan, float(v.std(ddof=1)) if len(v) > 1 else 0.0, len(v))


def ablation_table(df: pd.DataFrame, task: str, models) -> pd.DataFrame:
    """Validation / test seed means +- sd of the headline metric for the given models, with the gain over
    the GBDT offset alone."""
    rows = []
    z_val = seed_stats(df, task, OFFSET_NAME, "val")[0]
    for m in models:
        v, t = seed_stats(df, task, m, "val"), seed_stats(df, task, m, "test")
        if not v[2]:
            continue
        rows.append({"model": m, f"val {MAIN[task]}": f"{v[0]:.4f} +- {v[1]:.4f}",
                     f"test {MAIN[task]}": f"{t[0]:.4f} +- {t[1]:.4f}", "seeds": v[2],
                     "val gain over GBDT offset": round(v[0] - z_val, 4)})
    return pd.DataFrame(rows).set_index("model")


def verdict(df: pd.DataFrame, ref: pd.DataFrame, task: str, model: str, anchor: str = "lightgcn") -> dict:
    """Decision rule on validation only: PROMISING if the model's validation seed mean beats the best learned
    baseline's (reference cache, kinds learned_ref / gnn) by more than config.D_TOL[task]."""
    learned = ref[(ref.task == task) & ref.kind.isin(["learned_ref", "gnn"])]
    if task == "t1":
        learned = learned[learned.protocol == "stream"]
    cands = sorted(learned.model.unique())
    best = max(cands, key=lambda m: seed_stats(ref, task, m, "val")[0])
    nv, nt = seed_stats(df, task, model, "val"), seed_stats(df, task, model, "test")
    bv, bt = seed_stats(ref, task, best, "val"), seed_stats(ref, task, best, "test")
    av = seed_stats(ref, task, anchor, "val")
    tol = config.D_TOL[task]
    gain = nv[0] - bv[0]
    return dict(task=task, metric=MAIN[task], model=model, val=f"{nv[0]:.4f} +- {nv[1]:.4f}",
                test=f"{nt[0]:.4f} +- {nt[1]:.4f}", best_baseline=best, best_val=f"{bv[0]:.4f} +- {bv[1]:.4f}",
                best_test=f"{bt[0]:.4f} +- {bt[1]:.4f}", val_diff=round(gain, 4), test_diff=round(nt[0] - bt[0], 4),
                val_gain_over_lightgcn=round(nv[0] - av[0], 4), tol=tol,
                decision="PROMISING" if gain > tol else "NOT BETTER")
