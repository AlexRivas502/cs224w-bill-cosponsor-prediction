"""Idea 03: discrete-time hazard + procedural-funnel + cross-task multi-task training on G3 LightGCN-feat.

What it is. `HazardMTG3` is G3 (`baselines.models.lightgcn.LightGCNFeat`: same TypeEncoder, same parameter-free
diffusion blocks, same LinkHead) whose Task-2 NodeHead is split into the same 2d + x_b -> 128 trunk plus several
heads on the 128-d hidden layer:
- a discrete-time hazard head (5 logits h_j, one per interval of time-to-first-report [0,30], (30,90], (90,180],
  (180,365], (365, end]; DeepHit / discrete-time survival, Lee et al. AAAI 2018, Tutz & Schmid 2016). Bills never
  reported are right-censored at the Congress end; bills whose 180-day window passes the Congress end (the
  "censored" bills Task 2 throws away) enter with the intervals they were observed for. The Task-2 score is
  P(report <= 180) = 1 - prod_{j: ub_j <= 180} (1 - sigma(h_j)), returned as a logit, exactly the label.
- auxiliary procedural-funnel heads (ESMM-style funnel decomposition, Ma et al. SIGIR 2018): BCE for a hearing,
  a markup and any 'Reported by' (subcommittee included) within 180 days (bill_committees activity rows), and a
  Huber head on log1p(new cosponsors with lag in (0, 30]) and (0, 180] (corpus.CD).
- a cross-task term: the Task-2-primary model adds the Task-1 full-pool listwise softmax (train.listwise_softmax_loss,
  +stream phi) on a Task-1 mini-batch paired 1:1 with every Task-2 step (weight cross_w); the Task-1-primary model
  adds the hazard NLL on a Task-2 mini-batch paired with every Task-1 step (weight cross_w).

Why it stays leak-free. Every new quantity is a TRAINING TARGET of the supervision Congresses only (109-115 for the
validation fit, 109-116 for the refit); `build_targets` asserts it. No target enters x_b, the graph or phi: the
model reads exactly G3's inputs (`input_fingerprint` is asserted unchanged around every fit, and every Part's x_b
has G3's width). Censored intervals end at the Congress end, so the 116 refit targets end before 117 starts.
The validation Congress is used only through train.evaluate_val (early stopping on the headline metric); the test
Congress only through train.t1_result / t2_result. Congress 118 is never touched.

`fit_mt` is a copy of train.fit whose loss is a dict of weighted terms; `run_model_mt` is a copy of train.run_model
(validation fit 109-115 with early stopping on 116, E*, refit 109-116 for E* epochs on the same horizon, test 117).
Idea 04 can import both from here (`improvements.survival_multitask`).
"""
from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from baselines import config as bconfig
from baselines import train
from baselines.config import D_TOL, LightGCNConfig, RunConfig, config_dict, fold_plan, model_config, selection_tag
from baselines.data import Corpus, congress_end, to_day
from baselines.evaluate import auroc
from baselines.features import phi_columns, tbill_codes
from baselines.models import build_model
from baselines.models.heads import gather_sponsor
from baselines.models.lightgcn import LightGCNFeat
from baselines.train import FitResult, Part

AUX_BCE = ("hearing_180", "markup_180", "report_any_180")
AUX_REG = ("log_new_cosp_30", "log_new_cosp_180")
ACTIVITY_PREFIX = {"hearing_180": "hearings by", "markup_180": "markup by", "report_any_180": "reported by"}
MT_PROTOCOL = "stream"            # the Task-1 term (primary or cross) always uses the +stream pair features
HAZARD_BIAS0 = -3.0               # prior-rate bias init of the hazard logits (per-interval report rate is a few %)


# --- Config ------------------------------------------------------------------------------------------------
@dataclass
class HazardConfig(LightGCNConfig):
    """G3 settings plus the multi-task knobs. All a priori (not tuned): bins at typical committee milestones
    (DeepHit-style), aux_w 0.3 per auxiliary term, cross_w 0.25 for the other task's loss."""
    bins: tuple = (30, 90, 180, 365)
    horizon: int = 180
    aux_w: float = 0.3
    cross_w: float = 0.25
    huber_delta: float = 1.0
    use_aux: bool = True
    use_cross: bool = True
    use_censored: bool = True


# --- Model -------------------------------------------------------------------------------------------------
class HazardMTG3(LightGCNFeat):
    """G3 with the Task-2 NodeHead refactored into trunk (Linear(2d + x_b -> 128) + ReLU + Dropout, the same layers
    as G3's NodeHead) and heads: hazard (5 interval logits), funnel BCE (3) and cosponsor-growth Huber (2)."""

    def __init__(self, cfg, meta: dict):
        super().__init__(cfg, meta)
        self.bins = tuple(int(b) for b in cfg.bins)
        assert list(self.bins) == sorted(self.bins) and int(cfg.horizon) in self.bins, (self.bins, cfg.horizon)
        self.n_int = len(self.bins) + 1
        self.h_last = self.bins.index(int(cfg.horizon))          # last interval inside the horizon (2 for 180)
        layers = list(self.node.net)
        hidden = int(layers[0].out_features)
        self.trunk = nn.Sequential(*layers[:-1])                 # same 2d + xb -> 128 trunk as G3's NodeHead
        del self.node                                            # the single-logit output layer is replaced
        self.hazard = nn.Linear(hidden, self.n_int)
        nn.init.constant_(self.hazard.bias, HAZARD_BIAS0)
        self.use_aux = bool(cfg.use_aux)
        if self.use_aux:
            self.aux_bce = nn.Linear(hidden, len(AUX_BCE))
            self.aux_reg = nn.Linear(hidden, len(AUX_REG))

    def _z(self, emb: dict, part) -> torch.Tensor:
        assert part.xb.shape[1] == self.meta["xb_dim"], "x_b must be G3's x_b (no target column appended)"
        return self.trunk(torch.cat([emb["tbill"][part.tb], gather_sponsor(emb["leg"], part.sp), part.xb], 1))

    def hazard_logits(self, emb: dict, part) -> torch.Tensor:
        """Interval hazard logits [n, n_int]."""
        return self.hazard(self._z(emb, part))

    def p_horizon(self, h: torch.Tensor) -> torch.Tensor:
        """P(T <= horizon) = 1 - prod_{j <= h_last} (1 - sigma(h_j)), computed in log space."""
        log_surv = F.logsigmoid(-h[:, :self.h_last + 1]).sum(1)
        return -torch.expm1(log_surv)

    def score_t2(self, emb: dict, part) -> torch.Tensor:
        """Task-2 logit = logit(clamp(P(report <= 180), 1e-6, 1 - 1e-6))."""
        p = self.p_horizon(self.hazard_logits(emb, part))
        return torch.logit(p.clamp(1e-6, 1 - 1e-6))

    def t2_terms(self, emb: dict, part, tg: dict, with_aux: bool) -> dict:
        """Per-bill loss vectors and masks {name: (loss [n], mask [n])} of one Task-2 target part."""
        z = self._z(emb, part)
        h = self.hazard(z)
        nll = (F.binary_cross_entropy_with_logits(h, tg["E"], reduction="none") * tg["R"]).sum(1)
        out = {"hazard": (nll, torch.ones_like(nll))}
        if with_aux and self.use_aux:
            a = self.aux_bce(z)
            for i, name in enumerate(AUX_BCE):
                out[name] = (F.binary_cross_entropy_with_logits(a[:, i], tg["aux_y"][:, i], reduction="none"),
                             tg["aux_m"][:, i])
            r = self.aux_reg(z)
            for i, name in enumerate(AUX_REG):
                out[name] = (F.huber_loss(r[:, i], tg["reg_y"][:, i], reduction="none", delta=float(self.cfg.huber_delta)),
                             tg["reg_m"][:, i])
        return out


# --- Targets (supervision Congresses only) ------------------------------------------------------------------
@dataclass
class Targets:
    """Training targets of one supervision Congress, aligned with `rows` (tbill positions of data.tpos[k])."""
    k: int
    rows: np.ndarray
    sp: np.ndarray
    censored: np.ndarray
    R: np.ndarray            # [n, n_int] at-risk mask (intervals that enter the likelihood)
    E: np.ndarray            # [n, n_int] one-hot event interval (all zero if no event observed)
    aux_y: np.ndarray        # [n, 3]
    aux_m: np.ndarray        # [n, 3]
    reg_y: np.ndarray        # [n, 2]
    reg_m: np.ndarray        # [n, 2]
    y180: np.ndarray         # event within the horizon (= Task-2 label on uncensored rows)


_ACT_CACHE: dict = {}
_TARGET_CACHE: dict = {}


def _activity_days(corpus: Corpus, sup) -> pd.DataFrame:
    """First Eastern-date day number per (bill code, aux type) from bill_committees, rows of `sup` Congresses only
    (activity 'Hearings by...' / 'Markup by' / 'Reported by', any committee level)."""
    key = (corpus.token, tuple(sorted(sup)))
    if key not in _ACT_CACHE:
        bc = pd.read_parquet(corpus.load.parsed / "bill_committees.parquet",
                             columns=["bill_id", "activity", "activity_ts", "congress"])
        bc = bc[bc.congress.astype(int).isin(list(sup))]
        act = bc.activity.fillna("").str.lower()
        parts = []
        for name, pre in ACTIVITY_PREFIX.items():
            m = act.str.startswith(pre).to_numpy()
            if not m.any():
                continue
            ts = bc.activity_ts[m]
            if getattr(ts.dt, "tz", None) is None:
                ts = ts.dt.tz_localize("UTC")
            et = ts.dt.tz_convert("America/New_York").dt.tz_localize(None).dt.normalize()
            parts.append(pd.DataFrame({"code": corpus.billix.get_indexer(bc.bill_id[m]), "kind": name,
                                       "day": to_day(et.reset_index(drop=True))}))
        df = pd.concat(parts, ignore_index=True)
        df = df[(df.code >= 0) & (df.day < np.iinfo(np.int64).max)]
        _ACT_CACHE[key] = df.groupby(["code", "kind"]).day.min().reset_index()
    return _ACT_CACHE[key]


def build_targets(corpus: Corpus, data, sup, cfg: HazardConfig, log: Callable | None = print) -> dict[int, Targets]:
    """Hazard / funnel / cosponsor-growth targets of the supervision Congresses `sup` of a FoldData (asserted to be
    its fit Congresses). Uncensored law-capable bills always enter; censored ones (180-day window past the
    Congress end) enter with their observed intervals when cfg.use_censored."""
    sup = [int(k) for k in sup]
    assert set(sup) <= set(data.fit_congresses), f"target Congresses {sup} must be supervision Congresses"
    assert all(k < bconfig.LOCKED_FOLD for k in sup), "Congress 118 is locked"
    key = (corpus.token, id(data), tuple(sup), tuple(cfg.bins), int(cfg.horizon), bool(cfg.use_censored))
    if key in _TARGET_CACHE:
        return _TARGET_CACHE[key]
    bins = np.asarray(cfg.bins, float)
    J = len(bins) + 1
    h_last = list(cfg.bins).index(int(cfg.horizon))
    hz = float(cfg.horizon)
    acts = _activity_days(corpus, sup)
    CD = corpus.CD
    out = {}
    for k in sup:
        codes_k = np.asarray(data.graphs[k].tbill_codes)
        assert np.array_equal(codes_k, tbill_codes(corpus, k)), f"tbill rows of {k} differ from features.tbill_codes"
        a = corpus.adv[corpus.adv.congress == k]
        if data.quick:
            a = a[a.chamber == "Senate"]
        codes = corpus.billix.get_indexer(a.bill_id)
        pos = data.tpos[k].get_indexer(codes)
        cens = a.censored.to_numpy(bool)
        assert (pos[~cens] >= 0).all(), f"uncensored law-capable bills of {k} without a tbill row"
        miss = (pos < 0) & cens
        if miss.any() and log:
            log(f"  [targets {k}] dropped {int(miss.sum())} censored bills without a tbill row")
        keep = (pos >= 0) & (~cens | bool(cfg.use_censored))
        a, codes, pos, cens = a[keep], codes[keep], pos[keep], cens[keep]
        n = len(a)
        intro = a.introduced_date
        C = (congress_end(k) - intro).dt.days.to_numpy(float)                  # observation end (days)
        T = (a.reported_date - intro).dt.days.to_numpy(float)                   # time to first report (NaN = none)
        has = ~np.isnan(T)
        neg = has & (T < 0)                     # dated before introduction: the label calls it 0 -> censor at 180
        event = has & (T >= 0) & (T <= C)
        Ceff = np.where(neg, np.minimum(C, hz), C)
        R = np.zeros((n, J), np.float32)
        E = np.zeros((n, J), np.float32)
        Jev = np.searchsorted(bins, np.where(event, T, 0.0), side="left")       # interval index of the event
        n_surv = (bins[None, :] <= Ceff[:, None]).sum(1) + (Ceff > bins[-1])     # fully observed survived intervals
        ar = np.arange(J)[None, :]
        R[:] = np.where(event[:, None], ar <= Jev[:, None], ar < n_surv[:, None])
        E[np.flatnonzero(event), Jev[event]] = 1.0
        y180 = event & (Jev <= h_last)
        lab = a.label.to_numpy(int)
        assert np.array_equal(y180[~cens].astype(int), lab[~cens]), f"hazard horizon target != Task-2 label in {k}"
        # funnel targets: first committee activity of each kind within [0, 180] days; masked for censored bills
        iday = intro.to_numpy().astype("datetime64[D]").astype(np.int64)
        aux_y = np.zeros((n, len(AUX_BCE)), np.float32)
        aux_m = np.repeat((~cens)[:, None], len(AUX_BCE), 1).astype(np.float32)
        ak = acts[acts.code.isin(codes)]
        cpos = pd.Index(codes)
        for i, name in enumerate(AUX_BCE):
            s = ak[ak.kind == name]
            r = cpos.get_indexer(s.code.to_numpy())
            dd = s.day.to_numpy() - iday[r]
            ok = (dd >= 0) & (dd <= hz)
            aux_y[r[ok], i] = 1.0
        # cosponsor growth: log1p(# new cosponsors with lag in (0, 30] / (0, 180]); masked when the window passes the end
        reg_y = np.zeros((n, len(AUX_REG)), np.float32)
        reg_m = np.zeros((n, len(AUX_REG)), np.float32)
        r = cpos.get_indexer(CD["bill"])
        mrow = r >= 0
        lag = CD["lag"][mrow]
        for i, w in enumerate((30.0, hz)):
            m = (lag > 0) & (lag <= w)
            reg_y[:, i] = np.log1p(np.bincount(r[mrow][m], minlength=n)).astype(np.float32)
            reg_m[:, i] = (C >= w).astype(np.float32)
        sp = corpus.BL.spon.reindex(codes).to_numpy()
        out[k] = Targets(k, pos.astype(np.int64), sp.astype(np.int64), cens, R, E, aux_y, aux_m, reg_y, reg_m, y180)
    assert set(out) <= set(sup)
    _TARGET_CACHE[key] = out
    return out


def target_summary(targets: dict[int, Targets]) -> pd.DataFrame:
    """Per supervision Congress: Task-2 rows, censored bills added, hazard events (all / within 180 d / in censored
    bills) and auxiliary positives."""
    rows = []
    for k, t in sorted(targets.items()):
        c = t.censored
        ev = t.E.sum(1) > 0
        d = dict(congress=k, t2_rows_uncensored=int((~c).sum()), censored_added=int(c.sum()),
                 censored_with_report=int((ev & c).sum()), events_all=int(ev.sum()), events_le_180=int(t.y180.sum()),
                 events_after_180=int((ev & ~t.y180).sum()))
        for i, name in enumerate(AUX_BCE):
            d[name + "_pos"] = int((t.aux_y[:, i] * t.aux_m[:, i]).sum())
        for i, name in enumerate(AUX_REG):
            d[name.replace("log_", "") + "_mean"] = float(np.expm1(t.reg_y[t.reg_m[:, i] > 0, i]).mean())
        rows.append(d)
    return pd.DataFrame(rows).set_index("congress")


def _tg_tensors(t: Targets, idx: np.ndarray, dev) -> dict:
    return {n: torch.from_numpy(getattr(t, n)[idx]).to(dev) for n in ("R", "E", "aux_y", "aux_m", "reg_y", "reg_m")}


def _t2_part(data, t: Targets, idx: np.ndarray, w: float) -> Part:
    dev = data.device
    tb = torch.as_tensor(np.array(t.rows[idx]), device=dev)
    return Part(k=t.k, tb=tb, sp=torch.as_tensor(np.array(t.sp[idx]), device=dev), xb=data.graphs[t.k]["tbill"].x[tb], w=w)


def _t2_steps(targets: dict[int, Targets], batch: int, mix: bool, rng: np.random.Generator) -> list[dict]:
    """One epoch of Task-2 target steps {k: row indices into Targets} (mixed across Congresses if mix)."""
    items = [np.c_[np.full(len(t.rows), k), np.arange(len(t.rows))] for k, t in targets.items() if len(t.rows)]
    if not items:
        return []
    if mix:
        allx = np.vstack(items)
        allx = allx[rng.permutation(len(allx))]
        chunks = [allx[i:i + batch] for i in range(0, len(allx), batch)]
    else:
        chunks = []
        for it in items:
            it = it[rng.permutation(len(it))]
            chunks += [it[i:i + batch] for i in range(0, len(it), batch)]
        chunks = [chunks[i] for i in rng.permutation(len(chunks))]
    return [{int(k): np.sort(ch[ch[:, 0] == k, 1]) for k in np.unique(ch[:, 0])} for ch in chunks]


class _Cycle:
    """Endless stream of steps: refills with a fresh shuffled epoch whenever it runs out."""

    def __init__(self, make: Callable[[], list]):
        self.make, self.buf = make, []

    def next(self):
        if not self.buf:
            self.buf = list(reversed(self.make()))
        return self.buf.pop() if self.buf else None


def input_fingerprint(data) -> str:
    """sha1 over every graph's node features and target-edge indices (the model inputs besides phi)."""
    h = hashlib.sha1()
    for k in data.congresses:
        g = data.graphs[k]
        for t in ("leg", "hbill", "comm", "tbill"):
            h.update(g[t].x.detach().cpu().numpy().tobytes())
        for et in (("leg", "sponsors_t", "tbill"), ("leg", "cosp_t", "tbill"), ("comm", "referred_t", "tbill")):
            h.update(g[et].edge_index.cpu().numpy().tobytes())
    return h.hexdigest()


# --- Fit ---------------------------------------------------------------------------------------------------
def fit_mt(model_name: str, primary: str, mcfg, tcfg, tcfg_other, data, sup, val: int | None, test_congress: int,
           stop_epoch: int | None = None, horizon_epochs: int | None = None, seed: int = 0,
           log: Callable | None = print) -> FitResult:
    """train.fit with a dict-of-terms loss. primary "t2": hazard NLL (+ funnel terms at aux_w each if use_aux)
    (+ cross_w x Task-1 listwise softmax on a paired Task-1 step if use_cross). primary "t1": listwise softmax
    (+ cross_w x hazard NLL on a paired Task-2 step if use_cross). Early stopping on the primary validation metric
    (train.evaluate_val); refit: exactly stop_epoch epochs on a horizon of horizon_epochs x primary steps."""
    sup = [int(k) for k in sup]
    if any(k >= test_congress for k in sup) or (val is not None and val >= test_congress):
        raise ValueError(f"supervision {sup} / validation {val} must precede the test Congress {test_congress}")
    if val is not None and val in sup:
        raise ValueError("validation Congress inside the supervision set")
    assert set(sup) <= set(data.fit_congresses), "supervision Congresses must be the FoldData fit Congresses"
    assert "t1" in data.tasks and "t2" in data.tasks, "FoldData must hold both tasks"
    t_start = time.time()
    fp0 = input_fingerprint(data)
    train.set_seed(seed)
    cols = phi_columns(MT_PROTOCOL)
    meta = dict(data.meta, phi_dim=len(cols), task=primary, protocol=MT_PROTOCOL)
    model = build_model(model_name, mcfg, meta).to(data.device)
    assert isinstance(model, HazardMTG3)
    model.prepare(data, sup + ([val] if val is not None else []))
    targets = build_targets(data.corpus, data, sup, mcfg, log=log)
    use_cross = bool(mcfg.use_cross)
    t2cfg = tcfg if primary == "t2" else tcfg_other
    t1cfg = tcfg if primary == "t1" else tcfg_other
    w1 = train.sup_weights(sup, t1cfg.sup_half_life, train.sup_counts(data, "t1", sup))
    w2 = train.sup_weights(sup, t2cfg.sup_half_life, {k: len(t.rows) for k, t in targets.items()})
    rng = np.random.default_rng(seed)
    rng_x = np.random.default_rng(seed + 10_007)

    def t1_epoch(r):
        return train.make_steps(data, "t1", sup, t1cfg.batch_bills, t1cfg.mix_congresses, r)

    def t2_epoch(r):
        return _t2_steps(targets, t2cfg.batch_bills, t2cfg.mix_congresses, r)

    primary_epoch = t2_epoch if primary == "t2" else t1_epoch
    cross = _Cycle(lambda: (t1_epoch if primary == "t2" else t2_epoch)(rng_x)) if use_cross else None
    weights = {"t1": 1.0 if primary == "t1" else float(mcfg.cross_w),
               "hazard": 1.0 if primary == "t2" else float(mcfg.cross_w)}
    weights.update({n: float(mcfg.aux_w) for n in AUX_BCE + AUX_REG})
    with_aux = primary == "t2"
    max_epochs = 2 if data.quick else tcfg.max_epochs
    spe = len(primary_epoch(np.random.default_rng(0)))
    horizon = (horizon_epochs or max_epochs) * spe
    opt, sched = train.build_optimizer(model, tcfg, horizon)
    n_epochs = max_epochs if stop_epoch is None else min(int(stop_epoch), max_epochs)
    curve, losses = [], []
    best, best_state, best_epoch, bad = -np.inf, None, 0, 0
    patience = 10 ** 9 if data.quick else tcfg.patience
    ep = 0
    for ep in range(1, n_epochs + 1):
        model.train()
        tot: dict = {}
        for pst in primary_epoch(rng):
            st1, st2 = (pst, cross.next() if cross else None) if primary == "t1" else (cross.next() if cross else None, pst)
            opt.zero_grad(set_to_none=True)
            num: dict = {}
            den: dict = {}
            embs: dict = {}

            def emb(k):
                if k not in embs:
                    embs[k] = model(data.graphs[k])
                return embs[k]

            for k, idx in (st2 or {}).items():
                t = targets[k]
                p = _t2_part(data, t, idx, w2[k])
                for name, (v, m) in model.t2_terms(emb(k), p, _tg_tensors(t, idx, data.device), with_aux).items():
                    num[name] = num.get(name, 0.0) + p.w * (v * m).sum()
                    den[name] = den.get(name, 0.0) + float(m.sum())
            for k, parts in (st1 or {}).items():
                for bi, rows in parts:
                    p = data.t1_part(k, bi, rows, cols, w1[k])
                    lb = train.listwise_softmax_loss(model.score_t1(emb(k), p), p.Pos, p.Excl)
                    num["t1"] = num.get("t1", 0.0) + p.w * lb.sum()
                    den["t1"] = den.get("t1", 0.0) + len(rows)
            terms = {n: num[n] / max(den[n], 1e-12) for n in num if den[n] > 0}
            loss = sum(weights[n] * v for n, v in terms.items())
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), tcfg.clip)
            opt.step()
            sched.step()
            for n, v in terms.items():
                a = tot.setdefault(n, [0.0, 0])
                a[0] += float(v.detach())
                a[1] += 1
        losses.append({n: s / max(c, 1) for n, (s, c) in tot.items()})
        if val is None:
            if log:
                log(f"    epoch {ep:2d}  " + "  ".join(f"{n} {v:.4f}" for n, v in losses[-1].items()) + f"  (refit, stop at {n_epochs})")
            continue
        m = train.evaluate_val(model, data, primary, val, cols)
        curve.append(m)
        s = float(np.mean(curve[-tcfg.val_smooth:]))
        if s > best + 1e-6:
            best, best_epoch, bad = s, ep, 0
            best_state = {n: v.detach().clone() for n, v in model.state_dict().items()}
        else:
            bad += 1
        if log:
            log(f"    epoch {ep:2d}  " + "  ".join(f"{n} {v:.4f}" for n, v in losses[-1].items())
                + f"  val {'Recall@20' if primary == 't1' else 'AUROC'} {m:.4f} (avg {s:.4f})" + ("  *" if best_epoch == ep else ""))
        if bad >= patience:
            break
    if val is not None and best_state is not None:
        model.load_state_dict(best_state)
    else:
        best_epoch = n_epochs
    assert input_fingerprint(data) == fp0, "model inputs changed during training"
    return FitResult(model, best_epoch, curve, float(best) if val is not None else float("nan"),
                     time.time() - t_start, horizon, losses, ep)


def run_model_mt(model_name: str, primary: str, c: int, run_cfg: RunConfig, corpus: Corpus, seed: int = 0,
                 t0: int = 0, log: Callable | None = print) -> dict:
    """train.run_model for the multi-task models: validation fit (109..c-2, early stopping on c-1) -> E* -> refit
    on 109..c-1 for E* epochs with the same horizon -> test on c. Returns {"val", "test" EvalResults, "fit_val",
    "fit_test", "config", "data_val"}."""
    assert int(c) < bconfig.LOCKED_FOLD or run_cfg.locked_118, "Congress 118 is locked"
    config_set = run_cfg.config_set(c)
    mcfg, tcfg = model_config(model_name, primary, "frozen" if config_set == "frozen" else "apriori")
    other = "t1" if primary == "t2" else "t2"
    _, tcfg_other = model_config(model_name, other, "frozen" if config_set == "frozen" else "apriori")
    tag = selection_tag(getattr(mcfg, "tuned_on", ()), c)
    if tag == "contaminated" and not run_cfg.allow_contaminated:
        raise ValueError(f"config tuned on {mcfg.tuned_on} would be tested on {c}")
    protocol = MT_PROTOCOL if primary == "t1" else "plain"
    cols = phi_columns(MT_PROTOCOL)
    p = fold_plan(c)
    t_start = time.time()
    dv = train.fold_data(corpus, c, "val", t0, run_cfg, run_cfg.H, run_cfg.use_title, mcfg.phi_norm)
    fv = fit_mt(model_name, primary, mcfg, tcfg, tcfg_other, dv, p["sup_val"], p["val"], c, seed=seed, log=log)
    common = dict(kind="gnn", config_set=config_set, seed=seed, selection=tag)
    if primary == "t1":
        vres = train.t1_result(model_name, train.predict_t1(fv.model, dv, p["val"], cols), dv, p["val"], c, "val",
                               protocol, sup=train._rng(p["sup_val"]), **common)
    else:
        vres = train.t2_result(model_name, train.predict_t2(fv.model, dv, p["val"]), dv, p["val"], c, "val",
                               sup=train._rng(p["sup_val"]), **common)
    dr = train.fold_data(corpus, c, "refit", t0, run_cfg, run_cfg.H, run_cfg.use_title, mcfg.phi_norm)
    max_epochs = 2 if dr.quick else tcfg.max_epochs
    fr = fit_mt(model_name, primary, mcfg, tcfg, tcfg_other, dr, p["sup_refit"], None, c, stop_epoch=fv.best_epoch,
                horizon_epochs=max_epochs, seed=seed, log=log)
    if primary == "t1":
        tres = train.t1_result(model_name, train.predict_t1(fr.model, dr, c, cols), dr, c, c, "test", protocol,
                               sup=train._rng(p["sup_refit"]), **common)
    else:
        tres = train.t2_result(model_name, train.predict_t2(fr.model, dr, c), dr, c, c, "test",
                               sup=train._rng(p["sup_refit"]), **common)
    secs = time.time() - t_start
    vres.runtime_s = tres.runtime_s = secs
    info = dict(best_epoch=fv.best_epoch, val_metric=fv.val_metric, val_curve=fv.val_curve, H=run_cfg.H,
                use_title=run_cfg.use_title, model_cfg=config_dict(mcfg), train_cfg=config_dict(tcfg),
                loss_curve=fv.loss_curve)
    vres.extra, tres.extra = dict(info), dict(info)
    for r_ in (vres, tres):
        if getattr(r_, "new_hits", None) is not None:
            r_.extra["new_hits"] = r_.new_hits
    test_m = tres.per_bill[:, 1].mean() if primary == "t1" else auroc(tres.scores, tres.rows.y.to_numpy())
    print(f"[{model_name} {primary} seed {seed}] E* = {fv.best_epoch}, val {fv.val_metric:.4f}, test {test_m:.4f}, {secs:.0f}s")
    return dict(val=vres, test=tres, fit_val=fv, fit_test=fr, config=info, data_val=dv)


# --- Notebook helpers ----------------------------------------------------------------------------------------
VARIANTS = {   # name -> (primary task, HazardConfig overrides, display label)
    "survival_mt": ("t2", dict(use_aux=True, use_cross=True, use_censored=True), "G3 + hazard + funnel + T1 (MT)"),
    "survival_hz": ("t2", dict(use_aux=False, use_cross=False, use_censored=True), "G3 + hazard only"),
    "survival_t1": ("t1", dict(use_aux=False, use_cross=True, use_censored=True), "G3 + hazard aux (T1 primary)"),
}


def register(models_mod, config_mod) -> None:
    """REGISTRY / DISPLAY / MODEL_CFG_CLASS / APRIORI / FROZEN entries of the three variants (both tasks, since a
    primary model reads the other task's TrainConfig). Model settings = G3's FROZEN entry for the primary task
    (Task 2: dropout 0.5, validation-tuned on 114-116 in the baselines; Task 1: the APRIORI defaults) plus the a-priori
    multi-task knobs; TrainConfigs = the lightgcn APRIORI ones. FROZEN = APRIORI copy."""
    import copy
    for name, (primary, ov, label) in VARIANTS.items():
        models_mod.REGISTRY[name] = ("improvements.survival_multitask", "HazardMTG3")
        models_mod.DISPLAY[name] = label
        config_mod.MODEL_CFG_CLASS[name] = HazardConfig
        g3 = config_mod.FROZEN[("lightgcn", primary)]["model"]
        base = {f: getattr(g3, f) for f in LightGCNConfig.__dataclass_fields__}
        for task in ("t1", "t2"):
            mc = HazardConfig(**base, **ov)
            config_mod.APRIORI[(name, task)] = dict(model=mc, train=copy.deepcopy(config_mod.APRIORI[("lightgcn", task)]["train"]))
            config_mod.FROZEN[(name, task)] = copy.deepcopy(config_mod.APRIORI[(name, task)])


def run_all(cfg: RunConfig, corpus: Corpus, variants=None, log: Callable | None = None) -> tuple[list, dict]:
    """Run every variant over cfg.seeds on fold 117. Returns (EvalResults, {name: seed-0 run dict})."""
    results, keep = [], {}
    for name in (variants or VARIANTS):
        primary = VARIANTS[name][0]
        for seed in cfg.seeds:
            r = run_model_mt(name, primary, bconfig.SIMPLE_FOLD, cfg, corpus, seed=seed, log=log)
            results += [r["val"], r["test"]]
            if name not in keep:
                keep[name] = r
    return results, keep


def fit_table(results: list) -> pd.DataFrame:
    """E*, validation and test headline metric and runtime per run."""
    from baselines import report
    return report.fit_table(results)


def ref_frame(path: Path) -> pd.DataFrame:
    """Cached reference results (Row schema)."""
    df = pd.read_csv(path)
    df["seed"] = df["seed"].astype("Int64")
    return df


def _vals(df, task, model, role, metric):
    d = df[(df.task == task) & (df.model == model) & (df.role == role) & (df.metric == metric) & (df.fold == 117)
           & (df.t0 == 0) & ((df.protocol == "stream") if task == "t1" else True)]
    return d.groupby("seed", dropna=False).value.mean()


def ablation_table(df: pd.DataFrame) -> pd.DataFrame:
    """Seed-mean validation (and test) differences that isolate the components; cached G3 is the zero point."""
    rows = []
    for task, metric, a, b in (("t2", "AUROC", "survival_mt", "lightgcn"), ("t2", "AUROC", "survival_hz", "lightgcn"),
                               ("t2", "AUROC", "survival_mt", "survival_hz"), ("t1", "Recall@20", "survival_t1", "lightgcn")):
        r = dict(task=task, metric=metric, model=a, vs=b)
        for role in ("val", "test"):
            va, vb = _vals(df, task, a, role, metric), _vals(df, task, b, role, metric)
            r[f"{role} model"] = va.mean() if len(va) else np.nan
            r[f"{role} vs"] = vb.mean() if len(vb) else np.nan
            r[f"{role} diff"] = r[f"{role} model"] - r[f"{role} vs"]
        rows.append(r)
    return pd.DataFrame(rows)


def verdict(df: pd.DataFrame, new_models: dict, ref_kinds=("learned_ref", "gnn")) -> pd.DataFrame:
    """Per task and new model: val / test seed mean +- sd, the best learned baseline (by validation mean, cached
    rows only), the differences and PROMISING / NOT BETTER under config.D_TOL."""
    rows = []
    for task, names in new_models.items():
        metric = "Recall@20" if task == "t1" else "AUROC"
        d = df[(df.task == task) & (df.metric == metric) & (df.fold == 117) & (df.t0 == 0)]
        if task == "t1":
            d = d[d.protocol == "stream"]
        base = d[d.kind.isin(ref_kinds) & ~d.model.isin(list(VARIANTS))]
        bval = base[base.role == "val"].groupby("model").value.mean()
        best = bval.idxmax()
        bv = base[(base.model == best) & (base.role == "val")].value
        bt = base[(base.model == best) & (base.role == "test")].value
        for name in names:
            nv = d[(d.model == name) & (d.role == "val")].value
            nt = d[(d.model == name) & (d.role == "test")].value
            diff = nv.mean() - bv.mean()
            rows.append(dict(task=task, metric=metric, model=name, seeds=len(nv),
                             val=f"{nv.mean():.4f} +- {nv.std():.4f}", test=f"{nt.mean():.4f} +- {nt.std():.4f}",
                             best_baseline=best, base_val=f"{bv.mean():.4f} +- {bv.std():.4f}",
                             base_test=f"{bt.mean():.4f} +- {bt.std():.4f}", val_diff=round(diff, 4),
                             test_diff=round(nt.mean() - bt.mean(), 4), d_tol=D_TOL[task],
                             verdict="PROMISING" if diff > D_TOL[task] else "NOT BETTER"))
    return pd.DataFrame(rows)
