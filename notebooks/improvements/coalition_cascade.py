"""Idea 04: independent-cascade GNN (learned noisy-OR influence from the day-0 coalition) on top of G3.

What it adds to G3 LightGCN-feat (baselines/models/lightgcn.py):
- INFLUENCE. Per target Congress k and chamber pool (cand = corpus.roster_pit[(k, chamber)][0], the Task-1
  candidate columns, M ~ 440 / ~ 100), a legislator -> legislator transmission matrix
      u_ml = <A h_m, B h_l> / sqrt(rank) + e_ml @ w + b,   P = sigmoid(u) with a zero diagonal,
  with h the G3 legislator states (history-only diffusion) and e_ml = [log1p Hw_ml, log1p Hw_lm, Lco_ml,
  same_caucus, same_state] from the windowed history counts of W_k (the PairContext inputs: Hw = sponsor x
  cosponsor counts, Lco = log1p co-cosponsorship). learned_P = False uses the parameter-free row-normalised Lco.
- CASCADE (Kempe-Kleinberg-Tardos independent cascade / Reed-Frost noisy-OR, two waves). Seeds S [n, M]: the
  sponsor (weight softplus(alpha_s)) and the day-0 cosponsors (weight 1), read from the graph's own incoming
  target edges (sponsors_t, cosp_t, lag <= t0). Wave 1: L1 = S @ log(1 - P), a1 = 1 - exp(L1). Wave 2:
  a2 = 1 - exp(L1 + (a1 * keep * io) @ log(1 - rho P)), keep = 1 - seed mask, io = in office at introduction.
- Task 1: s = LinkHead (G3) + gamma * logit(a2); gamma = 0 is exactly G3.
- Task 2: four momentum features of the PREDICTED cascade over the chamber's in-office non-seed candidates
  (expected new cosponsors, its majority-caucus share, its cross-caucus share, expected count among the
  top-quartile sponsor_eb_rate legislators) are appended to x_b in the NodeHead. `fit_mt` trains Task 2 jointly
  with the Task-1 listwise loss (weight cross_w) on the same supervision Congresses, so the cascade is
  supervised by real cosponsorship; early stopping on validation AUROC; `run_model_mt` keeps the protocol of
  train.run_model (fit 109..c-2, stop on c-1, refit 109..c-1 for E* epochs on the same horizon, test c).

Leak notes: e uses finished Congresses W_k only; seeds are cosp_t / sponsors_t edges (asserted <= cutoff by
graphs.check_graph); the in-office mask for the momentum features is the latest monthly roster snapshot dated on
or before the introduction day (first snapshot of the Congress otherwise); no realised post-introduction
cosponsor ever enters Task 2; tbill is never a message source (the cascade runs on legislators only).
"""
from __future__ import annotations

import copy
import dataclasses
import math
import time
from dataclasses import dataclass
from itertools import zip_longest
from typing import Callable

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from baselines import config, train
from baselines.config import LightGCNConfig, fold_plan, model_config, selection_tag
from baselines.data import CHAMBERS
from baselines.evaluate import auroc
from baselines.features import assert_allowed, leg_rates, leg_static, phi_columns, windowed_counts
from baselines.models import build_model
from baselines.models.heads import NodeHead, gather_sponsor
from baselines.models.lightgcn import LightGCNFeat

EDGE_ATTR_NAMES = ("log_hw_ml", "log_hw_lm", "lco_ml", "same_caucus", "same_state")
MOMENTUM_NAMES = ("casc_exp_new_log1p", "casc_majority_share", "casc_cross_caucus_share", "casc_exp_new_top_eb_log1p")
assert_allowed(EDGE_ATTR_NAMES + MOMENTUM_NAMES)
ROSTER_SNAPSHOT_OFFSET = 14          # roster_pit snapshots are taken on day 15 of each month (data.ROSTER_REF_DAY)
EPS = 1e-6


@dataclass
class CascadeConfig(LightGCNConfig):
    """G3 LightGCN-feat + two-wave noisy-OR cascade (idea 04)."""
    rank: int = 32                   # low-rank bilinear influence form
    waves: int = 2                   # 1 or 2 cascade waves
    cross_w: float = 0.5             # weight of the auxiliary Task-1 listwise loss in the Task-2 joint fit
    learned_P: bool = True           # False: parameter-free row-normalised Lco influence
    use_momentum: bool = True        # Task 2: append the 4 cascade momentum features to x_b
    gamma_init: float = 0.1          # Task 1: initial weight of logit(a2)
    bias_init: float = -4.6          # sigmoid(-4.6) ~ 0.01 per (seed, candidate) pair at initialisation


# --- Static per-Congress inputs (history counts, roster) ---------------------------------------------------
_STATIC: dict = {}


def pool_static(corpus, k: int, H: int) -> dict:
    """Per chamber pool of Congress k: candidate codes, edge attributes e [M, M, 5], row-normalised Lco, roster
    snapshots, caucus / majority / top-quartile EB indicators. Only W_k history counts and the point-in-time
    roster are read. Cached per (corpus, k, H)."""
    key = (corpus.token, int(k), int(H))
    if key in _STATIC:
        return _STATIC[key]
    st = leg_static(corpus, k, H)
    Hw = windowed_counts(corpus, k, H, "sc").mat
    Lco = np.log1p(windowed_counts(corpus, k, H, "co").mat)
    eb = np.asarray(leg_rates(corpus, k, H, st)["sponsor_eb_rate"], float)
    cau_all = np.asarray(st["caucus"], dtype=object)
    state_all = np.asarray(st["state"], dtype=object)
    pools = []
    for ch in CHAMBERS:
        if (k, ch) not in corpus.roster_pit:
            continue
        cand, _, mdays, inoff = corpus.roster_pit[(k, ch)]
        cand = np.asarray(cand, np.int64)
        M = len(cand)
        hw = Hw[np.ix_(cand, cand)]
        lco = Lco[np.ix_(cand, cand)]
        cc, ss = cau_all[cand], state_all[cand]
        same_c = cc[:, None] == cc[None, :]
        same_s = (ss[:, None] == ss[None, :]) & (ss[:, None] != "")
        e = np.stack([np.log1p(hw), np.log1p(hw.T), lco, same_c, same_s], -1).astype(np.float32)
        rs = lco.sum(1, keepdims=True)
        lrow = np.divide(lco, rs, out=np.zeros_like(lco), where=rs > 0)
        np.fill_diagonal(lrow, 0.0)
        colpos = np.full(corpus.NL, -1, np.int64)
        colpos[cand] = np.arange(M)
        r = eb[cand]
        maj = corpus.maj(k, ch)
        pools.append(dict(
            ch=ch, cand=cand, M=M, colpos=colpos, cau=cc,
            e=torch.from_numpy(np.ascontiguousarray(e)), lrow=torch.from_numpy(lrow.astype(np.float32)),
            offdiag=1.0 - torch.eye(M), mdays=np.asarray(mdays, np.int64),
            inoff=torch.from_numpy(np.asarray(inoff, bool).astype(np.float32)),
            is_maj=torch.from_numpy((cc == maj).astype(np.float32)),
            topq=torch.from_numpy((r >= np.quantile(r, 0.75)).astype(np.float32))))
    out = dict(k=int(k), pools=pools, caucus=cau_all)
    _STATIC[key] = out
    return out


def tbill_static(corpus, graph, pools: list) -> dict:
    """Per target bill of `graph`: its chamber pool (-1 if none) and the roster snapshot index (latest snapshot
    dated on or before the introduction day, else the first one)."""
    codes = np.asarray(graph.tbill_codes)
    BL = corpus.BL
    ch = BL.chamber.reindex(codes).to_numpy()
    day = BL.day.reindex(codes).to_numpy(np.int64)
    tp = np.full(len(codes), -1, np.int64)
    mi = np.zeros(len(codes), np.int64)
    for pi, p in enumerate(pools):
        m = ch == p["ch"]
        tp[m] = pi
        j = np.searchsorted(p["mdays"] + ROSTER_SNAPSHOT_OFFSET, day[m], "right") - 1
        mi[m] = np.clip(j, 0, len(p["mdays"]) - 1)
    return dict(codes=codes, tb_pool=tp, tb_mi=mi)


def graph_seeds(graph, pools: list, tb_pool: np.ndarray) -> dict:
    """Seed edges of every target bill, mapped to pool columns, read from the graph's own target relations
    (sponsors_t and cosp_t, both dated <= the cutoff). Seeds outside the bill's pool are dropped and counted."""
    ei_s = graph["leg", "sponsors_t", "tbill"].edge_index
    ei_c = graph["leg", "cosp_t", "tbill"].edge_index
    cache = getattr(graph, "_casc", None)
    if cache is not None and cache[0] is ei_s and cache[1] is ei_c:
        return cache[2]
    s_l, s_b = ei_s[0].cpu().numpy(), ei_s[1].cpu().numpy()
    c_l, c_b = ei_c[0].cpu().numpy(), ei_c[1].cpu().numpy()
    out, n_seed, n_drop = [], 0, 0
    for pi, p in enumerate(pools):
        own_s, own_c = tb_pool[s_b] == pi, tb_pool[c_b] == pi
        sc, cc = p["colpos"][s_l], p["colpos"][c_l]
        ks, kc = own_s & (sc >= 0), own_c & (cc >= 0)
        out.append(dict(s_rows=s_b[ks], s_cols=sc[ks], c_rows=c_b[kc], c_cols=cc[kc]))
        n_seed += int(ks.sum() + kc.sum())
        n_drop += int((own_s & (sc < 0)).sum() + (own_c & (cc < 0)).sum())
    res = dict(pools=out, n_seeds=n_seed, n_dropped=n_drop, nb=int(graph["tbill"].num_nodes))
    graph._casc = (ei_s, ei_c, res)
    return res


def _seed_mats(seeds: dict, tb: np.ndarray, nb: int, M: int) -> tuple[torch.Tensor, torch.Tensor]:
    """(C, Sp) [n, M] float: day-0 cosponsor and sponsor indicators of the rows `tb` (unique tbill indices)."""
    pos = np.full(nb, -1, np.int64)
    pos[tb] = np.arange(len(tb))
    C = torch.zeros(len(tb), M)
    Sp = torch.zeros(len(tb), M)
    for mat, r, c in ((C, seeds["c_rows"], seeds["c_cols"]), (Sp, seeds["s_rows"], seeds["s_cols"])):
        pr = pos[r]
        m = pr >= 0
        if m.any():
            mat[torch.from_numpy(pr[m]), torch.from_numpy(c[m])] = 1.0
    C = C * (1.0 - Sp)                   # a sponsor is never also a cosponsor (safety)
    return C, Sp


# --- Model ---------------------------------------------------------------------------------------------------
class CascadeG3(LightGCNFeat):
    """G3 LightGCN-feat + learned noisy-OR influence cascade from the day-0 coalition (see module docstring)."""

    def __init__(self, cfg, meta: dict):
        super().__init__(cfg, meta)
        d, r = int(cfg.d), int(cfg.rank)
        self.rank, self.waves = r, int(cfg.waves)
        assert self.waves in (1, 2), "waves must be 1 or 2"
        self.learned_P, self.use_momentum = bool(cfg.learned_P), bool(cfg.use_momentum)
        if self.learned_P:
            self.inf_a = nn.Linear(d, r, bias=False)
            self.inf_b = nn.Linear(d, r, bias=False)
            self.inf_e = nn.Linear(len(EDGE_ATTR_NAMES), 1)
            nn.init.zeros_(self.inf_e.weight)
            nn.init.constant_(self.inf_e.bias, float(cfg.bias_init))
        self.alpha_s = nn.Parameter(torch.tensor(math.log(math.e - 1.0)))    # softplus(alpha_s) = 1 at init
        self.rho_raw = nn.Parameter(torch.tensor(0.0))                       # rho = 0.5 at init
        self.gamma = nn.Parameter(torch.tensor(float(cfg.gamma_init)))
        if self.use_momentum:
            self.node = NodeHead(d, meta["xb_dim"] + len(MOMENTUM_NAMES), 128, cfg.dropout)
        self._corpus, self._H = None, None
        self._tstat: dict = {}
        self._pool_of: dict = {}

    # --- static inputs ---------------------------------------------------------------------------------
    def prepare(self, data, congresses) -> None:
        """G3 diffusion for `congresses` plus the cascade inputs of every FoldData Congress."""
        super().prepare(data, congresses)
        self._corpus, self._H = data.corpus, int(data.H)
        for k in data.congresses:
            self._static(data.graphs[k])

    def _static(self, graph) -> tuple[dict, dict, dict]:
        """(pool statics, tbill statics, seeds) of a graph."""
        if self._corpus is None:
            raise RuntimeError("CascadeG3.prepare(data, ...) must run before the first forward")
        ps = pool_static(self._corpus, int(graph.k), self._H)
        key = int(graph.k)
        ts = self._tstat.get(key)
        if ts is None or not np.array_equal(ts["codes"], np.asarray(graph.tbill_codes)):
            ts = self._tstat[key] = tbill_static(self._corpus, graph, ps["pools"])
        return ps, ts, graph_seeds(graph, ps["pools"], ts["tb_pool"])

    def rho(self) -> torch.Tensor:
        return torch.sigmoid(self.rho_raw)

    def influence(self, h_leg: torch.Tensor, pool: dict) -> torch.Tensor:
        """P [M, M] for one pool (zero diagonal)."""
        if not self.learned_P:
            return pool["lrow"]
        hc = h_leg[torch.from_numpy(pool["cand"])]
        u = self.inf_a(hc) @ self.inf_b(hc).T / (self.rank ** 0.5) + self.inf_e(pool["e"]).squeeze(-1)
        return torch.sigmoid(u) * pool["offdiag"]

    def forward(self, graph) -> dict:
        emb = super().forward(graph)
        ps, ts, seeds = self._static(graph)
        rho = self.rho()
        Ps = []
        for pool in ps["pools"]:
            P = self.influence(emb["leg"], pool)
            Ps.append((P, torch.log(1.0 - P + EPS), torch.log(1.0 - rho * P + EPS)))
        emb["_P"] = Ps
        emb["_casc"] = (graph, ps, ts, seeds)
        return emb

    # --- cascade -----------------------------------------------------------------------------------------
    def cascade(self, emb: dict, pi: int, tb: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
        """(a2, keep) [n, M]: activation probability after the cascade and 1 - seed mask, for target bills `tb`
        of pool pi."""
        graph, ps, ts, seeds = emb["_casc"]
        pool = ps["pools"][pi]
        M = pool["M"]
        C, Sp = _seed_mats(seeds["pools"][pi], tb, seeds["nb"], M)
        S = C + F.softplus(self.alpha_s) * Sp
        _, lq1, lq2 = emb["_P"][pi]
        L = S @ lq1
        keep = 1.0 - (C + Sp).clamp(max=1.0)
        if self.waves == 2:
            a1 = -torch.expm1(L)
            # only legislators in office at introduction (latest roster snapshot on or before it) spread in wave 2:
            # the pool also lists members who join Congress k later, and their existence must not move other
            # candidates' scores (information dated after the cutoff)
            io = pool["inoff"][torch.from_numpy(ts["tb_mi"][np.asarray(tb)])]
            L = L + (a1 * keep * io) @ lq2
        return (-torch.expm1(L)).clamp(1e-5, 1.0 - 1e-5), keep

    def _pool_index(self, emb: dict, cand: torch.Tensor) -> int:
        _, ps, _, _ = emb["_casc"]
        c = cand.cpu().numpy()
        key = (ps["k"], len(c), int(c[0]), int(c[-1]))
        if key not in self._pool_of:
            hit = [pi for pi, p in enumerate(ps["pools"]) if p["M"] == len(c) and np.array_equal(p["cand"], c)]
            assert len(hit) == 1, "Task-1 candidates do not match a roster pool"
            self._pool_of[key] = hit[0]
        return self._pool_of[key]

    def score_t1(self, emb: dict, part) -> torch.Tensor:
        s = super().score_t1(emb, part)
        a2, _ = self.cascade(emb, self._pool_index(emb, part.cand), part.tb.cpu().numpy())
        return s + self.gamma * (torch.log(a2) - torch.log1p(-a2))

    def momentum(self, emb: dict, tb: torch.Tensor, sp: torch.Tensor) -> torch.Tensor:
        """[n, 4] momentum features (MOMENTUM_NAMES) of the predicted cascade of target bills tb."""
        graph, ps, ts, seeds = emb["_casc"]
        tbn, spn = tb.cpu().numpy(), sp.cpu().numpy()
        out = torch.zeros(len(tbn), len(MOMENTUM_NAMES))
        tp = ts["tb_pool"][tbn]
        for pi, pool in enumerate(ps["pools"]):
            rows = np.flatnonzero(tp == pi)
            if not len(rows):
                continue
            a2, keep = self.cascade(emb, pi, tbn[rows])
            io = pool["inoff"][torch.from_numpy(ts["tb_mi"][tbn[rows]])]
            wgt = a2 * keep * io
            tot = wgt.sum(1)
            spc = np.where(spn[rows] >= 0, ps["caucus"][np.maximum(spn[rows], 0)], "")
            cross = torch.from_numpy(((pool["cau"][None, :] != spc[:, None]) & (spc[:, None] != "")).astype(np.float32))
            vals = torch.stack([torch.log1p(tot), (wgt * pool["is_maj"]).sum(1) / tot.clamp(min=EPS),
                                (wgt * cross).sum(1) / tot.clamp(min=EPS), torch.log1p((wgt * pool["topq"]).sum(1))], 1)
            out = out.index_put((torch.from_numpy(rows),), vals)
        return out

    def score_t2(self, emb: dict, part) -> torch.Tensor:
        if not self.use_momentum:
            return super().score_t2(emb, part)
        xb = torch.cat([part.xb, self.momentum(emb, part.tb, part.sp)], 1)
        return self.node(emb["tbill"][part.tb], gather_sponsor(emb["leg"], part.sp), xb)

    def learned_scalars(self) -> dict:
        out = dict(gamma=float(self.gamma.detach()), rho=float(self.rho().detach()),
                   sponsor_weight=float(F.softplus(self.alpha_s).detach()))
        if self.learned_P:
            for n, w in zip(EDGE_ATTR_NAMES, self.inf_e.weight.detach().flatten().tolist()):
                out[f"w_{n}"] = w
            out["b"] = float(self.inf_e.bias.detach())
        return out


# --- Joint Task-2 + auxiliary Task-1 training -------------------------------------------------------------
def fit_mt(model_name: str, mcfg, tcfg, data, sup, val, test_congress: int, cross_w: float,
           stop_epoch: int | None = None, horizon_epochs: int | None = None, seed: int = 0,
           log: Callable | None = None) -> train.FitResult:
    """train.fit for Task 2 with an interleaved auxiliary Task-1 listwise loss: every step is one Task-2 batch
    (the APRIORI G3 schedule) plus one Task-1 batch sized so one epoch covers every supervision Task-1 bill once;
    loss = BCE_t2 + cross_w * listwise_t1, one encoder pass per Congress per step. Early stopping on validation
    AUROC (moving average val_smooth); without `val` it trains exactly stop_epoch epochs (refit)."""
    sup = [int(k) for k in sup]
    if any(k >= test_congress for k in sup) or (val is not None and val >= test_congress):
        raise ValueError(f"supervision {sup} / validation {val} must precede the test Congress {test_congress}")
    if val is not None and val in sup:
        raise ValueError("validation Congress inside the supervision set")
    assert set(sup) <= set(data.fit_congresses), "supervision Congresses must be the FoldData fit Congresses"
    use_t1 = cross_w > 0
    if use_t1:
        assert "t1" in data.tasks, "the joint fit needs Task-1 blocks (RunConfig.tasks must include t1)"
    t_start = time.time()
    train.set_seed(seed)
    cols = phi_columns("stream")
    meta = dict(data.meta, phi_dim=len(cols), task="t2", protocol="plain")
    model = build_model(model_name, mcfg, meta).to(data.device)
    model.prepare(data, sup + ([val] if val is not None else []))
    max_epochs = 2 if data.quick else tcfg.max_epochs
    spe = train.steps_per_epoch(data, "t2", sup, tcfg.batch_bills, tcfg.mix_congresses)
    n1 = sum(train.sup_counts(data, "t1", sup).values()) if use_t1 else 0
    b1 = max(1, int(math.ceil(n1 / max(spe, 1)))) if use_t1 else 1
    horizon = (horizon_epochs or max_epochs) * spe
    opt, sched = train.build_optimizer(model, tcfg, horizon)
    w2 = train.sup_weights(sup, tcfg.sup_half_life, train.sup_counts(data, "t2", sup))
    w1 = train.sup_weights(sup, tcfg.sup_half_life, train.sup_counts(data, "t1", sup)) if use_t1 else {}
    rng = np.random.default_rng(seed)
    n_epochs = max_epochs if stop_epoch is None else min(int(stop_epoch), max_epochs)
    curve, losses = [], []
    best, best_state, best_epoch, bad = -np.inf, None, 0, 0
    patience = 10 ** 9 if data.quick else tcfg.patience
    ep = 0
    for ep in range(1, n_epochs + 1):
        model.train()
        st2 = train.make_steps(data, "t2", sup, tcfg.batch_bills, tcfg.mix_congresses, rng)
        st1 = train.make_steps(data, "t1", sup, b1, tcfg.mix_congresses, rng) if use_t1 else []
        tot, nb = 0.0, 0
        for s2, s1 in zip_longest(st2, st1[:len(st2)]):     # len(st1) <= len(st2) by the choice of b1
            opt.zero_grad(set_to_none=True)
            embs: dict = {}

            def emb_of(k):
                if k not in embs:
                    embs[k] = model(data.graphs[k])
                return embs[k]
            loss = torch.zeros(())
            if s2:
                num, den = 0.0, 0.0
                for k, parts in s2.items():
                    for _, rows in parts:
                        p = data.t2_part(k, rows, w2[k])
                        lb = F.binary_cross_entropy_with_logits(model.score_t2(emb_of(k), p), p.y, reduction="none")
                        num, den = num + p.w * lb.sum(), den + len(rows)
                loss = loss + num / max(den, 1e-12)
                tot, nb = tot + float((num / max(den, 1e-12)).detach()) * den, nb + den
            if s1:
                num, den = 0.0, 0.0
                for k, parts in s1.items():
                    for bi, rows in parts:
                        p = data.t1_part(k, bi, rows, cols, w1[k])
                        lb = train.t1_loss(model.score_t1(emb_of(k), p), p, tcfg.loss)
                        num, den = num + p.w * lb.sum(), den + len(rows)
                loss = loss + cross_w * num / max(den, 1e-12)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), tcfg.clip)
            opt.step()
            sched.step()
        losses.append(tot / max(nb, 1e-12))
        if val is None:
            if log:
                log(f"    epoch {ep:2d}  t2 loss {losses[-1]:.4f}  (refit, stop at {n_epochs})")
            continue
        m = train.evaluate_val(model, data, "t2", val, cols)
        curve.append(m)
        s = float(np.mean(curve[-tcfg.val_smooth:]))
        if s > best + 1e-6:
            best, best_epoch, bad = s, ep, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            bad += 1
        if log:
            log(f"    epoch {ep:2d}  t2 loss {losses[-1]:.4f}  val AUROC {m:.4f} (avg {s:.4f})" + ("  *" if best_epoch == ep else ""))
        if bad >= patience:
            break
    if val is not None and best_state is not None:
        model.load_state_dict(best_state)
    else:
        best_epoch = n_epochs
    return train.FitResult(model, best_epoch, curve, float(best) if val is not None else float("nan"),
                           time.time() - t_start, horizon, losses, ep)


def run_model_mt(model_name: str, c: int, run_cfg, corpus, seed: int = 0, log: Callable | None = None) -> dict:
    """Task-2 protocol of train.run_model with fit_mt: validation fit 109..c-2 (stop on c-1 AUROC) -> E* ->
    refit 109..c-1 on the same horizon, stopped at E* -> test c. cross_w comes from the model config."""
    config_set = run_cfg.config_set(c)
    mcfg, tcfg = model_config(model_name, "t2", "frozen" if config_set == "frozen" else "apriori")
    tag = selection_tag(getattr(mcfg, "tuned_on", ()), c)
    if tag == "contaminated" and not run_cfg.allow_contaminated:
        raise ValueError(f"config tuned on {mcfg.tuned_on} would be tested on {c}")
    cw = float(mcfg.cross_w)
    p = fold_plan(c)
    t_start = time.time()
    dv = train.fold_data(corpus, c, "val", 0, run_cfg, run_cfg.H, run_cfg.use_title, mcfg.phi_norm)
    fv = fit_mt(model_name, mcfg, tcfg, dv, p["sup_val"], p["val"], c, cw, seed=seed, log=log)
    common = dict(kind="gnn", config_set=config_set, seed=seed, selection=tag)
    vres = train.t2_result(model_name, train.predict_t2(fv.model, dv, p["val"]), dv, p["val"], c, "val",
                           sup=train._rng(p["sup_val"]), **common)
    dr = train.fold_data(corpus, c, "refit", 0, run_cfg, run_cfg.H, run_cfg.use_title, mcfg.phi_norm)
    max_epochs = 2 if dr.quick else tcfg.max_epochs
    fr = fit_mt(model_name, mcfg, tcfg, dr, p["sup_refit"], None, c, cw, stop_epoch=fv.best_epoch,
                horizon_epochs=max_epochs, seed=seed, log=log)
    tres = train.t2_result(model_name, train.predict_t2(fr.model, dr, c), dr, c, c, "test",
                           sup=train._rng(p["sup_refit"]), **common)
    secs = time.time() - t_start
    vres.runtime_s = tres.runtime_s = secs
    info = dict(best_epoch=fv.best_epoch, val_metric=fv.val_metric, val_curve=fv.val_curve, H=run_cfg.H,
                use_title=run_cfg.use_title, cross_w=cw, model_cfg=config.config_dict(mcfg),
                train_cfg=config.config_dict(tcfg))
    vres.extra, tres.extra = dict(info), dict(info)
    return dict(val=vres, test=tres, fit_val=fv, fit_test=fr, config=info)


# --- Notebook helpers ------------------------------------------------------------------------------------------
def run_seeds(model_name: str, task: str, run_cfg, corpus, c: int = 117, log: Callable | None = print) -> dict:
    """All seeds of one model and task on fold c (Task 1: train.run_model, protocol stream; Task 2: run_model_mt).
    Returns {"results": [EvalResult...], "runs": {seed: run dict}}."""
    res, runs = [], {}
    for s in run_cfg.seeds:
        t = time.time()
        if task == "t1":
            r = train.run_model(model_name, "t1", c, run_cfg, corpus, 0, "stream", seed=s, log=None)
            v, te = r["val"].per_bill[:, 1].mean(), r["test"].per_bill[:, 1].mean()
        else:
            r = run_model_mt(model_name, c, run_cfg, corpus, seed=s, log=None)
            v = auroc(r["val"].scores, r["val"].rows.y.to_numpy())
            te = auroc(r["test"].scores, r["test"].rows.y.to_numpy())
        res += [r["val"], r["test"]]
        runs[s] = r
        if log:
            log(f"{model_name} {task} seed {s}: E* {r['fit_val'].best_epoch}, val {v:.4f}, test {te:.4f}, "
                f"{time.time() - t:.0f}s")
    return dict(results=res, runs=runs)


@torch.no_grad()
def cascade_summary(model, data, congresses, task: str = "t1") -> pd.DataFrame:
    """Per Congress and chamber: Task-1 bills, mean seeds, mean expected new cosponsors of the predicted cascade
    (sum of a2 over eligible non-seed candidates), the mean realised count in the label window (diagnostic only),
    and the dropped seeds. task = "t2" reports the expected size over the Task-2 rows instead (no labels)."""
    model.eval()
    rows = []
    for k in congresses:
        emb = model(data.graphs[k])
        _, ps, ts, seeds = emb["_casc"]
        if task == "t1":
            for bi, b in enumerate(data.blocks[k]):
                pi = model._pool_index(emb, torch.as_tensor(b.cand))
                tb = data.tpos[k].get_indexer(b.codes)
                a2, keep = model.cascade(emb, pi, tb)
                elig = torch.from_numpy(~b.Excl).float()
                rows.append(dict(congress=k, chamber=b.chamber[:5], bills=b.nb, seeds=float((1 - keep).sum(1).mean()),
                                 expected_new=float((a2 * elig).sum(1).mean()), realised_new=float(b.Pos.sum(1).mean()),
                                 dropped_seeds=seeds["n_dropped"]))
        else:
            d = data.t2[k]
            m = model.momentum(emb, torch.as_tensor(d["tb"]), torch.as_tensor(d["sp"]))
            rows.append(dict(congress=k, chamber="both", bills=len(d["tb"]),
                             expected_new=float(torch.expm1(m[:, 0]).mean()), majority_share=float(m[:, 1].mean()),
                             cross_share=float(m[:, 2].mean()), dropped_seeds=seeds["n_dropped"]))
    return pd.DataFrame(rows)


def learned_table(runs: dict) -> pd.DataFrame:
    """Learned cascade scalars (gamma, rho, sponsor weight, edge-attribute weights) per seed and fit."""
    out = []
    for s, r in runs.items():
        for fit_name in ("fit_val", "fit_test"):
            out.append(dict(seed=s, fit="validation" if fit_name == "fit_val" else "refit",
                            **r[fit_name].model.learned_scalars()))
    return pd.DataFrame(out)


LEARNED_KINDS = ("gnn", "learned_ref")


def _seed_values(df: pd.DataFrame, model: str, task: str, role: str, metric: str) -> np.ndarray:
    prot = "stream" if task == "t1" else "plain"
    x = df[(df.task == task) & (df.fold == 117) & (df.t0 == 0) & (df.protocol == prot) & (df.model == model)
           & (df.role == role) & (df.metric == metric)]
    return x.value.to_numpy(float)


def seed_table(df: pd.DataFrame, models, task: str) -> pd.DataFrame:
    """Mean +- sd over seeds of every metric of a task, validation and test, for the given models."""
    metrics = config.T1_METRICS if task == "t1" else ("AUROC", "AP", "Recall@20", "Recall@100", "Recall@500")
    out = []
    for mname in models:
        r = dict(model=mname)
        for role in ("val", "test"):
            for met in metrics:
                v = _seed_values(df, mname, task, role, met)
                r[f"{role} {met}"] = f"{v.mean():.4f} +- {v.std(ddof=1) if len(v) > 1 else 0:.4f}" if len(v) else ""
        r["seeds"] = len(_seed_values(df, mname, task, "val", "Recall@20" if task == "t1" else "AUROC"))
        out.append(r)
    return pd.DataFrame(out).set_index("model")


def verdict(df_all: pd.DataFrame, model: str, task: str, ref_models=None) -> pd.DataFrame:
    """Validation / test seed means +- sd of `model` vs the best learned baseline (by validation mean) and the
    D_TOL rule: PROMISING only if val mean - best val mean > config.D_TOL[task]."""
    main = "Recall@20" if task == "t1" else "AUROC"
    prot = "stream" if task == "t1" else "plain"
    d = df_all[(df_all.task == task) & (df_all.fold == 117) & (df_all.protocol == prot) & df_all.kind.isin(LEARNED_KINDS)]
    refs = [m for m in (ref_models or d.model.unique()) if m != model and not str(m).startswith("cascade_g3")]
    best = max(refs, key=lambda m: _seed_values(df_all, m, task, "val", main).mean()
               if len(_seed_values(df_all, m, task, "val", main)) else -np.inf)
    rows = []
    for m in (model, best):
        v, t = _seed_values(df_all, m, task, "val", main), _seed_values(df_all, m, task, "test", main)
        rows.append(dict(model=m, val_mean=v.mean(), val_sd=v.std(ddof=1) if len(v) > 1 else 0.0,
                         test_mean=t.mean(), test_sd=t.std(ddof=1) if len(t) > 1 else 0.0, seeds=len(v)))
    tab = pd.DataFrame(rows).set_index("model")
    dv = tab.val_mean.iloc[0] - tab.val_mean.iloc[1]
    dt = tab.test_mean.iloc[0] - tab.test_mean.iloc[1]
    dec = "PROMISING" if dv > config.D_TOL[task] else "NOT BETTER"
    print(f"{task} {main}: {model} val {tab.val_mean.iloc[0]:.4f} +- {tab.val_sd.iloc[0]:.4f}, test "
          f"{tab.test_mean.iloc[0]:.4f} +- {tab.test_sd.iloc[0]:.4f} | best learned baseline {best} val "
          f"{tab.val_mean.iloc[1]:.4f}, test {tab.test_mean.iloc[1]:.4f} | diff val {dv:+.4f}, test {dt:+.4f} | "
          f"D_TOL {config.D_TOL[task]} -> {dec}")
    tab["decision"] = [dec, "reference"]
    return tab
