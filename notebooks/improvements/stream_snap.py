"""Idea 05 StreamSnap: the current Congress enters message passing through monthly snapshot memory.

What it is. `StreamSnap` is G3 LightGCN-feat (`baselines.models.lightgcn.LightGCNFeat`: TypeEncoder, parameter-free
history diffusion, shared LinkHead / NodeHead) plus a ROLAND-style live-update memory over monthly snapshots of the
target Congress k (You, Du & Leskovec, KDD 2022; TGN memory, Rossi et al. 2020):
- Snapshots. D = the sorted unique cutoff-month starts (first day of the month of intro + t0, the rw*_st / cosup_st
  rule of features.py) of every target bill of k. A target bill reads snapshot m(b) with D[m(b)] <= cut_b.
- Parameter-free snapshot features (SIGN / SGC style precomputed diffusion, one hop over the Congress-k incidence
  graph, recency kernel exp(-(d - day) / tau) for tau in (30, 180, inf) days). For each snapshot day d only events
  dated < d are used: Congress-k cosponsorships (original / later), sponsorships of Congress-k bills introduced
  < d (all 8 bill types) and full-committee referrals dated < d. Stream-bill features are introduction-time only:
  16 title-SVD dims, bill type, chamber, sponsor caucus and log1p(cosponsors dated < d).
  leg P1 = weighted mean of stream-bill features + log1p weighted count, per channel (sponsor / orig / later);
  leg P2 = recency-weighted mean of the co-participants' caucus / majority / new flags (leg <- bill <- leg);
  comm C1 = weighted mean of the referred stream bills + log1p workload.
- Model. u^m = MLP([LN(P1^m); LN(P2^m)]) -> d_mem; h^m = GRUCell(u^m, h^{m-1}) with h^{-1} = Linear(G3 leg state)
  (forward in time only), roster legislators of k only (others keep their G3 state). c^m = c^0 + MLP(LN(C1^m)).
  Target bill readout z_b = h_b(G3) + Linear([h^m_sponsor ; mean_{cosp_t} h^m ; mean_{referred_t} c^m ;
  Bochner time encoding cos(w (cut_b - D[m]) + phase), 8 learnable frequencies (TGAT, Xu et al. 2020)]).
  Task 1: the candidate tower reads h_l + Linear(h^m_l) (d_mem -> d) for the candidates and the sponsor input of q;
  Task 2: the NodeHead reads z_b and the month-m sponsor state. phi is unchanged.
- Ablation `zero_stream=True`: identical parameters, the GRU input u^m and the committee snapshot input are 0, so no
  Congress-k event reaches the model (h^m is a GRU transform of the G3 state).
- Training: the lightgcn APRIORI train config with mix_congresses = False (see `register`: runtime).

Why it stays leak-free. Snapshot day d = D[m(b)] <= cut_b, and every snapshot feature uses events dated strictly
before d (asserted per snapshot, `max_day_minus_d < 0`). Label-window cosponsorships are dated > cut_b >= d. Target
bills still only receive (graphs.EDGE_TYPES is untouched, no tbill source); target-bill readouts read their own
incoming edges only. The GRU runs forward in time, so state m never sees month m+1; no statistic is pooled across
snapshots. No advancement / report / action fields, no policy area or subjects (assert_allowed on every name). The
title SVD is the role's fit (data.title, <= max fit Congress). `perturbation_test` wraps checks.perturbation_test so
the perturbed graph's snapshots are rebuilt from the perturbed corpus; `snapshot_shift_check` shows the cached
snapshot features are bit-identical when every event dated >= the snapshot day is moved or deleted.
"""
from __future__ import annotations

import contextlib
import copy
import dataclasses
import hashlib
import math
import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import sparse

from baselines import checks, config, report, train
from baselines.config import LightGCNConfig
from baselines.data import ALL_BILL_TYPES, CHAMBERS, INTMAX, Corpus, to_day
from baselines.features import CAUCUS3, assert_allowed, leg_static
from baselines.models.heads import mlp
from baselines.models.lightgcn import LazyRows, LightGCNFeat

SNAP_VERSION = "1"
CHANNELS = ("spon", "orig", "later")
LEG_FLAGS = ("caucus_D", "caucus_R", "caucus_other", "in_majority", "new_member")


@dataclass
class StreamSnapConfig(LightGCNConfig):
    """G3 settings + the snapshot memory (a-priori, see the notebook)."""
    taus: tuple = (30.0, 180.0, float("inf"))   # recency kernels in days (month, half a session, the whole Congress)
    d_mem: int = 64                            # GRU memory width (ROLAND / TGN use 64-172)
    title_dims: int = 16                       # leading title-SVD dims of a stream bill
    zero_stream: bool = False                  # ablation: GRU input and committee snapshot input are 0
    use_p2: bool = True                        # co-participant flags (the spec allows dropping it for runtime)
    n_freq: int = 8                            # Bochner time-encoding frequencies


# --- Names (allowlist) -----------------------------------------------------------------------------------
def _tau_name(t: float) -> str:
    return "inf" if math.isinf(t) else str(int(t))


def bill_feature_names(title_dims: int) -> list[str]:
    """Stream-bill feature names (introduction-time only + cosponsors dated before the snapshot)."""
    return ([f"title_{i}" for i in range(title_dims)] + [f"btype_{t}" for t in ALL_BILL_TYPES] + ["is_senate"]
            + [f"sp_caucus_{c}" for c in CAUCUS3] + ["log_cosp_before_snap"])


def snapshot_names(cfg) -> dict[str, list[str]]:
    """Column names of P1 (leg), P2 (leg co-participants) and C1 (comm), in storage order."""
    bf = bill_feature_names(cfg.title_dims) + ["log_wcount"]
    p1, p2, c1 = [], [], []
    for t in cfg.taus:
        tn = _tau_name(t)
        for ch in CHANNELS:
            p1 += [f"snap_{ch}_tau{tn}_{n}" for n in bf]
        if cfg.use_p2:
            p2 += [f"snap_coparticipant_tau{tn}_{n}" for n in LEG_FLAGS + ("log_wcount",)]
        c1 += [f"snap_referral_tau{tn}_{n}" for n in bf]
    for n in (p1, p2, c1):
        assert_allowed(n)
    return dict(P1=p1, P2=p2, C1=c1)


# --- Precompute ----------------------------------------------------------------------------------------
def mstart(days: np.ndarray) -> np.ndarray:
    """Day number of the first day of each day's month (same rule as data.mstart_day / BL.sm{t0})."""
    d = np.asarray(days, np.int64).astype("datetime64[D]")
    return d.astype("datetime64[M]").astype("datetime64[D]").astype(np.int64)


def _kernel(age: np.ndarray, tau: float) -> np.ndarray:
    return np.ones(len(age)) if math.isinf(tau) else np.exp(-np.asarray(age, float) / float(tau))


def _wmean(W: sparse.csr_matrix, Fb: np.ndarray) -> np.ndarray:
    """[weighted mean of Fb rows ; log1p(weight sum)] per row of W."""
    s = np.asarray(W @ Fb)
    c = np.asarray(W.sum(1)).ravel()
    mean = np.divide(s, c[:, None], out=np.zeros_like(s), where=c[:, None] > 0)
    return np.hstack([mean, np.log1p(c)[:, None]])


def congress_events(corpus: Corpus, k: int, H: int, title, title_dims: int) -> dict:
    """Dated Congress-k events and the static part of the stream-bill features (rows = Congress-k bills, all types)."""
    bk = corpus.bills[corpus.bills.congress == k]
    codes = corpus.billix.get_indexer(bk.bill_id)
    nb = len(bk)
    bday = to_day(bk.introduced_date)
    bsp = corpus.leg_index.get_indexer(bk.sponsor_bioguide_id.fillna("?"))
    st = leg_static(corpus, k, H)
    cau = st["caucus"]
    spc = np.where(bsp >= 0, cau[np.maximum(bsp, 0)], "")
    S0 = np.hstack([np.asarray(title.transform(codes), np.float64)[:, :title_dims],
                    (bk.bill_type.to_numpy()[:, None] == np.array(ALL_BILL_TYPES, dtype=object)[None]).astype(float),
                    (bk.chamber == "Senate").to_numpy(float)[:, None],
                    (spc[:, None] == np.array(CAUCUS3, dtype=object)[None]).astype(float)])
    bpos = pd.Index(codes)
    CD = corpus.CD
    m = (CD["cong"] == k) & (CD["leg"] >= 0) & (CD["day"] < INTMAX)
    row = bpos.get_indexer(CD["bill"][m])
    ok = row >= 0
    ev = pd.DataFrame(dict(row=row[ok], leg=CD["leg"][m][ok], day=CD["day"][m][ok], orig=CD["orig"][m][ok]))
    ev = ev.sort_values("day", kind="stable").drop_duplicates(["row", "leg"], keep="first")
    sok = (bsp >= 0) & (bday < INTMAX)
    ref = corpus.referrals
    r = ref[ref.congress == k]
    rrow = bpos.get_indexer(r.code.to_numpy())
    rok = (rrow >= 0) & (r.day.to_numpy() < INTMAX)
    rr = pd.DataFrame(dict(row=rrow[rok], comm=r.comm.to_numpy()[rok], day=r.day.to_numpy()[rok]))
    rr = rr.sort_values("day", kind="stable").drop_duplicates(["row", "comm"], keep="first")
    NL = corpus.NL
    flags = np.stack([cau == "D", cau == "R", cau == "other", st["in_majority"], st["new"]], 1).astype(float)
    roster = np.unique(np.concatenate([corpus.roster_pit[(k, ch)][0] for ch in CHAMBERS if (k, ch) in corpus.roster_pit]))
    return dict(k=int(k), nb=nb, NL=NL, NC=len(corpus.committees) + 1, S0=S0, flags=flags, roster=roster.astype(np.int64),
                c_row=ev.row.to_numpy(np.int64), c_leg=ev.leg.to_numpy(np.int64), c_day=ev.day.to_numpy(np.int64),
                c_orig=ev.orig.to_numpy(bool), s_row=np.flatnonzero(sok).astype(np.int64),
                s_leg=bsp[sok].astype(np.int64), s_day=bday[sok].astype(np.int64),
                r_row=rr.row.to_numpy(np.int64), r_comm=rr.comm.to_numpy(np.int64), r_day=rr.day.to_numpy(np.int64))


def _event_hash(ev: dict, D: np.ndarray, extra: str) -> str:
    h = hashlib.sha1(extra.encode())
    for n in ("S0", "flags", "roster", "c_row", "c_leg", "c_day", "c_orig", "s_row", "s_leg", "s_day",
              "r_row", "r_comm", "r_day"):
        h.update(np.ascontiguousarray(ev[n]).tobytes())
    h.update(np.ascontiguousarray(D, np.int64).tobytes())
    return h.hexdigest()[:12]


def snapshot_features(ev: dict, D: np.ndarray, taus, use_p2: bool = True) -> dict:
    """P1 [|D|, n_roster, F1], P2 [|D|, n_roster, F2], C1 [|D|, NC, FC] (float16) and the per-snapshot
    max(event day used) - d (< 0 by construction, asserted)."""
    nb, NL, NC = ev["nb"], ev["NL"], ev["NC"]
    roster = ev["roster"]
    P1, P2, C1, gap = [], [], [], []
    for d in np.asarray(D, np.int64):
        cm, sm, rm = ev["c_day"] < d, ev["s_day"] < d, ev["r_day"] < d
        used = np.r_[ev["c_day"][cm], ev["s_day"][sm], ev["r_day"][rm]]
        g = int(used.max() - d) if len(used) else -1
        assert g < 0, f"snapshot {d}: an event dated {g} days after the snapshot day is used"
        gap.append(g)
        ncos = np.bincount(ev["c_row"][cm], minlength=nb)
        Fb = np.hstack([ev["S0"], np.log1p(ncos)[:, None]])
        ch = {"spon": (ev["s_row"][sm], ev["s_leg"][sm], ev["s_day"][sm]),
              "orig": (ev["c_row"][cm & ev["c_orig"]], ev["c_leg"][cm & ev["c_orig"]], ev["c_day"][cm & ev["c_orig"]]),
              "later": (ev["c_row"][cm & ~ev["c_orig"]], ev["c_leg"][cm & ~ev["c_orig"]], ev["c_day"][cm & ~ev["c_orig"]])}
        a_row = np.r_[ch["spon"][0], ev["c_row"][cm]]
        a_leg = np.r_[ch["spon"][1], ev["c_leg"][cm]]
        a_day = np.r_[ch["spon"][2], ev["c_day"][cm]]
        if use_p2:
            Bbin = sparse.csr_matrix((np.ones(len(a_row)), (a_row, a_leg)), shape=(nb, NL))
            Bbin.data[:] = 1.0                    # binary incidence (a sponsor listed as cosponsor counts once)
            BF = np.asarray(Bbin @ ev["flags"])
            Bn = np.asarray(Bbin.sum(1)).ravel()
        p1, p2, c1 = [], [], []
        for tau in taus:
            for name in CHANNELS:
                rows, legs, days = ch[name]
                W = sparse.csr_matrix((_kernel(d - days, tau), (legs, rows)), shape=(NL, nb))
                p1.append(_wmean(W, Fb)[roster])
            if use_p2:
                Aw = sparse.csr_matrix((_kernel(d - a_day, tau), (a_leg, a_row)), shape=(NL, nb))
                rs = np.asarray(Aw.sum(1)).ravel()
                co = np.asarray(Aw @ BF) - rs[:, None] * ev["flags"]
                cn = np.maximum(np.asarray(Aw @ Bn).ravel() - rs, 0.0)
                mean = np.divide(co, cn[:, None], out=np.zeros_like(co), where=cn[:, None] > 1e-9)
                p2.append(np.hstack([mean, np.log1p(cn)[:, None]])[roster])
            Wc = sparse.csr_matrix((_kernel(d - ev["r_day"][rm], tau), (ev["r_comm"][rm], ev["r_row"][rm])), shape=(NC, nb))
            c1.append(_wmean(Wc, Fb))
        P1.append(np.hstack(p1))
        P2.append(np.hstack(p2) if p2 else np.zeros((len(roster), 0)))
        C1.append(np.hstack(c1))
    f16 = lambda x: np.stack(x).astype(np.float16)  # noqa: E731
    return dict(P1=f16(P1), P2=f16(P2), C1=f16(C1), gap=np.array(gap, np.int64))


def _title_key(title) -> tuple:
    return (int(title.max_congress), int(title.dim), float(np.abs(title.emb[:5]).sum()))


def stream_snapshots(corpus: Corpus, k: int, D: np.ndarray, title, H: int, cfg, cache: bool = True) -> dict:
    """snapshot_features for Congress k at snapshot days D, cached under data/cache/baselines/improvements/
    streamsnap_<k>_<hash>.npz (the hash covers the events, the title fit, D and the settings)."""
    ev = congress_events(corpus, k, H, title, cfg.title_dims)
    extra = f"{SNAP_VERSION}|{corpus.info.get('data_key')}|{k}|{H}|{tuple(cfg.taus)}|{cfg.title_dims}|{cfg.use_p2}|{_title_key(title)}"
    h = _event_hash(ev, D, extra)
    path = corpus.cache_dir / "improvements" / f"streamsnap_{k}_{h}.npz"
    if cache and path.exists():
        z = np.load(path)
        out = {n: z[n] for n in ("P1", "P2", "C1", "gap")}
    else:
        out = snapshot_features(ev, D, cfg.taus, cfg.use_p2)
        if cache:
            path.parent.mkdir(parents=True, exist_ok=True)
            np.savez(path, **out)
    assert int(out["gap"].max()) < 0
    out.update(roster=ev["roster"], n_events=dict(cosp=len(ev["c_day"]), spon=len(ev["s_day"]), ref=len(ev["r_day"])))
    return out


@dataclass
class SnapData:
    """Per-graph tensors of the snapshot channel (built once per graph object and settings)."""
    D: np.ndarray
    snap_idx: torch.Tensor          # [nb] month of each target bill
    dt: torch.Tensor                # [nb] cut_b - D[m(b)] in days
    roster: torch.Tensor            # [nR] legislator codes
    rpos: torch.Tensor              # [NL] roster position or -1
    P1: torch.Tensor                # [nD, nR, F1] float16
    P2: torch.Tensor
    C1: torch.Tensor                # [nD, NC, FC] float16
    tb_sp: torch.Tensor             # [nb] sponsor leg code or -1 (graph sponsors_t)
    cosp: tuple                     # (src leg, dst tbill) of cosp_t
    ref: tuple                      # (src comm, dst tbill) of referred_t
    seconds: float = 0.0
    gap: np.ndarray = None
    n_events: dict = field(default_factory=dict)

    def nbytes(self) -> int:
        """Bytes of the stored snapshot features."""
        return int(sum(t.numel() * t.element_size() for t in (self.P1, self.P2, self.C1)))


def build_snap_data(corpus: Corpus, graph, title, cfg, disk_cache: bool = True) -> SnapData:
    """Snapshot days, bill -> snapshot map and the snapshot features of one (standardised) graph."""
    t_start = time.time()
    k, t0 = int(graph.k), int(graph.t0)
    cut = np.asarray(graph.tbill_day, np.int64) + t0
    ms = mstart(cut)
    D = np.unique(ms)
    snap_idx = np.searchsorted(D, ms)
    assert (D[snap_idx] <= cut).all() and (D[snap_idx] == ms).all()
    if f"sm{t0}" in corpus.BL.columns:          # the same month rule as the rw*_st / cosup_st stream features
        assert np.array_equal(ms, corpus.BL[f"sm{t0}"].reindex(graph.tbill_codes).to_numpy(np.int64))
    s = stream_snapshots(corpus, k, D, title, int(graph.H), cfg, cache=disk_cache)
    NL = int(graph["leg"].num_nodes)
    rpos = np.full(NL, -1, np.int64)
    rpos[s["roster"]] = np.arange(len(s["roster"]))
    nb = int(graph["tbill"].num_nodes)
    ei = graph["leg", "sponsors_t", "tbill"].edge_index
    tb_sp = torch.full((nb,), -1, dtype=torch.long)
    tb_sp[ei[1]] = ei[0]
    ec = graph["leg", "cosp_t", "tbill"].edge_index
    er = graph["comm", "referred_t", "tbill"].edge_index
    return SnapData(D=D, snap_idx=torch.as_tensor(snap_idx, dtype=torch.long),
                    dt=torch.as_tensor((cut - D[snap_idx]).astype(np.float32)),
                    roster=torch.as_tensor(s["roster"]), rpos=torch.as_tensor(rpos),
                    P1=torch.from_numpy(s["P1"]), P2=torch.from_numpy(s["P2"]), C1=torch.from_numpy(s["C1"]),
                    tb_sp=tb_sp, cosp=(ec[0].clone(), ec[1].clone()), ref=(er[0].clone(), er[1].clone()),
                    seconds=time.time() - t_start, gap=s["gap"], n_events=s["n_events"])


def _snap_key(corpus: Corpus, graph, title, cfg) -> tuple:
    return (corpus.token, _title_key(title), int(graph.k), int(graph.t0), int(graph.H), tuple(cfg.taus),
            int(cfg.title_dims), bool(cfg.use_p2), SNAP_VERSION)


def ensure_snap(graph, corpus: Corpus, title, cfg) -> SnapData:
    """SnapData of `graph` (cached on the graph object; the perturbation wrapper tags graphs built from a
    modified corpus with `_snap_corpus`, which then takes precedence)."""
    tagged = getattr(graph, "_snap_corpus", None)
    corpus = tagged or corpus
    cache = getattr(graph, "_snap", None)
    if cache is None:
        cache = {}
        graph._snap = cache
    key = _snap_key(corpus, graph, title, cfg)
    if key not in cache:
        cache[key] = build_snap_data(corpus, graph, title, cfg, disk_cache=tagged is None)   # perturbed: RAM only
    return cache[key]


# --- Model ------------------------------------------------------------------------------------------------
class StreamSnap(LightGCNFeat):
    """G3 + ROLAND-style monthly snapshot memory of the target Congress (see the module docstring)."""

    def __init__(self, cfg, meta: dict):
        super().__init__(cfg, meta)
        d, dm, p = int(cfg.d), int(cfg.d_mem), float(cfg.dropout)
        names = snapshot_names(cfg)
        self.f1, self.f2, self.fc = len(names["P1"]), len(names["P2"]), len(names["C1"])
        self.dm, self.zero_stream = dm, bool(cfg.zero_stream)
        self.ln_p1 = nn.LayerNorm(self.f1)
        self.ln_p2 = nn.LayerNorm(self.f2) if self.f2 else None
        self.u_mlp = mlp([self.f1 + self.f2, dm, dm], p)
        self.gru = nn.GRUCell(dm, dm)
        self.h0_lin = nn.Linear(d, dm)
        self.ln_c1 = nn.LayerNorm(self.fc)
        self.c_mlp = mlp([self.fc, d, d], p)
        nf = int(cfg.n_freq)
        self.t_w = nn.Parameter(torch.as_tensor(1.0 / 10 ** np.linspace(0, 1.5, nf), dtype=torch.float32))
        self.t_b = nn.Parameter(torch.zeros(nf))
        self.read = nn.Linear(2 * dm + d + nf, d)
        self.k_snap = nn.Linear(dm, d)
        assert len(self.link.k) == 1 and isinstance(self.link.k[0], nn.Linear), "candidate tower must be one Linear"
        self._corpus, self._title = None, None

    # --- precomputation ----------------------------------------------------------------------------------
    def prepare(self, data, congresses) -> None:
        """G3 diffusion + snapshot features for the FoldData graphs of `congresses`; remembers the corpus and
        title fit for graphs prepared lazily (the test Congress, perturbed graphs)."""
        super().prepare(data, congresses)
        self._corpus, self._title = data.corpus, data.title
        for k in congresses:
            sd = self.snap_data(data.graphs[k])
            for b in data.blocks.get(k, []):
                assert np.isin(b.sm, sd.D).all(), "a Task-1 cutoff month is not a snapshot"

    def snap_data(self, graph) -> SnapData:
        """Cached SnapData of a graph."""
        if self._corpus is None:
            raise RuntimeError("StreamSnap.prepare(data, congresses) must run before the first forward")
        return ensure_snap(graph, self._corpus, self._title, self.cfg)

    # --- snapshot states ---------------------------------------------------------------------------------
    def _snap_states(self, leg: torch.Tensor, comm: torch.Tensor, sd: SnapData) -> dict:
        nD, nR = sd.P1.shape[0], sd.P1.shape[1]
        h = self.h0_lin(leg[sd.roster])
        if self.zero_stream:
            u = leg.new_zeros((nD, nR, self.dm))
            c_in = leg.new_zeros((nD, sd.C1.shape[1], self.fc))
        else:
            x = [self.ln_p1(sd.P1.float())] + ([self.ln_p2(sd.P2.float())] if self.f2 else [])
            u = self.u_mlp(torch.cat(x, -1))
            c_in = self.ln_c1(sd.C1.float())
        hs = []
        for m in range(nD):                       # forward in time only (live update)
            h = self.gru(u[m], h)
            hs.append(h)
        C = comm.unsqueeze(0) + self.c_mlp(c_in)
        return dict(H=torch.stack(hs), C=C, rpos=sd.rpos, snap_idx=sd.snap_idx, leg=leg, data=sd)

    def _mem(self, snap: dict, legs: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
        """Month-m memory (d_mem) of legislators `legs` (roster: GRU state; others: Linear(G3); -1: zeros)."""
        valid = legs >= 0
        l = legs.clamp(min=0)
        rp = snap["rpos"][l]
        inr = valid & (rp >= 0)
        hr = snap["H"][m, rp.clamp(min=0)]
        hn = self.h0_lin(snap["leg"][l])
        return torch.where(inr.unsqueeze(1), hr, hn) * valid.unsqueeze(1).to(hr.dtype)

    def _leg_t(self, snap: dict, legs: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
        """Time-aware legislator state in d: G3 state + Linear(h^m) for roster legislators; zeros for -1."""
        valid = legs >= 0
        l = legs.clamp(min=0)
        rp = snap["rpos"][l]
        inr = valid & (rp >= 0)
        add = self.k_snap(snap["H"][m, rp.clamp(min=0)]) * inr.unsqueeze(1).to(snap["leg"].dtype)
        return (snap["leg"][l] + add) * valid.unsqueeze(1).to(add.dtype)

    def _agg(self, snap: dict, src: torch.Tensor, dst: torch.Tensor, ti: torch.Tensor, fn, dim: int) -> torch.Tensor:
        """Mean over the incoming edges (src -> dst) of each target bill in ti of fn(src, month of dst)."""
        sd = snap["data"]
        nb = sd.snap_idx.numel()
        u, inv = torch.unique(ti, return_inverse=True)
        pos = torch.full((nb,), -1, dtype=torch.long)
        pos[u] = torch.arange(len(u))
        p = pos[dst]
        sel = p >= 0
        es, ep = src[sel], p[sel]
        out = snap["leg"].new_zeros((len(u), dim))
        if len(es):
            vals = fn(es, sd.snap_idx[u][ep])
            out = out.index_add(0, ep, vals)
            cnt = torch.bincount(ep, minlength=len(u)).clamp(min=1).to(out.dtype)
            out = out / cnt.unsqueeze(1)
        return out[inv]

    def _encode_tbill(self, graph, blocks, idx=None, snap=None) -> torch.Tensor:
        z = super()._encode_tbill(graph, blocks, idx)
        if snap is None:
            return z
        sd = snap["data"]
        ti = torch.arange(sd.snap_idx.numel()) if idx is None else torch.as_tensor(idx).long()
        m = sd.snap_idx[ti]
        h_sp = self._mem(snap, sd.tb_sp[ti], m)
        h_co = self._agg(snap, sd.cosp[0], sd.cosp[1], ti, lambda s, mm: self._mem(snap, s, mm), self.dm)
        c_ref = self._agg(snap, sd.ref[0], sd.ref[1], ti, lambda s, mm: snap["C"][mm, s], self.d)
        te = torch.cos(sd.dt[ti].unsqueeze(1) * self.t_w.unsqueeze(0) + self.t_b.unsqueeze(0))
        return z + self.read(torch.cat([h_sp, h_co, c_ref, te], 1))

    def forward(self, graph) -> dict:
        """{"leg", "comm", "tbill" (LazyRows in training), "_snap": {"H": [nD, nR, d_mem], "C": [nD, NC, d],
        "rpos": roster index map, ...}}."""
        bl = self.blocks(graph)
        sd = self.snap_data(graph)
        out = {t: self.mix[t](self._h0(t, graph), bl[t]) for t in ("leg", "comm")}
        snap = self._snap_states(out["leg"], out["comm"], sd)
        out["_snap"] = snap
        nb = int(graph["tbill"].num_nodes)
        if self.training:
            out["tbill"] = LazyRows(lambda idx: self._encode_tbill(graph, bl, idx, snap), nb, self.d)
        else:
            out["tbill"] = self._encode_tbill(graph, bl, None, snap)
        return out

    # --- heads -----------------------------------------------------------------------------------------------
    def _cand_keys(self, snap: dict, cand: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
        """Candidate keys [nb, M, tower] = k(h_l + Linear(h^{m(b)}_l)) (k is one Linear, so this is
        k(h_l) + (W_k W_snap) h^m + W_k b_snap), computed once per forward."""
        if "Kt" not in snap:
            lin = self.link.k[0]
            snap["Kt"] = F.linear(snap["H"], lin.weight @ self.k_snap.weight, lin.weight @ self.k_snap.bias)
            snap["Kst"] = self.link.k(snap["leg"])
        rp = snap["rpos"][cand]
        inr = (rp >= 0).to(snap["Kt"].dtype)
        Kt = snap["Kt"][m.unsqueeze(1), rp.clamp(min=0).unsqueeze(0)]
        return snap["Kst"][cand].unsqueeze(0) + Kt * inr.view(1, -1, 1)

    def score_t1(self, emb: dict, part) -> torch.Tensor:
        snap = emb["_snap"]
        h_b = emb["tbill"][part.tb]
        m = snap["snap_idx"][part.tb]
        h_s = self._leg_t(snap, part.sp, m)
        s = torch.zeros(part.phi.shape[:2], device=part.phi.device)
        if self.link.use_dot:
            q = self.link.q(torch.cat([h_b, h_s], 1))
            s = s + torch.einsum("bt,bmt->bm", q, self._cand_keys(snap, part.cand, m)) / (self.link.tower ** 0.5)
        if self.link.use_pair:
            s = s + self.link.g(part.phi).squeeze(-1)
        return s

    def score_t2(self, emb: dict, part) -> torch.Tensor:
        snap = emb["_snap"]
        m = snap["snap_idx"][part.tb]
        return self.node(emb["tbill"][part.tb], self._leg_t(snap, part.sp, m), part.xb)


# --- Notebook helpers -----------------------------------------------------------------------------------------
VARIANTS = {"stream_snap": (dict(zero_stream=False), "StreamSnap (G3 + snapshot memory)"),
            "stream_snap_zero": (dict(zero_stream=True), "StreamSnap zero-stream ablation")}


def register(models_mod, tasks=("t1", "t2"), mix_congresses: bool = False) -> pd.DataFrame:
    """Register both variants (REGISTRY, DISPLAY, MODEL_CFG_CLASS, APRIORI, FROZEN = APRIORI copy, tuned_on = ()).
    Model widths / dropout come from G3's FROZEN entry of each task, train configs from the lightgcn APRIORI with
    one documented change: mix_congresses = False (one Congress per step). The snapshot GRU costs ~45 ms per
    Congress forward on 8 threads, and a mixed 256-bill step forwards all 7-8 supervision Congresses, which would
    put the six runs per task far over budget; one Congress per step is the G1 / G2 / PairMLP recipe. Both
    variants use the same recipe, so the ablation stays exact."""
    rows = []
    for name, (ov, label) in VARIANTS.items():
        models_mod.REGISTRY[name] = ("improvements.stream_snap", "StreamSnap")
        models_mod.DISPLAY[name] = label
        config.MODEL_CFG_CLASS[name] = StreamSnapConfig
        for task in tasks:
            g3 = config.FROZEN[("lightgcn", task)]["model"]
            base = {f: getattr(g3, f) for f in LightGCNConfig.__dataclass_fields__ if f != "tuned_on"}
            config.APRIORI[(name, task)] = dict(model=StreamSnapConfig(**base, **ov, tuned_on=()),
                                                train=dataclasses.replace(config.APRIORI[("lightgcn", task)]["train"],
                                                                          mix_congresses=bool(mix_congresses)))
            config.FROZEN[(name, task)] = copy.deepcopy(config.APRIORI[(name, task)])
            m, t = config.FROZEN[(name, task)]["model"], config.FROZEN[(name, task)]["train"]
            rows.append(dict(model=name, task=task, zero_stream=m.zero_stream, d=m.d, d_mem=m.d_mem, taus=m.taus,
                             dropout=m.dropout, lr=t.lr, batch=t.batch_bills, mix=t.mix_congresses,
                             sup_half_life=t.sup_half_life, tuned_on=m.tuned_on))
    return pd.DataFrame(rows)


def precompute_report(corpus: Corpus, cfg_run, task: str = "t1") -> pd.DataFrame:
    """Build (or load) the snapshot features of every graph of both fold-117 roles; time, size, snapshots."""
    mcfg, _ = config.model_config("stream_snap", task, "frozen")
    rows = []
    for fit in ("val", "refit"):
        d = train.fold_data(corpus, 117, fit, 0, cfg_run)
        for k in d.congresses:
            sd = ensure_snap(d.graphs[k], corpus, d.title, mcfg)
            rows.append(dict(role=fit, congress=k, snapshots=len(sd.D), roster=int(sd.roster.numel()),
                             F_leg=int(sd.P1.shape[2] + sd.P2.shape[2]), F_comm=int(sd.C1.shape[2]),
                             cosp_events=sd.n_events["cosp"], spon_events=sd.n_events["spon"],
                             ref_events=sd.n_events["ref"], max_day_minus_d=int(sd.gap.max()),
                             MB=round(sd.nbytes() / 2 ** 20, 2), seconds=round(sd.seconds, 2)))
    return pd.DataFrame(rows)


@contextlib.contextmanager
def tag_corpus_graphs():
    """Inside the block, graphs built by checks.build_graph remember the corpus they came from, so StreamSnap
    rebuilds a perturbed graph's snapshots from the perturbed corpus (not the model's training corpus)."""
    orig = checks.build_graph

    def tagged(corpus, *a, **kw):
        g = orig(corpus, *a, **kw)
        g._snap_corpus = corpus
        return g

    checks.build_graph = tagged
    try:
        yield
    finally:
        checks.build_graph = orig


def perturbation_test(model, data, corpus: Corpus, k: int, task: str) -> list[dict]:
    """checks.perturbation_test with the perturbed graphs' snapshots rebuilt from the perturbed corpus."""
    with tag_corpus_graphs():
        return checks.perturbation_test(model, data, corpus, k, task, "stream" if task == "t1" else "plain")


def _shift_from(corpus: Corpus, k: int, d: int, mode: str, shift: int = 1000) -> Corpus:
    """Corpus where every Congress-k event dated >= d (cosponsorships, referrals, and Congress-k bill
    introductions = sponsorships) is moved +shift days ('shift') or the dated events are deleted ('truncate',
    cosponsorships and referrals; introductions are always shifted)."""
    c = checks.modified_corpus(corpus, k, d - 1, mode, shift)
    b = c.bills.copy()
    late = (b.congress == k) & (b.introduced_date >= pd.Timestamp(np.datetime64(int(d), "D")))
    b.loc[late, "introduced_date"] = b.loc[late, "introduced_date"] + pd.Timedelta(days=shift)
    return dataclasses.replace(c, bills=b)


def snapshot_shift_check(corpus: Corpus, data, k: int, n: int = 3) -> pd.DataFrame:
    """Manual check: the snapshot features of months 0..m are bit-identical when every Congress-k event dated >=
    D[m] is moved +1000 days or deleted (no disk cache). Raises on any difference."""
    mcfg, _ = config.model_config("stream_snap", "t1", "frozen")
    g = data.graphs[k]
    D = np.unique(mstart(np.asarray(g.tbill_day, np.int64) + int(g.t0)))
    base = snapshot_features(congress_events(corpus, k, data.H, data.title, mcfg.title_dims), D, mcfg.taus, mcfg.use_p2)
    rows = []
    for m in np.unique(np.linspace(1, len(D) - 2, n).astype(int)):
        for mode in ("shift", "truncate"):
            pc = _shift_from(corpus, k, int(D[m]), mode)
            new = snapshot_features(congress_events(pc, k, data.H, data.title, mcfg.title_dims), D[:m + 2],
                                    mcfg.taus, mcfg.use_p2)
            for nme in ("P1", "P2", "C1"):
                assert np.array_equal(base[nme][:m + 1], new[nme][:m + 1]), \
                    f"{nme} of months <= {m} changes when events dated >= D[m] are moved ({mode})"
            # not vacuous: the next snapshot does see the moved events, so it changes
            nxt = any(not np.array_equal(base[x][m + 1], new[x][m + 1]) for x in ("P1", "C1"))
            rows.append(dict(congress=k, month=int(m), snapshot_day=str(np.datetime64(int(D[m]), "D")), mode=mode,
                             months_le_m_identical=True, next_month_changes=nxt))
    return pd.DataFrame(rows)


def run_all(cfg_run, corpus: Corpus, names=tuple(VARIANTS), log=None) -> tuple[list, dict]:
    """train.run_model over variants x tasks x seeds (fold 117, +stream for Task 1); keeps the seed-0 fits and
    FoldData of `stream_snap` for the leak checks."""
    results, keep = [], {}
    for name in names:
        for task in cfg_run.tasks:
            for seed in cfg_run.seeds:
                r = train.run_model(name, task, 117, cfg_run, corpus, 0, "stream", seed=seed, log=log)
                results += [r["val"], r["test"]]
                if name == "stream_snap" and seed == cfg_run.seeds[0]:
                    keep[task] = dict(fit_val=r["fit_val"], fit_test=r["fit_test"])
    return results, keep


def ref_frame(path) -> pd.DataFrame:
    """Cached reference results (fold 117, 3 seeds) with the Row dtypes."""
    df = pd.read_csv(path)
    df["seed"] = df["seed"].astype("float").astype("Int64")
    return df


def _vals(df, model, task, role, metric):
    prot = "stream" if task == "t1" else "plain"
    x = df[(df.model == model) & (df.task == task) & (df.role == role) & (df.metric == metric) & (df.fold == 117)
           & (df.t0 == 0) & ((df.protocol == prot) | (task == "t2"))]
    return x.value.astype(float)


def ablation_table(df: pd.DataFrame) -> pd.DataFrame:
    """Seed means of StreamSnap, the zero-stream ablation, G3 and PairMLP, and the differences that isolate the
    snapshot channel (val decides; test for information)."""
    rows = []
    for task, metric in (("t1", "Recall@20"), ("t2", "AUROC")):
        if not len(_vals(df, "stream_snap", task, "val", metric)):
            continue                              # task not run (Task 2 is skipped: plain protocol)
        for role in ("val", "test"):
            mu = {m: _vals(df, m, task, role, metric).mean() for m in ("stream_snap", "stream_snap_zero", "lightgcn", "pair_mlp")}
            rows.append(dict(task=task, metric=metric, role=role, **{m: round(v, 4) for m, v in mu.items()},
                             snap_minus_zero=round(mu["stream_snap"] - mu["stream_snap_zero"], 4),
                             snap_minus_G3=round(mu["stream_snap"] - mu["lightgcn"], 4),
                             snap_minus_PairMLP=round(mu["stream_snap"] - mu["pair_mlp"], 4),
                             zero_minus_G3=round(mu["stream_snap_zero"] - mu["lightgcn"], 4)))
    return pd.DataFrame(rows)


def new_leg_summary(results) -> pd.DataFrame:
    """New- vs returning-legislator Hit@20 (Task 1), mean and sd over seeds, both roles."""
    nl = [report.new_legislator_table(results, r).assign(role=r) for r in ("val", "test")]
    nl = pd.concat([x for x in nl if len(x)], ignore_index=True) if any(len(x) for x in nl) else pd.DataFrame()
    if nl.empty:
        return nl
    return nl.groupby(["role", "model"])[["new_hit20", "returning_hit20"]].agg(["mean", "std"]).round(4)


def verdict(df: pd.DataFrame, tasks, name: str = "stream_snap") -> pd.DataFrame:
    """Per task: val / test seed means +- sd of `name`, the best learned baseline (by val mean) and the decision
    rule PROMISING iff val mean - best baseline val mean > D_TOL[task]."""
    rows = []
    for task in tasks:
        metric = "Recall@20" if task == "t1" else "AUROC"
        base = df[df.kind.isin(["gnn", "learned_ref"]) & ~df.model.isin(list(VARIANTS)) & (df.task == task)]
        best, bv = None, -np.inf
        for m in base.model.unique():
            v = _vals(df, m, task, "val", metric)
            if len(v) and v.mean() > bv:
                best, bv = m, float(v.mean())
        r = dict(task=task, metric=metric, model=name, best_baseline=best)
        for role in ("val", "test"):
            a, b = _vals(df, name, task, role, metric), _vals(df, best, task, role, metric)
            r[f"{role}_mean"], r[f"{role}_sd"] = float(a.mean()), float(a.std())
            r[f"{role}_base_mean"], r[f"{role}_base_sd"] = float(b.mean()), float(b.std())
            r[f"{role}_diff"] = float(a.mean() - b.mean())
        r["d_tol"] = config.D_TOL[task]
        r["decision"] = "PROMISING" if r["val_diff"] > config.D_TOL[task] else "NOT BETTER"
        rows.append(r)
    return pd.DataFrame(rows)


def ablation_pairs(results, a: str = "stream_snap", b: str = "stream_snap_zero") -> list[tuple]:
    """(StreamSnap, zero-stream) EvalResult pairs on the same task, role and seed (for report.show_paired)."""
    idx = {(r.task, r.role, r.seed): r for r in results if r.model == b}
    return [(r, idx[(r.task, r.role, r.seed)]) for r in results
            if r.model == a and (r.task, r.role, r.seed) in idx]
