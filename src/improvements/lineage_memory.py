"""Idea 02, lineage memory: target bills read their own earlier versions (hbill -> tbill reintroduction edges).

What it is. Many bills are reintroductions: about a third of the law-capable bills of 116 / 117 carry exactly the
title of a bill of the three previous Congresses (Krutz 2005; Wilkerson, Smith & Stramp 2015 on text-reuse
lineage). In the baseline graph a target bill has no edge to any history bill, so its predecessor reaches it only
through the sponsor, averaged with ~60 other bills. This module adds one relation, `precedes` (hbill -> tbill):
per target bill, the top K_lin = 3 same-chamber history bills of W_k by TF-IDF title cosine (sim >= tau = 0.5),
plus up to max_exact = 5 history bills with exactly the same normalised title (most recent first).

Model (`LineageG3`, on top of G3 LightGCN-feat). Each predecessor j is encoded from its standardised history
features x_j, which include its advancement outcome (adv_label, adv_censored, not_law_capable) and log final
cosponsors, and from the edge attributes e_j, so outcomes travel as message CONTENT: the TabR / UniMP idea of a
retrieved neighbour's label as a value (Gorishniy et al. ICLR 2024; Shi et al. 2021), with RETRO-style kNN
memory edges. A target bill attends over its predecessors plus a learned sentinel ('no predecessor'):
alpha = softmax(<W_q h0_b, W_k m_j> / sqrt(d_lin) + w.e_j), r_b = sum_j alpha_bj m_j, h_b' = h_b + Linear(r_b),
with h_b the G3 target-bill state. Task 2 reads h_b' through the unchanged NodeHead. Task 1 also gets a path
channel: C[b, l, c] = sum_j alpha_bj A_j,l,c with A the predecessor -> legislator incidence (sponsor, original and
later cosponsors), scored by a small zero-initialised MLP on log1p(C) ('l backed THIS bill before').

Ablations: `shuffle=True` keeps every target bill's number of lineage edges and their attributes but draws the
sources uniformly from the same-chamber W_k history bills (degree-preserving shuffle); `LineageCountsMLP` is
PairMLP plus the 3 uniform-alpha incidence counts (Task 1) and the lineage-mean adv_label (Task 2), i.e. the same
information without message passing or attention.

Why it stays leak-free. Sources are history bills of W_k = k-3..k-1 only (asserted), all finished before k
starts, so their outcome, cosponsors and committees are already legal hbill content. Matching reads only the
introduced official titles (corpus.titles), with a TF-IDF fitted on bills of Congresses <= max(fit_congresses)
(the TitleSVD rule). The relation points hbill -> tbill only: it is NOT added to graph.edge_types or
graphs.EDGE_TYPES (it lives in graph._lin), and no target bill sends anything. Related-bill tables, latest actions,
summaries and text versions are never read, and no same-Congress companion bill is used.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from baselines import config as bconfig
from baselines.config import HeteroSAGEConfig, LightGCNConfig
from baselines.data import caucus_pit
from baselines.evaluate import auc_ap
from baselines.features import FORBIDDEN_PATTERNS, assert_allowed
from baselines.graphs import EDGE_TYPES
from baselines.models.heads import GraphModel, NodeHead, gather_sponsor
from baselines.models.lightgcn import LazyRows, LightGCNFeat

# names of everything this idea adds (checked against FORBIDDEN_PATTERNS; 'related' is avoided on purpose)
LIN_EDGE_ATTRS = ("lin_sim", "lin_exact", "lin_same_sponsor", "lin_same_sponsor_caucus", "lin_lag_1", "lin_lag_2",
                  "lin_lag_3", "lin_same_bill_type")
LIN_PATH_NAMES = ("lin_path_sponsor", "lin_path_cosp_orig", "lin_path_cosp_later")
LIN_XB_NAMES = ("lin_adv_mean", "lin_has_pred")
LIN_REL_NAME = ("hbill", "precedes", "tbill")
E_DIM = len(LIN_EDGE_ATTRS)
INC_RELS = (("leg", "sponsors", "hbill"), ("leg", "cosp_orig", "hbill"), ("leg", "cosp_later", "hbill"))
N_COMMON = 256          # most frequent TF-IDF terms handled densely (exact cosine = dense part + sparse part)
CHUNK = 512             # target bills per similarity chunk
REPO = Path(__file__).resolve().parents[2]
REFERENCE_DIR = REPO / "src" / "baselines_results" / "reference_fold117_3seeds"
assert_allowed(LIN_EDGE_ATTRS + LIN_PATH_NAMES + LIN_XB_NAMES + (LIN_REL_NAME[1],))


# --- Configs ---------------------------------------------------------------------------------------------
@dataclass
class LineageConfig(LightGCNConfig):
    """G3 LightGCN-feat + lineage attention. K_lin / tau / max_exact define the edges, d_lin the message width;
    shuffle = degree-preserving source shuffle (ablation a); attn = False uses uniform alpha."""
    K_lin: int = 3
    tau: float = 0.5
    max_exact: int = 5
    d_lin: int = 64
    shuffle: bool = False
    attn: bool = True


@dataclass
class LineageCountsConfig(HeteroSAGEConfig):
    """Ablation b: PairMLP (layers = 0) + uniform-alpha lineage counts; no message passing, no attention."""
    layers: int = 0
    drop_edge: float = 0.0
    K_lin: int = 3
    tau: float = 0.5
    max_exact: int = 5
    shuffle: bool = False


def _lgcn_train(task: str):
    """lightgcn's FROZEN TrainConfig (= its APRIORI one: Task 1 and Task 2 train settings were never changed)."""
    return bconfig.model_config("lightgcn", task, "frozen")[1]


def apriori_entries() -> dict:
    """APRIORI entries of the three models of this idea (model config, TrainConfig).

    lineage_g3 copies G3's settings: TrainConfig of lightgcn for t1 / t2 and its model config. For Task 2 the G3
    model config is dropout 0.5 (chosen by G3's own validation search on 114-116, see config.FROZEN), so the
    comparison with the cached G3 changes one thing only (the lineage read); that entry inherits tuned_on.
    lineage_pairmlp copies pair_mlp's settings."""
    out = {}
    for task in ("t1", "t2"):
        g3m, _ = bconfig.model_config("lightgcn", task, "frozen")
        kw = dict(dropout=g3m.dropout, tuned_on=tuple(g3m.tuned_on) if task == "t2" else ())
        out[("lineage_g3", task)] = dict(model=LineageConfig(**kw), train=_lgcn_train(task))
        out[("lineage_g3_shuffle", task)] = dict(model=LineageConfig(shuffle=True, **kw), train=_lgcn_train(task))
        out[("lineage_pairmlp", task)] = dict(model=LineageCountsConfig(),
                                              train=bconfig.model_config("pair_mlp", task, "frozen")[1])
    return out


# --- Lineage context (title TF-IDF fitted on <= max(fit_congresses)) ---------------------------------------
_CTX: dict = {}


def _norm_title(t) -> str:
    return " ".join(str(t).lower().split())


def lineage_context(corpus, max_congress: int) -> tuple:
    """Fit (once per corpus and max Congress) the title TF-IDF with the features.fit_title_svd settings (word 1-2
    grams, min_df 5, sublinear tf, 50k features, l2 rows) on the introduced official titles of Congresses
    108..max_congress; transform every title (transform only). Returns the context key."""
    key = (corpus.token, int(max_congress))
    if key in _CTX:
        return key
    from sklearn.feature_extraction.text import TfidfVectorizer
    cong = corpus.bills.congress.to_numpy()
    txt = corpus.titles.fillna("").astype(str).to_numpy()
    m = (cong <= max_congress) & (cong >= 108)
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=5, sublinear_tf=True, max_features=50000)
    Xfit = vec.fit_transform(txt[m])
    df = np.asarray((Xfit > 0).sum(0)).ravel()
    common = np.sort(np.argsort(-df, kind="stable")[:N_COMMON])
    X = vec.transform(txt).astype(np.float32).tocsr()
    rare = np.setdiff1d(np.arange(X.shape[1]), common)
    _CTX[key] = dict(corpus=corpus, X=X, common=common, rare=rare, norm=np.array([_norm_title(t) for t in txt], object),
                     max_congress=int(max_congress), fitted_on=tuple(sorted(set(int(c) for c in cong[m]))))
    assert max(_CTX[key]["fitted_on"]) <= max_congress
    return key


# --- Lineage edges per graph ----------------------------------------------------------------------------
def _similar(ctx, t_codes, h_codes, K_lin, tau, max_exact, h_rank):
    """(dst positions in t_codes, src positions in h_codes, cosine) of the top-K_lin (sim >= tau) plus the exact
    normalised-title matches (<= max_exact, ordered by h_rank: most recent first)."""
    X, norm = ctx["X"], ctx["norm"]
    Xt, Xh = X[t_codes], X[h_codes]
    Xt_c = Xt[:, ctx["common"]].toarray()
    XhcT = np.ascontiguousarray(Xh[:, ctx["common"]].toarray().T)
    Xt_r = Xt[:, ctx["rare"]].tocsr()
    XhrT = Xh[:, ctx["rare"]].T.tocsr()
    exact: dict = {}
    for p in h_rank:
        s = norm[h_codes[p]]
        if s:
            exact.setdefault(s, []).append(int(p))
    kk = min(int(K_lin), len(h_codes))
    D, S_, V = [], [], []
    for a in range(0, len(t_codes), CHUNK):
        S = Xt_c[a:a + CHUNK] @ XhcT
        S += (Xt_r[a:a + CHUNK] @ XhrT).toarray()
        top = np.argpartition(-S, kk - 1, axis=1)[:, :kk] if kk > 0 else np.zeros((len(S), 0), int)
        for r in range(S.shape[0]):
            i = a + r
            cand = [int(j) for j in top[r] if S[r, j] >= tau]
            s = norm[t_codes[i]]
            if s and s in exact:
                cand += exact[s][:int(max_exact)]
            for j in dict.fromkeys(cand):
                D.append(i)
                S_.append(j)
                V.append(float(S[r, j]))
    return np.array(D, np.int64), np.array(S_, np.int64), np.clip(np.array(V, np.float32), 0.0, 1.0)


def _csr_ptr(index: np.ndarray, n: int) -> np.ndarray:
    return np.r_[0, np.cumsum(np.bincount(index, minlength=n))].astype(np.int64)


def build_lineage(graph, ctx, K_lin: int = 3, tau: float = 0.5, max_exact: int = 5, shuffle: bool = False) -> dict:
    """Lineage relation hbill -> tbill of one graph (sorted by dst, CSR `ptr` over tbills) with edge attributes
    [sim, exact, same_sponsor, same_sponsor_caucus, lag one-hot 1..3, same_bill_type], plus the hbill -> leg
    incidence CSR (sponsor / original / later cosponsor channels) used by the Task-1 path channel."""
    corpus = ctx["corpus"]
    B = corpus.bills
    k, H = int(graph.k), int(graph.H)
    W = tuple(int(x) for x in graph.window)
    tc, hc = np.asarray(graph.tbill_codes), np.asarray(graph.hbill_codes)
    nb, nh = len(tc), len(hc)
    chamber, cong, btype = B.chamber.to_numpy(), B.congress.to_numpy(), B.bill_type.to_numpy()
    day = B.introduced_date.to_numpy().astype("datetime64[D]").astype(np.int64)
    t_ch, h_ch, h_cong = chamber[tc], chamber[hc], cong[hc]
    assert set(np.unique(h_cong).tolist()) <= set(W) and (h_cong < k).all(), "hbill outside W_k"
    dst, src, sim = [], [], []
    pools = {}
    for ch in pd.unique(t_ch):
        ti, hi = np.flatnonzero(t_ch == ch), np.flatnonzero(h_ch == ch)
        pools[ch] = hi
        if not len(ti) or not len(hi):
            continue
        rank = np.lexsort((-day[hc[hi]], -h_cong[hi]))          # most recent Congress first, then latest date
        d, s, v = _similar(ctx, tc[ti], hc[hi], K_lin, tau, max_exact, rank)
        dst.append(ti[d])
        src.append(hi[s])
        sim.append(v)
    dst = np.concatenate(dst) if dst else np.zeros(0, np.int64)
    src = np.concatenate(src) if src else np.zeros(0, np.int64)
    sim = np.concatenate(sim) if sim else np.zeros(0, np.float32)
    norm = ctx["norm"]
    nt, nhh = norm[tc[dst]], norm[hc[src]]
    exact = np.array([a == b and a != "" for a, b in zip(nt, nhh)], bool)
    li = corpus.leg_index
    sp_t = li.get_indexer(B.sponsor_bioguide_id.iloc[tc].fillna("?"))
    sp_h = li.get_indexer(B.sponsor_bioguide_id.iloc[hc].fillna("?"))
    cau = caucus_pit(corpus, k, H)
    a_s, b_s = sp_t[dst], sp_h[src]
    same_sp = (a_s >= 0) & (a_s == b_s)
    same_cau = (a_s >= 0) & (b_s >= 0) & (cau[np.maximum(a_s, 0)] == cau[np.maximum(b_s, 0)])
    lag = k - h_cong[src]
    same_type = btype[tc[dst]] == btype[hc[src]]
    eattr = np.column_stack([sim, exact, same_sp, same_cau, lag == 1, lag == 2, lag == 3, same_type]).astype(np.float32)
    if shuffle and len(dst):
        # degree-preserving: each tbill keeps its edge count and attributes, sources drawn uniformly (without
        # replacement) from the same-chamber W_k history bills
        rng = np.random.default_rng(10_000 + k)
        src = src.copy()
        for i in np.unique(dst):
            e = np.flatnonzero(dst == i)
            pool = pools[t_ch[i]]
            src[e] = pool[rng.choice(len(pool), size=len(e), replace=False)]
    o = np.lexsort((src, dst))
    dst, src, eattr = dst[o], src[o], eattr[o]
    # hbill -> leg incidence (3 channels), CSR over hbill
    il, ih, ic = [], [], []
    for c, rel in enumerate(INC_RELS):
        ei = graph[rel].edge_index.cpu().numpy()
        il.append(ei[0])
        ih.append(ei[1])
        ic.append(np.full(ei.shape[1], c))
    il, ih, ic = np.concatenate(il), np.concatenate(ih), np.concatenate(ic)
    oi = np.lexsort((ic, il, ih))
    dev = graph["leg"].x.device

    def T(a, dt=torch.long):
        return torch.as_tensor(np.ascontiguousarray(a), dtype=dt, device=dev)

    return dict(src_hbill=T(src), dst_tbill=T(dst), eattr=T(eattr, torch.float32), ptr=T(_csr_ptr(dst, nb)),
                inc_ptr=T(_csr_ptr(ih[oi], nh)), inc_leg=T(il[oi]), inc_ch=T(ic[oi]),
                same_chamber=t_ch[dst] == h_ch[src], has_pred=np.bincount(dst, minlength=nb) > 0,
                n_tbill=nb, n_hbill=nh, k=k, window=W, shuffle=bool(shuffle), names=LIN_EDGE_ATTRS)


def get_lineage(graph, ctx_key: tuple, K_lin: int = 3, tau: float = 0.5, max_exact: int = 5,
                shuffle: bool = False) -> dict:
    """Lineage of `graph`, cached on the graph object (graph._lin, or graph._lin_shuf for the shuffled ablation)
    and keyed by (context, K_lin, tau, max_exact). Built lazily for graphs that were not prepared (test Congress,
    perturbed graphs of checks.perturbation_test)."""
    if ctx_key is None or ctx_key not in _CTX:
        raise RuntimeError("lineage context missing: call model.prepare(data, congresses) first")
    attr = "_lin_shuf" if shuffle else "_lin"
    params = (ctx_key, int(K_lin), float(tau), int(max_exact), bool(shuffle))
    lin = getattr(graph, attr, None)
    stale = lin is not None and lin["ptr"].device != graph["leg"].x.device   # cached on CPU, graph moved to a GPU
    if lin is None or stale or lin.get("params") != params:
        lin = build_lineage(graph, _CTX[ctx_key], K_lin, tau, max_exact, shuffle)
        lin["params"] = params
        setattr(graph, attr, lin)
    return lin


def lineage_check(graph, shuffle: bool = False) -> dict:
    """Asserts on graph._lin (or _lin_shuf): every source is an hbill of W_k (Congress < k), every destination a
    tbill, same chamber, attributes finite with sim in [0, 1], the relation is not a graph edge type, no edge type
    has a tbill source, and no name matches FORBIDDEN_PATTERNS. Returns a one-line summary dict."""
    lin = getattr(graph, "_lin_shuf" if shuffle else "_lin", None)
    assert lin is not None, "graph has no lineage: run model.lineage(graph) first"
    src, dst, e = lin["src_hbill"], lin["dst_tbill"], lin["eattr"]
    nh, nb = int(graph["hbill"].num_nodes), int(graph["tbill"].num_nodes)
    assert lin["n_hbill"] == nh and lin["n_tbill"] == nb, "lineage built for another graph"
    if src.numel():
        assert int(src.min()) >= 0 and int(src.max()) < nh, "lineage source is not an hbill index"
        assert int(dst.min()) >= 0 and int(dst.max()) < nb, "lineage destination is not a tbill index"
        hc = graph["hbill"].congress[src].cpu().numpy()
        assert np.isin(hc, list(graph.window)).all() and (hc < int(graph.k)).all(), "lineage source outside W_k"
    assert bool(np.all(lin["same_chamber"])), "lineage edge across chambers"
    assert e.shape == (src.numel(), E_DIM) and bool(torch.isfinite(e).all()), "bad lineage attributes"
    assert bool(((e[:, 0] >= 0) & (e[:, 0] <= 1)).all()), "lineage sim outside [0, 1]"
    assert bool((lin["ptr"][1:] >= lin["ptr"][:-1]).all()) and int(lin["ptr"][-1]) == src.numel()
    assert bool((dst[1:] >= dst[:-1]).all()), "lineage edges not sorted by destination"
    assert LIN_REL_NAME not in graph.edge_types and LIN_REL_NAME not in EDGE_TYPES, "lineage must stay off EDGE_TYPES"
    for et in list(graph.edge_types) + list(EDGE_TYPES):
        assert et[0] != "tbill", f"edge type {et} has tbill as source"
    assert_allowed(list(lin["names"]) + list(LIN_PATH_NAMES) + list(LIN_XB_NAMES) + [LIN_REL_NAME[1]])
    assert not any(p in LIN_REL_NAME[1] for p in FORBIDDEN_PATTERNS)
    return dict(k=int(graph.k), edges=int(src.numel()), share_with_pred=float(lin["has_pred"].mean()))


# --- Shared tensor helpers ------------------------------------------------------------------------------
def edges_of(ptr: torch.Tensor, rows: torch.Tensor):
    """CSR gather: (edge ids, segment = position in rows, count per row) of the edges of `rows`."""
    rows = rows.long()
    start = ptr[rows]
    cnt = ptr[rows + 1] - start
    total = int(cnt.sum())
    seg = torch.repeat_interleave(torch.arange(len(rows), device=ptr.device), cnt)
    first = torch.cumsum(cnt, 0) - cnt
    eid = torch.repeat_interleave(start, cnt) + (torch.arange(total, device=ptr.device) - torch.repeat_interleave(first, cnt))
    return eid, seg, cnt


def path_counts(lin: dict, seg: torch.Tensor, src: torch.Tensor, alpha: torch.Tensor, cand: torch.Tensor,
                n: int, n_leg: int) -> torch.Tensor:
    """C [n, M, 3]: C[b, l, c] = sum_j alpha_bj A_j,l,c over the lineage edges (seg, src, alpha) of n bills, with
    A the hbill -> leg incidence of channel c (sponsor, original cosponsor, later cosponsor)."""
    M = int(cand.numel())
    eid2, seg2, _ = edges_of(lin["inc_ptr"], src)
    legs, ch = lin["inc_leg"][eid2], lin["inc_ch"][eid2]
    b, w = seg[seg2], alpha[seg2]
    pos = torch.full((int(n_leg),), -1, dtype=torch.long, device=cand.device)
    pos[cand.long()] = torch.arange(M, device=cand.device)
    p = pos[legs]
    ok = p >= 0
    flat = (b[ok] * M + p[ok]) * 3 + ch[ok]
    C = torch.zeros(n * M * 3, dtype=alpha.dtype, device=alpha.device).index_add(0, flat, w[ok])
    return C.view(n, M, 3)


def _path_gate() -> nn.Sequential:
    g = nn.Sequential(nn.Linear(3, 8), nn.ReLU(), nn.Linear(8, 1))
    nn.init.zeros_(g[2].weight)
    nn.init.zeros_(g[2].bias)
    return g


# --- LineageG3 --------------------------------------------------------------------------------------------
class _LinView:
    """emb["_lin"]: target-bill rows with their lineage read (h_b', seg, src, alpha). Eval mode precomputes every
    row once; training mode computes only the rows a part asks for (so mix_congresses mini-batches stay cheap)."""

    def __init__(self, model, graph, blocks, lin, precompute: bool):
        self.model, self.graph, self.blocks, self.lin = model, graph, blocks, lin
        self.n_leg = int(graph["leg"].num_nodes)
        self.full = None
        if precompute:
            rows = torch.arange(int(graph["tbill"].num_nodes), device=lin["ptr"].device)
            self.full = model._tbill_rows(graph, blocks, lin, rows)

    def rows(self, idx):
        idx = torch.as_tensor(idx, dtype=torch.long, device=self.lin["ptr"].device)
        if self.full is None:
            return self.model._tbill_rows(self.graph, self.blocks, self.lin, idx)
        h, _, _, alpha = self.full
        eid, seg, _ = edges_of(self.lin["ptr"], idx)
        return h[idx], seg, self.lin["src_hbill"][eid], alpha[eid]


class LineageG3(LightGCNFeat):
    """G3 LightGCN-feat whose target-bill state adds an attention read over the bill's own earlier versions."""

    def __init__(self, cfg, meta: dict):
        super().__init__(cfg, meta)
        dl = int(cfg.d_lin)
        self.K_lin, self.tau, self.max_exact = int(cfg.K_lin), float(cfg.tau), int(cfg.max_exact)
        self.shuffle, self.attn, self.d_lin = bool(cfg.shuffle), bool(cfg.attn), dl
        self.lin_enc = nn.Linear(int(meta["x_dims"]["hbill"]) + E_DIM, dl)
        self.lin_norm = nn.LayerNorm(dl)
        self.lin_msg = nn.Sequential(nn.Linear(dl + E_DIM, dl), nn.ReLU(), nn.Linear(dl, dl))
        self.lin_q = nn.Linear(int(cfg.d), dl, bias=False)
        self.lin_k = nn.Linear(dl, dl, bias=False)
        self.lin_we = nn.Linear(E_DIM, 1, bias=False)
        self.lin_sk = nn.Parameter(torch.zeros(dl))         # sentinel key ('no predecessor')
        self.lin_sv = nn.Parameter(torch.randn(dl) * 0.02)  # sentinel value
        self.lin_drop = nn.Dropout(float(cfg.dropout))
        self.lin_out = nn.Linear(dl, int(cfg.d))
        self.g_lin = _path_gate()
        self._ctx = None

    # --- lineage ---------------------------------------------------------------------------------------------
    def lineage(self, graph) -> dict:
        return get_lineage(graph, self._ctx, self.K_lin, self.tau, self.max_exact, self.shuffle)

    def prepare(self, data, congresses) -> None:
        """G3 diffusion plus the lineage edges of the prepared graphs (TF-IDF fitted on <= max(fit_congresses))."""
        super().prepare(data, congresses)
        self._ctx = lineage_context(data.corpus, max(data.fit_congresses))
        for k in congresses:
            self.lineage(data.graphs[k])

    def _read(self, graph, lin, h0, rows):
        """Attention over predecessors + sentinel: (r [n, d_lin], seg, src, alpha) for target rows `rows`."""
        eid, seg, cnt = edges_of(lin["ptr"], rows)
        n = int(rows.numel())
        src, e = lin["src_hbill"][eid], lin["eattr"][eid]
        enc = F.relu(self.lin_norm(self.lin_enc(torch.cat([graph["hbill"].x[src], e], 1))))
        m = self.lin_msg(torch.cat([enc, e], 1))
        if self.attn:
            scale = 1.0 / math.sqrt(self.d_lin)
            q = self.lin_q(h0)
            logit = (q[seg] * self.lin_k(m)).sum(1) * scale + self.lin_we(e).squeeze(-1)
            ls = (q @ self.lin_sk) * scale
            mx = ls.detach().scatter_reduce(0, seg, logit.detach(), reduce="amax", include_self=True)
            ex, es = torch.exp(logit - mx[seg]), torch.exp(ls - mx)
            Z = es.index_add(0, seg, ex)
            alpha, a_s = ex / Z[seg], es / Z
        else:
            alpha = 1.0 / cnt[seg].clamp(min=1).to(m.dtype)
            a_s = (cnt == 0).to(m.dtype)
        r = a_s.unsqueeze(1) * self.lin_sv.unsqueeze(0)
        r = r.index_add(0, seg, alpha.unsqueeze(1) * m)
        return r, seg, src, alpha

    def _tbill_rows(self, graph, blocks, lin, idx):
        h0 = self._h0("tbill", graph, idx)
        bl = [b[idx] for b in blocks["tbill"]]
        h = self.mix["tbill"](h0, bl)
        r, seg, src, alpha = self._read(graph, lin, h0, idx)
        return h + self.lin_out(self.lin_drop(r)), seg, src, alpha

    def _encode_tbill(self, graph, blocks, idx=None) -> torch.Tensor:
        """G3 target-bill state plus the lineage read h_b' = h_b + Linear(r_b)."""
        lin = self.lineage(graph)
        if idx is None:
            idx = torch.arange(int(graph["tbill"].num_nodes), device=lin["ptr"].device)
        return self._tbill_rows(graph, blocks, lin, torch.as_tensor(idx, dtype=torch.long))[0]

    def forward(self, graph) -> dict:
        bl = self.blocks(graph)
        lin = self.lineage(graph)
        out = {t: self.mix[t](self._h0(t, graph), bl[t]) for t in ("leg", "comm")}
        view = _LinView(self, graph, bl, lin, precompute=not self.training)
        nb = int(graph["tbill"].num_nodes)
        out["tbill"] = LazyRows(lambda idx: view.rows(idx)[0], nb, self.d) if self.training else view.full[0]
        out["_lin"] = view
        return out

    def score_t1(self, emb: dict, part) -> torch.Tensor:
        view = emb["_lin"]
        h_b, seg, src, alpha = view.rows(part.tb)
        s = self.link(h_b, gather_sponsor(emb["leg"], part.sp), emb["leg"][part.cand], part.phi)
        C = path_counts(view.lin, seg, src, alpha, part.cand, int(part.tb.numel()), view.n_leg)
        return s + self.g_lin(torch.log1p(C)).squeeze(-1)

    def score_t2(self, emb: dict, part) -> torch.Tensor:
        h_b = emb["_lin"].rows(part.tb)[0]
        return self.node(h_b, gather_sponsor(emb["leg"], part.sp), part.xb)


# --- Ablation b: PairMLP + plain lineage counts -------------------------------------------------------------
class LineageCountsMLP(GraphModel):
    """PairMLP (no message passing) plus g_lin(log1p(uniform-alpha lineage incidence counts)) in the Task-1 score and
    [lineage-mean standardised adv_label, has-predecessor flag] as two extra x_b columns of the Task-2 NodeHead."""

    def __init__(self, cfg, meta: dict):
        super().__init__(cfg, meta)
        self.node = NodeHead(int(cfg.d), int(meta["xb_dim"]) + len(LIN_XB_NAMES), 128, float(cfg.dropout))
        self.g_lin = _path_gate()
        self.K_lin, self.tau, self.max_exact, self.shuffle = int(cfg.K_lin), float(cfg.tau), int(cfg.max_exact), bool(cfg.shuffle)
        self._ctx = None

    def lineage(self, graph) -> dict:
        return get_lineage(graph, self._ctx, self.K_lin, self.tau, self.max_exact, self.shuffle)

    def prepare(self, data, congresses) -> None:
        self._ctx = lineage_context(data.corpus, max(data.fit_congresses))
        for k in congresses:
            self.lineage(data.graphs[k])

    def forward(self, graph) -> dict:
        emb = super().forward(graph)
        emb["_lin"] = (graph, self.lineage(graph))
        return emb

    def score_t1(self, emb: dict, part) -> torch.Tensor:
        graph, lin = emb["_lin"]
        tb = part.tb.long()
        eid, seg, cnt = edges_of(lin["ptr"], tb)
        alpha = 1.0 / cnt[seg].clamp(min=1).to(torch.float32)
        C = path_counts(lin, seg, lin["src_hbill"][eid], alpha, part.cand, int(tb.numel()), int(graph["leg"].num_nodes))
        return super().score_t1(emb, part) + self.g_lin(torch.log1p(C)).squeeze(-1)

    def score_t2(self, emb: dict, part) -> torch.Tensor:
        graph, lin = emb["_lin"]
        tb = part.tb.long()
        eid, seg, cnt = edges_of(lin["ptr"], tb)
        ia = list(graph.feature_names["hbill"]).index("adv_label")
        v = graph["hbill"].x[lin["src_hbill"][eid], ia]
        mean = torch.zeros(int(tb.numel()), dtype=v.dtype, device=v.device).index_add(0, seg, v) / cnt.clamp(min=1).to(v.dtype)
        extra = torch.stack([mean, (cnt > 0).to(v.dtype)], 1)
        return self.node(emb["tbill"][tb], gather_sponsor(emb["leg"], part.sp), torch.cat([part.xb, extra], 1))


# --- Notebook helpers ----------------------------------------------------------------------------------------
def run_seeds(name: str, task: str, cfg, corpus, seeds, fold: int = 117, protocol: str = "stream") -> tuple[list, dict]:
    """train.run_model per seed (validation fit 109..115 -> E* -> refit 109..116 -> test 117), the same protocol as
    train.run_models. Returns (EvalResults [val, test, ...], {seed: run dict with fit_val / fit_test models})."""
    from baselines import train
    from baselines.evaluate import auroc
    res, runs = [], {}
    for s in seeds:
        r = train.run_model(name, task, fold, cfg, corpus, 0, protocol, seed=s, log=None, keep_scores=True)
        res += [r["val"], r["test"]]
        runs[s] = r
        tm = r["test"].per_bill[:, 1].mean() if task == "t1" else auroc(r["test"].scores, r["test"].rows.y.to_numpy())
        print(f"{name} {task} seed {s}: E* = {r['fit_val'].best_epoch}, val {r['fit_val'].val_metric:.4f}, "
              f"test {tm:.4f}, {r['val'].runtime_s:.0f}s")
    return res, runs


def describe_lineage(data, congresses, K_lin: int = 3, tau: float = 0.5, max_exact: int = 5) -> pd.DataFrame:
    """Descriptive lineage statistics per Congress of a FoldData (no labels): share of target bills with >= 1
    lineage edge, with an exact title match, edges per bill (among bills with a predecessor), mean sim, share of
    edges with the same sponsor."""
    key = lineage_context(data.corpus, max(data.fit_congresses))
    rows = []
    for k in congresses:
        g = data.graphs[k]
        lin = get_lineage(g, key, K_lin, tau, max_exact, False)
        lineage_check(g)
        e = lin["eattr"].cpu().numpy()
        dst = lin["dst_tbill"].cpu().numpy()
        nb = lin["n_tbill"]
        ex = np.bincount(dst[e[:, 1] > 0], minlength=nb) > 0 if len(dst) else np.zeros(nb, bool)
        hp = lin["has_pred"]
        rows.append(dict(congress=k, tbills=nb, share_with_pred=hp.mean(), share_exact=ex.mean(),
                         edges_per_pred_bill=len(dst) / max(hp.sum(), 1), mean_sim=e[:, 0].mean() if len(e) else np.nan,
                         share_same_sponsor=e[:, 2].mean() if len(e) else np.nan,
                         share_lag1=e[:, 4].mean() if len(e) else np.nan))
    return pd.DataFrame(rows).set_index("congress")


def has_pred_split(results: list, data, k: int = 117) -> pd.DataFrame:
    """Test metrics split by has-predecessor vs not (descriptive), per model and seed."""
    key = lineage_context(data.corpus, max(data.fit_congresses))
    lin = get_lineage(data.graphs[k], key)
    tpos = data.tpos[k]
    out = []
    for r in results:
        if r.role != "test" or r.fold != k:
            continue
        hp = lin["has_pred"][tpos.get_indexer(r.codes)]
        for grp, m in (("has_pred", hp), ("no_pred", ~hp)):
            row = dict(task=r.task, model=r.model, seed=r.seed, group=grp, n=int(m.sum()))
            if r.task == "t1":
                row.update({"Recall@20": float(r.per_bill[m, 1].mean()), "NDCG@20": float(r.per_bill[m, 2].mean())})
            else:
                y = r.rows.y.to_numpy()[m]
                auc, ap, rate = auc_ap(r.scores[m], y, np.ones((1, int(m.sum()))))
                row.update(dict(AUROC=float(auc[0]), AP=float(ap[0]), pos_rate=float(rate[0])))
            out.append(row)
    df = pd.DataFrame(out)
    if df.empty:
        return df
    return df.groupby(["task", "model", "group"]).mean(numeric_only=True).drop(columns="seed").round(4)


def reference_new_hits(path: Path | None = None) -> pd.DataFrame:
    """New-legislator Hit@20 of the cached reference run, parsed from its 80_compare stdout (Task 1, stream)."""
    path = Path(path or REFERENCE_DIR / "80_compare.stdout.txt")
    if not path.exists():
        return pd.DataFrame()
    pat = re.compile(r"^\s*\d+\s+(\d+)\s+(\d+)\s+(\w+)\s+(.+?)\s+(NaN|\d+\.\d+)\s+(\d+\.\d+)\s+(\d+)\s+(\d+\.\d+)\s+(\d+\.\d+)\s*$")
    rows, on = [], False
    for line in path.read_text().splitlines():
        if line.startswith("Hit@20 on positives from new legislators"):
            on = True
            continue
        if on and not line.strip():
            break
        mt = pat.match(line) if on else None
        if mt:
            rows.append(dict(fold=int(mt[1]), protocol=mt[3], model=mt[4].strip(),
                             seed=np.nan if mt[5] == "NaN" else int(float(mt[5])), new_hit20=float(mt[6]),
                             returning_hit20=float(mt[8])))
    return pd.DataFrame(rows)


def new_hits_table(results: list, display: dict) -> pd.DataFrame:
    """Seed-mean new / returning legislator Hit@20 (test 117, stream) of new results next to the reference."""
    rows = []
    for r in results:
        nh = (r.extra or {}).get("new_hits")
        if r.task == "t1" and r.role == "test" and nh:
            rows.append(dict(protocol=r.protocol, model=display.get(r.model, r.model), seed=r.seed,
                             new_hit20=nh["new"]["hit_rate"], returning_hit20=nh["returning"]["hit_rate"]))
    df = pd.concat([reference_new_hits(), pd.DataFrame(rows)], ignore_index=True)
    if df.empty:
        return df
    df = df[df.protocol == "stream"]
    return (df.groupby("model")[["new_hit20", "returning_hit20"]].agg(["mean", "std"]).round(4)
            .sort_values(("new_hit20", "mean"), ascending=False))


LEARNED_BASELINES = ("pair_mlp", "hetero_sage", "rgcn", "lightgcn", "TabGBDT", "TabLogReg")


def verdict(df: pd.DataFrame, task: str, model: str, fold: int = 117, baselines=LEARNED_BASELINES) -> dict:
    """Seed means +- sd (val, test) of `model` vs the best learned baseline (by VALIDATION mean) and vs G3; the
    decision is PROMISING only if the validation mean beats the best learned baseline by more than D_TOL[task]."""
    main = "Recall@20" if task == "t1" else "AUROC"
    d = df[(df.task == task) & (df.fold == fold) & (df.t0 == 0) & (df.metric == main)]
    if task == "t1":
        d = d[d.protocol == "stream"]

    def stats(name):
        out = {}
        for role in ("val", "test"):
            x = d[(d.model == name) & (d.role == role)].value
            out[role] = (float(x.mean()), float(x.std()) if len(x) > 1 else float("nan"), int(len(x)))
        return out

    base = {b: stats(b) for b in baselines if ((d.model == b) & (d.role == "val")).any()}
    best = max(base, key=lambda b: base[b]["val"][0])
    m = stats(model)
    tol = bconfig.D_TOL[task]
    gain = m["val"][0] - base[best]["val"][0]
    g3 = base.get("lightgcn")
    return dict(task=task, metric=main, model=model, val=m["val"], test=m["test"], best_baseline=best,
                best_val=base[best]["val"], best_test=base[best]["test"], val_gain=gain,
                test_diff=m["test"][0] - base[best]["test"][0],
                val_gain_vs_g3=(m["val"][0] - g3["val"][0]) if g3 else float("nan"),
                test_diff_vs_g3=(m["test"][0] - g3["test"][0]) if g3 else float("nan"),
                tol=tol, decision="PROMISING" if gain > tol else "NOT BETTER")


def print_verdict(v: dict) -> None:
    def f(t):
        return f"{t[0]:.4f} +- {t[1]:.4f} (n={t[2]})"
    print(f"[{v['task']} {v['metric']}] {v['model']}: val {f(v['val'])} | test {f(v['test'])}")
    print(f"    best learned baseline (by val) {v['best_baseline']}: val {f(v['best_val'])} | test {f(v['best_test'])}")
    print(f"    val gain {v['val_gain']:+.4f} (tol {v['tol']}), test diff {v['test_diff']:+.4f}; "
          f"vs G3: val {v['val_gain_vs_g3']:+.4f}, test {v['test_diff_vs_g3']:+.4f}  ->  {v['decision']}")
