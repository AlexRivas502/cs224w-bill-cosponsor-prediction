"""Idea 07, GraphGym design space: a controlled random search over a generalised heterogeneous GNN (GymHGNN).

What it is. GraphGym (You, Ying & Leskovec, "Design Space for Graph Neural Networks", NeurIPS 2020) describes a GNN
by a few design dimensions and studies them with a CONTROLLED RANDOM SEARCH: sample random base designs, change one
dimension at a time with every other dimension held at the base value, rank the values inside each (base,
dimension) group, and report the distribution of ranks per value. Their findings: batch norm helps, dropout 0 is
often best (GNNs tend to underfit), PReLU and sum aggregation win on average, skip connections help, and depth /
pre / post layers depend on the task. Tasks that rely on node features prefer other designs than tasks that rely
on structure. Our earlier tuning never tried sum / max aggregation, batch norm, dropout 0, PReLU / swish,
pre / post-process layers or skip-cat.

Model (`GymHGNN`, a GraphModel subclass that overrides message passing and the heads only):
- pre-process: the shared TypeEncoder, then (pre - 1) per-type Linear -> norm -> dropout -> act layers;
- L message-passing layers. Each is HeteroConv({relation: SAGEConv((w, w), d, aggr)}, sum across relations), then,
  in GraphGym order, m = conv(h) -> norm -> dropout -> act per destination type, and the connectivity
  stack (h = m), skip-sum (h = h + m) or skip-cat (h = [h ; m], so widths grow and the next SAGEConv input follows;
  a final Linear maps leg / tbill back to d before the heads). The last layer only computes relations into leg /
  tbill (the heads never read hbill / comm states), as in HeteroSAGE. DropEdge 0.1 on history edges, training only;
- norm none / LayerNorm / BatchNorm1d (per node type per layer, running statistics, momentum 0.1). At eval BN uses
  the running statistics of the supervision Congresses, never the batch statistics of the evaluation Congress
  (those would pool all of Congress k's target bills, which is transductive);
- act relu / PReLU(d) per type per layer / swish (SiLU); aggr mean / max / sum inside each relation;
- post-process: NodeHead hidden layers = post (width 128), LinkHead q tower [2d, d x post, tower] and k tower
  [d, d x (post - 1), tower]. The pair MLP g(phi) is unchanged. post = 1 with relu gives the shared heads exactly.
- Task 1 only: the a-priori lineage-count channel of idea 02 (lineage_memory.path_counts with uniform alpha over the
  predecessors, K_lin = 3, tau = 0.5, max_exact = 5, TF-IDF fitted on Congresses <= max(fit_congresses)), scored by a
  zero-initialised g_lin(log1p(C)) added to the LinkHead score. Without it no design could plausibly reach the
  lineage_g3 reference. Task 2 has no lineage (one change at a time against R-GCN).
GraphGym matches parameter budgets: for every design d is chosen from {32, 48, ..., 256} so that the parameter count
is closest to FROZEN HeteroSAGE's for the task and never above 1.10x.

Why it stays leak-free. Only graphs.EDGE_TYPES are used (no tbill source; asserted in the constructor), so a target
bill reads only its own incoming edges and cannot change any other state. BatchNorm uses running statistics at
eval, so a bill's score does not depend on any other evaluation bill (unit-tested below and by the perturbation
test). The lineage channel reads history bills of W_k only (lineage_memory.lineage_check). No new feature is added.

Selection discipline. Screening uses the validation fit of fold 117 only (fit 109-115, early stopping and ranking
on val 116, seed 100). It never refits, never touches 117 / 118, and never calls train.run_search / train._val_score
(for Task 2 they average 114-116 and would consume val 115, the confirmation Congress of notebook 08).
"""
from __future__ import annotations

import copy
import dataclasses
import gc
import hashlib
import json
import math
import os
import re
import resource
import struct
import sys
import threading
import time
import warnings
import zlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import HeteroConv, SAGEConv

from baselines import config as bconfig
from baselines import report as breport
from baselines import train as btrain
from baselines.config import HeteroSAGEConfig, fold_plan
from baselines.evaluate import auroc
from baselines.features import assert_allowed, phi_columns
from baselines.graphs import EDGE_TYPES, NODE_TYPES
from baselines.models.heads import GraphModel, NodeHead
from baselines.models.hetero_sage import HIST_EDGE_TYPES, OUTPUT_TYPES, HeteroSAGE, drop_edges

import improvements.lineage_memory as LM

# --- Search space and pre-registered constants -------------------------------------------------------------
MODEL_NAME = "gym_hgnn"
DISPLAY_NAME = "GymHGNN"
SPACE: dict[str, tuple] = {
    "norm": ("none", "layer", "batch"),
    "dropout": (0.0, 0.3, 0.6),
    "act": ("relu", "prelu", "swish"),
    "aggr": ("mean", "max", "sum"),
    "layers": (1, 2, 3, 4),
    "pre": (1, 2, 3),
    "post": (1, 2, 3),
    "conn": ("stack", "skip-sum", "skip-cat"),
    "lr": (1e-3, 3e-3, 1e-2),
}
DIMS = tuple(SPACE)
RUNS_PER_BASE = 1 + sum(len(v) - 1 for v in SPACE.values())          # 20
GYM_REF = dict(norm="layer", dropout=0.2, act="relu", aggr="mean", layers=2, pre=1, post=1, conn="skip-sum", lr=3e-3)
HEAVIEST = dict(norm="batch", dropout=0.3, act="prelu", aggr="sum", layers=4, pre=3, post=3, conn="skip-cat", lr=3e-3)
D_GRID = tuple(range(32, 257, 16))
PARAM_CAP = 1.10
SCREEN_SEED = 100
PLAN_SEEDS = {"t1": 2027, "t2": 2026}
N_BASE = {"t1": 5, "t2": 6}
N_BASE_MIN = 2                  # cut from 4 (2026-12-04): the measured ~190 s per run made 4+ bases a 10 h search
TIE_EPS = {"t1": 0.0025, "t2": 0.005}       # D_TOL / 2, about one single-seed sd
MEM_LIMIT_GB = 16.0
MEM_SAFETY = 1.25
FOLD = 117
LIN_KW = dict(K_lin=3, tau=0.5, max_exact=5)
DEPTH_PROBE_L = (6, 8)
EST_RUN_S = {"t1": 120.0, "t2": 75.0}       # spec estimate, used until measured runs exist
METRIC = {"t1": "Recall@20", "t2": "AUROC"}
PROTOCOL = {"t1": "stream", "t2": "plain"}
REPO = Path(__file__).resolve().parents[2]
OUT_DIR = REPO / "notebooks" / "improvements" / "results" / "graphgym_design"
REFERENCE_DIR = REPO / "notebooks" / "baselines_results" / "reference_fold117_3seeds"
FINALIST_NAMES = ("gym_ref", "gym_f1", "gym_f2")

assert all(et[0] != "tbill" for et in EDGE_TYPES), "graphs.EDGE_TYPES has a tbill source"
assert {et[2] for et in EDGE_TYPES} == set(NODE_TYPES), "every node type must be a destination (skip-cat widths)"
assert RUNS_PER_BASE == 20


# --- Config ---------------------------------------------------------------------------------------------
@dataclass
class GymConfig(HeteroSAGEConfig):
    """GymHGNN: HeteroSAGEConfig fields (d, layers = L, dropout, drop_edge 0.1, aggr, heads) plus the GraphGym
    dimensions norm / act / pre / post / conn and the Task-1 lineage-count channel."""
    norm: str = "layer"
    act: str = "relu"
    pre: int = 1
    post: int = 1
    conn: str = "skip-sum"
    lineage: bool = False
    K_lin: int = 3
    tau: float = 0.5
    max_exact: int = 5


def canon(design: dict) -> dict:
    """Canonical design dict over DIMS (typed, fixed order); used for keys, configs and JSON."""
    out = {}
    for k in DIMS:
        v = design[k]
        if k in ("dropout", "lr"):
            out[k] = float(v)
        elif k in ("layers", "pre", "post"):
            out[k] = int(v)
        else:
            out[k] = str(v)
    return out


def design_str(design: dict) -> str:
    """Short readable design label."""
    d = canon(design)
    return (f"{d['norm']}/do{d['dropout']:g}/{d['act']}/{d['aggr']}/L{d['layers']}/pre{d['pre']}/post{d['post']}/"
            f"{d['conn']}/lr{d['lr']:g}")


def run_key(task: str, design: dict, seed: int, fold: int) -> str:
    """sha1(task, design, seed, fold): the resumability key of one run."""
    blob = json.dumps(dict(task=task, design=canon(design), seed=int(seed), fold=int(fold)), sort_keys=True)
    return hashlib.sha1(blob.encode()).hexdigest()


def run_sig(task: str, design: dict, d, params) -> str:
    """sha1 of what a run depends on beyond its key: width d and parameter count under the current code and budget,
    the full GymConfig and TrainConfig, the lineage settings. A logged run whose `sig` differs is stale (the model
    code, the budget or a FROZEN train setting changed since it ran) and is re-run instead of reused."""
    ds = canon(design)
    blob = dict(task=task, design=ds, d=d, params=params, cap=PARAM_CAP, lin=LIN_KW,
                model=bconfig.config_dict(gym_config(ds, int(d), task)) if d is not None else None,
                train=bconfig.config_dict(gym_train(ds, task)))
    return hashlib.sha1(json.dumps(blob, sort_keys=True, default=str).encode()).hexdigest()


def gym_config(design: dict, d: int, task: str, tuned_on: tuple = ()) -> GymConfig:
    """GymConfig of a design at width d (lineage channel on for Task 1 only)."""
    ds = canon(design)
    return GymConfig(d=int(d), layers=ds["layers"], dropout=ds["dropout"], aggr=ds["aggr"], norm=ds["norm"],
                     act=ds["act"], pre=ds["pre"], post=ds["post"], conn=ds["conn"], lineage=(task == "t1"),
                     drop_edge=0.1, tuned_on=tuple(tuned_on), **LIN_KW)


def gym_train(design: dict, task: str) -> bconfig.TrainConfig:
    """FROZEN hetero_sage TrainConfig of the task with lr = design lr (AdamW, wd 1e-4, warmup + cosine, clip 1,
    t1 batch 1024 / 20 epochs / patience 4 / val_smooth 3, t2 2048 / 30 / 6 / 3, mix_congresses False)."""
    _, t = bconfig.model_config("hetero_sage", task, "frozen")
    assert not t.mix_congresses and t.sup_half_life is None
    return dataclasses.replace(t, lr=float(canon(design)["lr"]))


# --- Building blocks -----------------------------------------------------------------------------------
def make_act(name: str, width: int) -> nn.Module:
    """relu | prelu (one slope per channel) | swish (SiLU)."""
    if name == "relu":
        return nn.ReLU()
    if name == "prelu":
        return nn.PReLU(int(width))
    if name == "swish":
        return nn.SiLU()
    raise ValueError(f"unknown activation {name!r}")


def make_norm(name: str, width: int) -> nn.Module:
    """none | layer (LayerNorm) | batch (BatchNorm1d with running statistics, momentum 0.1)."""
    if name == "none":
        return nn.Identity()
    if name == "layer":
        return nn.LayerNorm(int(width))
    if name == "batch":
        return nn.BatchNorm1d(int(width), momentum=0.1, track_running_stats=True)
    raise ValueError(f"unknown norm {name!r}")


def head_mlp(dims: list[int], act: str, dropout: float = 0.0) -> nn.Sequential:
    """Linear-act(-Dropout) stack (no activation after the last Linear); relu reproduces heads.mlp exactly."""
    layers: list[nn.Module] = []
    for i in range(len(dims) - 1):
        layers.append(nn.Linear(dims[i], dims[i + 1]))
        if i < len(dims) - 2:
            layers.append(make_act(act, dims[i + 1]))
            if dropout:
                layers.append(nn.Dropout(dropout))
    return nn.Sequential(*layers)


class GymHGNN(GraphModel):
    """GraphGym-generalised heterogeneous GraphSAGE (see the module docstring)."""

    def __init__(self, cfg, meta: dict):
        super().__init__(cfg, meta)
        d, L = int(cfg.d), int(cfg.layers)
        norm, act, conn = str(cfg.norm), str(cfg.act), str(cfg.conn)
        pre, post = int(cfg.pre), int(cfg.post)
        if norm not in SPACE["norm"] or act not in SPACE["act"] or conn not in SPACE["conn"]:
            raise ValueError(f"bad design norm={norm} act={act} conn={conn}")
        if cfg.aggr not in SPACE["aggr"] or L < 1 or pre < 1 or post < 1:
            raise ValueError(f"bad design aggr={cfg.aggr} L={L} pre={pre} post={post}")
        for et in EDGE_TYPES:
            assert et[0] != "tbill", f"edge type {et} has a tbill source"
        self.d, self.L, self.norm_kind, self.act_kind, self.conn = d, L, norm, act, conn
        self.p = float(cfg.dropout)
        self.drop_edge = float(getattr(cfg, "drop_edge", 0.0))
        # heads: post-process layers (the pair MLP g(phi) is kept as built by GraphModel)
        tower = int(cfg.tower)
        self.link.q = head_mlp([2 * d] + [d] * post + [tower], act, self.p)
        self.link.k = head_mlp([d] + [d] * (post - 1) + [tower], act, 0.0)
        self.node = NodeHead(d, int(meta["xb_dim"]), 128, self.p)
        self.node.net = head_mlp([2 * d + int(meta["xb_dim"])] + [128] * post + [1], act, self.p)
        # pre-process layers beyond the shared TypeEncoder
        self.pre = nn.ModuleList([
            nn.ModuleDict({t: nn.Sequential(nn.Linear(d, d), make_norm(norm, d), nn.Dropout(self.p), make_act(act, d))
                           for t in NODE_TYPES}) for _ in range(pre - 1)])
        # message-passing layers
        self.layer_rels, self.in_widths = [], []
        convs, norms, acts = [], [], []
        w = d
        for i in range(L):
            rels = EDGE_TYPES if i < L - 1 else tuple(et for et in EDGE_TYPES if et[2] in OUTPUT_TYPES)
            self.layer_rels.append(tuple(rels))
            self.in_widths.append(w)
            with warnings.catch_warnings():   # last layer: hbill / comm are intentionally not destinations
                warnings.filterwarnings("ignore", message="There exist node types")
                convs.append(HeteroConv({et: SAGEConv((w, w), d, aggr=str(cfg.aggr), root_weight=True) for et in rels},
                                        aggr="sum"))
            dst = sorted({et[2] for et in rels})
            norms.append(nn.ModuleDict({t: make_norm(norm, d) for t in dst}))
            acts.append(nn.ModuleDict({t: make_act(act, d) for t in dst}))
            w = w + d if conn == "skip-cat" else d
        self.out_width = w
        self.convs, self.norms, self.acts = nn.ModuleList(convs), nn.ModuleList(norms), nn.ModuleList(acts)
        self.proj = nn.ModuleDict({t: nn.Linear(w, d) for t in OUTPUT_TYPES}) if conn == "skip-cat" else None
        # Task-1 lineage-count channel (idea 02, a priori)
        self.use_lin = bool(getattr(cfg, "lineage", False))
        if self.use_lin:
            self.g_lin = LM._path_gate()
            self.K_lin, self.tau, self.max_exact = int(cfg.K_lin), float(cfg.tau), int(cfg.max_exact)
        self._ctx = None

    # --- lineage ---------------------------------------------------------------------------------------------
    def lineage(self, graph) -> dict:
        return LM.get_lineage(graph, self._ctx, self.K_lin, self.tau, self.max_exact, False)

    def prepare(self, data, congresses) -> None:
        """Task 1: lineage edges of the prepared graphs (TF-IDF fitted on <= max(fit_congresses)); else nothing."""
        if not self.use_lin:
            return
        self._ctx = LM.lineage_context(data.corpus, max(data.fit_congresses))
        for k in congresses:
            self.lineage(data.graphs[k])

    # --- message passing ---------------------------------------------------------------------------------------
    def edge_dict(self, graph, rels) -> dict:
        """Edge indices of `rels`, DropEdge on history (and reverse) edges in training mode only."""
        out = {}
        for et in rels:
            ei = graph[et].edge_index
            if self.training and et in HIST_EDGE_TYPES:
                ei = drop_edges(ei, self.drop_edge)
            out[et] = ei
        return out

    def message_passing(self, h: dict, graph) -> dict:
        for layer in self.pre:
            h = {t: layer[t](x) for t, x in h.items()}
        for conv, norm, act, rels in zip(self.convs, self.norms, self.acts, self.layer_rels):
            m = conv(h, self.edge_dict(graph, rels))
            new = dict(h)
            for t, mt in m.items():
                mt = act[t](F.dropout(norm[t](mt), self.p, self.training))
                if self.conn == "stack":
                    new[t] = mt
                elif self.conn == "skip-sum":
                    new[t] = h[t] + mt
                else:
                    new[t] = torch.cat([h[t], mt], 1)
            h = new
        if self.proj is not None:
            h = dict(h)
            for t in OUTPUT_TYPES:
                h[t] = self.proj[t](h[t])
        return h

    def forward(self, graph) -> dict:
        emb = super().forward(graph)
        if self.use_lin:
            emb["_lin"] = (graph, self.lineage(graph))
        return emb

    def score_t1(self, emb: dict, part) -> torch.Tensor:
        s = super().score_t1(emb, part)
        if not self.use_lin:
            return s
        graph, lin = emb["_lin"]
        tb = part.tb.long()
        eid, seg, cnt = LM.edges_of(lin["ptr"], tb)
        alpha = 1.0 / cnt[seg].clamp(min=1).to(torch.float32)
        C = LM.path_counts(lin, seg, lin["src_hbill"][eid], alpha, part.cand, int(tb.numel()),
                           int(graph["leg"].num_nodes))
        return s + self.g_lin(torch.log1p(C)).squeeze(-1)


# --- Registration (notebooks 07 and 08) ------------------------------------------------------------------
def register(models_mod, config_mod, entries: dict | None = None) -> None:
    """Register GymHGNN under MODEL_NAME (gym_ref entries in APRIORI / FROZEN) and, optionally, finalist entries
    {(name, task): dict(model=GymConfig, train=TrainConfig)} under their own names (all with class GymHGNN)."""
    models_mod.REGISTRY[MODEL_NAME] = ("improvements.graphgym_design", "GymHGNN")
    models_mod.DISPLAY[MODEL_NAME] = DISPLAY_NAME
    config_mod.MODEL_CFG_CLASS[MODEL_NAME] = GymConfig
    for task in ("t1", "t2"):
        e = dict(model=gym_config(GYM_REF, 128, task), train=gym_train(GYM_REF, task))
        config_mod.APRIORI[(MODEL_NAME, task)] = e
        config_mod.FROZEN[(MODEL_NAME, task)] = copy.deepcopy(e)
    for (name, task), e in (entries or {}).items():
        models_mod.REGISTRY[name] = ("improvements.graphgym_design", "GymHGNN")
        models_mod.DISPLAY[name] = {"gym_ref": "GymHGNN gym_ref", "gym_f1": "GymHGNN F1 (consensus)",
                                    "gym_f2": "GymHGNN F2 (best screened)"}.get(name, f"GymHGNN {name}")
        config_mod.MODEL_CFG_CLASS[name] = GymConfig
        config_mod.APRIORI[(name, task)] = copy.deepcopy(e)
        config_mod.FROZEN[(name, task)] = copy.deepcopy(e)


def finalist_entries(path: Path | None = None, tasks=("t1", "t2")) -> dict:
    """{(name, task): dict(model=GymConfig (d from finalists.json, tuned_on), train=TrainConfig)} for every finalist
    in finalists.json that was not dropped. Names: gym_ref, gym_f1, gym_f2."""
    fin = json.loads(Path(path or OUT_DIR / "finalists.json").read_text())
    out = {}
    for task in tasks:
        for f in fin["tasks"].get(task, {}).get("finalists", []):
            if f.get("dropped"):
                continue
            out[(f["name"], task)] = dict(model=gym_config(f["design"], f["d"], task, tuple(f["tuned_on"])),
                                          train=gym_train(f["design"], task))
    return out


# --- Parameter budget -------------------------------------------------------------------------------------
def task_meta(data, task: str) -> dict:
    """The meta dict train.fit passes to the model for `task` (phi_dim of the task protocol)."""
    prot = PROTOCOL[task]
    return dict(data.meta, phi_dim=len(phi_columns(prot)), task=task, protocol=prot)


def _n_params(module: nn.Module) -> int:
    return int(sum(p.numel() for p in module.parameters()))


def reference_params(meta: dict, task: str) -> int:
    """Parameter count of FROZEN HeteroSAGE (G1) for the task: the budget every design is matched to."""
    mcfg, _ = bconfig.model_config("hetero_sage", task, "frozen")
    with torch.device("meta"):
        return _n_params(HeteroSAGE(mcfg, meta))


_PCACHE: dict = {}


def count_params(design: dict, d: int, meta: dict, task: str) -> int:
    """Exact parameter count of GymHGNN for a design at width d (built on the meta device, no memory)."""
    ds = canon(design)
    sig = (task, json.dumps({k: v for k, v in ds.items() if k not in ("dropout", "lr")}, sort_keys=True), int(d),
           json.dumps({k: v for k, v in meta.items() if k in ("x_dims", "n_states", "n_comm", "xb_dim", "phi_dim")},
                      sort_keys=True, default=str))
    if sig not in _PCACHE:
        with torch.device("meta"):
            _PCACHE[sig] = _n_params(GymHGNN(gym_config(ds, d, task), meta))
    return _PCACHE[sig]


def solve_d(design: dict, meta: dict, ref_params: int, task: str) -> tuple[int | None, int | None]:
    """(d, params): d in D_GRID with params closest to ref_params and params <= PARAM_CAP x ref_params;
    (None, params at d = 32) if even d = 32 is over the cap."""
    best = None
    cap = PARAM_CAP * ref_params
    for d in D_GRID:
        p = count_params(design, d, meta, task)
        if p > cap:
            break                                        # params grow with d
        if best is None or abs(p - ref_params) < abs(best[1] - ref_params):
            best = (d, p)
    if best is None:
        return None, count_params(design, D_GRID[0], meta, task)
    return best


# --- Memory ----------------------------------------------------------------------------------------------
def _rss_bytes() -> int | None:
    try:
        import psutil
        return int(psutil.Process().memory_info().rss)
    except Exception:  # noqa: BLE001
        return None


def _maxrss_bytes() -> int:
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(r if sys.platform == "darwin" else r * 1024)


def total_ram_gb() -> float:
    try:
        import psutil
        return psutil.virtual_memory().total / 1e9
    except Exception:  # noqa: BLE001
        return float("nan")


class RSSSampler:
    """Background thread that samples the process RSS every `interval` s; .peak (bytes), .start (bytes)."""

    def __init__(self, interval: float = 0.05):
        self.interval, self.start, self.peak = float(interval), 0, 0
        self._stop = threading.Event()
        self._thread = None

    def _loop(self):
        while not self._stop.wait(self.interval):
            r = _rss_bytes()
            if r is not None and r > self.peak:
                self.peak = r

    def __enter__(self):
        r = _rss_bytes()
        self.start = self.peak = r if r is not None else _maxrss_bytes()
        if r is not None:
            self._thread = threading.Thread(target=self._loop, daemon=True)
            self._thread.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        if self._thread is not None:
            self._thread.join()
        r = _rss_bytes()
        self.peak = max(self.peak, r if r is not None else _maxrss_bytes())
        return False


class MemoryGuardError(RuntimeError):
    """The process RSS went over the memory guard during a run."""


class NonFiniteLossError(RuntimeError):
    """The training loss became NaN or inf."""


class EpochHook:
    """`log` callback of train.fit (called once per epoch): counts epochs, parses the loss (raises on NaN / inf)
    and samples the RSS (raises over the memory guard)."""
    _LOSS = re.compile(r"loss\s+(\S+)")

    def __init__(self, limit_bytes: float):
        self.limit, self.epochs, self.losses, self.peak = float(limit_bytes), 0, [], 0

    def __call__(self, msg: str) -> None:
        self.epochs += 1
        mt = self._LOSS.search(str(msg))
        if mt:
            try:
                v = float(mt.group(1))
            except ValueError:
                v = float("nan")
            self.losses.append(v)
            if not math.isfinite(v):
                raise NonFiniteLossError(f"training loss {v} at epoch {self.epochs}")
        r = _rss_bytes()
        if r is not None:
            self.peak = max(self.peak, r)
            if r > self.limit:
                raise MemoryGuardError(f"RSS {r / 1e9:.1f} GB over the guard {self.limit / 1e9:.1f} GB")


def graph_stats(graph) -> dict:
    """Node counts per type and edge counts per relation (keys 'src|rel|dst')."""
    return dict(nodes={t: int(graph[t].num_nodes) for t in NODE_TYPES},
                edges={"|".join(et): int(graph[et].edge_index.shape[1]) for et in EDGE_TYPES})


def activation_proxy(design: dict, d: int, gs: dict) -> float:
    """Activation-memory proxy (float units) of one forward on a graph: gathered messages E x w_in per relation,
    per-relation outputs N_dst x d, and the post-conv tensors (norm, dropout mask, act, connectivity) per type."""
    ds = canon(design)
    N, E = gs["nodes"], gs["edges"]
    c = 2 + (ds["norm"] != "none") + (ds["dropout"] > 0) + (ds["conn"] != "stack")
    units = float(sum(N.values())) * d * 4 * (ds["pre"] - 1)
    w = d
    L = ds["layers"]
    for i in range(L):
        rels = EDGE_TYPES if i < L - 1 else [et for et in EDGE_TYPES if et[2] in OUTPUT_TYPES]
        for et in rels:
            units += E["|".join(et)] * w + N[et[2]] * d
        for t in {et[2] for et in rels}:
            units += N[t] * d * c
        w = w + d if ds["conn"] == "skip-cat" else d
    return units


def guard_gb(probe: dict) -> float:
    """Memory guard of a run: MEM_LIMIT_GB (16 GB), lowered to 92% of the machine RAM if that is smaller."""
    tot = probe.get("total_ram_gb")
    lim = float(probe["limit_gb"])
    return min(lim, 0.92 * float(tot)) if tot is not None and np.isfinite(tot) else lim


def mem_estimate_gb(design: dict, d: int, probe: dict) -> float:
    """Probe-extrapolated peak RSS (GB) of a run: baseline RSS + MEM_SAFETY x bytes-per-unit x proxy."""
    return float(probe["rss_before_gb"] + MEM_SAFETY * probe["bytes_per_unit"] * activation_proxy(design, d, probe["graph_stats"]) / 1e9)


def _step_loss(model, data, task: str, k: int, tcfg, cols) -> torch.Tensor:
    """Loss of the first training step of Congress k, computed exactly as train.fit does."""
    steps = btrain.make_steps(data, task, [k], tcfg.batch_bills, False, np.random.default_rng(0))
    st = steps[0]
    num, den = 0.0, 0.0
    for kk, parts in st.items():
        emb = model(data.graphs[kk])
        for bi, rows in parts:
            if task == "t1":
                p = data.t1_part(kk, bi, rows, cols)
                lb = btrain.t1_loss(model.score_t1(emb, p), p, tcfg.loss)
            else:
                p = data.t2_part(kk, rows)
                lb = F.binary_cross_entropy_with_logits(model.score_t2(emb, p), p.y, reduction="none")
            num = num + lb.sum()
            den += len(rows)
    return num / max(den, 1e-12)


def memory_probe(data, meta: dict, ref_params: int, task: str = "t1", design: dict | None = None) -> dict:
    """One forward + backward (one training step) of the heaviest cell (L 4, skip-cat, sum, batch norm, pre 3,
    post 3, prelu, d at budget) on the largest graph of `data`. Records the RSS before, the sampled peak, the
    delta and the bytes per activation-proxy unit used to extrapolate every other configuration."""
    design = canon(design or HEAVIEST)
    if _rss_bytes() is None:
        warnings.warn("psutil is not installed: the memory probe falls back to the process peak RSS (ru_maxrss), so "
                      "the per-unit estimate can be ~0 and the per-epoch memory guard is inactive. "
                      "Install psutil (ipykernel already depends on it) for a working guard.")
    sizes = {k: sum(graph_stats(data.graphs[k])["nodes"].values()) + sum(graph_stats(data.graphs[k])["edges"].values())
             for k in data.fit_congresses}
    k = max(sizes, key=sizes.get)
    d, params = solve_d(design, meta, ref_params, task)
    assert d is not None, "heaviest cell has no width under the parameter budget"
    torch.manual_seed(SCREEN_SEED)
    model = GymHGNN(gym_config(design, d, task), meta)
    model.prepare(data, [k])
    model.train()
    tcfg = gym_train(design, task)
    cols = phi_columns(PROTOCOL[task])
    gc.collect()
    t = time.time()
    with warnings.catch_warnings(), RSSSampler(0.005) as rs:
        warnings.simplefilter("ignore")
        loss = _step_loss(model, data, task, k, tcfg, cols)
        loss.backward()
    secs = time.time() - t
    delta = max(rs.peak - rs.start, 1)
    gs = graph_stats(data.graphs[k])
    units = activation_proxy(design, d, gs)
    out = dict(task=task, congress=int(k), design=design, d=int(d), params=int(params), ref_params=int(ref_params),
               rss_before_gb=rs.start / 1e9, peak_gb=rs.peak / 1e9, delta_gb=delta / 1e9, step_seconds=secs,
               proxy_units=units, bytes_per_unit=delta / units, graph_stats=gs, limit_gb=MEM_LIMIT_GB,
               safety=MEM_SAFETY, total_ram_gb=total_ram_gb(), loss=float(loss.detach()),
               rss_source="psutil" if _rss_bytes() is not None else "ru_maxrss (psutil missing)")
    out["est_peak_gb_heaviest"] = mem_estimate_gb(design, d, out)
    del model, loss
    gc.collect()
    return out


def load_or_run_memory_probe(data, meta: dict, ref_params: int, out_dir: Path) -> dict:
    """memory_probe.json if it exists (so a resumed session keeps the same feasibility decisions), else probe."""
    p = Path(out_dir) / "memory_probe.json"
    if p.exists():
        return json.loads(p.read_text())
    probe = memory_probe(data, meta, ref_params, "t1")
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(probe, indent=1))
    return probe


# --- Pre-registered plan ------------------------------------------------------------------------------------
def _run_id(task: str, b: int, dim: str | None, value) -> str:
    if dim is None:
        return f"{task}.b{b}.base"
    v = f"{value:g}" if isinstance(value, float) else str(value)
    return f"{task}.b{b}.{dim}={v}"


def feasibility(design: dict, meta: dict, ref_params: int, task: str, probe: dict) -> dict:
    """d, params and the memory estimate of a design; status ok / infeasible_budget / infeasible_memory."""
    d, p = solve_d(design, meta, ref_params, task)
    if d is None:
        return dict(d=None, params=p, est_peak_gb=None, status="infeasible_budget")
    est = mem_estimate_gb(design, d, probe)
    return dict(d=int(d), params=int(p), est_peak_gb=est, status="ok" if est <= guard_gb(probe) else "infeasible_memory")


def build_plan(task: str, meta: dict, ref_params: int, probe: dict, seed: int | None = None,
               n_base: int | None = None, fold: int = FOLD, screen_seed: int = SCREEN_SEED) -> dict:
    """Sample n_base base designs uniformly from the grid (numpy default_rng(seed), no duplicates, bases that are
    infeasible under the budget or memory guard are redrawn and listed), then list the one-dimension-at-a-time
    runs: per base the base run plus every other value of every dimension (20 runs per base)."""
    seed = PLAN_SEEDS[task] if seed is None else int(seed)
    n_base = N_BASE[task] if n_base is None else int(n_base)
    rng = np.random.default_rng(seed)
    bases, rejected, seen, draws = [], [], set(), 0
    while len(bases) < n_base:
        draws += 1
        if draws > 10_000:
            raise RuntimeError("could not draw enough feasible bases")
        des = canon({k: SPACE[k][int(rng.integers(len(SPACE[k])))] for k in DIMS})
        s = json.dumps(des, sort_keys=True)
        if s in seen:
            continue
        seen.add(s)
        fz = feasibility(des, meta, ref_params, task, probe)
        if fz["status"] != "ok":
            rejected.append(dict(design=des, **fz))
            continue
        bases.append(des)
    runs, groups = [], []
    for b, base in enumerate(bases):
        bkey = run_key(task, base, screen_seed, fold)
        runs.append(dict(base=b, dim=None, value=None, design=base, key=bkey, run_id=_run_id(task, b, None, None),
                         **feasibility(base, meta, ref_params, task, probe)))
        for dim in DIMS:
            members = []
            for v in SPACE[dim]:
                if v == base[dim]:
                    members.append(dict(value=v, key=bkey))
                    continue
                des = canon(dict(base, **{dim: v}))
                key = run_key(task, des, screen_seed, fold)
                runs.append(dict(base=b, dim=dim, value=v, design=des, key=key, run_id=_run_id(task, b, dim, v),
                                 **feasibility(des, meta, ref_params, task, probe)))
                members.append(dict(value=v, key=key))
            groups.append(dict(base=b, dim=dim, base_value=base[dim], members=members))
    assert all(sum(r["base"] == b for r in runs) == RUNS_PER_BASE for b in range(n_base))
    return dict(task=task, seed=seed, n_base=n_base, n_base_min=N_BASE_MIN, fold=fold, val=fold - 1,
                screen_seed=screen_seed, tie_eps=TIE_EPS[task], metric=METRIC[task], protocol=PROTOCOL[task],
                ref_model="hetero_sage FROZEN", ref_params=int(ref_params), param_cap=PARAM_CAP, d_grid=list(D_GRID),
                space={k: list(v) for k, v in SPACE.items()}, gym_ref=canon(GYM_REF), bases=bases,
                rejected_bases=rejected, runs=runs, groups=groups)


def make_plan(task: str, meta: dict, ref_params: int, probe: dict, out_dir: Path) -> dict:
    """The task's plan from search_plan.json if it exists (it is never re-drawn once written), else build it and
    write it BEFORE any training of the task. Checks that a stored plan matches the space, seed and budget."""
    p = Path(out_dir) / "search_plan.json"
    allp = json.loads(p.read_text()) if p.exists() else {"tasks": {}}
    if task in allp["tasks"]:
        plan = allp["tasks"][task]
        assert plan["space"] == {k: list(v) for k, v in SPACE.items()}, "search space changed since the plan was written"
        assert plan["seed"] == PLAN_SEEDS[task] and plan["ref_params"] == int(ref_params), "plan seed / budget changed"
        return plan
    plan = build_plan(task, meta, ref_params, probe)
    allp["tasks"][task] = plan
    allp.update(written=time.strftime("%Y-%m-%d %H:%M:%S"), runs_per_base=RUNS_PER_BASE,
                rule=("controlled random search (You et al. 2020): per base and dimension, every value with the others "
                      "held at the base; ranks within (base, dimension) groups, ties below tie_eps share the average "
                      "rank, failed runs get the worst rank, infeasible runs are left out of their group"),
                finalist_rule=FINALIST_RULE)
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(allp, indent=1))
    return plan


def plan_table(plan: dict) -> pd.DataFrame:
    """One row per base design (with d, params and memory estimate)."""
    rows = []
    for r in plan["runs"]:
        if r["dim"] is None:
            rows.append(dict(base=r["base"], **r["design"], d=r["d"], params=r["params"],
                             est_peak_gb=round(r["est_peak_gb"], 1)))
    return pd.DataFrame(rows).set_index("base")


# --- Runs log (resumable) -----------------------------------------------------------------------------------
def load_runs(out_dir: Path) -> dict:
    """{key: record} from search_runs.jsonl (last record per key wins)."""
    p = Path(out_dir) / "search_runs.jsonl"
    out = {}
    if p.exists():
        for line in p.read_text().splitlines():
            if line.strip():
                rec = json.loads(line)
                out[rec["key"]] = rec
    return out


def _append_jsonl(path: Path, rec: dict) -> None:
    with open(path, "a") as f:
        f.write(json.dumps(rec, default=float) + "\n")
        f.flush()
        os.fsync(f.fileno())


def _append_rows(path: Path, key: str, rows: pd.DataFrame) -> None:
    rows = rows.copy()
    rows.insert(0, "key", key)
    rows.to_csv(path, mode="a", header=not path.exists(), index=False)


def val_result(name: str, model, task: str, data, fold: int, seed: int, config_set: str, selection: str):
    """(EvalResult on the validation Congress fold - 1 with the given model, its headline metric)."""
    p = fold_plan(fold)
    k = p["val"]
    prot = PROTOCOL[task]
    common = dict(kind="gnn", config_set=config_set, seed=seed, sup=btrain._rng(p["sup_val"]), selection=selection)
    if task == "t1":
        S = btrain.predict_t1(model, data, k, phi_columns(prot))
        r = btrain.t1_result(name, S, data, k, fold, "val", prot, **common)
        return r, float(r.per_bill[:, 1].mean())
    s = btrain.predict_t2(model, data, k)
    r = btrain.t2_result(name, s, data, k, fold, "val", **common)
    return r, (auroc(s, data.t2[k]["y"]) if np.isfinite(s).all() else float("nan"))


_MEM_MSG = ("memory", "allocate", "alloc")


def screen_run(spec: dict, task: str, data, corpus, meta: dict, ref_params: int, probe: dict,
               seed: int = SCREEN_SEED, fold: int = FOLD, keep_model: bool = False, phase: str = "screen") -> tuple:
    """One validation-only fit of a design (fit 109..fold-2, early stopping on fold-1, the TrainConfig of FROZEN
    HeteroSAGE with the design lr). Returns (record, results-frame rows or None, model or None). Never refits."""
    p = fold_plan(fold)
    assert fold <= 117 and p["val"] <= 116, "screening never touches 117 / 118"
    assert tuple(data.fit_congresses) == tuple(p["sup_val"]) and max(data.congresses) == p["val"]
    design = canon(spec["design"])
    rec = dict(key=spec.get("key") or run_key(task, design, seed, fold), run_id=spec["run_id"], phase=phase,
               task=task, fold=fold, val_congress=p["val"], seed=int(seed), base=spec.get("base"), dim=spec.get("dim"),
               value=spec.get("value"), design=design, ref_params=int(ref_params), threads=torch.get_num_threads(),
               quick=bool(data.quick), started=time.strftime("%Y-%m-%d %H:%M:%S"))
    fz = feasibility(design, meta, ref_params, task, probe)
    rec.update(d=fz["d"], params=fz["params"], params_ratio=(fz["params"] / ref_params) if fz["params"] else None,
               est_peak_gb=fz["est_peak_gb"], sig=run_sig(task, design, fz["d"], fz["params"]))
    if fz["status"] != "ok":
        rec.update(status=fz["status"], val_metric=None, wall_s=0.0)
        return rec, None, None
    mcfg, tcfg = gym_config(design, fz["d"], task), gym_train(design, task)
    max_epochs = 2 if data.quick else tcfg.max_epochs
    hook = EpochHook(guard_gb(probe) * 1e9)
    t = time.time()
    fv, vres, metric, status, err = None, None, float("nan"), "ok", None
    sampler = RSSSampler(0.05)
    try:
        with sampler, warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fv = btrain.fit(MODEL_NAME, task, mcfg, tcfg, data, p["sup_val"], p["val"], fold, PROTOCOL[task],
                            seed=seed, log=hook)
            vres, metric = val_result(MODEL_NAME, fv.model, task, data, fold, seed, spec["run_id"], phase)
        if not math.isfinite(metric):
            status, err = "failed_nan", "non-finite validation metric"
    except MemoryGuardError as e:
        status, err = "failed_memory_guard", str(e)
    except NonFiniteLossError as e:
        status, err = "failed_nan", str(e)
    except MemoryError as e:
        status, err = "failed_oom", repr(e)
    except RuntimeError as e:
        if not any(s in str(e).lower() for s in _MEM_MSG):
            raise
        status, err = "failed_oom", str(e)[:300]
    except ValueError as e:
        if not any(s in str(e).lower() for s in ("nan", "infinity", "inf ")):
            raise
        status, err = "failed_nan", str(e)[:300]
    rec.update(status=status, error=err, wall_s=time.time() - t, epochs_logged=hook.epochs,
               peak_rss_gb=max(sampler.peak, hook.peak) / 1e9, max_epochs=int(max_epochs))
    if status == "ok":
        rec.update(val_metric=float(metric), val_smooth=float(fv.val_metric), best_epoch=int(fv.best_epoch),
                   epochs_run=int(fv.epochs_run), hit_max_epochs=bool(fv.best_epoch == max_epochs),
                   val_curve=[float(x) for x in fv.val_curve], loss_curve=[float(x) for x in fv.loss_curve],
                   n_eval=int(len(vres.codes)))
    else:
        rec.update(val_metric=None)
    model = fv.model if (keep_model and fv is not None and status == "ok") else None
    rows = breport.results_frame([vres], corpus) if (status == "ok" and vres is not None) else None
    del fv
    gc.collect()
    return rec, rows, model


def _est_run_s(runs: dict, task: str) -> float:
    w = [r["wall_s"] for r in runs.values() if r["task"] == task and r.get("status") == "ok" and r.get("phase") == "screen"]
    return float(np.median(w)) if w else EST_RUN_S[task]


def fresh_runs(runs: dict, plans: dict, metas: dict, refs: dict, probe: dict) -> dict:
    """`runs` without the stale records of plan runs (a record whose `sig` no longer matches run_sig under the
    current code and budget). Records outside the plans (depth probe) are checked against their own design."""
    plan_task = {r["key"]: (t, r["design"]) for t, p in plans.items() for r in p["runs"]}
    out = {}
    for k, rec in runs.items():
        task, design = plan_task.get(k, (rec.get("task"), rec.get("design")))
        if task not in metas or design is None:
            out[k] = rec
            continue
        fz = feasibility(design, metas[task], refs[task], task, probe)
        if rec.get("sig") == run_sig(task, design, fz["d"], fz["params"]):
            out[k] = rec
    return out


def run_search(plans: dict, data, corpus, metas: dict, refs: dict, probe: dict, tasks, out_dir: Path,
               time_cap_min: float, t_start: float, seed: int = SCREEN_SEED, fold: int = FOLD,
               printer=print) -> pd.DataFrame:
    """Run the plans base by base, interleaving the tasks (t2 b0, t1 b0, t2 b1, ...), skipping runs already in
    search_runs.jsonl (with a matching `sig`; stale records are re-run). Bases 0..N_BASE_MIN-1 always run; a later
    base starts only if its projected end is inside `time_cap_min` (minutes since t_start), so a cut always falls on
    a complete-base boundary. One line per run."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    jl, rows_csv = out_dir / "search_runs.jsonl", out_dir / "search_rows.csv"
    runs = fresh_runs(load_runs(out_dir), {t: plans[t] for t in tasks if t in plans}, metas, refs, probe)
    tasks = tuple(tasks)
    if not tasks:
        return pd.DataFrame(columns=["task"]).set_index("task")
    cut = {t: None for t in tasks}
    n_new = {t: 0 for t in tasks}
    for b in range(max(plans[t]["n_base"] for t in tasks)):
        for task in tasks:
            plan = plans[task]
            if b >= plan["n_base"] or cut[task] is not None:
                continue
            specs = [r for r in plan["runs"] if r["base"] == b]
            todo = list({s["key"]: s for s in specs if s["key"] not in runs}.values())
            if not todo:
                continue
            elapsed = (time.time() - t_start) / 60
            proj = elapsed + len(todo) * _est_run_s(runs, task) / 60
            if b >= N_BASE_MIN and proj > time_cap_min:
                cut[task] = b
                printer(f"{task}: time cap {time_cap_min:.0f} min would be exceeded by base {b} "
                        f"(projected {proj:.0f} min); stopping {task} at {b} complete bases")
                continue
            for s in todo:
                if s["key"] in runs:
                    continue
                rec, rows, _ = screen_run(s, task, data, corpus, metas[task], refs[task], probe, seed, fold)
                _append_jsonl(jl, rec)
                if rows is not None:
                    _append_rows(rows_csv, rec["key"], rows)
                runs[rec["key"]] = rec
                n_new[task] += 1
                printer(run_line(rec))
    out = []
    for task in tasks:
        plan = plans[task]
        st = [runs.get(r["key"], {}).get("status") for r in plan["runs"]]
        complete = complete_bases(plan, runs)
        out.append(dict(task=task, bases_planned=plan["n_base"], bases_complete=len(complete),
                        runs_planned=len({r["key"] for r in plan["runs"]}), runs_new_this_session=n_new[task],
                        ok=sum(s == "ok" for s in st), failed=sum(bool(s) and s.startswith("failed") for s in st),
                        infeasible=sum(bool(s) and s.startswith("infeasible") for s in st),
                        cut_at_base=cut[task], minutes_elapsed=round((time.time() - t_start) / 60, 1)))
    return pd.DataFrame(out).set_index("task")


def run_line(rec: dict) -> str:
    """One printed line per run."""
    head = f"{rec['run_id']:<26s} d={rec['d'] if rec['d'] is not None else '-':>3} "
    if rec["status"] == "ok":
        return (head + f"params={rec['params'] / 1e3:6.0f}k  val {METRIC[rec['task']]} {rec['val_metric']:.4f}  "
                f"E*={rec['best_epoch']:2d}/{rec['epochs_run']:2d}  {rec['wall_s']:4.0f}s  rss {rec['peak_rss_gb']:.1f}GB")
    return head + f"{rec['status'].upper()}  {rec.get('error') or ''}"[:160]


def complete_bases(plan: dict, runs: dict) -> list[int]:
    """Bases whose every run has a record (ok, failed or infeasible)."""
    out = []
    for b in range(plan["n_base"]):
        if all(r["key"] in runs for r in plan["runs"] if r["base"] == b):
            out.append(b)
    return out


# --- Ranking -------------------------------------------------------------------------------------------------
def rank_group(members: list[tuple], eps: float) -> list[dict]:
    """members [(value, record or None)] -> [{value, metric, status, rank, top}]. Successful runs are ranked by
    the metric (1 = best); runs within eps of the first run of a tie block share the block's average rank;
    failed runs share the worst ranks; infeasible runs get rank None and are left out of the group."""
    ok = [(v, r) for v, r in members if r is not None and r.get("status") == "ok"]
    failed = [(v, r) for v, r in members if r is not None and str(r.get("status", "")).startswith("failed")]
    inf = [(v, r) for v, r in members if r is None or str(r.get("status", "")).startswith("infeasible")]
    ok.sort(key=lambda x: -x[1]["val_metric"])
    out, i = [], 0
    while i < len(ok):
        j = i
        while j + 1 < len(ok) and ok[i][1]["val_metric"] - ok[j + 1][1]["val_metric"] < eps:
            j += 1
        avg = (i + 1 + j + 1) / 2
        for v, r in ok[i:j + 1]:
            out.append(dict(value=v, metric=r["val_metric"], status="ok", rank=avg, top=(i == 0)))
        i = j + 1
    if failed:
        avg = (len(ok) + 1 + len(ok) + len(failed)) / 2
        for v, r in failed:
            out.append(dict(value=v, metric=None, status=r["status"], rank=avg, top=False))
    for v, r in inf:
        out.append(dict(value=v, metric=None, status=(r or {}).get("status", "missing"), rank=None, top=False))
    return out


def group_ranks(plan: dict, runs: dict) -> pd.DataFrame:
    """Rank of every value in every (base, dimension) group of the complete bases."""
    task, eps = plan["task"], plan["tie_eps"]
    done = set(complete_bases(plan, runs))
    rows = []
    for g in plan["groups"]:
        if g["base"] not in done:
            continue
        mem = [(m["value"], runs.get(m["key"])) for m in g["members"]]
        best = max([r["val_metric"] for _, r in mem if r and r.get("status") == "ok"], default=np.nan)
        for x in rank_group(mem, eps):
            rows.append(dict(task=task, base=g["base"], dim=g["dim"], value=x["value"], is_base_value=x["value"] == g["base_value"],
                             metric=x["metric"], gap_to_best=(x["metric"] - best) if x["metric"] is not None else np.nan,
                             status=x["status"], rank=x["rank"], top=x["top"], n_in_group=len(g["members"])))
    return pd.DataFrame(rows)


def rank_distribution(gr: pd.DataFrame) -> pd.DataFrame:
    """Per (dimension, value): mean / median rank, share of rank 1 (top tie block), mean gap to the group best,
    n groups ranked, failed and infeasible counts. Rows in SPACE order."""
    rows = []
    for dim in DIMS:
        for v in SPACE[dim]:
            g = gr[(gr.dim == dim) & (gr.value == v)] if len(gr) else gr
            rk = g[g["rank"].notna()] if len(g) else g
            rows.append(dict(dim=dim, value=_vstr(v), n_groups=int(len(rk)),
                             mean_rank=float(rk["rank"].mean()) if len(rk) else np.nan,
                             median_rank=float(rk["rank"].median()) if len(rk) else np.nan,
                             share_rank1=float(rk["top"].mean()) if len(rk) else np.nan,
                             mean_gap_to_best=float(g["gap_to_best"].mean()) if len(g) else np.nan,
                             n_failed=int(g["status"].str.startswith("failed").sum()) if len(g) else 0,
                             n_infeasible=int(g["rank"].isna().sum()) if len(g) else 0))
    return pd.DataFrame(rows)


def _vstr(v) -> str:
    return f"{v:g}" if isinstance(v, float) else str(v)


def side_by_side(dists: dict) -> pd.DataFrame:
    """Mean rank and share of rank 1 per (dimension, value), one column pair per task (structure vs features)."""
    parts = []
    for task, dist in dists.items():
        d = dist.set_index(["dim", "value"])[["mean_rank", "share_rank1", "n_groups"]]
        d.columns = [f"{task} {c}" for c in d.columns]
        parts.append(d)
    return pd.concat(parts, axis=1) if parts else pd.DataFrame()


def epochs_flag(plan: dict, runs: dict) -> dict:
    """Share of successful screening runs whose E* hit max_epochs (GraphGym: 'more epochs help')."""
    rs = [runs[k] for k in {r["key"] for r in plan["runs"]} if k in runs and runs[k].get("status") == "ok"]
    share = float(np.mean([r["hit_max_epochs"] for r in rs])) if rs else float("nan")
    return dict(task=plan["task"], runs_ok=len(rs), share_E_star_eq_max=share, flag=bool(share > 0.25))


def failures_table(plans: dict, runs: dict) -> pd.DataFrame:
    """Every failed or infeasible run of the plans."""
    rows = []
    for task, plan in plans.items():
        for k in dict.fromkeys(r["key"] for r in plan["runs"]):
            r = runs.get(k)
            if r and r.get("status") != "ok":
                rows.append(dict(task=task, run_id=r["run_id"], status=r["status"], d=r.get("d"), params=r.get("params"),
                                 est_peak_gb=r.get("est_peak_gb"), error=(r.get("error") or "")[:80],
                                 design=design_str(r["design"])))
    return pd.DataFrame(rows)


# --- Finalists ----------------------------------------------------------------------------------------------
FINALIST_RULE = ("F1 = consensus design: per dimension the value with the lowest mean rank over the complete bases "
                 "(exact ties go to the gym_ref value, else to the value closest to it, else grid order). "
                 "F2 = the single best screened run of the task (argmax val metric over all successful screening "
                 "runs); dropped if it equals F1; its screened value is biased upward (winner's curse) and is never "
                 "quoted as a result. Plus gym_ref. Every finalist gets d re-solved under the parameter budget. "
                 "At least N_BASE_MIN complete bases are required.")


def _pick(dim: str, dist: pd.DataFrame) -> tuple:
    d = dist[(dist.dim == dim) & dist.mean_rank.notna()]
    m = d.mean_rank.min()
    tied = [v for v in SPACE[dim] if _vstr(v) in set(d[np.isclose(d.mean_rank, m, rtol=0, atol=1e-9)].value)]
    ref = GYM_REF[dim]
    if ref in tied:
        return ref, tied
    if isinstance(ref, (int, float)) and not isinstance(ref, bool):
        return min(tied, key=lambda v: (abs(float(v) - float(ref)), SPACE[dim].index(v))), tied
    return tied[0], tied


def select_finalists(plan: dict, runs: dict, meta: dict, ref_params: int, probe: dict) -> dict:
    """Finalists of one task by FINALIST_RULE: gym_ref, F1 (consensus) and F2 (best screened run, dropped if equal
    to F1), each with d re-solved under the parameter budget."""
    task = plan["task"]
    nb = len(complete_bases(plan, runs))
    if nb < N_BASE_MIN and not any(r.get("quick") for r in runs.values()):
        raise RuntimeError(f"{task}: only {nb} complete bases (< {N_BASE_MIN}); finish the search first")
    dist = rank_distribution(group_ranks(plan, runs))
    f1, ties = {}, {}
    for dim in DIMS:
        f1[dim], ties[dim] = _pick(dim, dist)
    f1 = canon(f1)
    keys = list(dict.fromkeys(r["key"] for r in plan["runs"]))
    ok = [runs[k] for k in keys if k in runs and runs[k].get("status") == "ok"]
    best = max(ok, key=lambda r: r["val_metric"])
    f2 = canon(best["design"])

    def entry(name, design, tuned_on, **kw):
        fz = feasibility(design, meta, ref_params, task, probe)
        return dict(name=name, design=canon(design), design_str=design_str(design), d=fz["d"], params=fz["params"],
                    ref_params=int(ref_params), params_ratio=fz["params"] / ref_params, est_peak_gb=fz["est_peak_gb"],
                    feasible=fz["status"] == "ok", tuned_on=list(tuned_on), **kw)

    fins = [entry("gym_ref", GYM_REF, (), source="a-priori reference design (control)"),
            entry("gym_f1", f1, (plan["val"],), source="consensus of rank distributions",
                  mean_rank={dim: float(dist[(dist.dim == dim) & (dist.value == _vstr(f1[dim]))].mean_rank.iloc[0])
                             for dim in DIMS},
                  ties={dim: [_vstr(v) for v in t] for dim, t in ties.items() if len(t) > 1})]
    f2e = entry("gym_f2", f2, (plan["val"],), source="best single screened run",
                screened_run_id=best["run_id"], screened_val_DO_NOT_QUOTE=best["val_metric"],
                note="winner's curse: the screened value is biased upward and is never quoted as a result")
    if f2 == f1:
        f2e.update(dropped=True, dropped_reason="identical to F1")
    fins.append(f2e)
    for f in fins:
        if f["name"] != "gym_f2" or not f.get("dropped"):
            assert f["feasible"], f"finalist {f['name']} is infeasible: {f}"
    return dict(task=task, complete_bases=nb, screen_seed=plan["screen_seed"], fold=plan["fold"], val=plan["val"],
                metric=plan["metric"], finalists=fins)


def write_finalists(fin_by_task: dict, out_dir: Path) -> Path:
    """Merge finalists of the given tasks into finalists.json (tasks finished in earlier sessions are kept)."""
    p = Path(out_dir) / "finalists.json"
    allf = json.loads(p.read_text()) if p.exists() else {"tasks": {}}
    allf["tasks"].update(fin_by_task)
    allf.update(rule=FINALIST_RULE, written=time.strftime("%Y-%m-%d %H:%M:%S"),
                note="validation only (fit 109-115, val 116, seed 100); nothing else from notebook 07 may enter 08")
    p.write_text(json.dumps(allf, indent=1))
    return p


def finalists_table(fin_by_task: dict) -> pd.DataFrame:
    rows = []
    for task, fin in fin_by_task.items():
        for f in fin["finalists"]:
            rows.append(dict(task=task, name=f["name"], dropped=bool(f.get("dropped")), d=f["d"], params=f["params"],
                             ratio=round(f["params_ratio"], 3), tuned_on=tuple(f["tuned_on"]), **f["design"]))
    return pd.DataFrame(rows).set_index(["task", "name"])


# --- Generic validation-only fit (for notebook 08: val 116 of fold 117, val 115 of fold 116) ------------------
def validation_fit(name: str, task: str, fold: int, run_cfg, corpus, seed: int, mcfg=None, tcfg=None,
                   log=None, data=None, config_set: str = "frozen") -> tuple:
    """Validation-only fit of a REGISTERED model: fit 109..fold-2, early stopping on fold-1, no refit, no test.
    Uses train.fit directly (never run_search / _val_score). Returns (EvalResult on fold-1, FitResult, metric).
    The selection tag is recorded, not enforced (a val-only fit never scores the test Congress)."""
    assert not run_cfg.locked_118 and int(fold) <= 117
    p = fold_plan(fold)
    if mcfg is None:
        mcfg, tcfg = bconfig.model_config(name, task, "frozen")
    if data is None:
        data = btrain.fold_data(corpus, fold, "val", 0, run_cfg, None, None, mcfg.phi_norm)
    assert max(data.congresses) == p["val"] and tuple(data.fit_congresses) == tuple(p["sup_val"])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fv = btrain.fit(name, task, mcfg, tcfg, data, p["sup_val"], p["val"], fold, PROTOCOL[task], seed=seed, log=log)
        tag = bconfig.selection_tag(getattr(mcfg, "tuned_on", ()), p["val"])
        r, metric = val_result(name, fv.model, task, data, fold, seed, config_set, tag)
    r.kind = "learned_ref" if name == "pair_mlp" else "gnn"
    r.extra = dict(best_epoch=fv.best_epoch, val_metric=fv.val_metric, val_curve=fv.val_curve,
                   model_cfg=bconfig.config_dict(mcfg), train_cfg=bconfig.config_dict(tcfg))
    return r, fv, metric


# --- Population check (like with like) ----------------------------------------------------------------------
def population_check(df: pd.DataFrame, fold: int = FOLD) -> pd.DataFrame:
    """n_eval of our validation rows must equal the cached reference rows (t1 hetero_sage +stream Recall@20, t2
    rgcn AUROC, val 116). Raises on a mismatch; returns the comparison table."""
    ref = pd.read_csv(REFERENCE_DIR / "results.csv")
    out = []
    for task, model in (("t1", "hetero_sage"), ("t2", "rgcn")):
        m = METRIC[task]
        r = ref[(ref.task == task) & (ref.fold == fold) & (ref.role == "val") & (ref.t0 == 0) & (ref.metric == m)
                & (ref.model == model) & (ref.protocol == PROTOCOL[task])]
        o = df[(df.task == task) & (df.metric == m)] if len(df) else df
        if r.empty or o.empty:
            continue
        ne_ref, ne = sorted(set(r.n_eval.astype(int))), sorted(set(o.n_eval.astype(int)))
        out.append(dict(task=task, metric=m, n_eval_reference=ne_ref, n_eval_ours=ne, ok=ne == ne_ref))
        assert ne == ne_ref, f"{task}: evaluation population differs from the cached reference ({ne} vs {ne_ref})"
    return pd.DataFrame(out)


# --- Plot (matplotlib if available, else a dependency-free PNG) -------------------------------------------
_FONT = {  # classic 5x7 column font (bit 0 = top row)
    "A": (0x7E, 0x11, 0x11, 0x11, 0x7E), "B": (0x7F, 0x49, 0x49, 0x49, 0x36), "C": (0x3E, 0x41, 0x41, 0x41, 0x22),
    "D": (0x7F, 0x41, 0x41, 0x22, 0x1C), "E": (0x7F, 0x49, 0x49, 0x49, 0x41), "F": (0x7F, 0x09, 0x09, 0x09, 0x01),
    "G": (0x3E, 0x41, 0x49, 0x49, 0x7A), "H": (0x7F, 0x08, 0x08, 0x08, 0x7F), "I": (0x00, 0x41, 0x7F, 0x41, 0x00),
    "J": (0x20, 0x40, 0x41, 0x3F, 0x01), "K": (0x7F, 0x08, 0x14, 0x22, 0x41), "L": (0x7F, 0x40, 0x40, 0x40, 0x40),
    "M": (0x7F, 0x02, 0x0C, 0x02, 0x7F), "N": (0x7F, 0x04, 0x08, 0x10, 0x7F), "O": (0x3E, 0x41, 0x41, 0x41, 0x3E),
    "P": (0x7F, 0x09, 0x09, 0x09, 0x06), "Q": (0x3E, 0x41, 0x51, 0x21, 0x5E), "R": (0x7F, 0x09, 0x19, 0x29, 0x46),
    "S": (0x46, 0x49, 0x49, 0x49, 0x31), "T": (0x01, 0x01, 0x7F, 0x01, 0x01), "U": (0x3F, 0x40, 0x40, 0x40, 0x3F),
    "V": (0x1F, 0x20, 0x40, 0x20, 0x1F), "W": (0x3F, 0x40, 0x38, 0x40, 0x3F), "X": (0x63, 0x14, 0x08, 0x14, 0x63),
    "Y": (0x07, 0x08, 0x70, 0x08, 0x07), "Z": (0x61, 0x51, 0x49, 0x45, 0x43), "0": (0x3E, 0x51, 0x49, 0x45, 0x3E),
    "1": (0x00, 0x42, 0x7F, 0x40, 0x00), "2": (0x42, 0x61, 0x51, 0x49, 0x46), "3": (0x21, 0x41, 0x45, 0x4B, 0x31),
    "4": (0x18, 0x14, 0x12, 0x7F, 0x10), "5": (0x27, 0x45, 0x45, 0x45, 0x39), "6": (0x3C, 0x4A, 0x49, 0x49, 0x30),
    "7": (0x01, 0x71, 0x09, 0x05, 0x03), "8": (0x36, 0x49, 0x49, 0x49, 0x36), "9": (0x06, 0x49, 0x49, 0x29, 0x1E),
    ".": (0x00, 0x60, 0x60, 0x00, 0x00), "-": (0x08, 0x08, 0x08, 0x08, 0x08), "=": (0x14, 0x14, 0x14, 0x14, 0x14),
    ":": (0x00, 0x36, 0x36, 0x00, 0x00), "(": (0x00, 0x1C, 0x22, 0x41, 0x00), ")": (0x00, 0x41, 0x22, 0x1C, 0x00),
    "/": (0x20, 0x10, 0x08, 0x04, 0x02), "_": (0x40, 0x40, 0x40, 0x40, 0x40), "+": (0x08, 0x08, 0x3E, 0x08, 0x08),
    ",": (0x00, 0x50, 0x30, 0x00, 0x00), "@": (0x32, 0x49, 0x79, 0x41, 0x3E), " ": (0, 0, 0, 0, 0),
}


def _text(img, x, y, s, scale=2, color=(30, 30, 30)):
    for ch in str(s).upper():
        cols = _FONT.get(ch, _FONT[" "])
        for i, c in enumerate(cols):
            for j in range(7):
                if c >> j & 1:
                    img[y + j * scale:y + (j + 1) * scale, x + i * scale:x + (i + 1) * scale] = color
        x += 6 * scale


def _write_png(path: Path, img: np.ndarray) -> None:
    h, w, _ = img.shape
    raw = b"".join(b"\x00" + img[y].tobytes() for y in range(h))

    def chunk(t, data):
        return struct.pack(">I", len(data)) + t + data + struct.pack(">I", zlib.crc32(t + data) & 0xFFFFFFFF)
    Path(path).write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
                           + chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b""))


def rank_plot(grs: dict, path: Path) -> str:
    """Strip plot of the rank of every value per dimension (1 = best, one point per (base, dimension) group, black
    bar = mean rank), one column per task. matplotlib if installed, else a dependency-free PNG. Returns the backend."""
    tasks = [t for t in ("t1", "t2") if t in grs and len(grs[t])]
    titles = {"t1": "T1 COSPONSOR (RECALL@20)", "t2": "T2 ADVANCEMENT (AUROC)"}
    colors = {"t1": (31, 119, 180), "t2": (220, 110, 20)}
    rng = np.random.default_rng(0)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(len(DIMS), max(len(tasks), 1), figsize=(5.5 * max(len(tasks), 1), 1.6 * len(DIMS)),
                                 squeeze=False)
        for c, task in enumerate(tasks):
            gr = grs[task]
            for r, dim in enumerate(DIMS):
                ax = axes[r][c]
                vals = SPACE[dim]
                for i, v in enumerate(vals):
                    rk = gr[(gr.dim == dim) & (gr.value == v) & gr["rank"].notna()]["rank"].to_numpy()
                    ax.scatter(i + rng.uniform(-0.12, 0.12, len(rk)), rk, s=14, color=np.array(colors[task]) / 255)
                    if len(rk):
                        ax.hlines(rk.mean(), i - 0.25, i + 0.25, color="k", lw=2)
                ax.set_xticks(range(len(vals)), [_vstr(v) for v in vals], fontsize=8)
                ax.set_ylim(len(vals) + 0.5, 0.5)
                ax.set_ylabel(dim, fontsize=9)
                if r == 0:
                    ax.set_title(titles[task], fontsize=10)
        fig.suptitle("GraphGym rank distribution (1 = best), screening seed 100, val 116", fontsize=11)
        fig.tight_layout()
        fig.savefig(path, dpi=110)
        plt.close(fig)
        return "matplotlib"
    except ImportError:
        pass
    LM_, PW, PH, RH, TOP = 120, 380, 84, 132, 70
    W = 20 + len(tasks) * (LM_ + PW + 30)
    H = TOP + len(DIMS) * RH + 10
    img = np.full((H, max(W, 400), 3), 255, np.uint8)
    _text(img, 20, 15, "GRAPHGYM RANK DISTRIBUTION (1 = BEST), SEED 100, VAL 116", 2)
    _text(img, 20, 38, "ONE POINT PER (BASE, DIMENSION) GROUP; BLACK BAR = MEAN RANK", 1, (90, 90, 90))
    for c, task in enumerate(tasks):
        gr = grs[task]
        x0 = 20 + c * (LM_ + PW + 30) + LM_
        _text(img, x0, 52, titles[task], 1, colors[task])
        for r, dim in enumerate(DIMS):
            y0 = TOP + r * RH + 6
            vals = SPACE[dim]
            n = len(vals)
            img[y0:y0 + PH, x0] = img[y0:y0 + PH, x0 + PW - 1] = (170, 170, 170)
            img[y0, x0:x0 + PW] = img[y0 + PH - 1, x0:x0 + PW] = (170, 170, 170)

            def ypos(rank):
                return int(y0 + 8 + (rank - 1) / max(n - 1, 1) * (PH - 16))
            for rr in range(1, n + 1):
                img[ypos(rr), x0 + 1:x0 + PW - 1] = (235, 235, 235)
            _text(img, x0 - 14, ypos(1) - 3, "1", 1, (90, 90, 90))
            _text(img, x0 - 14, ypos(n) - 3, str(n), 1, (90, 90, 90))
            _text(img, x0 - LM_ + 4, y0 + PH // 2 - 7, dim, 2)
            for i, v in enumerate(vals):
                xc = int(x0 + (i + 0.5) * PW / n)
                rk = gr[(gr.dim == dim) & (gr.value == v) & gr["rank"].notna()]["rank"].to_numpy()
                for q in rk:
                    xx, yy = xc + int(rng.uniform(-12, 12)), ypos(q)
                    img[yy - 2:yy + 3, xx - 2:xx + 3] = colors[task]
                if len(rk):
                    ym = ypos(rk.mean())
                    img[ym - 1:ym + 2, xc - 18:xc + 19] = (0, 0, 0)
                lab = _vstr(v)
                _text(img, xc - 3 * len(lab), y0 + PH + 6, lab, 1)
    _write_png(path, img)
    return "png-fallback"


# --- Depth probe (descriptive) ---------------------------------------------------------------------------------
def depth_probe_specs(task: str, design: dict, fold: int = FOLD, seed: int = SCREEN_SEED) -> list[dict]:
    """The consensus design at L in DEPTH_PROBE_L (descriptive only; never a finalist)."""
    out = []
    for L in DEPTH_PROBE_L:
        des = dict(canon(design), layers=int(L))
        out.append(dict(design=des, key=run_key(task, des, seed, fold), run_id=f"{task}.depth.L{L}", base=None,
                        dim="layers", value=int(L)))
    return out


# --- Unit checks on a tiny synthetic graph (no data) ------------------------------------------------------------
def _synthetic(seed: int = 0, n=dict(leg=30, hbill=40, comm=6, tbill=12), fdim=7):
    from torch_geometric.data import HeteroData
    g = torch.Generator().manual_seed(seed)
    gr = HeteroData()
    for t in NODE_TYPES:
        gr[t].x = torch.randn(n[t], fdim, generator=g)
        gr[t].num_nodes = n[t]
    gr["leg"].state_idx = torch.randint(0, 5, (n["leg"],), generator=g)
    gr["comm"].emb_idx = torch.arange(n["comm"])
    for et in EDGE_TYPES:
        e = 60
        gr[et].edge_index = torch.stack([torch.randint(0, n[et[0]], (e,), generator=g),
                                         torch.randint(0, n[et[2]], (e,), generator=g)])
    meta = dict(x_dims={t: fdim for t in NODE_TYPES}, n_states=5, n_comm=n["comm"], xb_dim=fdim, phi_dim=6, n_leg=n["leg"])
    return gr, meta


def unit_checks(verbose: bool = False) -> dict:
    """Cheap structural checks (seconds, no data): no EDGE_TYPES entry with a tbill source; skip-cat SAGEConv input
    widths are d x (layer + 1) and the projection maps back to d; forward + backward run for corner designs (every
    norm / act / aggr / conn, L 1 and 4, pre / post 3); post = 1 + relu heads have the shared-head shapes; in eval
    mode with BatchNorm a target bill's scores do not change when ANOTHER target bill's features change (running
    statistics, no batch pooling at eval); gym_ref's parameter count equals HeteroSAGE's at d = 128."""
    from baselines.train import Part
    assert all(et[0] != "tbill" for et in EDGE_TYPES)
    gr, meta = _synthetic()
    designs = [dict(GYM_REF), dict(HEAVIEST)]
    for dim, vals in SPACE.items():
        for v in vals:
            designs.append(dict(HEAVIEST if dim != "layers" else GYM_REF, **{dim: v}))
    tb = torch.arange(5)
    sp = torch.tensor([0, 3, -1, 7, 2])
    cand = torch.arange(20)
    phi = torch.randn(5, 20, 6)
    Pos = torch.zeros(5, 20, dtype=torch.bool)
    Pos[:, :2] = True
    Excl = torch.zeros(5, 20, dtype=torch.bool)
    n_ok = 0
    for des in designs:
        des = canon(des)
        d = 16
        torch.manual_seed(0)
        m = GymHGNN(gym_config(des, d, "t2"), meta)
        if des["conn"] == "skip-cat":
            assert m.in_widths == [d * (i + 1) for i in range(des["layers"])], m.in_widths
            assert m.out_width == d * (des["layers"] + 1) and all(p.in_features == m.out_width for p in m.proj.values())
            for i, conv in enumerate(m.convs):
                for c in conv.convs.values():
                    assert c.lin_l.in_channels == d * (i + 1) and c.lin_r.in_channels == d * (i + 1)
        else:
            assert m.in_widths == [d] * des["layers"]
        m.train()
        emb = m(gr)
        assert emb["leg"].shape == (30, d) and emb["tbill"].shape == (12, d)
        p1 = Part(k=0, tb=tb, sp=sp, cand=cand, phi=phi, Pos=Pos, Excl=Excl)
        p2 = Part(k=0, tb=tb, sp=sp, xb=gr["tbill"].x[tb], y=torch.tensor([1.0, 0, 0, 1, 0]))
        loss = btrain.listwise_softmax_loss(m.score_t1(emb, p1), Pos, Excl).mean() + \
            F.binary_cross_entropy_with_logits(m.score_t2(emb, p2), p2.y)
        loss.backward()
        assert torch.isfinite(loss)
        n_ok += 1
    # shared-head shapes for post = 1, relu
    m = GymHGNN(gym_config(GYM_REF, 16, "t2"), meta)
    assert [type(x).__name__ for x in m.link.q] == ["Linear", "ReLU", "Dropout", "Linear"]
    assert [type(x).__name__ for x in m.node.net] == ["Linear", "ReLU", "Dropout", "Linear"]
    # BatchNorm at eval: no pooling across evaluation bills
    des = canon(dict(HEAVIEST, dropout=0.0))
    m = GymHGNN(gym_config(des, 16, "t2"), meta)
    m.train()
    for _ in range(3):
        m(gr)                                           # populate running statistics
    m.eval()
    with torch.no_grad():
        s0 = m.score_t2(m(gr), Part(k=0, tb=tb, sp=sp, xb=gr["tbill"].x[tb]))
        g2 = gr.clone()
        g2["tbill"].x = gr["tbill"].x.clone()
        g2["tbill"].x[8:] += 5.0                        # change OTHER target bills (rows 8..11 are not in tb)
        s1 = m.score_t2(m(g2), Part(k=0, tb=tb, sp=sp, xb=g2["tbill"].x[tb]))
    assert torch.equal(s0, s1), "eval-mode scores depend on other target bills"
    # gym_ref has HeteroSAGE's parameter count at d = 128
    hs = HeteroSAGE(HeteroSAGEConfig(), meta)
    gref = GymHGNN(gym_config(GYM_REF, 128, "t2"), meta)
    assert _n_params(hs) == _n_params(gref), (_n_params(hs), _n_params(gref))
    out = dict(designs_checked=n_ok, skip_cat_dims="ok", bn_eval_independent=True, gym_ref_params_eq_heterosage=True)
    if verbose:
        print(out)
    return out
