"""Round 2, notebooks 07 / 08: GraphGym design space as a controlled random search over three model families.

What it is. GraphGym (You, Ying & Leskovec, NeurIPS 2020; CS224W lecture 19) describes a GNN by design dimensions and
studies them with a CONTROLLED RANDOM SEARCH: draw random base designs, change one dimension at a time with every other
dimension held at the base value, rank the values inside each (base, dimension) group and look at the distribution of
ranks per value. This module runs that search around our three incumbents and then confirms the best designs on fresh
seeds:
- LightGym (G3 knobs) and LineageGym (lineage_g3 knobs): G3 LightGCN-feat / lineage_g3 whose per-type mix-MLP (the only
  learned part of the G3 encoder) gets GraphGym knobs: hop connectivity conn {concat, mean, last}, mix-MLP depth post
  {1, 2, 3}, norm {none, layer, batch}, act {relu, prelu, swish} and dropout {0, 0.2, 0.5}. K = 2, lr and the TrainConfig
  stay at FROZEN. With (concat, 2, none, relu, incumbent dropout) both classes are the incumbents parameter for parameter
  (asserted by `equivalence_tests`).
- GymRGCN (G2 knobs): R-GCN with aggregation {mean, sum, max}, layers {1, 2, 3}, num_bases {2, 4, 8}, norm, act, dropout
  and connectivity {stack, skip-sum, skip-cat}. Its defaults reproduce baselines RGCN exactly (same state dict, same
  outputs; `unit_checks` and `equivalence_tests`).
- GH: the pilot GymHGNN of notebook graphgym_design (G1 HeteroSAGE along 9 GraphGym dimensions, width solved to the
  FROZEN HeteroSAGE parameter budget, lineage-count channel on t1). It is imported unchanged; its seed-100 pilot runs are
  reused only if the pilot code path is unchanged (`pilot_forward_check`) and each stored `sig` equals
  graphgym_design.run_sig under the current code.

Protocol (fold 117). Screening: seed 100, fit 109-115, early stopping on validation 116 (patience 3 for t1, 4 for t2),
validation only; screening values only rank designs inside a family, form candidates and apply the futility gate.
Confirmation: seeds 0, 1, 2 with the full TrainConfig on validation 116; pick = higher 3-seed mean of C1 / C2. Guard:
the pick and the reference on validation 115 (fit 109-114), seeds 0-2, pass / fail only. Final: refit 109-116 at the
same-seed E*, test 117 (reported only). Congress 118 is never built, 119 never loaded.

Why it stays leak-free. No model here adds an edge type or a feature: every family uses graphs.EDGE_TYPES (no tbill
source) and the baseline features; LineageGym reads lineage edges exactly as lineage_memory does (history bills of W_k
only). BatchNorm uses running statistics at evaluation, so a bill's score never depends on another evaluation bill
(unit-checked; checks.perturbation_test on every final pick). A training mini-batch with fewer than 2 target bills
normalises with the running statistics instead of crashing.
"""
from __future__ import annotations

import copy
import dataclasses
import difflib
import dis
import hashlib
import inspect
import json
import marshal
import math
import sys
import time
import types
import warnings
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from baselines import checks as bchecks
from baselines import config as bconfig
from baselines import report as breport
from baselines import train as btrain
from baselines.config import LightGCNConfig, RGCNConfig
from baselines.evaluate import auroc, block_metrics
from baselines.features import assert_allowed, phi_columns
from baselines.graphs import EDGE_TYPES, NODE_TYPES
from baselines.models import build_model
from baselines.models.heads import GraphModel, TypeEncoder
from baselines.models.lightgcn import TBILL_GROUPS, LightGCNFeat, block_dims
from baselines.models.rgcn import HIST_EDGE_TYPES as RG_HIST_EDGE_TYPES
from baselines.models.rgcn import RGCN, drop_mask, rgcn_layer

import improvements.graphgym_design as GG
import improvements.lineage_memory as LM
from improvements.lineage_memory import LineageConfig, LineageG3

# --- Constants ------------------------------------------------------------------------------------------------------
REPO = Path(__file__).resolve().parents[2]
NOTEBOOKS = REPO / "notebooks"
IMP = NOTEBOOKS / "improvements"
RESULTS_DIR = IMP / "results"
REFERENCE_DIR = NOTEBOOKS / "baselines_results" / "reference_fold117_3seeds"
REGISTRY_JSON = IMP / "registry.json"
PILOT_DIR = GG.OUT_DIR
PILOT_SNAPSHOT_DIR = RESULTS_DIR / "design_search_t1" / "pilot_code"
PILOT_PYC = PILOT_SNAPSHOT_DIR / "graphgym_design.pilot_run.cpython-311.pyc"
PILOT_STATIC = PILOT_SNAPSHOT_DIR / "static_check.json"
SLUG = {"t1": "design_search_t1", "t2": "design_search_t2"}
NOTEBOOK_ID = {"t1": "07", "t2": "08"}
FOLD, VAL, VAL2, MAX_CONGRESS = 117, 116, 115, 117
SUP_VAL = tuple(range(109, 116))
SUP_VAL2 = tuple(range(109, 115))
SUP_REFIT = tuple(range(109, 117))
SCREEN_SEED = GG.SCREEN_SEED                     # 100, outside the reported seeds {0, 1, 2}
CONFIRM_SEEDS = (0, 1, 2)
SCREEN_PATIENCE = {"t1": 3, "t2": 4}
TIE_EPS = dict(GG.TIE_EPS)                       # t1 0.0025, t2 0.005 (= D_TOL / 2)
METRIC = dict(GG.METRIC)
PROTOCOL = dict(GG.PROTOCOL)
D_TOL = dict(bconfig.D_TOL)
FP_EPS = 1e-12
PARAM_FLAG = 1.5
POOL_DIMS = ("norm", "act", "dropout")
CONFIG_SET = "design_search"
QUICK_MAX_RUNS = 3
EXPECTED_N_EVAL_VAL = {"t1": 5391, "t2": 11866}
LEARNED_BASELINES = {"t1": ("pair_mlp", "hetero_sage", "rgcn", "lightgcn"),
                     "t2": ("pair_mlp", "hetero_sage", "rgcn", "lightgcn", "TabGBDT", "TabLogReg")}
ALLOWED_PILOT_MODULE_CHANGES = ("N_BASE_MIN",)   # search-loop bookkeeping, not on any model / training path

NORMS = ("none", "layer", "batch")
ACTS = ("relu", "prelu", "swish")
LG_CONNS = ("concat", "mean", "last")
RG_CONNS = ("stack", "skip-sum", "skip-cat")
AGGRS = ("mean", "sum", "max")
LG_SPACE: dict[str, tuple] = {"conn": LG_CONNS, "post": (1, 2, 3), "norm": NORMS, "act": ACTS, "dropout": (0.0, 0.2, 0.5)}
RG_SPACE: dict[str, tuple] = {"aggr": AGGRS, "layers": (1, 2, 3), "num_bases": (2, 4, 8), "norm": NORMS, "act": ACTS,
                              "dropout": (0.0, 0.2, 0.5), "conn": RG_CONNS}
INT_DIMS = ("post", "layers", "num_bases", "pre")
FLOAT_DIMS = ("dropout", "lr")

FAMILIES = {
    ("t1", "LG"): dict(model="dsg_lineage", n_base=2, rng=2701, restrict={}, incumbent="lineage_g3",
                       label="LineageGym (lineage_g3 knobs)"),
    ("t1", "GH"): dict(model="dsg_gym_lin", pilot=True, incumbent=None, label="GymHGNN + lineage counts (pilot)"),
    ("t2", "G3"): dict(model="dsg_g3", n_base=3, rng=2801, restrict={}, incumbent="lightgcn",
                       label="LightGym (G3 knobs)"),
    ("t2", "RG"): dict(model="dsg_rgcn", n_base=2, rng=2802, restrict={"aggr": ("mean", "sum")}, incumbent="rgcn",
                       label="GymRGCN (G2 knobs)"),
    ("t2", "GH"): dict(model="dsg_gym", pilot=True, incumbent=None, label="GymHGNN (pilot)"),
}
TASK_FAMILIES = {"t1": ("LG", "GH"), "t2": ("G3", "RG", "GH")}
CLASS_OF = {"dsg_lineage": "LineageGym", "dsg_g3": "LightGym", "dsg_rgcn": "GymRGCN"}
DISPLAY = {"dsg_lineage": "07 LineageGym (G3+lineage, design search)",
           "dsg_gym_lin": "07 GymHGNN + lineage counts (design search)",
           "dsg_g3": "08 LightGym (G3, design search)", "dsg_rgcn": "08 GymRGCN (G2, design search)",
           "dsg_gym": "08 GymHGNN (design search)",
           "lineage_g3_ref115": "02 G3+lineage (reference, val 115)", "rgcn_ref115": "G2 R-GCN (reference, val 115)"}


# --- Building blocks -------------------------------------------------------------------------------------------------
class SafeBatchNorm1d(nn.BatchNorm1d):
    """BatchNorm1d (running statistics, momentum 0.1) that normalises a TRAINING batch of fewer than 2 rows with the
    running statistics (F.batch_norm with training=False) instead of raising. G3 encodes target bills lazily per
    mini-batch part, so a part can hold a single bill."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.training and x.shape[0] < 2:
            return F.batch_norm(x, self.running_mean, self.running_var, self.weight, self.bias, False, 0.0, self.eps)
        return super().forward(x)


def make_norm(kind: str, width: int) -> nn.Module:
    """none (Identity) | layer (LayerNorm) | batch (SafeBatchNorm1d)."""
    if kind == "none":
        return nn.Identity()
    if kind == "layer":
        return nn.LayerNorm(int(width))
    if kind == "batch":
        return SafeBatchNorm1d(int(width), momentum=0.1)
    raise ValueError(f"unknown norm {kind!r} (none | layer | batch)")


def gym_mlp(dims: list[int], dropout: float = 0.0, norm: str = "none", act: str = "relu") -> nn.Sequential:
    """Linear [-> norm] -> act [-> Dropout] per hidden layer, no activation after the last Linear. norm 'none' adds no
    module, so (none, relu) is heads.mlp module for module (same state-dict keys)."""
    layers: list[nn.Module] = []
    for i in range(len(dims) - 1):
        layers.append(nn.Linear(int(dims[i]), int(dims[i + 1])))
        if i < len(dims) - 2:
            if norm != "none":
                layers.append(make_norm(norm, dims[i + 1]))
            layers.append(GG.make_act(act, int(dims[i + 1])))
            if dropout:
                layers.append(nn.Dropout(dropout))
    return nn.Sequential(*layers)


class _GymBlockMLP(nn.Module):
    """z = LayerNorm(h0 + gym_mlp([h0 ; LN(block_1) ; ... ; LN(block_m)])). Replaces lightgcn._BlockMLP; the input and
    output LayerNorms stay, only the hidden layers get the knobs."""

    def __init__(self, d: int, dims: list[int], hidden: tuple, dropout: float, norm: str = "none", act: str = "relu"):
        super().__init__()
        self.lns = nn.ModuleList([nn.LayerNorm(int(x)) for x in dims])
        self.net = gym_mlp([d + int(sum(dims)), *[int(h) for h in hidden], d], dropout, norm, act)
        self.out_norm = nn.LayerNorm(d)

    def forward(self, h0: torch.Tensor, blocks: list[torch.Tensor]) -> torch.Tensor:
        x = torch.cat([h0] + [ln(b) for ln, b in zip(self.lns, blocks)], 1)
        return self.out_norm(h0 + self.net(x))


def keep_index(K: int, conn: str, dims: dict) -> dict:
    """Indices of the diffused blocks kept by `conn`: all of them (concat / mean), or only the hop-K blocks ('last':
    leg / comm hop K, and hop K of each target-bill group; hop 0 still enters through the residual h0)."""
    if conn != "last":
        return {t: list(range(len(dims[t]))) for t in dims}
    assert len(dims["tbill"]) == len(TBILL_GROUPS) * (K + 1), dims
    out = {t: ([K - 1] if K > 0 else []) for t in ("leg", "comm")}
    out["tbill"] = [g * (K + 1) + K for g in range(len(TBILL_GROUPS))]
    return out


def _check_choice(name: str, value, allowed) -> None:
    if value not in allowed:
        raise ValueError(f"bad design {name}={value!r} (allowed {allowed})")


class LightGym(LightGCNFeat):
    """G3 LightGCN-feat with GraphGym knobs on the per-type mix-MLP (conn, post, norm, act, dropout). The constructor
    builds the modules in the same order as LightGCNFeat, so the incumbent knobs give the same parameters for the same
    seed. 'last' reuses the cached concat diffusion and keeps the hop-K blocks only."""

    def __init__(self, cfg, meta: dict):
        GraphModel.__init__(self, cfg, meta)            # = LightGCNFeat.__init__ with _GymBlockMLP (same RNG order)
        d = int(cfg.d)
        conn = str(getattr(cfg, "conn", "concat"))
        post, norm, act = int(getattr(cfg, "post", 2)), str(getattr(cfg, "norm", "none")), str(getattr(cfg, "act", "relu"))
        _check_choice("conn", conn, LG_CONNS)
        _check_choice("post", post, (1, 2, 3))
        _check_choice("norm", norm, NORMS)
        _check_choice("act", act, ACTS)
        if cfg.mlp and int(cfg.mlp[-1]) != d:
            raise ValueError(f"mlp must end in d = {d}, got {cfg.mlp}")
        self.K, self.conn = int(cfg.K), conn
        self.combine = "mean" if conn == "mean" else "concat"
        if str(cfg.combine) != self.combine:
            raise ValueError(f"combine {cfg.combine!r} contradicts conn {conn!r}")
        self.encoder = TypeEncoder(meta, d, types=("leg", "comm", "tbill"))
        self.dims = block_dims(meta["x_dims"], self.K, self.combine)
        self.keep = keep_index(self.K, conn, self.dims)
        width = int(cfg.mlp[0]) if len(cfg.mlp) > 1 else 256
        hidden = (width,) * (post - 1)
        self.mix = nn.ModuleDict({t: _GymBlockMLP(d, [self.dims[t][i] for i in self.keep[t]], hidden, float(cfg.dropout),
                                                  norm, act) for t in ("leg", "comm", "tbill")})
        self.d = d

    def blocks(self, graph) -> dict:
        full = super().blocks(graph)
        if self.conn != "last":
            return full
        return {t: [full[t][i] for i in self.keep[t]] for t in full}


class LineageGym(LineageG3, LightGym):
    """lineage_g3 with the LightGym knobs. MRO LineageGym -> LineageG3 -> LightGym -> LightGCNFeat: LineageG3.__init__
    calls LightGym.__init__ (gym mix-MLPs) and then builds its lineage modules, so the lineage read, path_counts and
    g_lin are the round-1 code unchanged."""


def sum_aggregate(x_src: torch.Tensor, src: torch.Tensor, dst: torch.Tensor, n_dst: int) -> torch.Tensor:
    """Per-destination sum of x_src[src] (zeros for destinations without edges)."""
    out = torch.zeros(n_dst, x_src.shape[1], dtype=x_src.dtype, device=x_src.device)
    if src.numel() == 0:
        return out
    return out.index_add_(0, dst, x_src.index_select(0, src))


def max_aggregate(x_src: torch.Tensor, src: torch.Tensor, dst: torch.Tensor, n_dst: int) -> torch.Tensor:
    """Per-destination elementwise max of x_src[src]; 0 for destinations without edges (include_self=False)."""
    out = torch.zeros(n_dst, x_src.shape[1], dtype=x_src.dtype, device=x_src.device)
    if src.numel() == 0:
        return out
    idx = dst.unsqueeze(1).expand(-1, x_src.shape[1])
    return out.scatter_reduce(0, idx, x_src.index_select(0, src), reduce="amax", include_self=False)


def gym_rgcn_layer(conv, h: dict, graph, dst_types, drop_edge: float = 0.0, training: bool = False,
                   aggr: str = "mean") -> dict:
    """R-GCN layer with aggregation mean (= rgcn.rgcn_layer, reused), sum (no degree division; transform-order trick
    kept because the sum is linear) or max (messages W_r h_j are transformed BEFORE the max)."""
    if aggr == "mean":
        return rgcn_layer(conv, h, graph, dst_types, drop_edge, training)
    W = conv.dense()
    out = {t: h[t] @ conv.root + conv.bias for t in dst_types}
    for r, et in enumerate(EDGE_TYPES):
        s, _, t = et
        if t not in dst_types:
            continue
        ei = graph[et].edge_index
        if training and et in RG_HIST_EDGE_TYPES:
            keep = drop_mask(ei.shape[1], drop_edge, ei.device)
            if keep is not None:
                ei = ei[:, keep]
        n_src, n_dst = h[s].shape[0], h[t].shape[0]
        if aggr == "sum":
            if n_src <= n_dst:
                out[t] = out[t] + sum_aggregate(conv.apply(h[s], r, W), ei[0], ei[1], n_dst)
            else:
                out[t] = out[t] + conv.apply(sum_aggregate(h[s], ei[0], ei[1], n_dst), r, W)
        elif aggr == "max":
            out[t] = out[t] + max_aggregate(conv.apply(h[s], r, W), ei[0], ei[1], n_dst)
        else:
            raise ValueError(f"unknown aggr {aggr!r}")
    return out


class GymRGCN(RGCN):
    """G2 R-GCN with GraphGym knobs. Per layer and destination type: m = RGCN_aggr(h); a = Dropout(act(m)); z = h + a
    (skip-sum) | a (stack) | W_cat[t]([h ; a]) (skip-cat); h = norm(z). Defaults (mean, layer, relu, skip-sum) are
    RGCN.message_passing exactly; extra modules are created after RGCN's, and only for non-default knobs."""

    def __init__(self, cfg, meta: dict):
        super().__init__(cfg, meta)
        if self.impl != "manual":
            raise ValueError("GymRGCN needs impl='manual'")
        d = int(cfg.d)
        self.aggr = str(getattr(cfg, "aggr", "mean"))
        self.norm_kind = str(getattr(cfg, "norm", "layer"))
        self.act_kind = str(getattr(cfg, "act", "relu"))
        self.conn = str(getattr(cfg, "conn", "skip-sum"))
        _check_choice("aggr", self.aggr, AGGRS)
        _check_choice("norm", self.norm_kind, NORMS)
        _check_choice("act", self.act_kind, ACTS)
        _check_choice("conn", self.conn, RG_CONNS)
        if self.norm_kind != "layer":
            self.norms = nn.ModuleList([nn.ModuleDict({t: make_norm(self.norm_kind, d) for t in dst})
                                        for dst in self.layer_dst])
        self.acts = (nn.ModuleList([nn.ModuleDict({t: GG.make_act(self.act_kind, d) for t in dst})
                                    for dst in self.layer_dst]) if self.act_kind != "relu" else None)
        self.cat = (nn.ModuleList([nn.ModuleDict({t: nn.Linear(2 * d, d) for t in dst}) for dst in self.layer_dst])
                    if self.conn == "skip-cat" else None)

    def message_passing(self, h: dict, graph) -> dict:
        for i, (conv, norm, dst) in enumerate(zip(self.convs, self.norms, self.layer_dst)):
            m = gym_rgcn_layer(conv, h, graph, dst, self.drop_edge, self.training, self.aggr)
            new = dict(h)
            for t in dst:
                a = F.relu(m[t]) if self.acts is None else self.acts[i][t](m[t])
                a = F.dropout(a, self.dropout, self.training)
                if self.conn == "skip-sum":
                    z = h[t] + a
                elif self.conn == "stack":
                    z = a
                else:
                    z = self.cat[i][t](torch.cat([h[t], a], 1))
                new[t] = norm[t](z)
            h = new
        return h


# --- Configs ---------------------------------------------------------------------------------------------------------
@dataclass
class LightGymConfig(LightGCNConfig):
    """LightGCNConfig + GraphGym knobs of the mix-MLP (combine follows conn)."""
    conn: str = "concat"
    post: int = 2
    norm: str = "none"
    act: str = "relu"


@dataclass
class LineageGymConfig(LineageConfig):
    """LineageConfig (lineage_g3) + the LightGym knobs."""
    conn: str = "concat"
    post: int = 2
    norm: str = "none"
    act: str = "relu"


@dataclass
class GymRGCNConfig(RGCNConfig):
    """RGCNConfig + aggregation, norm, activation and connectivity (defaults = R-GCN)."""
    aggr: str = "mean"
    norm: str = "layer"
    act: str = "relu"
    conn: str = "skip-sum"


assert_allowed([f.name for cls in (LightGymConfig, LineageGymConfig, GymRGCNConfig) for f in dataclasses.fields(cls)]
               + list(DISPLAY))


def _fields(obj) -> dict:
    return {f.name: getattr(obj, f.name) for f in dataclasses.fields(obj)}


def space_of(fam: str) -> dict:
    return GG.SPACE if fam == "GH" else (RG_SPACE if fam == "RG" else LG_SPACE)


def canon_design(fam: str, design: dict) -> dict:
    """Typed design dict in the family's dimension order (values checked against the space)."""
    if fam == "GH":
        return GG.canon(design)
    out = {}
    for k, vals in space_of(fam).items():
        v = design[k]
        v = float(v) if k in FLOAT_DIMS else (int(v) if k in INT_DIMS else str(v))
        if v not in vals:
            raise ValueError(f"{fam}: {k}={v!r} is outside the space {vals}")
        out[k] = v
    return out


def design_str(fam: str, design: dict) -> str:
    if fam == "GH":
        return GG.design_str(design)
    d = canon_design(fam, design)
    if fam in ("LG", "G3"):
        return f"{d['conn']}/post{d['post']}/{d['norm']}/{d['act']}/do{d['dropout']:g}"
    return f"{d['aggr']}/L{d['layers']}/B{d['num_bases']}/{d['norm']}/{d['act']}/do{d['dropout']:g}/{d['conn']}"


def _vstr(v) -> str:
    return f"{v:g}" if isinstance(v, float) else str(v)


def incumbent_configs(task: str, fam: str) -> tuple:
    """(model config, TrainConfig) of the incumbent a family generalises: lineage_g3 APRIORI (LG), FROZEN lightgcn
    (G3) or FROZEN rgcn (RG). Deep copies."""
    if fam == "LG":
        e = LM.apriori_entries()[("lineage_g3", task)]
        return copy.deepcopy(e["model"]), copy.deepcopy(e["train"])
    if fam == "G3":
        return bconfig.model_config("lightgcn", task, "frozen")
    if fam == "RG":
        return bconfig.model_config("rgcn", task, "frozen")
    raise KeyError(f"family {fam!r} has no incumbent config")


def incumbent_design(task: str, fam: str) -> dict | None:
    """The incumbent as a design (base 0 of LG / G3 / RG); None for GH."""
    if fam == "GH":
        return None
    m, _ = incumbent_configs(task, fam)
    if fam in ("LG", "G3"):
        return canon_design(fam, dict(conn=m.combine, post=len(m.mlp), norm="none", act="relu", dropout=m.dropout))
    assert m.impl == "manual" and m.decomposition == "basis"
    return canon_design(fam, dict(aggr="mean", layers=m.layers, num_bases=m.num_bases, norm="layer", act="relu",
                                  dropout=m.dropout, conn="skip-sum"))


def base_tuned_on(task: str, fam: str) -> tuple:
    if fam in ("GH", "REF"):
        return ()
    return tuple(int(x) for x in incumbent_configs(task, fam)[0].tuned_on)


def stage_tuned_on(task: str, fam: str, stage: str) -> tuple:
    """tuned_on of a config at each stage: screening = the incumbent's; confirmation and the 115 check = + 116 (the
    candidates were chosen on 116); final refit = + 115 and 116 (the pick also passed the 115 guard)."""
    base = set(base_tuned_on(task, fam))
    if stage.startswith("screen"):
        extra = set()
    elif stage.startswith("refit"):
        extra = {VAL2, VAL}
    else:
        extra = {VAL}
    return tuple(sorted(base | extra))


def family_configs(task: str, fam: str, design: dict, tuned_on: tuple | None = None, d: int | None = None) -> tuple:
    """(registered model name, model config, TrainConfig) of a design. LG / G3 / RG start from the incumbent's config
    and TrainConfig (FROZEN; lr not searched); GH uses graphgym_design.gym_config / gym_train at width d."""
    name = FAMILIES[(task, fam)]["model"] if (task, fam) in FAMILIES else {"LG": "dsg_lineage", "G3": "dsg_g3",
                                                                            "RG": "dsg_rgcn"}[fam]
    if fam == "GH":
        if d is None:
            raise ValueError("GH needs the budget width d")
        ds = GG.canon(design)
        return name, GG.gym_config(ds, int(d), task, tuple(tuned_on or ())), GG.gym_train(ds, task)
    ds = canon_design(fam, design)
    m0, t0 = incumbent_configs(task, fam)
    kw = _fields(m0)
    if tuned_on is not None:
        kw["tuned_on"] = tuple(sorted(set(int(x) for x in tuned_on)))
    if fam in ("LG", "G3"):
        kw.update(conn=ds["conn"], post=ds["post"], norm=ds["norm"], act=ds["act"], dropout=ds["dropout"],
                  combine="mean" if ds["conn"] == "mean" else "concat")
        cls = LineageGymConfig if fam == "LG" else LightGymConfig
    else:
        kw.update(aggr=ds["aggr"], layers=ds["layers"], num_bases=ds["num_bases"], norm=ds["norm"], act=ds["act"],
                  dropout=ds["dropout"], conn=ds["conn"])
        cls = GymRGCNConfig
    return name, cls(**kw), copy.deepcopy(t0)


def reference_configs(task: str, model: str) -> tuple:
    """(registered name, model config, TrainConfig) of the adoption reference (lineage_g3 APRIORI or a FROZEN GNN)."""
    if model == "lineage_g3":
        e = LM.apriori_entries()[("lineage_g3", task)]
        return "lineage_g3", copy.deepcopy(e["model"]), copy.deepcopy(e["train"])
    if model in ("pair_mlp", "hetero_sage", "rgcn", "lightgcn"):
        m, t = bconfig.model_config(model, task, "frozen")
        return model, m, t
    raise ValueError(f"no trainable config for reference {model!r} (115 check impossible)")


# --- Registration ------------------------------------------------------------------------------------------------------
def register(models_mod, config_mod) -> pd.DataFrame:
    """Register LightGym / LineageGym / GymRGCN (dsg_g3, dsg_lineage, dsg_rgcn), the pilot GymHGNN under gym_hgnn,
    dsg_gym_lin and dsg_gym, and lineage_g3 (needed for the t1 reference on validation 115). APRIORI / FROZEN entries
    are the incumbent designs (tuned_on of the incumbent). Returns a table of what was registered."""
    rows = []
    for name, fam in (("dsg_lineage", "LG"), ("dsg_g3", "G3"), ("dsg_rgcn", "RG")):
        models_mod.REGISTRY[name] = ("improvements.design_space", CLASS_OF[name])
        models_mod.DISPLAY[name] = DISPLAY[name]
        cfg_cls = {"LG": LineageGymConfig, "G3": LightGymConfig, "RG": GymRGCNConfig}[fam]
        config_mod.MODEL_CFG_CLASS[name] = cfg_cls
        for task in ("t1", "t2"):
            _, m, t = family_configs(task, fam, incumbent_design(task, fam))
            config_mod.APRIORI[(name, task)] = dict(model=m, train=t)
            config_mod.FROZEN[(name, task)] = copy.deepcopy(dict(model=m, train=t))
        rows.append(dict(name=name, cls=CLASS_OF[name], module="improvements.design_space", display=DISPLAY[name]))
    GG.register(models_mod, config_mod)
    for name in ("dsg_gym_lin", "dsg_gym"):
        models_mod.REGISTRY[name] = ("improvements.graphgym_design", "GymHGNN")
        models_mod.DISPLAY[name] = DISPLAY[name]
        config_mod.MODEL_CFG_CLASS[name] = GG.GymConfig
        for task in ("t1", "t2"):
            e = dict(model=GG.gym_config(GG.GYM_REF, 128, task), train=GG.gym_train(GG.GYM_REF, task))
            config_mod.APRIORI[(name, task)] = e
            config_mod.FROZEN[(name, task)] = copy.deepcopy(e)
        rows.append(dict(name=name, cls="GymHGNN", module="improvements.graphgym_design", display=DISPLAY[name]))
    if "lineage_g3" not in models_mod.REGISTRY:
        models_mod.REGISTRY["lineage_g3"] = ("improvements.lineage_memory", "LineageG3")
        models_mod.DISPLAY.setdefault("lineage_g3", "02 G3+lineage")
        config_mod.MODEL_CFG_CLASS["lineage_g3"] = LineageConfig
        ent = LM.apriori_entries()
        for task in ("t1", "t2"):
            config_mod.APRIORI[("lineage_g3", task)] = ent[("lineage_g3", task)]
            config_mod.FROZEN[("lineage_g3", task)] = copy.deepcopy(ent[("lineage_g3", task)])
    rows.append(dict(name="lineage_g3", cls=models_mod.REGISTRY["lineage_g3"][1],
                     module=models_mod.REGISTRY["lineage_g3"][0], display=models_mod.DISPLAY["lineage_g3"]))
    for name in ("lineage_g3_ref115", "rgcn_ref115"):
        models_mod.DISPLAY[name] = DISPLAY[name]
    return pd.DataFrame(rows)


# --- Keys, signatures, JSON ------------------------------------------------------------------------------------------
def _sha1(b: bytes) -> str:
    return hashlib.sha1(b).hexdigest()


def _file_sha1(rel: str) -> str:
    return _sha1((NOTEBOOKS / rel).read_bytes())


_CODE_FILES = {
    "LG": ("baselines/models/heads.py", "baselines/models/lightgcn.py", "improvements/lineage_memory.py",
           "baselines/train.py"),
    "G3": ("baselines/models/heads.py", "baselines/models/lightgcn.py", "baselines/train.py"),
    "RG": ("baselines/models/heads.py", "baselines/models/rgcn.py", "baselines/train.py"),
    "GH": ("improvements/graphgym_design.py", "improvements/lineage_memory.py", "baselines/models/heads.py",
           "baselines/models/hetero_sage.py", "baselines/train.py"),
    "REF": ("baselines/models/heads.py", "baselines/models/lightgcn.py", "baselines/models/rgcn.py",
            "baselines/models/hetero_sage.py", "improvements/lineage_memory.py", "baselines/train.py"),
}
_CODE_SIG: dict = {}


def _code_objects(fam: str) -> tuple:
    common = (SafeBatchNorm1d, make_norm, GG.make_act)
    if fam == "LG":
        return common + (gym_mlp, _GymBlockMLP, keep_index, LightGym, LineageGym)
    if fam == "G3":
        return common + (gym_mlp, _GymBlockMLP, keep_index, LightGym)
    if fam == "RG":
        return common + (sum_aggregate, max_aggregate, gym_rgcn_layer, GymRGCN)
    return ()


def code_sig(fam: str) -> str:
    """sha1 of the source of the family's model code in this module plus the files it depends on."""
    if fam not in _CODE_SIG:
        parts = [inspect.getsource(o) for o in _code_objects(fam)]
        parts += [f + ":" + _file_sha1(f) for f in _CODE_FILES[fam]]
        _CODE_SIG[fam] = _sha1("\n".join(parts).encode())
    return _CODE_SIG[fam]


def run_key(task: str, fam: str, design, seed: int, sup, val, stage: str, train_over: dict | None = None,
            variant: str = "") -> str:
    """sha1 over (task, family, canonical design, seed, supervision, validation Congress, stage, train overrides,
    variant): the resumability key of one fit."""
    des = None if design is None else canon_design(fam, design)
    blob = dict(task=task, family=fam, design=des, seed=int(seed), sup=[int(k) for k in sup],
                val=None if val is None else int(val), stage=stage, train=train_over or {}, variant=variant)
    return _sha1(json.dumps(blob, sort_keys=True, default=str).encode())


def ref_key(task: str, model: str, seed: int, sup, val: int, stage: str, variant: str = "") -> str:
    """Resumability key of a reference fit (no design)."""
    blob = dict(task=task, ref=model, seed=int(seed), sup=[int(k) for k in sup], val=int(val), stage=stage, variant=variant)
    return _sha1(json.dumps(blob, sort_keys=True).encode())


def run_sig(fam: str, mcfg, tcfg, quick: bool) -> str:
    """sha1 of what a fit depends on beyond its key: the model code, the full model / train configs, quick mode."""
    blob = dict(code=code_sig(fam), model=bconfig.config_dict(mcfg), train=bconfig.config_dict(tcfg), quick=bool(quick))
    return _sha1(json.dumps(blob, sort_keys=True, default=str).encode())


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (Path, set)):
        return str(o) if isinstance(o, Path) else sorted(o)
    return str(o)


def _dumps(obj, indent=None) -> str:
    return json.dumps(obj, default=_json_default, indent=indent)


class Store:
    """Append-only jsonl of fit records (last record per key wins) plus an optional CSV of result rows (Row schema with
    a leading `key` column). A partial last line (killed run) is ignored."""

    def __init__(self, jsonl: Path, rows_csv: Path | None = None):
        self.jsonl, self.rows_csv = Path(jsonl), (Path(rows_csv) if rows_csv else None)

    def load(self) -> dict:
        out = {}
        if self.jsonl.exists():
            for line in self.jsonl.read_text().splitlines():
                if not line.strip():
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                out[rec["key"]] = rec
        return out

    def append(self, rec: dict, rows: pd.DataFrame | None = None) -> None:
        self.jsonl.parent.mkdir(parents=True, exist_ok=True)
        if rows is not None and self.rows_csv is not None and len(rows):
            r = rows.copy()
            r.insert(0, "key", rec["key"])
            r.to_csv(self.rows_csv, mode="a", header=not self.rows_csv.exists(), index=False)
        with open(self.jsonl, "a") as f:
            f.write(_dumps(rec) + "\n")
            f.flush()

    def rows(self, keys) -> pd.DataFrame:
        cols = ["key"] + breport.ROW_COLS
        if self.rows_csv is None or not self.rows_csv.exists():
            return pd.DataFrame(columns=cols)
        df = pd.read_csv(self.rows_csv)
        df = df[df.key.isin(list(keys))].drop_duplicates(["key", "metric"], keep="last")
        return df.reset_index(drop=True)


# --- Session -----------------------------------------------------------------------------------------------------------
def guard_fold_data(d, sup, ev) -> dict:
    """Every FoldData used here: supervision / evaluation exactly as planned, nothing above 117, no 118 / 119."""
    assert tuple(d.fit_congresses) == tuple(sup), f"fit Congresses {d.fit_congresses} != {tuple(sup)}"
    assert tuple(d.congresses) == tuple(sup) + (int(ev),), f"Congresses {d.congresses}"
    assert max(d.congresses) <= MAX_CONGRESS and 118 not in d.congresses and 119 not in d.congresses
    assert int(ev) not in d.fit_congresses
    assert max(d.title.fitted_on) <= max(d.fit_congresses)
    if "t1" in d.tasks:
        assert tuple(d.phi_fitted_on) == tuple(d.fit_congresses)
    return dict(fit=list(d.fit_congresses), eval=int(ev), max_congress=int(max(d.congresses)))


class Session:
    """One notebook run of one task: corpus, RunConfig, output folder, stores, plans, timers and guard events.

    Stores (results/<slug>/): screening_runs.jsonl (screening; pilot GH records copied with source 'pilot'),
    confirm_runs.jsonl + confirm_rows.csv (confirmation, 115 check, final refit). progress.log gets one line per fit."""

    def __init__(self, task: str, corpus, cfg, out_dir: Path | None = None, printer=print):
        assert task in ("t1", "t2")
        assert not cfg.locked_118, "Congress 118 is locked"
        assert task in cfg.tasks, f"{task} not in RunConfig.tasks {cfg.tasks}"
        self.task, self.corpus, self.cfg, self.printer = task, corpus, cfg, printer
        self.quick = bool(cfg.quick)
        out = Path(out_dir) if out_dir else RESULTS_DIR / SLUG[task]
        self.out = out / "quick" if self.quick else out
        self.out.mkdir(parents=True, exist_ok=True)
        self.t_start = time.time()
        self.screen = Store(self.out / "screening_runs.jsonl")
        self.runs = Store(self.out / "confirm_runs.jsonl", self.out / "confirm_rows.csv")
        self.progress = self.out / "progress.log"
        self.events: list = []
        self.timings: dict = {}
        self.plans: dict = {}
        self.dropped: dict = {}
        self.provenance: dict = {}
        self.ref: dict | None = None
        self.models: dict = {}
        self._data: dict = {}
        self._gh: dict = {}
        self._inc_params: dict = {}
        self.frozen = (self.out / "candidates.json").exists()
        self.line(f"=== session start {time.strftime('%Y-%m-%d %H:%M:%S')} task {task} quick {self.quick} "
                  f"threads {torch.get_num_threads()}" + (" | candidates frozen (no new screening)" if self.frozen else ""))

    # --- bookkeeping ---------------------------------------------------------------------------------------------
    def elapsed_min(self) -> float:
        return (time.time() - self.t_start) / 60

    def line(self, msg: str) -> None:
        """One flushed printed line, also appended to progress.log (visible with tail -f while a cell runs)."""
        self.printer(msg, flush=True) if self.printer is print else self.printer(msg)
        with open(self.progress, "a") as f:
            f.write(msg + "\n")

    def event(self, kind: str, **kw) -> None:
        self.events.append(dict(event=kind, at_min=round(self.elapsed_min(), 2), **kw))

    @contextmanager
    def phase(self, name: str):
        t = time.time()
        try:
            yield
        finally:
            self.timings[name] = round(self.timings.get(name, 0.0) + time.time() - t, 1)

    # --- data ------------------------------------------------------------------------------------------------------
    def data(self, kind: str):
        """Cached FoldData: 'val' (fit 109-115, eval 116), 'val115' (fit 109-114, eval 115) or 'refit' (fit 109-116,
        eval 117). Built through btrain.fold_data / custom_fold_data at call time (so a normaliser patch applies)."""
        if kind in self._data:
            return self._data[kind]
        c, cfg = self.corpus, self.cfg
        if kind == "val":
            d, sup, ev = btrain.fold_data(c, FOLD, "val", 0, cfg), SUP_VAL, VAL
        elif kind == "val115":
            d, sup, ev = btrain.custom_fold_data(c, list(SUP_VAL2), VAL2, 0, cfg), SUP_VAL2, VAL2
        elif kind == "refit":
            d, sup, ev = btrain.fold_data(c, FOLD, "refit", 0, cfg), SUP_REFIT, FOLD
        else:
            raise KeyError(kind)
        guard_fold_data(d, sup, ev)
        self._data[kind] = d
        return d

    def meta(self, data=None) -> dict:
        d = data if data is not None else self.data("val")
        return dict(d.meta, phi_dim=len(phi_columns(PROTOCOL[self.task])), task=self.task, protocol=PROTOCOL[self.task])

    def gh(self) -> dict:
        """GymHGNN context: task meta, FROZEN HeteroSAGE parameter budget and the pilot memory probe (read only)."""
        if not self._gh:
            d = self.data("val")
            meta = GG.task_meta(d, self.task)
            ref = GG.reference_params(meta, self.task)
            p = PILOT_DIR / "memory_probe.json"
            if p.exists():
                probe = json.loads(p.read_text())
            else:
                mine = self.out / "memory_probe.json"
                probe = json.loads(mine.read_text()) if mine.exists() else GG.memory_probe(d, meta, ref, self.task)
                mine.write_text(_dumps(probe, 1))
            self._gh = dict(meta=meta, ref=ref, probe=probe)
        return self._gh

    def gh_width(self, design: dict) -> tuple:
        g = self.gh()
        return GG.solve_d(GG.canon(design), g["meta"], g["ref"], self.task)

    def configs(self, fam: str, design: dict | None, stage: str = "confirm", tuned_on: tuple | None = None) -> tuple:
        """(registered name, model config, TrainConfig, EvalResult model name) of a family design at a stage."""
        if fam == "REF":
            name, m, t = reference_configs(self.task, self.ref["model"])
            return name, m, t, f"{self.ref['model']}_ref115"
        tuned = stage_tuned_on(self.task, fam, stage) if tuned_on is None else tuple(tuned_on)
        if fam == "GH":
            d, _ = self.gh_width(design)
            if d is None:
                raise ValueError(f"GH design {design} has no width under the parameter budget")
            name, m, t = family_configs(self.task, fam, design, tuned, d)
        else:
            name, m, t = family_configs(self.task, fam, design, tuned)
        return name, m, t, FAMILIES[(self.task, fam)]["model"]

    def incumbent_params(self, fam: str) -> int:
        """Parameter count of the family's incumbent (GH: the FROZEN HeteroSAGE budget)."""
        if fam not in self._inc_params:
            if fam == "GH":
                self._inc_params[fam] = int(self.gh()["ref"])
            else:
                name, m, _ = reference_configs(self.task, FAMILIES[(self.task, fam)]["incumbent"])
                self._inc_params[fam] = count_params(name, m, self.meta())
        return self._inc_params[fam]

    def families(self) -> tuple:
        return tuple(f for f in TASK_FAMILIES[self.task] if f not in self.dropped)


def count_params(name: str, mcfg, meta: dict) -> int:
    """Exact parameter count of a registered model built on the meta device (no memory, no RNG use)."""
    with torch.device("meta"):
        m = build_model(name, mcfg, meta)
    return int(sum(p.numel() for p in m.parameters()))


def mem_limit_bytes() -> float:
    return GG.guard_gb(dict(limit_gb=GG.MEM_LIMIT_GB, total_ram_gb=GG.total_ram_gb())) * 1e9


def guarded_fit(name: str, task: str, mcfg, tcfg, data, sup, val, test_congress: int, seed: int,
                stop_epoch: int | None = None, horizon_epochs: int | None = None) -> dict:
    """train.fit with the pilot's guards (EpochHook: NaN / inf loss -> 'diverged', RSS over the guard -> 'oom').
    Returns dict(fit, status ok | diverged | oom, error, wall_s)."""
    hook = GG.EpochHook(mem_limit_bytes())
    t = time.time()
    fv, status, err = None, "ok", None
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fv = btrain.fit(name, task, mcfg, tcfg, data, list(sup), val, test_congress, PROTOCOL[task],
                            stop_epoch=stop_epoch, horizon_epochs=horizon_epochs, seed=seed, log=hook)
    except GG.NonFiniteLossError as e:
        status, err = "diverged", str(e)
    except GG.MemoryGuardError as e:
        status, err = "oom", str(e)
    except MemoryError as e:
        status, err = "oom", repr(e)
    except RuntimeError as e:
        if not any(s in str(e).lower() for s in GG._MEM_MSG):
            raise
        status, err = "oom", str(e)[:300]
    return dict(fit=fv, status=status, error=err, wall_s=time.time() - t)


def predict_eval(model, data, task: str, k: int) -> tuple:
    """(scores, headline metric, all scores finite) of a model on Congress k (eval mode)."""
    cols = phi_columns(PROTOCOL[task])
    if task == "t1":
        S = btrain.predict_t1(model, data, k, cols)
        finite = all(bool(np.isfinite(s).all()) for s in S)
        if not finite or not S:
            return S, float("nan"), finite
        per = np.vstack([block_metrics(s, b, btrain.EVAL_TIEBREAK) for s, b in zip(S, data.blocks[k])])
        return S, float(per[:, 1].mean()), True
    s = btrain.predict_t2(model, data, k)
    finite = bool(np.isfinite(s).all())
    return s, (auroc(s, data.t2[k]["y"]) if finite else float("nan")), finite


def make_result(task: str, name: str, scores, data, k: int, fold: int, role: str, seed: int, sup, selection: str):
    """EvalResult through train.t1_result / t2_result (the baselines' functions and bill codes)."""
    common = dict(kind="gnn", config_set=CONFIG_SET, seed=int(seed), sup=btrain._rng(list(sup)), selection=selection)
    if task == "t1":
        r = btrain.t1_result(name, scores, data, k, fold, role, PROTOCOL[task], **common)
    else:
        r = btrain.t2_result(name, scores, data, k, fold, role, **common)
    return r


# --- Pilot code check and reuse -----------------------------------------------------------------------------------------
GH_CODE_PATH = ("GymHGNN", "GymConfig", "head_mlp", "make_act", "make_norm", "gym_config", "gym_train", "canon",
                "solve_d", "count_params", "task_meta", "reference_params", "_n_params", "screen_run", "val_result",
                "EpochHook", "run_sig", "run_key", "feasibility", "mem_estimate_gb", "activation_proxy", "guard_gb",
                "_rss_bytes", "RSSSampler")


def _code_walk(c, prefix: str = "") -> dict:
    out, seen = {}, {}
    for x in c.co_consts:
        if isinstance(x, types.CodeType):
            n = x.co_name
            seen[n] = seen.get(n, 0) + 1
            q = prefix + n + ("" if seen[n] == 1 else f"#{seen[n]}")
            out[q] = x
            out.update(_code_walk(x, q + "."))
    return out


def _code_norm(c):
    if isinstance(c, types.CodeType):
        return (c.co_code, tuple(_code_norm(x) for x in c.co_consts), c.co_names, c.co_varnames, c.co_freevars,
                c.co_cellvars)
    return c


def _module_changes(old, new) -> list[str]:
    """Global names whose module-level assignment differs between two module code objects."""
    def seq(c):
        return [(i.opname, i.argval.co_name if isinstance(i.argval, types.CodeType) else repr(i.argval))
                for i in dis.get_instructions(c)]
    a, b = seq(old), seq(new)
    out = set()
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(a=a, b=b, autojunk=False).get_opcodes():
        if tag == "equal":
            continue
        for op, arg in b[j1:]:
            if op in ("STORE_NAME", "STORE_GLOBAL"):
                out.add(arg.strip("'"))
                break
    return sorted(out)


def pilot_forward_check() -> dict:
    """Did the GymHGNN code path change between the pilot runs (21:29-23:25 on 2026-12-04) and now?

    graphgym_design.py was rewritten at 23:27, after the last pilot run. Its pilot-time bytecode was saved before any
    later import could overwrite it (results/design_search_t1/pilot_code/). Here every code object on the model /
    training path (GymHGNN and its methods, head_mlp, make_act / make_norm, gym_config / gym_train, solve_d, screen_run,
    run_sig, ...) is compared with the current source, plus the module-level assignments; dependency files are compared
    by sha1 with the static check written alongside the snapshot. status 'unchanged' (reuse allowed), 'changed' or
    'unverified' (both mean: the pilot runs are stale)."""
    out = dict(status="unverified", method=None, changed_code=[], module_changes=[], deps_changed=[], notes=[])
    static = json.loads(PILOT_STATIC.read_text()) if PILOT_STATIC.exists() else None
    src = Path(GG.__file__)
    if static:
        for f, h in static["sha1"].items():
            if f == "improvements/graphgym_design.py":
                continue
            if _file_sha1(f) != h:
                out["deps_changed"].append(f)
    else:
        out["notes"].append("static_check.json missing: dependency files not verified")
    if PILOT_PYC.exists() and sys.version_info[:2] == (3, 11):
        # the snapshot is this repo's own compiled module (copied from __pycache__ by the search builder), not
        # external data; marshal only rebuilds code objects here, nothing is executed
        old = marshal.loads(PILOT_PYC.read_bytes()[16:])
        new = compile(src.read_text(), str(src), "exec")
        o, n = _code_walk(old), _code_walk(new)
        for q in sorted(set(o) | set(n)):
            if q.split(".")[0].split("#")[0] not in GH_CODE_PATH:
                continue
            if q not in o or q not in n or _code_norm(o[q]) != _code_norm(n[q]):
                out["changed_code"].append(q)
        out["module_changes"] = _module_changes(old, new)
        out["method"] = "bytecode diff against the pilot-time pyc snapshot"
    elif static and _file_sha1("improvements/graphgym_design.py") == static["sha1"]["improvements/graphgym_design.py"]:
        out["changed_code"] = list(static["diff_result"]["code_objects_changed"])
        out["module_changes"] = [s.split(":")[0] for s in static["diff_result"]["module_level_changes"]]
        out["method"] = "static record (source unchanged since the recorded bytecode diff)"
    else:
        out["notes"].append("no Python 3.11 bytecode snapshot and the source changed since the static check")
    if out["method"] is not None:
        bad_mod = [m for m in out["module_changes"] if m not in ALLOWED_PILOT_MODULE_CHANGES]
        out["status"] = "changed" if (out["changed_code"] or bad_mod or out["deps_changed"]) else "unchanged"
    out["forward_path_changed"] = out["status"] != "unchanged"
    return out


def verify_pilot_validation_only() -> dict:
    """The pilot never scored a test Congress for a round-2 candidate: every pilot run and result row is fold 117,
    validation 116; and no round2_final test rows of GymHGNN exist. Raises otherwise."""
    runs = GG.load_runs(PILOT_DIR)
    assert all(r.get("fold") == FOLD and r.get("val_congress") == VAL for r in runs.values()), "pilot run outside val 116"
    rows_p = PILOT_DIR / "search_rows.csv"
    n_rows = 0
    if rows_p.exists():
        rows = pd.read_csv(rows_p)
        n_rows = len(rows)
        assert (rows.role == "val").all() and (rows.fold == FOLD).all(), "pilot result rows include a non-validation row"
    r2 = RESULTS_DIR / "round2_final" / "results.csv"
    test_rows = 0
    if r2.exists():
        df = pd.read_csv(r2)
        test_rows = int(((df.role == "test") & df.model.astype(str).str.startswith("gym_")).sum())
        assert test_rows == 0, "round2_final holds test rows of GymHGNN designs"
    return dict(pilot_runs=len(runs), pilot_rows=n_rows, all_val116=True, round2_final_gym_test_rows=test_rows)


def _gg_status(s: str) -> str:
    s = str(s or "")
    if s == "ok":
        return "ok"
    if s == "failed_nan":
        return "diverged"
    if s.startswith("failed"):
        return "oom"
    if s.startswith("infeasible"):
        return "infeasible"
    return s or "missing"


def _from_gg(r: dict, spec: dict, source: str) -> dict:
    """A graphgym_design screening record in this module's record format."""
    return dict(key=r["key"], sig=r["sig"], source=source, task=r["task"], family="GH", base=spec.get("base"),
                dim=spec.get("dim"), value=spec.get("value"), design=GG.canon(r["design"]), run_id=spec["run_id"],
                pilot_run_id=r.get("run_id"), seed=int(r["seed"]), fold=int(r["fold"]), val_congress=int(r["val_congress"]),
                sup=btrain._rng(list(SUP_VAL)), stage="screen", status=_gg_status(r.get("status")),
                val=r.get("val_metric"), val_smooth=r.get("val_smooth"), best_epoch=r.get("best_epoch"),
                epochs_run=r.get("epochs_run"), max_epochs=r.get("max_epochs"), hit_max_epochs=r.get("hit_max_epochs"),
                wall_s=r.get("wall_s"), n_params=r.get("params"), param_ratio=r.get("params_ratio"), d=r.get("d"),
                started=r.get("started"), threads=r.get("threads"), quick=bool(r.get("quick")), error=r.get("error"),
                n_eval=r.get("n_eval"))


# --- Screening plans ----------------------------------------------------------------------------------------------------
def draw_bases(fam: str, space: dict, n_base: int, seed: int, base0: dict, restrict: dict) -> list[dict]:
    """[base0] + bases drawn uniformly from the grid with numpy default_rng(seed) (dimension order of the space;
    `restrict` narrows a dimension's draw domain); duplicates are redrawn."""
    rng = np.random.default_rng(int(seed))
    bases, seen, draws = [canon_design(fam, base0)], {_dumps(canon_design(fam, base0))}, 0
    while len(bases) < n_base:
        draws += 1
        if draws > 10_000:
            raise RuntimeError("could not draw distinct bases")
        des = {}
        for k, vals in space.items():
            dom = tuple(restrict.get(k, vals))
            des[k] = dom[int(rng.integers(len(dom)))]
        des = canon_design(fam, des)
        s = _dumps(des)
        if s in seen:
            continue
        seen.add(s)
        bases.append(des)
    return bases


def _screen_train_over(task: str) -> dict:
    return {"patience": SCREEN_PATIENCE[task]}


def _spec_sig(sess: Session, fam: str, design: dict) -> tuple:
    """(run key, sig) of a screening run of a design."""
    task = sess.task
    if fam == "GH":
        d, p = sess.gh_width(design)
        return GG.run_key(task, GG.canon(design), SCREEN_SEED, FOLD), GG.run_sig(task, GG.canon(design), d, p)
    name, m, t = family_configs(task, fam, design)
    t = dataclasses.replace(t, patience=SCREEN_PATIENCE[task])
    key = run_key(task, fam, design, SCREEN_SEED, SUP_VAL, VAL, "screen", _screen_train_over(task))
    return key, run_sig(fam, m, t, sess.quick)


def screen_plan(sess: Session, fam: str) -> dict:
    """Controlled random search plan of a family: bases (base 0 = the incumbent; GH: the pilot's base 0), and per base
    the base run plus every other value of one dimension with the rest fixed (base-major order). Groups list the
    members of every (base, dimension) group. Saved to screening_plan.json."""
    task = sess.task
    space = space_of(fam)
    if fam == "GH":
        pplan = json.loads((PILOT_DIR / "search_plan.json").read_text())["tasks"][task]
        bases = [GG.canon(pplan["bases"][0])]
        info = dict(source="pilot search_plan.json base 0 (numpy seed %d)" % pplan["seed"], n_base=1)
    else:
        f = FAMILIES[(task, fam)]
        bases = draw_bases(fam, space, f["n_base"], f["rng"], incumbent_design(task, fam), f["restrict"])
        info = dict(source="base 0 = incumbent; bases 1.. from numpy default_rng(%d)" % f["rng"], n_base=f["n_base"],
                    restrict={k: list(v) for k, v in f["restrict"].items()})
    specs, groups, sigs = [], [], {}

    def add(base_i, dim, value, des, run_id):
        key, sig = _spec_sig(sess, fam, des)
        if key not in sigs:
            sigs[key] = sig
            sp = dict(family=fam, base=base_i, dim=dim, value=value, design=des, run_id=run_id, key=key, sig=sig)
            if fam == "GH":
                sp["pilot_run_id"] = GG._run_id(task, base_i, dim, value)
            specs.append(sp)
        return key

    for b, base in enumerate(bases):
        bkey = add(b, None, None, base, f"{fam}.b{b}.base")
        for dim, vals in space.items():
            members = []
            for v in vals:
                if v == base[dim]:
                    members.append(dict(value=v, key=bkey))
                    continue
                des = canon_design(fam, dict(base, **{dim: v}))
                members.append(dict(value=v, key=add(b, dim, v, des, f"{fam}.b{b}.{dim}={_vstr(v)}")))
            groups.append(dict(base=b, dim=dim, base_value=base[dim], members=members))
    plan = dict(task=task, family=fam, bases=bases, specs=specs, groups=groups, extra=[], sigs=sigs,
                incumbent=incumbent_design(task, fam), space={k: list(v) for k, v in space.items()}, **info)
    sess.plans[fam] = plan
    p = sess.out / "screening_plan.json"
    allp = json.loads(p.read_text()) if p.exists() else {}
    allp[fam] = {k: v for k, v in plan.items() if k != "sigs"}
    p.write_text(_dumps(allp, 1))
    return plan


def plan_table(sess: Session) -> pd.DataFrame:
    """One row per base design of every planned family."""
    rows = []
    for fam, plan in sess.plans.items():
        for b, base in enumerate(plan["bases"]):
            rows.append(dict(family=fam, base=b, design=design_str(fam, base),
                             incumbent=bool(plan["incumbent"] is not None and base == plan["incumbent"]),
                             runs=sum(1 for s in plan["specs"] if s["base"] == b)))
    return pd.DataFrame(rows).set_index(["family", "base"])


def valid_records(sess: Session, fam: str) -> dict:
    """{key: record} of the family's screening records whose sig matches the plan (stale records are ignored)."""
    plan = sess.plans[fam]
    out = {}
    for k, r in sess.screen.load().items():
        if r.get("family") == fam and r.get("task") == sess.task and plan["sigs"].get(k) == r.get("sig"):
            if r.get("status") != "skipped":
                out[k] = r
    return out


def ingest_pilot(sess: Session, check: dict) -> pd.DataFrame:
    """Copy the pilot GymHGNN seed-100 runs of base 0 into screening_runs.jsonl (source 'pilot') when the forward path
    is unchanged and each stored sig equals graphgym_design.run_sig recomputed now. If the code path changed, GH is
    dropped from this notebook (sess.dropped['GH']). Returns the provenance table."""
    plan = sess.plans["GH"]
    if check["status"] != "unchanged":
        sess.dropped["GH"] = f"pilot forward path {check['status']}: {check}"
        sess.event("gh_dropped", reason=sess.dropped["GH"])
        return pd.DataFrame([dict(run_id=s["run_id"], status="stale (code path " + check["status"] + ")")
                             for s in plan["specs"]])
    pilot = GG.load_runs(PILOT_DIR)
    have = sess.screen.load()
    rows = []
    for s in plan["specs"]:
        r = pilot.get(s["key"])
        row = dict(run_id=s["run_id"], pilot_run_id=s.get("pilot_run_id"), key=s["key"][:12])
        if r is None:
            row.update(status="missing")
        elif bool(r.get("quick")) != sess.quick:
            row.update(status="stale (quick mismatch)")
        elif not (r.get("fold") == FOLD and r.get("val_congress") == VAL and int(r.get("seed", -1)) == SCREEN_SEED
                  and r.get("phase") == "screen"):
            row.update(status="rejected (not a seed-100 val-116 screening run)")
        elif r.get("sig") != s["sig"]:
            row.update(status="stale (sig differs under the current code)")
        else:
            rec = _from_gg(r, s, "pilot")
            row.update(status="reused", val=rec["val"], wall_s=rec["wall_s"], sig=rec["sig"][:12])
            if have.get(s["key"], {}).get("sig") != rec["sig"]:
                sess.screen.append(rec)
        rows.append(row)
    df = pd.DataFrame(rows)
    sess.provenance["GH_pilot"] = dict(file=str(PILOT_DIR / "search_runs.jsonl"),
                                       file_sha1=_sha1((PILOT_DIR / "search_runs.jsonl").read_bytes()),
                                       reused=[r["run_id"] for r in rows if r["status"] == "reused"],
                                       not_reused={r["run_id"]: r["status"] for r in rows if r["status"] != "reused"})
    return df


def gh_completion_specs(sess: Session, dims=("conn", "lr")) -> list[dict]:
    """Specs of the GH base-0 groups `dims` that have no valid record yet (07: conn {stack, skip-cat}, lr {1e-3, 3e-3})."""
    if "GH" in sess.dropped:
        return []
    done = valid_records(sess, "GH")
    return [s for s in sess.plans["GH"]["specs"] if s["dim"] in dims and s["key"] not in done]


# --- Screening runs -------------------------------------------------------------------------------------------------------
def screen_fit(sess: Session, fam: str, spec: dict) -> dict:
    """One seed-100 validation-only fit (fit 109-115, early stopping on 116). LG / G3 / RG: the family TrainConfig with
    patience 3 (t1) / 4 (t2), full max_epochs, val_smooth 3. GH: graphgym_design.screen_run unchanged (the pilot's
    TrainConfig, so completed groups are comparable with the reused runs). Returns the record."""
    task = sess.task
    data = sess.data("val")
    if fam == "GH":
        g = sess.gh()
        gspec = dict(design=spec["design"], key=spec["key"], run_id=spec.get("pilot_run_id") or spec["run_id"],
                     base=spec.get("base"), dim=spec.get("dim"), value=spec.get("value"))
        r, _, _ = GG.screen_run(gspec, task, data, sess.corpus, g["meta"], g["ref"], g["probe"], SCREEN_SEED, FOLD,
                                phase="screen")
        rec = _from_gg(r, spec, "new")
        if rec["sig"] != spec["sig"]:
            sess.event("gh_sig_mismatch", run_id=spec["run_id"], planned=spec["sig"], recorded=rec["sig"])
        return rec
    name, mcfg, tcfg = family_configs(task, fam, spec["design"])
    tcfg = dataclasses.replace(tcfg, patience=SCREEN_PATIENCE[task])
    meta = sess.meta(data)
    n_params = count_params(name, mcfg, meta)
    rec = dict(key=spec["key"], sig=spec["sig"], source="new", task=task, family=fam, base=spec.get("base"),
               dim=spec.get("dim"), value=spec.get("value"), design=canon_design(fam, spec["design"]),
               run_id=spec["run_id"], seed=SCREEN_SEED, fold=FOLD, val_congress=VAL, sup=btrain._rng(list(SUP_VAL)),
               stage="screen", started=time.strftime("%Y-%m-%d %H:%M:%S"), threads=torch.get_num_threads(),
               quick=sess.quick, n_params=n_params, param_ratio=n_params / sess.incumbent_params(fam),
               patience=int(tcfg.patience))
    out = guarded_fit(name, task, mcfg, tcfg, data, SUP_VAL, VAL, FOLD, SCREEN_SEED)
    max_epochs = 2 if data.quick else int(tcfg.max_epochs)
    rec.update(status=out["status"], error=out["error"], wall_s=out["wall_s"], max_epochs=max_epochs)
    fv = out["fit"]
    if out["status"] == "ok":
        # the unsmoothed validation metric of epoch E*, i.e. of the restored best-epoch weights (evaluation is
        # deterministic in eval mode, so re-scoring would give the same number)
        ok_curve = fv.best_epoch >= 1 and len(fv.val_curve) >= fv.best_epoch
        metric = float(fv.val_curve[fv.best_epoch - 1]) if ok_curve else float("nan")
        if not (ok_curve and math.isfinite(metric) and math.isfinite(float(fv.val_metric))):
            rec.update(status="diverged", error="no finite validation metric", val=None)
        else:
            rec.update(val=metric, val_smooth=float(fv.val_metric), best_epoch=int(fv.best_epoch),
                       epochs_run=int(fv.epochs_run), hit_max_epochs=bool(fv.best_epoch == max_epochs),
                       val_curve=[float(x) for x in fv.val_curve], loss_curve=[float(x) for x in fv.loss_curve])
    else:
        rec["val"] = None
    del out, fv
    return rec


def _fit_line(i: int, n: int, label: str, rec: dict, task: str, elapsed: float, eta: float | None) -> str:
    v = rec.get("val")
    vs = f"{METRIC[task]} {v:.4f}" if isinstance(v, (int, float)) and v is not None and math.isfinite(v) else \
        str(rec.get("status", "?")).upper()
    e = rec.get("best_epoch")
    es = f" E*={e}/{rec.get('epochs_run')}" if e is not None else ""
    eta_s = f" ETA {eta:.1f} min" if eta is not None else ""
    return (f"[{i}/{n}] {label} {vs}{es} {float(rec.get('wall_s') or 0):.0f}s elapsed {elapsed:.1f} min{eta_s}")


def run_screening(sess: Session, fam: str, specs: list[dict], stop_min: float | None = None,
                  start_gate_min: float | None = None, label: str = "screen") -> pd.DataFrame:
    """Run the specs that have no valid record (resumable). New runs start only while elapsed < stop_min; with
    start_gate_min the whole batch is skipped if it would start later than that. One line per fit (stdout and
    progress.log). Returns a table of the specs and their status."""
    if fam in sess.dropped:
        sess.line(f"{fam}: dropped ({sess.dropped[fam][:80]}); no screening")
        return pd.DataFrame()
    done = valid_records(sess, fam)
    todo = [s for s in specs if s["key"] not in done]
    if sess.frozen and todo:
        sess.event("screen_skipped_frozen", family=fam, runs=len(todo), label=label)
        sess.line(f"{fam} {label}: candidates already frozen in candidates.json; {len(todo)} unscreened runs left out")
        todo = []
    if start_gate_min is not None and todo and sess.elapsed_min() > start_gate_min:
        sess.event("screen_gate_closed", family=fam, label=label, at_min=round(sess.elapsed_min(), 1),
                   gate_min=start_gate_min, runs=len(todo))
        sess.line(f"{fam} {label}: elapsed {sess.elapsed_min():.1f} min > {start_gate_min} min, {len(todo)} runs skipped "
                  f"(their groups are reported as incomplete)")
        todo = []
    if sess.quick and len(todo) > QUICK_MAX_RUNS:
        todo = todo[:QUICK_MAX_RUNS]
    n, i0 = len(specs), len(specs) - len([s for s in specs if s["key"] not in done])
    walls = [float(r["wall_s"]) for r in done.values() if r.get("status") == "ok" and r.get("source") == "new"]
    stopped = 0
    for j, s in enumerate(todo):
        el = sess.elapsed_min()
        if stop_min is not None and el >= stop_min:
            stopped = len(todo) - j
            sess.event("screen_stop", family=fam, label=label, stop_min=stop_min, runs_left=stopped)
            sess.line(f"{fam} {label}: elapsed {el:.1f} min >= {stop_min} min; {stopped} runs not started "
                      f"(only complete groups are ranked)")
            break
        rec = screen_fit(sess, fam, s)
        sess.screen.append(rec)
        if rec.get("status") == "ok":
            walls.append(float(rec["wall_s"]))
        left = len(todo) - j - 1
        eta = left * float(np.median(walls)) / 60 if walls else None
        dv = "base" if s["dim"] is None else f"{s['dim']}={_vstr(s['value'])}"
        bl = f"b{s['base']}" if s.get("base") is not None else "-"
        sess.line(_fit_line(i0 + j + 1, n, f"{fam} {bl} {dv}", rec, sess.task, sess.elapsed_min(), eta))
    done = valid_records(sess, fam)
    return pd.DataFrame([dict(run_id=s["run_id"], status=done.get(s["key"], {}).get("status", "not run"),
                              val=done.get(s["key"], {}).get("val")) for s in specs])


# --- Rank tables --------------------------------------------------------------------------------------------------------
def rank_members(members: list, eps: float) -> list[dict]:
    """members [(value, record)] -> [{value, val, status, rank}]: successful runs ranked by val (1 = best); a run within
    eps of the leader of its tie block shares the block's (better) rank; diverged / oom runs share the last rank;
    infeasible runs get rank None (left out)."""
    ok = [(v, r) for v, r in members if r is not None and r.get("status") == "ok" and r.get("val") is not None]
    bad = [(v, r) for v, r in members if r is not None and r.get("status") in ("diverged", "oom")]
    inf = [(v, r) for v, r in members if r is not None and r.get("status") == "infeasible"]
    ok.sort(key=lambda x: -float(x[1]["val"]))
    out, i = [], 0
    while i < len(ok):
        lead, j = float(ok[i][1]["val"]), i
        while j + 1 < len(ok) and lead - float(ok[j + 1][1]["val"]) < eps:
            j += 1
        for v, r in ok[i:j + 1]:
            out.append(dict(value=v, val=float(r["val"]), status="ok", rank=i + 1))
        i = j + 1
    for v, r in bad:
        out.append(dict(value=v, val=None, status=r["status"], rank=len(ok) + 1))
    for v, r in inf:
        out.append(dict(value=v, val=None, status="infeasible", rank=None))
    return out


def group_ranks(sess: Session, fam: str) -> pd.DataFrame:
    """Rank of every value in every COMPLETE (base, dimension) group of a family (a group with a missing member is
    left out)."""
    plan = sess.plans[fam]
    recs = valid_records(sess, fam)
    eps = TIE_EPS[sess.task]
    rows = []
    for g in plan["groups"]:
        mem = [(m["value"], recs.get(m["key"])) for m in g["members"]]
        if any(r is None for _, r in mem):
            continue
        bmem = next(m for m in g["members"] if m["value"] == g["base_value"])
        brec = recs[bmem["key"]]
        bval = brec.get("val") if brec.get("status") == "ok" else None
        by_value = {m["value"]: recs[m["key"]] for m in g["members"]}
        for x in rank_members(mem, eps):
            r = by_value[x["value"]]
            rows.append(dict(family=fam, base=g["base"], dim=g["dim"], value=x["value"], value_str=_vstr(x["value"]),
                             is_base_value=x["value"] == g["base_value"], val=x["val"], rank=x["rank"],
                             top=x["rank"] == 1, status=x["status"],
                             delta_vs_base=(x["val"] - bval) if (x["val"] is not None and bval is not None
                                                                 and x["value"] != g["base_value"]) else np.nan,
                             n_params=r.get("n_params"), param_ratio=r.get("param_ratio"), n_in_group=len(mem)))
    return pd.DataFrame(rows)


def rank_table(sess: Session, fams=None) -> pd.DataFrame:
    """Per (family, dimension, value): n complete groups, mean rank, share of rank 1, rank histogram, mean delta vs the
    base value, parameter ratio vs the incumbent (flag above 1.5x). Descriptive: n = number of bases (GH t1: one
    controlled sweep around a single random base)."""
    rows = []
    for fam in (fams or sess.families()):
        if fam not in sess.plans:
            continue
        gr = group_ranks(sess, fam)
        for dim, vals in space_of(fam).items():
            for v in vals:
                g = gr[(gr.dim == dim) & (gr.value_str == _vstr(v))] if len(gr) else gr
                rk = g[g["rank"].notna()] if len(g) else g
                hist = " ".join(f"{k}:{int((rk['rank'] == k).sum())}" for k in range(1, len(vals) + 1)) if len(rk) else ""
                pr = pd.to_numeric(g["param_ratio"], errors="coerce") if len(g) else pd.Series(dtype=float)
                rows.append(dict(family=fam, dim=dim, value=_vstr(v), n=int(len(rk)),
                                 mean_rank=float(rk["rank"].mean()) if len(rk) else np.nan,
                                 share_rank1=float(rk["top"].mean()) if len(rk) else np.nan, rank_hist=hist,
                                 mean_delta_vs_base=float(g["delta_vs_base"].mean()) if len(g) and g["delta_vs_base"].notna().any() else np.nan,
                                 mean_param_ratio=float(pr.mean()) if len(pr.dropna()) else np.nan,
                                 params_over_1_5x=bool((pr > PARAM_FLAG).any()) if len(pr.dropna()) else False,
                                 n_failed=int((g["status"].isin(["diverged", "oom"])).sum()) if len(g) else 0,
                                 n_bases=len(sess.plans[fam]["bases"])))
    return pd.DataFrame(rows)


def _dropout_level(v) -> str:
    v = float(v)
    if v == 0.0:
        return "0"
    return "low (0.2 / 0.3)" if v < 0.4 else "high (0.5 / 0.6)"


def pooled_table(sess: Session, fams=None) -> pd.DataFrame:
    """Ranks pooled across the task's families over norm, act and dropout only (the dimensions that mean the same thing
    in every family; dropout pooled by level because the grids differ: GH {0, 0.3, 0.6}, others {0, 0.2, 0.5})."""
    parts = [group_ranks(sess, f) for f in (fams or sess.families()) if f in sess.plans]
    gr = pd.concat([p for p in parts if len(p)], ignore_index=True) if any(len(p) for p in parts) else pd.DataFrame()
    if gr.empty:
        return pd.DataFrame(columns=["dim", "level", "n", "mean_rank", "share_rank1", "families"])
    gr = gr[gr.dim.isin(POOL_DIMS) & gr["rank"].notna()].copy()
    gr["level"] = [_dropout_level(v) if d == "dropout" else str(v) for d, v in zip(gr.dim, gr.value)]
    out = (gr.groupby(["dim", "level"])
           .agg(n=("rank", "size"), mean_rank=("rank", "mean"), share_rank1=("top", "mean"),
                families=("family", lambda s: ",".join(sorted(set(s)))))
           .reset_index())
    out["dim"] = pd.Categorical(out["dim"], list(POOL_DIMS), ordered=True)
    return out.sort_values(["dim", "mean_rank"]).reset_index(drop=True)


# --- Consensus and candidates -----------------------------------------------------------------------------------------
def consensus(sess: Session, fam: str) -> tuple:
    """(design, info): start from the best-screened base (the base whose runs hold the family's best screened value) and
    set each dimension to its best mean-rank value over the family's complete groups; ties keep the base value (else the
    higher mean delta, then grid order); dimensions without a complete group keep the base value."""
    plan = sess.plans[fam]
    recs = valid_records(sess, fam)
    best_b, best_v = 0, -np.inf
    for b in range(len(plan["bases"])):
        keys = {m["key"] for g in plan["groups"] if g["base"] == b for m in g["members"]}
        vals = [float(recs[k]["val"]) for k in keys if k in recs and recs[k].get("status") == "ok"]
        if vals and max(vals) > best_v + FP_EPS:
            best_b, best_v = b, max(vals)
    base = dict(plan["bases"][best_b])
    rt = rank_table(sess, [fam])
    design, why = dict(base), {}
    for dim, vals in space_of(fam).items():
        r = rt[(rt.dim == dim) & (rt.n > 0)]
        if r.empty:
            why[dim] = "base value (no complete group)"
            continue
        m = r.mean_rank.min()
        tied = [v for v in vals if _vstr(v) in set(r[np.isclose(r.mean_rank, m, rtol=0, atol=1e-9)].value)]
        if base[dim] in tied:
            why[dim] = "base value (best mean rank" + (", tied" if len(tied) > 1 else "") + ")"
            continue
        if len(tied) > 1:
            delta = {v: float(r[r.value == _vstr(v)].mean_delta_vs_base.iloc[0]) for v in tied}
            tied = sorted(tied, key=lambda v: (-(delta[v] if np.isfinite(delta[v]) else -1e9), vals.index(v)))
        design[dim] = tied[0]
        why[dim] = f"{_vstr(tied[0])} (mean rank {m:.2f})"
    design = canon_design(fam, design)
    return design, dict(best_base=best_b, base=base, why=why, design_str=design_str(fam, design))


def screen_consensus(sess: Session, fam: str, stop_min: float | None = None, screen: bool = True) -> dict:
    """Screen the family consensus once (seed 100) if no run of that design exists; recorded as screening.
    screen=False only computes it (08: no new GH screening)."""
    if fam in sess.dropped:
        return {}
    design, info = consensus(sess, fam)
    key, sig = _spec_sig(sess, fam, design)
    plan = sess.plans[fam]
    if key not in plan["sigs"] and screen:
        plan["sigs"][key] = sig
        spec = dict(family=fam, base=info["best_base"], dim="consensus", value=None, design=design,
                    run_id=f"{fam}.consensus", key=key, sig=sig)
        if fam == "GH":
            spec["pilot_run_id"] = f"{sess.task}.consensus"
        plan["extra"].append(spec)
        run_screening(sess, fam, [spec], stop_min=stop_min, label="consensus")
    rec = valid_records(sess, fam).get(key)
    info.update(design=design, key=key, screened=rec is not None and rec.get("status") == "ok",
                screen_val=rec.get("val") if rec else None)
    return info


def screening_table(sess: Session) -> pd.DataFrame:
    """Every valid screening record of the task's planned families (screening.csv)."""
    rows = []
    for fam in sess.plans:
        for r in valid_records(sess, fam).values():
            rows.append(dict(family=fam, base=r.get("base"), dim=r.get("dim") or "base",
                             value=_vstr(r["value"]) if r.get("value") is not None else "",
                             config=design_str(fam, r["design"]), source=r.get("source"), val=r.get("val"),
                             best_epoch=r.get("best_epoch"), epochs_run=r.get("epochs_run"),
                             hit_max_epochs=r.get("hit_max_epochs"), wall_s=r.get("wall_s"), n_params=r.get("n_params"),
                             param_ratio=r.get("param_ratio"),
                             param_flag=bool((r.get("param_ratio") or 0) > PARAM_FLAG), status=r.get("status"),
                             run_id=r.get("run_id"), full_config=_dumps(r["design"]), key=r["key"]))
    df = pd.DataFrame(rows)
    return df.sort_values(["family", "val"], ascending=[True, False]).reset_index(drop=True) if len(df) else df


def _cand_entry(sess: Session, fam: str, cid: str, source: str, design: dict, screen_val) -> dict:
    name, m, t, rname = sess.configs(fam, design, "confirm116")
    meta = sess.meta()
    entry = dict(id=cid, source=source, model_name=rname, registered=name, design=canon_design(fam, design),
                 design_str=design_str(fam, design), model_cfg=bconfig.config_dict(m), train_cfg=bconfig.config_dict(t),
                 n_params=count_params(name, m, meta), screen_val=screen_val)
    if fam == "GH":
        entry["d"] = int(m.d)
    return entry


def select_candidates(sess: Session, c1_only_after_min: float) -> dict:
    """Futility gate, C1 / C2 per family, and which candidates are confirmed; frozen to candidates.json the first time
    (a resumed session reuses the file, so later screening can never change a started confirmation).

    Gate: confirm a family iff its best screened value > reference val116 + D_TOL / 2; the task's top-screened family
    is always confirmed. The incumbent's own screening run (LG / G3 / RG base 0) is not a candidate, so the gate and
    the top family use the best NON-incumbent value. C1 = best screened non-incumbent design; C2 = the consensus if it
    differs from C1 and from the incumbent, else the second-best screened design (GH designs without a width under the
    parameter budget are skipped). If confirmation starts after `c1_only_after_min`, C1 only."""
    p = sess.out / "candidates.json"
    if p.exists():
        doc = json.loads(p.read_text())
        sess.frozen = True
        return doc
    task = sess.task
    ref_m = float(sess.ref["val116"][0])
    thr = ref_m + D_TOL[task] / 2
    def feasible(fam, design):
        return fam != "GH" or sess.gh_width(design)[0] is not None

    best = {}
    for fam in sess.families():
        inc = sess.plans[fam]["incumbent"]
        oks = [r for r in valid_records(sess, fam).values() if r.get("status") == "ok" and r.get("val") is not None
               and (inc is None or canon_design(fam, r["design"]) != inc)]
        best[fam] = max((float(r["val"]) for r in oks), default=None)
    scored = {f: v for f, v in best.items() if v is not None}
    top = max(scored, key=scored.get) if scored else None
    c1_only = sess.elapsed_min() > c1_only_after_min
    if c1_only:
        sess.event("confirm_c1_only", at_min=round(sess.elapsed_min(), 1), limit_min=c1_only_after_min)
    fams = {}
    for fam in sess.families():
        recs = sorted([r for r in valid_records(sess, fam).values() if r.get("status") == "ok" and r.get("val") is not None],
                      key=lambda r: -float(r["val"]))
        inc = sess.plans[fam]["incumbent"]
        non_inc = [r for r in recs if (inc is None or canon_design(fam, r["design"]) != inc) and feasible(fam, r["design"])]
        cands = []
        if non_inc:
            c1 = non_inc[0]
            cands.append(_cand_entry(sess, fam, "C1", "best_screened", c1["design"], float(c1["val"])))
            cons, cinfo = consensus(sess, fam)
            crec = next((r for r in recs if canon_design(fam, r["design"]) == cons), None)
            if cons != canon_design(fam, c1["design"]) and (inc is None or cons != inc) and feasible(fam, cons):
                cands.append(_cand_entry(sess, fam, "C2", "consensus", cons, float(crec["val"]) if crec else None))
            else:
                second = next((r for r in non_inc[1:] if canon_design(fam, r["design"]) != canon_design(fam, c1["design"])), None)
                if second is not None:
                    cands.append(_cand_entry(sess, fam, "C2", "second_best_screened", second["design"], float(second["val"])))
        bv = best[fam]
        is_open = bool(cands) and ((bv is not None and bv > thr + FP_EPS) or fam == top)
        reason = ("no non-incumbent screened design" if not cands else
                  ("best screened > threshold" if (bv is not None and bv > thr + FP_EPS) else
                   ("top-screened family of the task (always confirmed)" if fam == top else "best screened <= threshold")))
        confirm_ids = ([c["id"] for c in cands][:1] if c1_only else [c["id"] for c in cands]) if is_open else []
        fams[fam] = dict(model_name=FAMILIES[(task, fam)]["model"], label=FAMILIES[(task, fam)]["label"],
                         gate=dict(best_screen=bv, threshold=thr, open=is_open, top_screened=fam == top, reason=reason),
                         candidates=cands, confirm_ids=confirm_ids)
    doc = dict(schema_version=1, task=task, written=time.strftime("%Y-%m-%d %H:%M:%S"),
               written_at_min=round(sess.elapsed_min(), 1), c1_only=c1_only, reference_val116=ref_m, threshold=thr,
               top_family=top, dropped=dict(sess.dropped), families=fams)
    p.write_text(_dumps(doc, 1))
    sess.frozen = True
    return doc


def candidates_table(doc: dict) -> pd.DataFrame:
    rows = []
    for fam, f in doc["families"].items():
        g = f["gate"]
        if not f["candidates"]:
            rows.append(dict(family=fam, cand="-", source="-", config="-", screen_val=None, n_params=None,
                             gate_best=g["best_screen"], threshold=g["threshold"], gate_open=g["open"],
                             confirmed=False, reason=g["reason"]))
        for c in f["candidates"]:
            rows.append(dict(family=fam, cand=c["id"], source=c["source"], config=c["design_str"],
                             screen_val=c["screen_val"], n_params=c["n_params"], gate_best=g["best_screen"],
                             threshold=g["threshold"], gate_open=g["open"], confirmed=c["id"] in f["confirm_ids"],
                             reason=g["reason"]))
    return pd.DataFrame(rows)


# --- Confirmation, 115 check and final refit ----------------------------------------------------------------------------
def confirm_fit(sess: Session, fam: str, design: dict | None, seed: int, val_congress: int = VAL,
                stage: str | None = None, cand_id: str | None = None, data=None, result_name: str | None = None,
                tuned_on: tuple | None = None, variant: str = "") -> dict:
    """Validation fit with the FULL TrainConfig: val 116 (fold_data(117, 'val'), fit 109-115) or val 115
    (custom_fold_data(109-114, 115)). EvalResult via t1_result / t2_result, rows stored in confirm_rows.csv; returns
    the record (with '_result' and '_model' when the fit ran in this session). fam 'REF' = the adoption reference.
    `data` (e.g. a rank-mapped FoldData) and `variant` (part of the key) let notebook 09 reuse this function."""
    task = sess.task
    if val_congress == VAL:
        sup, fold, kind = SUP_VAL, FOLD, "val"
    elif val_congress == VAL2:
        sup, fold, kind = SUP_VAL2, VAL, "val115"
    else:
        raise ValueError(f"validation Congress must be {VAL} or {VAL2}")
    stage = stage or f"confirm{val_congress}"
    if data is None:
        data = sess.data(kind)
    else:
        guard_fold_data(data, sup, val_congress)
    name, mcfg, tcfg, rname = sess.configs(fam, design, stage, tuned_on)
    rname = result_name or rname
    key = (ref_key(task, sess.ref["model"], seed, sup, val_congress, stage, variant) if fam == "REF"
           else run_key(task, fam, design, seed, sup, val_congress, stage, {}, variant))
    sig = run_sig(fam, mcfg, tcfg, sess.quick)
    old = sess.runs.load().get(key)
    if old is not None and old.get("sig") == sig:
        return old
    out = guarded_fit(name, task, mcfg, tcfg, data, sup, val_congress, fold, seed)
    rec = dict(key=key, sig=sig, stage=stage, variant=variant, task=task, family=fam, cand_id=cand_id,
               design=None if design is None else canon_design(fam, design), model=rname, registered=name,
               seed=int(seed), fold=fold, val_congress=val_congress, sup=btrain._rng(list(sup)),
               status=out["status"], error=out["error"], wall_s=out["wall_s"],
               n_params=count_params(name, mcfg, sess.meta(data)), tuned_on=list(getattr(mcfg, "tuned_on", ())),
               started=time.strftime("%Y-%m-%d %H:%M:%S"), quick=sess.quick)
    rows = None
    fv = out["fit"]
    if out["status"] == "ok":
        S, metric, finite = predict_eval(fv.model, data, task, val_congress)
        if not finite:
            rec.update(status="diverged", error="non-finite validation scores")
        else:
            tag = bconfig.selection_tag(getattr(mcfg, "tuned_on", ()), fold if val_congress == VAL else val_congress)
            res = make_result(task, rname, S, data, val_congress, fold, "val", seed, sup, tag)
            res.runtime_s = out["wall_s"]
            res.extra = dict(best_epoch=int(fv.best_epoch), val_metric=float(fv.val_metric), stage=stage, cand=cand_id,
                             family=fam, model_cfg=bconfig.config_dict(mcfg), train_cfg=bconfig.config_dict(tcfg))
            rows = breport.results_frame([res], sess.corpus)
            rec.update(val=metric, val_smooth=float(fv.val_metric), best_epoch=int(fv.best_epoch),
                       epochs_run=int(fv.epochs_run), max_epochs=2 if data.quick else int(tcfg.max_epochs),
                       n_eval=int(len(res.codes)), selection=tag, val_curve=[float(x) for x in fv.val_curve])
            if not sess.quick and val_congress == VAL:
                assert rec["n_eval"] == EXPECTED_N_EVAL_VAL[task], f"n_eval {rec['n_eval']} != {EXPECTED_N_EVAL_VAL[task]}"
            sess.runs.append(rec, rows)
            return dict(rec, _result=res, _model=fv.model, _fresh=True)
    sess.runs.append(rec, rows)
    return dict(rec, _fresh=True)


def refit_key(sess: Session, fam: str, design: dict, seed: int, stop_epoch: int, variant: str = "", data=None) -> str:
    """Key of the final refit of a design at a given stop epoch (horizon = max_epochs of its TrainConfig)."""
    d = data if data is not None else sess.data("refit")
    t = sess.configs(fam, design, "refit117")[2]
    max_epochs = 2 if d.quick else int(t.max_epochs)
    return run_key(sess.task, fam, design, seed, SUP_REFIT, None, "refit117",
                   {"stop_epoch": int(stop_epoch), "horizon": max_epochs}, variant)


def final_refit(sess: Session, fam: str, design: dict, seed: int, stop_epoch: int, data=None,
                result_name: str | None = None, tuned_on: tuple | None = None, save_model: bool = False,
                variant: str = "") -> dict:
    """Refit on 109-116 for exactly the same-seed confirmation E* epochs on a max_epochs horizon (train.run_model's
    refit), predict and score 117 (test, reported only). Asserts selection_tag(117) == 'clean' and the test n_eval
    of the cached baselines. save_model writes the state dict (perturbation test on resume)."""
    task = sess.task
    if data is None:
        data = sess.data("refit")
    else:
        guard_fold_data(data, SUP_REFIT, FOLD)
    name, mcfg, tcfg, rname = sess.configs(fam, design, "refit117", tuned_on)
    rname = result_name or rname
    tag = bconfig.selection_tag(getattr(mcfg, "tuned_on", ()), FOLD)
    assert tag == "clean", f"selection tag {tag} for test {FOLD}"
    max_epochs = 2 if data.quick else int(tcfg.max_epochs)
    key = run_key(task, fam, design, seed, SUP_REFIT, None, "refit117",
                  {"stop_epoch": int(stop_epoch), "horizon": max_epochs}, variant)
    sig = run_sig(fam, mcfg, tcfg, sess.quick)
    path = sess.out / "models" / f"{rname}{('_' + variant) if variant else ''}_seed{int(seed)}_refit117.pt"
    old = sess.runs.load().get(key)
    if old is not None and old.get("sig") == sig and (not save_model or path.exists() or old.get("status") != "ok"):
        return old
    out = guarded_fit(name, task, mcfg, tcfg, data, SUP_REFIT, None, FOLD, seed, stop_epoch=int(stop_epoch),
                      horizon_epochs=max_epochs)
    rec = dict(key=key, sig=sig, stage="refit117", variant=variant, task=task, family=fam, design=canon_design(fam, design),
               model=rname, registered=name, seed=int(seed), fold=FOLD, test_congress=FOLD, sup=btrain._rng(list(SUP_REFIT)),
               stop_epoch=int(stop_epoch), horizon_epochs=max_epochs, status=out["status"], error=out["error"],
               wall_s=out["wall_s"], tuned_on=list(getattr(mcfg, "tuned_on", ())), selection=tag,
               started=time.strftime("%Y-%m-%d %H:%M:%S"), quick=sess.quick)
    rows = None
    fv = out["fit"]
    if out["status"] == "ok":
        S, metric, finite = predict_eval(fv.model, data, task, FOLD)
        if not finite:
            rec.update(status="diverged", error="non-finite test scores")
        else:
            res = make_result(task, rname, S, data, FOLD, FOLD, "test", seed, SUP_REFIT, tag)
            res.runtime_s = out["wall_s"]
            res.extra = dict(best_epoch=int(stop_epoch), stop_epoch=int(stop_epoch), horizon_epochs=max_epochs,
                             family=fam, model_cfg=bconfig.config_dict(mcfg), train_cfg=bconfig.config_dict(tcfg))
            rows = breport.results_frame([res], sess.corpus)
            rec.update(test=metric, epochs_run=int(fv.epochs_run), n_eval=int(len(res.codes)))
            if not sess.quick:
                exp = reference_n_eval(task)["test"]
                assert rec["n_eval"] == exp, f"test n_eval {rec['n_eval']} != baseline {exp}"
            if save_model:
                path.parent.mkdir(parents=True, exist_ok=True)
                torch.save(fv.model.state_dict(), path)
                rec["model_file"] = str(path)
            sess.models[(fam, int(seed), variant)] = fv.model
    sess.runs.append(rec, rows)
    return dict(rec, _fresh=True)


def refit_model(sess: Session, fam: str, design: dict, seed: int = 0, variant: str = ""):
    """The final refit model of a pick (in memory, or rebuilt from its saved state dict), prepared for Congress 117."""
    m = sess.models.get((fam, int(seed), variant))
    data = sess.data("refit")
    if m is None:
        name, mcfg, tcfg, rname = sess.configs(fam, design, "refit117")
        path = sess.out / "models" / f"{rname}{('_' + variant) if variant else ''}_seed{int(seed)}_refit117.pt"
        m = build_model(name, mcfg, sess.meta(data))
        m.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))   # our own tensors-only state dict
    if hasattr(m, "prepare"):
        m.prepare(data, [FOLD])
    m.eval()
    return m


def check115_rule(pick_seeds: dict, ref_seeds: dict, task: str) -> dict:
    """passed_115 = mean gain > 0 AND the pick beats the reference's 3-seed mean on at least 2 of 3 seeds;
    strict_115 = mean gain > D_TOL (reported)."""
    pv = [float(v) for v in pick_seeds.values()]
    rv = [float(v) for v in ref_seeds.values()]
    if len(pv) < 3 or len(rv) < 3:
        return dict(gain115=None, wins=None, passed_115=False, strict_115=False, note="incomplete 115 fits")
    rm = float(np.mean(rv))
    gain = float(np.mean(pv)) - rm
    wins = int(sum(v > rm for v in pv))
    return dict(gain115=gain, wins=wins, passed_115=bool(gain > 0 and wins >= 2),
                strict_115=bool(gain - D_TOL[task] > FP_EPS))


def _seed_vals(recs: list, field: str = "val") -> dict:
    return {int(r["seed"]): float(r[field]) for r in recs if r.get("status") == "ok" and r.get(field) is not None}


def _msn(vals: dict) -> list:
    v = list(vals.values())
    return [float(np.mean(v)) if v else None, float(np.std(v, ddof=1)) if len(v) > 1 else None, len(v)]


def run_confirmation(sess: Session, doc: dict) -> pd.DataFrame:
    """Seeds 0, 1, 2 on validation 116 for every confirmed candidate (resumable); one line per fit."""
    jobs = [(fam, c, s) for fam, f in doc["families"].items() for c in f["candidates"] if c["id"] in f["confirm_ids"]
            for s in CONFIRM_SEEDS]
    walls = []
    for i, (fam, c, s) in enumerate(jobs):
        rec = confirm_fit(sess, fam, c["design"], s, VAL, "confirm116", cand_id=c["id"])
        if rec.get("_fresh") and rec.get("status") == "ok":
            walls.append(float(rec["wall_s"]))
        eta = (len(jobs) - i - 1) * float(np.median(walls)) / 60 if walls else None
        sess.line(_fit_line(i + 1, len(jobs), f"{fam} {c['id']} seed={s} val116", rec, sess.task, sess.elapsed_min(), eta))
    return confirm_table(sess, doc)


def confirmation_summary(sess: Session, doc: dict) -> dict:
    """{family: {cand id: dict(seeds, mean/sd/n, E* per seed, complete)}} from validation-116 records only."""
    recs = sess.runs.load()
    out = {}
    for fam, f in doc["families"].items():
        out[fam] = {}
        for c in f["candidates"]:
            if c["id"] not in f["confirm_ids"]:
                continue
            rs = [recs.get(run_key(sess.task, fam, c["design"], s, SUP_VAL, VAL, "confirm116", {})) for s in CONFIRM_SEEDS]
            rs = [r for r in rs if r is not None]
            vals = _seed_vals(rs)
            out[fam][c["id"]] = dict(seeds=vals, msn=_msn(vals), E_star={int(r["seed"]): int(r["best_epoch"])
                                                                        for r in rs if r.get("status") == "ok"},
                                     keys={int(r["seed"]): r["key"] for r in rs}, complete=len(vals) == len(CONFIRM_SEEDS))
    return out


def picks(sess: Session, doc: dict) -> dict:
    """{family: candidate dict of the pick} = the confirmed candidate with the higher 3-seed validation-116 mean
    (complete candidates only)."""
    summ = confirmation_summary(sess, doc)
    out = {}
    for fam, f in doc["families"].items():
        best = None
        for c in f["candidates"]:
            s = summ.get(fam, {}).get(c["id"])
            if s and s["complete"] and (best is None or s["msn"][0] > best[1]["msn"][0] + FP_EPS):
                best = (c, s)
        if best:
            out[fam] = dict(best[0], confirm=best[1])
    return out


def run_check115(sess: Session, doc: dict) -> pd.DataFrame:
    """The 115 guard: the reference (seeds 0-2, shared across families) and every family pick (seeds 0-2), each fitted
    on 109-114 with early stopping on 115. Never skipped."""
    pk = picks(sess, doc)
    jobs = [("REF", None, s) for s in CONFIRM_SEEDS] + [(fam, p, s) for fam, p in pk.items() for s in CONFIRM_SEEDS]
    walls = []
    for i, (fam, p, s) in enumerate(jobs):
        if fam == "REF":
            rec = confirm_fit(sess, "REF", None, s, VAL2, "ref115")
        else:
            rec = confirm_fit(sess, fam, p["design"], s, VAL2, "check115", cand_id=p["id"])
        if rec.get("_fresh") and rec.get("status") == "ok":
            walls.append(float(rec["wall_s"]))
        eta = (len(jobs) - i - 1) * float(np.median(walls)) / 60 if walls else None
        label = f"{fam if fam != 'REF' else sess.ref['model']} {(p or {}).get('id', 'ref')} seed={s} val115"
        sess.line(_fit_line(i + 1, len(jobs), label, rec, sess.task, sess.elapsed_min(), eta))
    return confirm_table(sess, doc)


def run_final(sess: Session, doc: dict) -> pd.DataFrame:
    """Refit 109-116 at the same-seed confirmation E* and test 117 for every family pick, seeds 0-2 (never skipped).
    The seed-0 state dict is saved for the perturbation test."""
    pk = picks(sess, doc)
    jobs = [(fam, p, s) for fam, p in pk.items() for s in CONFIRM_SEEDS]
    walls = []
    for i, (fam, p, s) in enumerate(jobs):
        rec = final_refit(sess, fam, p["design"], s, p["confirm"]["E_star"][s], save_model=(s == CONFIRM_SEEDS[0]))
        if rec.get("_fresh") and rec.get("status") == "ok":
            walls.append(float(rec["wall_s"]))
        eta = (len(jobs) - i - 1) * float(np.median(walls)) / 60 if walls else None
        r2 = dict(rec, val=rec.get("test"))
        sess.line(_fit_line(i + 1, len(jobs), f"{fam} {p['id']} seed={s} refit@E*={rec['stop_epoch']} test117", r2,
                            sess.task, sess.elapsed_min(), eta).replace(METRIC[sess.task], "test " + METRIC[sess.task]))
    return confirm_table(sess, doc)


def confirm_table(sess: Session, doc: dict) -> pd.DataFrame:
    """confirm.csv: one row per confirmation / 115 / refit record of this task."""
    rows = []
    for r in sess.runs.load().values():
        if r.get("variant"):
            continue
        rows.append(dict(stage=r["stage"], family=r["family"], cand=r.get("cand_id") or "", model=r.get("model"),
                         config=design_str(r["family"], r["design"]) if r.get("design") else (sess.ref or {}).get("model", ""),
                         seed=r["seed"], fold=r.get("fold"), eval_congress=r.get("val_congress", r.get("test_congress")),
                         sup=r.get("sup"), value=r.get("val", r.get("test")), best_epoch=r.get("best_epoch", r.get("stop_epoch")),
                         epochs_run=r.get("epochs_run"), wall_s=r.get("wall_s"), n_params=r.get("n_params"),
                         status=r.get("status"), n_eval=r.get("n_eval")))
    df = pd.DataFrame(rows)
    if len(df):
        order = {"confirm116": 0, "ref115": 1, "check115": 2, "refit117": 3}
        df["_o"] = df.stage.map(order).fillna(9)
        df = df.sort_values(["_o", "family", "cand", "seed"]).drop(columns="_o").reset_index(drop=True)
    return df


# --- Reference ------------------------------------------------------------------------------------------------------------
def _stats(df: pd.DataFrame, model: str, role: str) -> list:
    x = df[(df.model == model) & (df.role == role)].value
    return [float(x.mean()) if len(x) else None, float(x.std()) if len(x) > 1 else None, int(len(x))]


def reference_n_eval(task: str) -> dict:
    """n_eval of the cached baseline rows (val 116 / test 117) of the task's headline metric."""
    ref = pd.read_csv(REFERENCE_DIR / "results.csv")
    m = "hetero_sage" if task == "t1" else "rgcn"
    d = ref[(ref.task == task) & (ref.fold == FOLD) & (ref.t0 == 0) & (ref.metric == METRIC[task])
            & (ref.protocol == PROTOCOL[task]) & (ref.model == m)]
    return dict(val=int(d[d.role == "val"].n_eval.max()), test=int(d[d.role == "test"].n_eval.max()))


def reference(task: str) -> dict:
    """The adoption reference computed now: the best 3-seed val-116 mean among the learned baselines (cached reference
    file) and the round-1 improvements whose registry verdict for the task says 'adopted'. Expected: lineage_g3 (t1),
    rgcn (t2). Also the best learned baseline (deltas are reported against both)."""
    main, prot = METRIC[task], PROTOCOL[task]
    pool = []

    def add(df, model, slug, path):
        d = df[(df.task == task) & (df.fold == FOLD) & (df.t0 == 0) & (df.metric == main) & (df.protocol == prot)]
        st = _stats(d, model, "val")
        if st[0] is not None:
            pool.append(dict(slug=slug, model=model, val116=st, test117=_stats(d, model, "test"), file=str(path)))

    base_file = REFERENCE_DIR / "results.csv"
    base = pd.read_csv(base_file)
    for m in LEARNED_BASELINES[task]:
        add(base, m, "baselines", base_file)
    n_base = len(pool)
    reg = json.loads(REGISTRY_JSON.read_text())
    for idea in reg.get("ideas", []):
        if int(idea.get("round", 99)) >= 2:
            continue
        verdict = str(idea.get("verdict", {}).get(task, "")).lower()
        if "adopted" not in verdict or "not adopted" in verdict:
            continue
        path = IMP / idea["results"]
        if not path.exists():
            continue
        df = pd.read_csv(path)
        for mname, info in idea.get("models", {}).items():
            if task in info.get("tasks", []) and info.get("primary"):
                add(df, mname, idea["slug"], path)
    best = max(pool, key=lambda r: r["val116"][0])
    best_base = max(pool[:n_base], key=lambda r: r["val116"][0])
    return dict(task=task, metric=main, slug=best["slug"], model=best["model"], val116=best["val116"],
                test117=best["test117"], best_baseline=dict(model=best_base["model"], val116=best_base["val116"],
                                                            test117=best_base["test117"]),
                pool=pool, n_eval=reference_n_eval(task))


def reference_table(ref: dict) -> pd.DataFrame:
    rows = [dict(slug=p["slug"], model=p["model"], val116_mean=p["val116"][0], val116_sd=p["val116"][1],
                 n=p["val116"][2], reference=p["model"] == ref["model"], best_baseline=p["model"] == ref["best_baseline"]["model"])
            for p in ref["pool"]]
    return pd.DataFrame(rows).sort_values("val116_mean", ascending=False).reset_index(drop=True)


# --- Selection ------------------------------------------------------------------------------------------------------------
def selection(sess: Session, doc: dict) -> dict:
    """selection.json (schema_version 1) from VALIDATION records only (val 116 and val 115); test is added later by
    write_outputs under 'reported_test117' and never changes a label."""
    task, ref = sess.task, sess.ref
    recs = sess.runs.load()
    summ = confirmation_summary(sess, doc)
    pk = picks(sess, doc)
    ref115 = [recs.get(ref_key(task, ref["model"], s, SUP_VAL2, VAL2, "ref115")) for s in CONFIRM_SEEDS]
    ref115_vals = _seed_vals([r for r in ref115 if r])
    fams = {}
    for fam, f in doc["families"].items():
        cands = []
        for c in f["candidates"]:
            s = summ.get(fam, {}).get(c["id"])
            cands.append(dict({k: c[k] for k in ("id", "source", "model_name", "model_cfg", "train_cfg", "n_params",
                                                  "screen_val", "design", "design_str")},
                              confirmed=c["id"] in f["confirm_ids"],
                              val116_seeds={str(k): v for k, v in (s["seeds"] if s else {}).items()},
                              val116=s["msn"] if s else [None, None, 0],
                              E_star_seeds={str(k): v for k, v in (s["E_star"] if s else {}).items()}))
        entry = dict(model_name=f["model_name"], label=f["label"], gate=f["gate"], candidates=cands,
                     confirm_ids=f["confirm_ids"], pick=None, val115=None, val115_seeds={}, gain115=None,
                     passed_115=False, strict_115=False, delta_val116_vs_ref=None, delta_val116_vs_best_baseline=None,
                     winners_curse_note=None)
        p = pk.get(fam)
        if p:
            prs = [recs.get(run_key(task, fam, p["design"], s, SUP_VAL2, VAL2, "check115", {})) for s in CONFIRM_SEEDS]
            pv = _seed_vals([r for r in prs if r])
            rule = check115_rule(pv, ref115_vals, task)
            m116, sd116, n116 = p["confirm"]["msn"]
            k = len([c for c in cands if c["confirmed"] and c["val116"][2] == len(CONFIRM_SEEDS)])
            bias = (float(sd116) / math.sqrt(math.pi)) if (k >= 2 and sd116 is not None) else 0.0
            entry.update(pick=p["id"], pick_design=p["design"], pick_design_str=p["design_str"],
                         pick_val116=[m116, sd116, n116], val115=_msn(pv), val115_seeds={str(a): b for a, b in pv.items()},
                         gain115=rule["gain115"], wins115=rule["wins"], passed_115=rule["passed_115"],
                         strict_115=rule["strict_115"], delta_val116_vs_ref=m116 - ref["val116"][0],
                         delta_val116_vs_best_baseline=m116 - ref["best_baseline"]["val116"][0],
                         winners_curse_note=dict(n_confirmed=k, expected_bias=bias,
                                                 text=(f"max of {k} confirmed candidates: expected upward bias about "
                                                       f"sd_3seed / sqrt(pi) = {bias:.4f}" if k >= 2 else
                                                       "one confirmed candidate: no max-of-candidates bias")),
                         adoptable=bool((m116 - ref["val116"][0]) - D_TOL[task] > FP_EPS and rule["passed_115"]))
        fams[fam] = entry
    winner = None
    withpick = {f: e for f, e in fams.items() if e["pick"] is not None}
    if withpick:
        wf = max(withpick, key=lambda f: withpick[f]["pick_val116"][0])
        e = withpick[wf]
        winner = dict(family=wf, model_name=e["model_name"], delta_val116_vs_ref=e["delta_val116_vs_ref"],
                      delta_val116_vs_best_baseline=e["delta_val116_vs_best_baseline"], gain115=e["gain115"],
                      passed_115=e["passed_115"], strict_115=e["strict_115"],
                      winners_curse_bias=e["winners_curse_note"]["expected_bias"],
                      adopted=bool(e["delta_val116_vs_ref"] - D_TOL[task] > FP_EPS and e["passed_115"]))
    return dict(schema_version=1, task=task, metric=METRIC[task], d_tol=D_TOL[task], tie_eps=TIE_EPS[task],
                screen_seed=SCREEN_SEED, confirm_seeds=list(CONFIRM_SEEDS),
                reference=dict(slug=ref["slug"], model=ref["model"], val116=ref["val116"], val115=_msn(ref115_vals),
                               val115_seeds={str(a): b for a, b in ref115_vals.items()}),
                best_baseline=ref["best_baseline"], families=fams, dropped=dict(sess.dropped), winner=winner,
                rules=("gate: best screened > ref val116 + D_TOL/2, top-screened family always confirmed; pick = higher "
                       "3-seed val116 mean of C1 / C2; passed_115 = mean gain on val 115 > 0 and >= 2 of 3 seeds above "
                       "the reference 3-seed mean (no fallback to the other candidate); adopted = delta_val116_vs_ref > "
                       "D_TOL and passed_115; winner = confirmed pick with the best val116 mean; test 117 is reported "
                       "only"),
                note_t2=("the t2 incumbents' FROZEN entries (G3 dropout 0.5, R-GCN APRIORI kept) were chosen on 114-116, "
                         "so the 115 guard is not fully independent for t2") if task == "t2" else None)


def selection_table(sel: dict) -> pd.DataFrame:
    rows = []
    for fam, e in sel["families"].items():
        rows.append(dict(family=fam, model=e["model_name"], gate_open=e["gate"]["open"], pick=e["pick"],
                         config=e.get("pick_design_str"), val116=(e.get("pick_val116") or [None])[0],
                         val116_sd=(e.get("pick_val116") or [None, None])[1],
                         d_vs_ref=e["delta_val116_vs_ref"], d_vs_best_baseline=e["delta_val116_vs_best_baseline"],
                         winners_curse=(e["winners_curse_note"] or {}).get("expected_bias"),
                         val115=(e["val115"] or [None])[0], gain115=e["gain115"], passed_115=e["passed_115"],
                         strict_115=e["strict_115"], adoptable=e.get("adoptable", False)))
    return pd.DataFrame(rows)


# --- Checks -----------------------------------------------------------------------------------------------------------------
class _PertData:
    """FoldData view with Task-1 blocks of Congress k added (checks.perturbation_test picks cut days and bills from
    data.blocks even for Task 2, as the baseline test does with a both-task FoldData)."""

    def __init__(self, data, k: int, corpus):
        from baselines.data import t1_blocks
        self._d = data
        bl = t1_blocks(corpus, k, data.t0)
        if data.quick:
            bl = [b for b in bl if b.chamber == "Senate"]
        self.blocks = dict(data.blocks)
        self.blocks[k] = bl

    def __getattr__(self, name):
        return getattr(self._d, name)


def perturbation_checks(sess: Session, doc: dict) -> pd.DataFrame:
    """checks.perturbation_test on the seed-0 refit model of every family pick on Congress 117 (threads = 1): Congress-117
    events after a cutoff day move 1000 days and the scores of bills with that cutoff must not change. Raises."""
    out = []
    data = sess.data("refit")
    for fam, p in picks(sess, doc).items():
        m = refit_model(sess, fam, p["design"], CONFIRM_SEEDS[0])
        d = data if (sess.task == "t1" or data.blocks.get(FOLD)) else _PertData(data, FOLD, sess.corpus)
        old = torch.get_num_threads()
        torch.set_num_threads(1)
        try:
            res = bchecks.perturbation_test(m, d, sess.corpus, FOLD, sess.task, PROTOCOL[sess.task])
        finally:
            torch.set_num_threads(old)
        row = dict(family=fam, model=p["model_name"], congress=FOLD, days=[r["day"] for r in res],
                   bills=sum(r["bills"] for r in res), ok=all(r["ok"] for r in res))
        assert row["ok"] and row["bills"] > 0, f"perturbation test failed or vacuous: {row}"
        out.append(row)
    return pd.DataFrame(out)


def t2_plain_checks(sess: Session) -> pd.DataFrame:
    """checks.check_t2_plain on the 116 (validation fit) and 117 (refit) graphs, and no 'policy' column in x_b."""
    rows = []
    for kind, k in (("val", VAL), ("refit", FOLD)):
        d = sess.data(kind)
        g = d.graphs[k]
        r = bchecks.check_t2_plain(g, sess.corpus, k, d.H)
        names = list(g.feature_names["tbill"])
        assert not any("policy" in str(n).lower() for n in names), "policy column in x_b"
        assert_allowed(names)
        rows.append(dict(congress=k, hbill_congresses=r["hbill_congresses"], xb_columns=len(names), policy_columns=0))
    return pd.DataFrame(rows)


# --- Equivalence and unit checks ---------------------------------------------------------------------------------------------
def _state_equal(a: nn.Module, b: nn.Module) -> tuple:
    sa, sb = a.state_dict(), b.state_dict()
    keys_ok = list(sa) == list(sb)
    shapes_ok = keys_ok and all(sa[k].shape == sb[k].shape for k in sa)
    vals_ok = shapes_ok and all(torch.equal(sa[k], sb[k]) for k in sa)
    return keys_ok, shapes_ok, vals_ok


def equivalence_tests(sess: Session, pairs=None, tol: float = 1e-6) -> pd.DataFrame:
    """BLOCKING: each gym class with the incumbent knobs vs its incumbent on the real validation FoldData: same seed ->
    identical state dict (keys, shapes, values), and a 1-epoch fit gives the same first-epoch loss and validation metric
    within tol. pairs: list of family ids ('LG' = LineageGym vs LineageG3, 'G3' = LightGym vs LightGCNFeat, 'RG' =
    GymRGCN vs RGCN) on this task. Raises on any mismatch."""
    task = sess.task
    pairs = pairs or (("LG", "G3") if task == "t1" else ("G3", "RG"))
    data = sess.data("val")
    meta = sess.meta(data)
    rows = []
    for fam in pairs:
        ref_name = {"LG": "lineage_g3", "G3": "lightgcn", "RG": "rgcn"}[fam]
        rname, rm, rt = reference_configs(task, ref_name)
        gname, gm, gt = family_configs(task, fam, incumbent_design(task, fam))
        btrain.set_seed(0)
        a = build_model(rname, rm, meta)
        btrain.set_seed(0)
        b = build_model(gname, gm, meta)
        keys_ok, shapes_ok, vals_ok = _state_equal(a, b)
        n_a, n_b = sum(p.numel() for p in a.parameters()), sum(p.numel() for p in b.parameters())
        del a, b
        t = time.time()
        rt1, gt1 = dataclasses.replace(rt, max_epochs=1), dataclasses.replace(gt, max_epochs=1)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fa = btrain.fit(rname, task, rm, rt1, data, list(SUP_VAL), VAL, FOLD, PROTOCOL[task], seed=0, log=None)
            fb = btrain.fit(gname, task, gm, gt1, data, list(SUP_VAL), VAL, FOLD, PROTOCOL[task], seed=0, log=None)
        dl = abs(fa.loss_curve[0] - fb.loss_curve[0])
        dv = abs(fa.val_curve[0] - fb.val_curve[0])
        row = dict(pair=f"{gname} vs {rname}", task=task, params_ref=n_a, params_gym=n_b, state_keys=keys_ok,
                   state_shapes=shapes_ok, state_values=vals_ok, loss_ref=fa.loss_curve[0], loss_gym=fb.loss_curve[0],
                   d_loss=dl, val_ref=fa.val_curve[0], val_gym=fb.val_curve[0], d_val=dv,
                   seconds=round(time.time() - t, 1))
        rows.append(row)
        assert keys_ok and shapes_ok and vals_ok and n_a == n_b, f"state dicts differ: {row}"
        assert dl <= tol and dv <= tol, f"first-epoch loss / validation metric differ: {row}"
        del fa, fb
    return pd.DataFrame(rows)


def unit_checks(verbose: bool = False) -> dict:
    """Cheap synthetic checks (seconds, no data): GymRGCN defaults == RGCN (state dict, eval and train forward within
    1e-6); LightGym incumbent knobs == LightGCNFeat (state dict, eval forward); LineageGym == LineageG3 state dict;
    forward + backward for every value of every LightGym / GymRGCN dimension; BatchNorm with a 1-row training batch does
    not crash; eval-mode scores of a bill do not change when OTHER target bills change (BatchNorm uses running stats);
    max aggregation gives 0 to nodes without in-edges; 'last' keeps hop-K blocks only."""
    from baselines.train import Part
    gr, meta = GG._synthetic()
    tb, sp = torch.arange(5), torch.tensor([0, 3, -1, 7, 2])
    cand = torch.arange(20)
    phi = torch.randn(5, 20, 6, generator=torch.Generator().manual_seed(1))
    Pos = torch.zeros(5, 20, dtype=torch.bool)
    Pos[:, :2] = True
    Excl = torch.zeros(5, 20, dtype=torch.bool)
    y = torch.tensor([1.0, 0, 0, 1, 0])

    def loss_of(m, g):
        emb = m(g)
        p1 = Part(k=0, tb=tb, sp=sp, cand=cand, phi=phi, Pos=Pos, Excl=Excl)
        p2 = Part(k=0, tb=tb, sp=sp, xb=g["tbill"].x[tb], y=y)
        return btrain.listwise_softmax_loss(m.score_t1(emb, p1), Pos, Excl).mean() + \
            F.binary_cross_entropy_with_logits(m.score_t2(emb, p2), y)

    out = {}
    # GymRGCN defaults == RGCN
    rc = RGCNConfig(d=16)
    torch.manual_seed(0)
    a = RGCN(rc, meta)
    torch.manual_seed(0)
    b = GymRGCN(GymRGCNConfig(d=16), meta)
    assert all(_state_equal(a, b)), "GymRGCN default state dict != RGCN"
    a.eval()
    b.eval()
    with torch.no_grad():
        ea, eb = a(gr), b(gr)
    diff = max(float((ea[t] - eb[t]).abs().max()) for t in ("leg", "tbill"))
    a.train()
    b.train()
    torch.manual_seed(5)
    ea = a(gr)
    torch.manual_seed(5)
    eb = b(gr)
    diff = max(diff, max(float((ea[t] - eb[t]).abs().max()) for t in ("leg", "tbill")))
    assert diff <= 1e-6, f"GymRGCN default differs from RGCN by {diff}"
    out["rgcn_default_max_diff"] = diff
    # LightGym incumbent == LightGCNFeat
    lc = LightGCNConfig(d=16, mlp=(32, 16))
    torch.manual_seed(0)
    a = LightGCNFeat(lc, meta)
    torch.manual_seed(0)
    b = LightGym(LightGymConfig(d=16, mlp=(32, 16)), meta)
    assert all(_state_equal(a, b)), "LightGym incumbent state dict != LightGCNFeat"
    a.eval()
    b.eval()
    with torch.no_grad():
        ea, eb = a(gr), b(gr)
    diff = max(float((ea[t] - eb[t]).abs().max()) for t in ("leg", "tbill"))
    assert diff <= 1e-6, f"LightGym differs from LightGCNFeat by {diff}"
    out["lightgym_default_max_diff"] = diff
    torch.manual_seed(0)
    a = LineageG3(LineageConfig(d=16, mlp=(32, 16)), meta)
    torch.manual_seed(0)
    b = LineageGym(LineageGymConfig(d=16, mlp=(32, 16)), meta)
    assert all(_state_equal(a, b)), "LineageGym incumbent state dict != LineageG3"
    assert [c.__name__ for c in LineageGym.__mro__[:4]] == ["LineageGym", "LineageG3", "LightGym", "LightGCNFeat"]
    # 'last' keeps hop-K blocks
    m = LightGym(LightGymConfig(d=16, mlp=(32, 16), conn="last"), meta)
    full = LightGCNFeat.blocks(m, gr)
    kept = m.blocks(gr)
    assert [x.shape[1] for x in kept["tbill"]] == [full["tbill"][i].shape[1] for i in (2, 5, 8)]
    assert kept["leg"][0] is full["leg"][1]
    # every knob value: forward + backward
    n_ok = 0
    base_lg = dict(conn="concat", post=2, norm="none", act="relu", dropout=0.2)
    for dim, vals in LG_SPACE.items():
        for v in vals:
            ds = dict(base_lg, **{dim: v})
            cfg = LightGymConfig(d=16, mlp=(32, 16), combine="mean" if ds["conn"] == "mean" else "concat", **ds)
            torch.manual_seed(0)
            m = LightGym(cfg, meta)
            m.train()
            loss = loss_of(m, gr)
            loss.backward()
            assert torch.isfinite(loss)
            n_ok += 1
    base_rg = dict(aggr="mean", layers=2, num_bases=4, norm="layer", act="relu", dropout=0.2, conn="skip-sum")
    for dim, vals in RG_SPACE.items():
        for v in vals:
            ds = dict(base_rg, **{dim: v})
            torch.manual_seed(0)
            m = GymRGCN(GymRGCNConfig(d=16, **ds), meta)
            m.train()
            loss = loss_of(m, gr)
            loss.backward()
            assert torch.isfinite(loss)
            n_ok += 1
    out["designs_checked"] = n_ok
    # BatchNorm: 1-row training batch, and eval independence from other target bills
    m = LightGym(LightGymConfig(d=16, mlp=(32, 16), norm="batch", dropout=0.0), meta)
    m.train()
    emb = m(gr)
    one = emb["tbill"][torch.tensor([3])]
    assert one.shape == (1, 16) and torch.isfinite(one).all()
    for _ in range(3):
        loss_of(m, gr)
    for model in (m, GymRGCN(GymRGCNConfig(d=16, norm="batch", dropout=0.0), meta)):
        model.train()
        for _ in range(3):
            model(gr)
        model.eval()
        with torch.no_grad():
            s0 = model.score_t2(model(gr), Part(k=0, tb=tb, sp=sp, xb=gr["tbill"].x[tb]))
            g2 = gr.clone()
            g2["tbill"].x = gr["tbill"].x.clone()
            g2["tbill"].x[8:] += 5.0
            s1 = model.score_t2(model(g2), Part(k=0, tb=tb, sp=sp, xb=g2["tbill"].x[tb]))
        assert torch.equal(s0, s1), "eval-mode scores depend on other target bills"
    out["bn_eval_independent"] = True
    # aggregations
    x = torch.tensor([[1.0, -2.0], [3.0, -1.0], [-5.0, 4.0]])
    src, dst = torch.tensor([0, 1, 2]), torch.tensor([0, 0, 2])
    mx = max_aggregate(x, src, dst, 4)
    assert torch.equal(mx, torch.tensor([[3.0, -1.0], [0.0, 0.0], [-5.0, 4.0], [0.0, 0.0]]))
    sm = sum_aggregate(x, src, dst, 4)
    assert torch.equal(sm, torch.tensor([[4.0, -3.0], [0.0, 0.0], [-5.0, 4.0], [0.0, 0.0]]))
    out["aggregations"] = "ok"
    if verbose:
        print(out)
    return out


# --- Outputs ---------------------------------------------------------------------------------------------------------------
def versions() -> dict:
    import platform
    out = dict(python=platform.python_version(), torch=torch.__version__, numpy=np.__version__, pandas=pd.__version__)
    try:
        import torch_geometric
        out["torch_geometric"] = torch_geometric.__version__
    except ImportError:
        pass
    return out


def results_frame(sess: Session, doc: dict) -> pd.DataFrame:
    """results.csv rows (baseline schema): fold 117 val rows (the picks' confirmation fits, sup 109-115) and test rows
    (refit 109-116) x 3 seeds; fold 116 val rows (sup 109-114) for every 115 fit, incl. <ref>_ref115. No fold-116 test
    rows, no Congress 118."""
    recs = sess.runs.load()
    keys = []
    for fam, p in picks(sess, doc).items():
        for s in CONFIRM_SEEDS:
            keys.append(run_key(sess.task, fam, p["design"], s, SUP_VAL, VAL, "confirm116", {}))
            keys.append(run_key(sess.task, fam, p["design"], s, SUP_VAL2, VAL2, "check115", {}))
            keys.append(refit_key(sess, fam, p["design"], s, p["confirm"]["E_star"][s]))
    keys += [ref_key(sess.task, sess.ref["model"], s, SUP_VAL2, VAL2, "ref115") for s in CONFIRM_SEEDS]
    df = sess.runs.rows(keys)
    df = df[breport.ROW_COLS].copy() if len(df) else pd.DataFrame(columns=breport.ROW_COLS)
    if len(df):
        df["seed"] = df["seed"].astype(int)
        assert (df.fold <= MAX_CONGRESS).all() and not df.sup.astype(str).str.contains("118").any()
        assert not ((df.fold == VAL) & (df.role != "val")).any(), "fold-116 rows must be validation rows"
        assert set(df.role) <= {"val", "test"}
        assert not ((df.role == "test") & (df.fold != FOLD)).any()
    return df.reset_index(drop=True)


def write_outputs(sess: Session, doc: dict, sel: dict, extra: dict | None = None) -> dict:
    """Write results.csv + results_meta.json (report.save_results), selection.json, screening.csv, rank_table.csv,
    rank_table_pooled.csv and confirm.csv. Adds the test 117 means of the picks under 'reported_test117' (reported
    only, after every label is fixed). Returns paths."""
    df = results_frame(sess, doc)
    main = METRIC[sess.task]
    for fam, e in sel["families"].items():
        if e["pick"] is None:
            continue
        t = df[(df.model == e["model_name"]) & (df.role == "test") & (df.metric == main)]
        e["reported_test117"] = [float(t.value.mean()), float(t.value.std()) if len(t) > 1 else None, int(len(t))] \
            if len(t) else None
    ref = sess.ref
    sel["reference"]["test117_reported"] = ref.get("test117")
    paths = {}
    p = sess.out / "selection.json"
    p.write_text(_dumps(sel, 1))
    paths["selection"] = p
    st = screening_table(sess)
    st.to_csv(sess.out / "screening.csv", index=False)
    rank_table(sess).to_csv(sess.out / "rank_table.csv", index=False)
    pooled_table(sess).to_csv(sess.out / "rank_table_pooled.csv", index=False)
    confirm_table(sess, doc).to_csv(sess.out / "confirm.csv", index=False)
    meta = dict(task=sess.task, notebook=NOTEBOOK_ID[sess.task], slug=SLUG[sess.task], quick=sess.quick,
                threads=torch.get_num_threads(), minutes=round(sess.elapsed_min(), 1), phase_seconds=sess.timings,
                guard_events=sess.events, provenance=sess.provenance, dropped=sess.dropped, versions=versions(),
                code_sig={f: code_sig(f) for f in ("LG", "G3", "RG", "GH", "REF")}, seeds=list(CONFIRM_SEEDS),
                screen_seed=SCREEN_SEED, fold=FOLD, val=VAL, val2=VAL2, reference=dict(model=ref["model"], slug=ref["slug"]),
                n_rows=int(len(df)), **(extra or {}))
    paths["results"] = breport.save_results(df, sess.out, extra=meta)
    return paths


# --- Notebook 09 helpers ------------------------------------------------------------------------------------------------
def load_selection(task: str, out_dir: Path | None = None) -> dict:
    """selection.json of notebook 07 (t1) / 08 (t2)."""
    return json.loads((Path(out_dir or RESULTS_DIR / SLUG[task]) / "selection.json").read_text())


def pick_entry(task: str, family: str | None = None, stage: str = "refit117", out_dir: Path | None = None,
               sess: Session | None = None) -> dict | None:
    """The pick of a family (default: the winner) as dict(family, model_name, registered, design, mcfg, tcfg,
    E_star_seeds {seed: E*}, adopted / passed_115 flags). GH needs `sess` (budget width). None if there is no pick."""
    sel = load_selection(task, out_dir)
    fam = family or (sel["winner"] or {}).get("family")
    if fam is None or sel["families"].get(fam, {}).get("pick") is None:
        return None
    e = sel["families"][fam]
    cand = next(c for c in e["candidates"] if c["id"] == e["pick"])
    tuned = stage_tuned_on(task, fam, stage)
    if fam == "GH":
        assert sess is not None, "GH needs a Session for its budget width"
        name, m, t, _ = sess.configs(fam, cand["design"], stage)
    else:
        name, m, t = family_configs(task, fam, cand["design"], tuned)
    return dict(family=fam, model_name=e["model_name"], registered=name, design=cand["design"], mcfg=m, tcfg=t,
                E_star_seeds={int(k): int(v) for k, v in cand["E_star_seeds"].items()}, passed_115=e["passed_115"],
                adopted=bool((sel["winner"] or {}).get("family") == fam and sel["winner"]["adopted"]),
                val116=cand["val116"], gain115=e["gain115"])


def results_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Seed mean / sd / n per (fold, role, sup, model, metric) of a results frame (headline and secondary metrics)."""
    if df.empty:
        return pd.DataFrame()
    g = df.groupby(["fold", "role", "sup", "model", "metric"]).value.agg(["mean", "std", "count"]).reset_index()
    return g.rename(columns={"std": "sd", "count": "n"})


def verdict_lines(sel: dict) -> list[str]:
    """Plain-text verdict of a selection.json (validation decides; test only reported)."""
    t, m, tol = sel["task"], sel["metric"], sel["d_tol"]
    ref = sel["reference"]

    def f(x):
        return "n/a" if x is None else f"{x:+.4f}"
    out = [f"[{t} {m}] reference {ref['model']} ({ref['slug']}): val116 {ref['val116'][0]:.4f} +- "
           f"{(ref['val116'][1] or 0):.4f} (n={ref['val116'][2]}), val115 "
           + (f"{ref['val115'][0]:.4f}" if ref["val115"][0] is not None else "n/a")]
    for fam, e in sel["families"].items():
        g = e["gate"]
        head = (f"  {fam} {e['model_name']}: gate {'OPEN' if g['open'] else 'closed'} (best screened "
                + (f"{g['best_screen']:.4f}" if g["best_screen"] is not None else "n/a") + f" vs {g['threshold']:.4f}; {g['reason']})")
        if e["pick"] is None:
            out.append(head + "; no pick")
            continue
        out.append(head + f"; pick {e['pick']} {e.get('pick_design_str')}: val116 {e['pick_val116'][0]:.4f} +- "
                   f"{(e['pick_val116'][1] or 0):.4f}, d vs ref {f(e['delta_val116_vs_ref'])} (tol {tol}, max-of-candidates "
                   f"bias ~{e['winners_curse_note']['expected_bias']:.4f}), d vs best baseline "
                   f"{f(e['delta_val116_vs_best_baseline'])}; 115 gain {f(e['gain115'])} ({e.get('wins115')}/3 seeds), "
                   f"passed_115 {e['passed_115']}, strict_115 {e['strict_115']}"
                   + (f"; test117 (reported only) {e['reported_test117'][0]:.4f}" if e.get("reported_test117") else ""))
    w = sel["winner"]
    out.append("  winner: " + ("none (no confirmed pick)" if w is None else
                               f"{w['family']} {w['model_name']}: d vs ref {f(w['delta_val116_vs_ref'])}, passed_115 "
                               f"{w['passed_115']} -> {'ADOPTED' if w['adopted'] else 'not adopted'}"))
    return out
