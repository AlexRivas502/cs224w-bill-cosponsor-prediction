"""Idea 06, rank map: an empirical-CDF -> N(0, 1) (quantile) transform of numeric node and pair features.

What it is. The baselines z-score every node feature (leg, hbill, comm, tbill x, hence x_b) and the 22 pair
features phi with moments fitted on the supervision Congresses. Real table columns are skewed, zero-inflated and
have outliers (PluRel, lecture 16 on real-table imperfections). Gradient-boosted trees are invariant to monotone
transforms, neural nets are not. `RankMapper` replaces the z-score of every non-binary, non-title column by a
mid-rank empirical CDF fitted on supervision rows, mapped through Phi^-1 and clipped to [-5, 5]:

- constant columns (sd < 1e-8) -> 0;
- binary / one-hot columns (<= 2 distinct values) -> z-score, identical to the baseline Standardizer;
- title_* columns (the 64 TitleSVD dims) -> z-score (mode 'rm_title' rank-maps them too);
- every other column -> rank map: knots = unique values of a deterministic subsample (seed 0, <= 200k rows per
  node type; phi uses exactly the rows of features.phi_moments: non-Excl pairs, <= 2M rows, seed 0), mid-rank
  u = (searchsorted_left + searchsorted_right) / (2n) so a point mass at zero maps to ONE value, linear
  interpolation in u between knots, u clipped to [0.5/n, 1 - 0.5/n], z = Phi^-1(u) clipped to [-5, 5];
- zero-inflation indicators (mode 'rm' and 'rm_title'): for rank-mapped NODE columns with supervision zero share
  >= 0.25, a centred 0/1 column 'zero__<name>' (1{x == 0} - supervision zero share) is APPENDED at the end of x
  and graph.feature_names is extended (LineageCountsMLP looks 'adv_label' up by name, so existing indices never
  move). The indicator list is frozen per fold from the sup_val Congresses (109-115 for fold 117) and reused by
  the refit FoldData. Phi gets no indicators (with mid-ranks the indicator is a deterministic function of the
  mapped value, and phi is float16 [nb, M, 22], so extra columns would cost memory for nothing).
- missing values: features.py fills missing values with 0 and missingness is already carried by flags (cand_new,
  hist_depth_*, adv_censored), so no missing indicators are added; every raw x and phi array is asserted finite.

Integration without editing baselines/. `use_normalizer(mode)` patches, inside try/finally,
train.fit_node_standardizers (returns RankMappers, which have the Standardizer interface, so
graphs.standardized() calls them unchanged), train.FoldData (subclass `RankFoldData` that rank-maps phi into new
arrays after super().__init__ and sets phi_mu = 0, phi_sd = 1 so FoldData.t1_part is unchanged; the memoised raw
phi of features.block_phi is never written), and train.fold_data / train.custom_fold_data (cache key extended
with the mode, so a rank-mapped FoldData never collides with a z-scored one). It clears the FoldData cache on
entry and on exit (never hold the z and rm Task-1 FoldData at once) and asserts that the originals are restored.
Mode 'z' builds the original FoldData, so it is bitwise equal to unpatched code (`check_z_bitwise`).

Why it stays leak-free. Every mapper (knots, z-score moments, zero shares, the indicator list) is fitted on
FoldData.fit_congresses only (asserted through `fitted_on`), the same rows the baseline standardisers and phi
moments use; evaluation-Congress values are only transformed (unseen values interpolate, values outside the
supervision range clip). No per-Congress quantile is ever fitted. `refit_invariance_check` rebuilds the mappers
with and without the evaluation Congress in the raw dict and asserts identical knot tables; the perturbation test
(checks.perturbation_test, with the phi map applied to the perturbed pair features) asserts bit-identical scores
when post-cutoff events move.
"""
from __future__ import annotations

import contextlib
import copy
import dataclasses
import gc
import json
import pickle
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.special import ndtri

from baselines import checks, train
from baselines import config as bconfig
from baselines.config import D_TOL, fold_plan
from baselines.evaluate import EvalResult, auroc
from baselines.features import PHI_ALL, assert_allowed, block_phi, phi_columns
from baselines.graphs import NODE_TYPES, build_graph

# --- Pre-registered constants (fixed before any run) ---------------------------------------------------------
MODES = ("z", "rm", "rm_noind", "rm_title")
RM_MODES = ("rm", "rm_noind", "rm_title")
MODE_SPEC = {"rm": dict(indicators=True, rank_title=False),
             "rm_noind": dict(indicators=False, rank_title=False),
             "rm_title": dict(indicators=True, rank_title=True)}
MODE_LABEL = {"z": "z-score (in-session control)", "rm": "rank map", "rm_noind": "rank map, no indicators",
              "rm_title": "rank map incl. title"}
ADOPTABLE_MODES = ("rm",)                 # rm_noind / rm_title are descriptive ablations
ZERO_SHARE_MIN = 0.25                     # zero-inflation indicator threshold
NODE_MAX_ROWS = 200_000                   # subsample cap per node type for the knots
PHI_MAX_ROWS = 2_000_000                  # = features.phi_moments max_rows
MAX_KNOTS = 10_001                        # knot thinning above this many unique values (point masses kept)
Z_CLIP = 5.0
SD_EPS = 1e-8
IND_PREFIX = "zero__"
MAX_EVAL_CONGRESS = 117                   # Congress 118 is locked, 119 excluded
MAIN = {"t1": "Recall@20", "t2": "AUROC"}
REFERENCE = {"t1": "lineage_g3", "t2": "rgcn"}           # adoption references of round 2
BEST_PLAIN = {"t1": "hetero_sage", "t2": "rgcn"}         # best plain baseline by validation
BEST_IMPROVEMENT = {"t1": ("lineage_g3", "best improvement (round 1, adopted)"),
                    "t2": ("cascade_g3", "best round-1, not adopted")}
REPRO_TOL = 0.002                          # in-session z rerun vs cached validation value, per seed
TAB_TOL = 0.002                            # TabGBDT raw vs rank-mapped x_b (monotone invariance)

REPO = Path(__file__).resolve().parents[2]
REFERENCE_DIR = REPO / "src" / "baselines_results" / "reference_fold117_3seeds"
IMPROVEMENT_DIR = REPO / "src" / "improvements" / "results"
CACHED_FILES = (REFERENCE_DIR / "results.csv", IMPROVEMENT_DIR / "lineage_memory" / "results.csv",
                IMPROVEMENT_DIR / "coalition_cascade" / "results.csv")

_ORIG = dict(fit_node_standardizers=train.fit_node_standardizers, FoldData=train.FoldData,
             fold_data=train.fold_data, custom_fold_data=train.custom_fold_data)
_STATE = dict(mode=None, ind_from=None)
FIT_RECORDS: list = []                     # one record per RankFoldData built in this process


# --- The mapper --------------------------------------------------------------------------------------------------
def classify_column(col: np.ndarray, name: str, rank_title: bool = False) -> str:
    """'const' (sd < 1e-8), 'binary' (<= 2 distinct values), 'title_z' (title_* unless rank_title) or 'rank'."""
    col = np.asarray(col, np.float64)
    sd = float(col.std()) if len(col) else 0.0
    if not np.isfinite(sd) or sd < SD_EPS:
        return "const"
    mn, mx = col.min(), col.max()
    if bool(np.all((col == mn) | (col == mx))):
        return "binary"
    if name.startswith("title_") and not rank_title:
        return "title_z"
    return "rank"


def mid_rank_knots(values: np.ndarray, max_knots: int = MAX_KNOTS) -> tuple[np.ndarray, np.ndarray]:
    """(x knots, u knots) of the mid-rank empirical CDF of `values`: u = (left + right) / (2n) over the unique
    values. Above `max_knots` unique values the table is thinned to an even u grid, always keeping the two
    extremes and every point mass >= 1 / (max_knots - 1) of the rows."""
    s = np.sort(np.asarray(values, np.float64))
    n = len(s)
    v = np.unique(s)
    left = np.searchsorted(s, v, "left")
    right = np.searchsorted(s, v, "right")
    u = (left + right) / (2.0 * n)
    if len(v) > max_knots:
        keep = np.zeros(len(v), bool)
        keep[[0, -1]] = True
        keep[(right - left) / n >= 1.0 / (max_knots - 1)] = True
        grid = np.linspace(u[0], u[-1], max_knots)
        keep[np.clip(np.searchsorted(u, grid), 0, len(v) - 1)] = True
        v, u = v[keep], u[keep]
    return v, u


def choose_indicators(arrays, names, rank_title: bool = False, threshold: float = ZERO_SHARE_MIN) -> list[str]:
    """Names of the columns that are rank-mapped on the stacked `arrays` and whose zero share is >= threshold."""
    X = np.vstack([np.asarray(a, np.float64) for a in arrays])
    out = []
    for j, n in enumerate(names):
        col = X[:, j]
        if classify_column(col, n, rank_title) == "rank" and float((col == 0).mean()) >= threshold:
            out.append(n)
    return out


class RankMapper:
    """Column-wise quantile-normal map with the features.Standardizer interface: fit(arrays, congresses, names)
    and transform(X). Fitted on the stacked supervision arrays only (`fitted_on` records the Congresses).

    indicators: append 'zero__<name>' columns for `indicator_names` (or, if None, the columns chosen by
    choose_indicators on `indicator_arrays`, default the fit arrays). max_rows: knot subsample cap (None = use
    every row, e.g. a presampled phi matrix). Output float32 (transform) or float16 (transform_nd for phi)."""

    def __init__(self, indicators: bool = True, rank_title: bool = False, max_rows: int | None = NODE_MAX_ROWS,
                 seed: int = 0, indicator_names=None, indicator_arrays=None):
        self.indicators, self.rank_title = bool(indicators), bool(rank_title)
        self.max_rows, self.seed = max_rows, int(seed)
        self._ind_names_in = None if indicator_names is None else list(indicator_names)
        self._ind_arrays = indicator_arrays
        self.fitted_on: tuple = ()
        self.names: list = []

    def fit(self, arrays, congresses, names=None) -> "RankMapper":
        X = np.vstack([np.asarray(a, np.float64) for a in arrays])
        n_all, F = X.shape
        names = list(names) if names is not None else [f"c{j}" for j in range(F)]
        assert len(names) == F, "names do not match the columns"
        assert np.isfinite(X).all(), "non-finite raw feature values in the supervision rows"
        if self.max_rows is not None and n_all > self.max_rows:
            Xs = X[np.random.default_rng(self.seed).choice(n_all, int(self.max_rows), replace=False)]
        else:
            Xs = X
        self.n_rows, self.n_sample = int(n_all), int(len(Xs))
        self.kinds, self.kx, self.ku = [], [], []
        self.mean, self.std = np.zeros(F), np.ones(F)
        self.zero_share, self.sup_min, self.sup_max = np.zeros(F), np.zeros(F), np.zeros(F)
        for j, n in enumerate(names):
            col = X[:, j]
            kind = classify_column(col, n, self.rank_title)
            sd = float(col.std())
            self.mean[j], self.std[j] = float(col.mean()), (sd if sd > SD_EPS else 1.0)
            self.zero_share[j] = float((col == 0).mean())
            self.sup_min[j], self.sup_max[j] = float(col.min()), float(col.max())
            if kind == "rank":
                kx, ku = mid_rank_knots(Xs[:, j])
            else:
                kx, ku = np.zeros(0), np.zeros(0)
            self.kinds.append(kind)
            self.kx.append(kx)
            self.ku.append(ku)
        if not self.indicators:
            ind = []
        elif self._ind_names_in is not None:
            ind = list(self._ind_names_in)
        else:
            ind = choose_indicators(self._ind_arrays if self._ind_arrays is not None else [X], names, self.rank_title)
        missing = [n for n in ind if n not in names]
        assert not missing, f"frozen indicator columns not in the feature names: {missing}"
        self.ind_names = ind
        self.ind_idx = [names.index(n) for n in ind]
        self.ind_mean = [float((X[:, j] == 0).mean()) for j in self.ind_idx]
        self.names = names
        self.out_names = names + [IND_PREFIX + n for n in ind]
        assert_allowed(self.out_names)
        self.fitted_on = tuple(int(c) for c in congresses)
        self._ind_arrays = None                       # do not keep raw arrays alive
        return self

    # --- transform -------------------------------------------------------------------------------------------
    def map_column(self, x: np.ndarray, j: int) -> np.ndarray:
        """Mapped values (float64) of raw column j."""
        x = np.asarray(x, np.float64)
        kind = self.kinds[j]
        if kind == "const":
            return np.zeros(len(x))
        if kind in ("binary", "title_z"):
            return (x - self.mean[j]) / self.std[j]
        u = np.interp(x, self.kx[j], self.ku[j])
        lo = 0.5 / self.n_sample
        return np.clip(ndtri(np.clip(u, lo, 1.0 - lo)), -Z_CLIP, Z_CLIP)

    def transform(self, X: np.ndarray) -> np.ndarray:
        """[n, F] raw -> [n, F + n_indicators] float32 (indicators appended at the end)."""
        X = np.asarray(X, np.float64)
        F = len(self.names)
        assert X.ndim == 2 and X.shape[1] == F, f"expected {F} columns, got {X.shape}"
        assert np.isfinite(X).all(), "non-finite raw feature values"
        out = np.empty((len(X), len(self.out_names)), np.float32)
        for j in range(F):
            out[:, j] = self.map_column(X[:, j], j)
        for i, (j, p) in enumerate(zip(self.ind_idx, self.ind_mean)):
            out[:, F + i] = (X[:, j] == 0).astype(np.float64) - p
        return out

    def transform_nd(self, A: np.ndarray, dtype=np.float16) -> np.ndarray:
        """Map the last axis of an array [..., F] (phi [nb, M, 22]); no indicators allowed."""
        assert not self.ind_names, "transform_nd is for indicator-free mappers (phi)"
        F = len(self.names)
        assert A.shape[-1] == F
        flat = A.reshape(-1, F)
        out = np.empty(flat.shape, dtype)
        for j in range(F):
            col = flat[:, j].astype(np.float64)
            assert np.isfinite(col).all(), "non-finite raw pair-feature values"
            out[:, j] = self.map_column(col, j)
        return out.reshape(A.shape)

    # --- introspection ---------------------------------------------------------------------------------------
    def same_fit(self, other: "RankMapper") -> bool:
        """True if two mappers have identical column classes, moments, knot tables and indicators."""
        if (self.names != other.names or self.kinds != other.kinds or self.ind_names != other.ind_names
                or self.n_sample != other.n_sample or self.fitted_on != other.fitted_on):
            return False
        if not (np.array_equal(self.mean, other.mean) and np.array_equal(self.std, other.std)
                and np.array_equal(np.asarray(self.ind_mean), np.asarray(other.ind_mean))):
            return False
        return all(np.array_equal(a, b) for a, b in zip(self.kx, other.kx)) and \
            all(np.array_equal(a, b) for a, b in zip(self.ku, other.ku))

    def column_table(self) -> pd.DataFrame:
        """One row per input column: class, zero share, supervision range, knots, indicator flag."""
        return pd.DataFrame(dict(column=self.names, cls=self.kinds, sup_zero_share=self.zero_share,
                                 sup_min=self.sup_min, sup_max=self.sup_max, n_knots=[len(k) for k in self.kx],
                                 indicator=[n in self.ind_names for n in self.names]))

    def record(self) -> dict:
        """JSON-friendly summary (classes, indicators, fitted_on)."""
        cls = {}
        for n, k in zip(self.names, self.kinds):
            cls.setdefault(k, []).append(n)
        return dict(fitted_on=list(self.fitted_on), n_rows=self.n_rows, n_sample=self.n_sample,
                    classes={k: (v if k != "title_z" else [f"{len(v)} title_* columns"]) for k, v in cls.items()},
                    indicators=list(self.ind_names), indicator_zero_share=[round(p, 4) for p in self.ind_mean],
                    out_dim=len(self.out_names))


def fit_rank_mappers(graphs: dict, sup_congresses, mode: str, ind_from=None) -> dict[str, RankMapper]:
    """Per node type RankMapper fitted on the supervision Congress graphs (raw x), the indicator list chosen on
    the `ind_from` Congresses (default: the supervision Congresses). Same signature idea as
    graphs.fit_node_standardizers."""
    spec = MODE_SPEC[mode]
    sup = [int(k) for k in sup_congresses]
    ind = [int(k) for k in (ind_from if ind_from is not None else sup)]
    assert set(ind) <= set(sup), "indicator Congresses must be supervision Congresses"
    assert all(k in graphs for k in sup + ind)
    out = {}
    for t in NODE_TYPES:
        arrs = [graphs[k][t].x.cpu().numpy() for k in sup]
        names = list(graphs[sup[0]].feature_names[t])
        ind_arrs = [graphs[k][t].x.cpu().numpy() for k in ind] if spec["indicators"] else None
        m = RankMapper(indicators=spec["indicators"], rank_title=spec["rank_title"], indicator_arrays=ind_arrs)
        m.fit(arrs, sup, names)
        m.ind_from = tuple(ind)
        out[t] = m
    return out


def phi_fit_rows(phis, excls, max_rows: int = PHI_MAX_ROWS, seed: int = 0) -> np.ndarray:
    """Exactly the rows of features.phi_moments: non-Excl pairs of the supervision blocks, concatenated in
    order, subsampled to max_rows with default_rng(seed).choice(..., replace=False); float64."""
    rng = np.random.default_rng(seed)
    X = np.concatenate([p[~e] for p, e in zip(phis, excls)], 0)
    if len(X) > max_rows:
        X = X[rng.choice(len(X), max_rows, replace=False)]
    return X.astype(np.float64)


def fit_phi_mapper(phis, excls, congresses) -> RankMapper:
    """Indicator-free RankMapper on the phi_moments rows (no further subsampling)."""
    return RankMapper(indicators=False, rank_title=False, max_rows=None).fit([phi_fit_rows(phis, excls)],
                                                                               congresses, list(PHI_ALL))


# --- Patched training pieces -------------------------------------------------------------------------------------
def _patched_fit_node_standardizers(graphs: dict, sup_congresses) -> dict:
    mode = _STATE["mode"]
    assert mode in RM_MODES, "rank mappers are only built inside use_normalizer(<rm mode>)"
    for k, g in graphs.items():
        for t in NODE_TYPES:
            assert np.isfinite(g[t].x.cpu().numpy()).all(), f"non-finite raw x ({t}, Congress {k})"
    return fit_rank_mappers(graphs, list(sup_congresses), mode, _STATE["ind_from"])


class RankFoldData(_ORIG["FoldData"]):
    """train.FoldData whose node standardisers are RankMappers (via the patched fit_node_standardizers) and whose
    phi blocks are rank-mapped into NEW float16 arrays (phi_mu = 0, phi_sd = 1, so t1_part is unchanged).
    `ind_from`: Congresses that freeze the zero-indicator list (fold plan sup_val; default fit_congresses)."""

    def __init__(self, corpus, fit_congresses, congresses, t0: int, H: int, use_title: bool = True,
                 phi_norm: str = "global", tasks=("t1", "t2"), quick: bool = False, device: str = "cpu",
                 check: bool = True, ind_from=None):
        mode = _STATE["mode"]
        assert mode in RM_MODES, "RankFoldData must be built inside use_normalizer(<rm mode>)"
        assert phi_norm == "global", "the rank map replaces the global phi moments only"
        assert max(int(k) for k in congresses) <= MAX_EVAL_CONGRESS, "Congress > 117 in a FoldData"
        fit = tuple(int(k) for k in fit_congresses)
        ind = tuple(int(k) for k in (ind_from if ind_from is not None else fit))
        assert set(ind) <= set(fit)
        _STATE["ind_from"] = ind
        try:
            super().__init__(corpus, fit_congresses, congresses, t0, H, use_title, phi_norm, tasks, quick, device,
                             check)
        finally:
            _STATE["ind_from"] = None
        self.norm_mode, self.ind_from = mode, ind
        for t in NODE_TYPES:
            m = self.stds[t]
            assert isinstance(m, RankMapper), "node standardisers are not RankMappers (patch inactive?)"
            assert m.fitted_on == self.fit_congresses, f"{t} mapper fitted on {m.fitted_on}, not {self.fit_congresses}"
        names = {t: list(self.stds[t].out_names) for t in NODE_TYPES}
        for k, g in self.graphs.items():
            g.feature_names = {t: list(v) for t, v in names.items()}     # new dict: the raw graph keeps its names
            for t in NODE_TYPES:
                assert g[t].x.shape[1] == len(names[t])
                assert bool(torch.isfinite(g[t].x).all()), f"non-finite mapped x ({t}, Congress {k})"
        self.phi_mapper = None
        if "t1" in self.tasks:
            for k in self.congresses:
                for p in self.phi[k]:
                    assert np.isfinite(p).all(), f"non-finite raw phi (Congress {k})"
            sup_phi = [p for k in self.fit_congresses for p in self.phi[k]]
            sup_ex = [b.Excl for k in self.fit_congresses for b in self.blocks[k]]
            pm = fit_phi_mapper(sup_phi, sup_ex, self.fit_congresses)
            # the z-scored (binary) phi columns must reproduce the baseline phi moments (same rows)
            for j, kind in enumerate(pm.kinds):
                if kind == "binary":
                    assert np.isclose(pm.mean[j], self.phi_mu[j], rtol=1e-5, atol=1e-6), PHI_ALL[j]
                    assert np.isclose(pm.std[j], self.phi_sd[j], rtol=1e-5, atol=1e-6), PHI_ALL[j]
            self.phi_mapper = pm
            self.phi = {k: [pm.transform_nd(p) for p in self.phi[k]] for k in self.congresses}
            self.phi_mu = np.zeros(len(PHI_ALL), np.float32)
            self.phi_sd = np.ones(len(PHI_ALL), np.float32)
            self.phi_fitted_on = self.fit_congresses
        self.rm_record = dict(mode=mode, fit_congresses=list(self.fit_congresses), congresses=list(self.congresses),
                              indicator_from=list(ind), quick=bool(quick), t0=int(t0), H=int(H),
                              node={t: self.stds[t].record() for t in NODE_TYPES},
                              phi=None if self.phi_mapper is None else self.phi_mapper.record())
        FIT_RECORDS.append(self.rm_record)


def _guard(run_cfg, ev: int) -> None:
    assert not getattr(run_cfg, "locked_118", False), "locked_118 must stay False"
    assert int(ev) <= MAX_EVAL_CONGRESS, f"evaluation Congress {ev} > {MAX_EVAL_CONGRESS}"


def _build(corpus, sup, ev, t0, H, use_title, phi_norm, tasks, quick, device, ind_from):
    mode = _STATE["mode"]
    assert max(sup) < ev, "supervision must precede the evaluation Congress"
    if mode == "z":
        d = _ORIG["FoldData"](corpus, sup, list(sup) + [ev], t0, H, use_title, phi_norm, tasks, quick, device)
    else:
        d = RankFoldData(corpus, sup, list(sup) + [ev], t0, H, use_title, phi_norm, tasks, quick, device,
                         ind_from=ind_from)
    d.norm_mode = mode
    assert max(d.congresses) <= MAX_EVAL_CONGRESS
    return d


def _patched_fold_data(corpus, c: int, fit: str, t0: int, run_cfg, H: int | None = None,
                       use_title: bool | None = None, phi_norm: str = "global"):
    """train.fold_data with the normaliser mode in the cache key (fold plan sup_val freezes the indicators)."""
    mode = _STATE["mode"]
    assert mode in MODES
    H = run_cfg.H if H is None else H
    use_title = run_cfg.use_title if use_title is None else use_title
    p = fold_plan(c)
    sup = p["sup_val"] if fit == "val" else p["sup_refit"]
    ev = p["val"] if fit == "val" else p["test"]
    _guard(run_cfg, ev)
    key = (corpus.token, c, fit, t0, H, use_title, phi_norm, run_cfg.quick, tuple(run_cfg.tasks), run_cfg.device,
           "norm", mode)
    if key not in train._FOLD_CACHE:
        train._FOLD_CACHE[key] = _build(corpus, sup, ev, t0, H, use_title, phi_norm, tuple(run_cfg.tasks),
                                        run_cfg.quick, run_cfg.device, p["sup_val"])
    return train._FOLD_CACHE[key]


def _patched_custom_fold_data(corpus, sup, ev: int, t0: int, run_cfg, H: int | None = None,
                              use_title: bool | None = None, phi_norm: str = "global", tasks=None):
    """train.custom_fold_data with the mode in the cache key (indicators frozen on `sup` itself)."""
    mode = _STATE["mode"]
    assert mode in MODES
    H = run_cfg.H if H is None else H
    use_title = run_cfg.use_title if use_title is None else use_title
    tasks = tuple(tasks or run_cfg.tasks)
    _guard(run_cfg, ev)
    key = (corpus.token, tuple(sup), ev, t0, H, use_title, phi_norm, run_cfg.quick, tasks, run_cfg.device,
           "norm", mode)
    if key not in train._FOLD_CACHE:
        train._FOLD_CACHE[key] = _build(corpus, list(sup), int(ev), t0, H, use_title, phi_norm, tasks,
                                        run_cfg.quick, run_cfg.device, list(sup))
    return train._FOLD_CACHE[key]


def _assert_originals() -> None:
    for n, f in _ORIG.items():
        assert getattr(train, n) is f, f"train.{n} is still patched"


def active_mode() -> str | None:
    """The normaliser mode of the active use_normalizer context (None outside)."""
    return _STATE["mode"]


@contextlib.contextmanager
def use_normalizer(mode: str):
    """Run train.fold_data / custom_fold_data / FoldData with normaliser `mode` ('z', 'rm', 'rm_noind',
    'rm_title'). Clears the FoldData cache on entry and exit; restores and asserts the originals."""
    if mode not in MODES:
        raise ValueError(f"unknown normaliser mode {mode!r}; use one of {MODES}")
    if _STATE["mode"] is not None:
        raise RuntimeError(f"use_normalizer({mode!r}) inside use_normalizer({_STATE['mode']!r})")
    _assert_originals()
    train.clear_cache()
    gc.collect()
    _STATE["mode"] = mode
    try:
        train.fold_data = _patched_fold_data
        train.custom_fold_data = _patched_custom_fold_data
        if mode != "z":
            train.fit_node_standardizers = _patched_fit_node_standardizers
            train.FoldData = RankFoldData
        yield mode
    finally:
        for n, f in _ORIG.items():
            setattr(train, n, f)
        _STATE["mode"], _STATE["ind_from"] = None, None
        train.clear_cache()
        gc.collect()
        _assert_originals()


# --- Registration -----------------------------------------------------------------------------------------------
def register_lineage_g3() -> pd.DataFrame:
    """Register lineage_g3 (idea 02, improvements.lineage_memory.LineageG3) with its APRIORI = FROZEN entries,
    exactly as notebook 02 does. Returns a one-row-per-task summary."""
    import improvements.lineage_memory as LM
    from baselines import models
    entries = LM.apriori_entries()
    name = "lineage_g3"
    models.REGISTRY[name] = ("improvements.lineage_memory", "LineageG3")
    models.DISPLAY[name] = "G3+lineage"
    bconfig.MODEL_CFG_CLASS[name] = type(entries[(name, "t1")]["model"])
    for task in ("t1", "t2"):
        bconfig.APRIORI[(name, task)] = entries[(name, task)]
        bconfig.FROZEN[(name, task)] = copy.deepcopy(entries[(name, task)])
    return pd.DataFrame([dict(model=name, task=t, dropout=bconfig.FROZEN[(name, t)]["model"].dropout,
                              lr=bconfig.FROZEN[(name, t)]["train"].lr,
                              tuned_on=tuple(bconfig.FROZEN[(name, t)]["model"].tuned_on)) for t in ("t1", "t2")])


def run_name(model: str, mode: str) -> str:
    """Result name of a run: '<model>__<mode>' (the in-session z control is '<model>__z')."""
    return f"{model}__{mode}"


def split_name(name: str) -> tuple[str, str]:
    """('<model>', '<mode>') of a result name; cached rows have mode 'cached'."""
    if "__" in name:
        a, b = name.rsplit("__", 1)
        return a, b
    return name, "cached"


def register_display(names) -> None:
    """DISPLAY labels for '<model>__<mode>' result names, e.g. 'PairMLP [rank map]'."""
    from baselines import models
    for n in names:
        base, mode = split_name(n)
        models.DISPLAY[n] = f"{models.DISPLAY.get(base, base)} [{MODE_LABEL.get(mode, mode)}]"


# --- One validation run -------------------------------------------------------------------------------------------
@dataclasses.dataclass
class ValRun:
    """Outcome of run_val: the validation EvalResult, E* and the FitResult (model kept in memory)."""
    result: EvalResult
    best_epoch: int
    fit: object

    def __iter__(self):
        return iter((self.result, self.best_epoch, self.fit))


def n_params(model: torch.nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters()))


def run_val(name: str, task: str, fold: int, mode: str, seed: int, cfg, corpus, t0: int = 0, log=None,
            config_set: str = "round2") -> ValRun:
    """Validation-only fit of FROZEN `name` on fold `fold` (supervision 109..fold-2, early stopping on fold-1, no
    refit, no test) under normaliser `mode`; Task 1 protocol '+stream', Task 2 'plain'. Must run inside
    use_normalizer(mode) (opened here, with a fresh FoldData build, if no normaliser is active). Returns
    ValRun(EvalResult named '<name>__<mode>', E*, FitResult)."""
    if active_mode() is None:
        with use_normalizer(mode):
            return run_val(name, task, fold, mode, seed, cfg, corpus, t0, log, config_set)
    if active_mode() != mode:
        raise RuntimeError(f"run_val(mode={mode!r}) inside use_normalizer({active_mode()!r})")
    p = fold_plan(fold)
    _guard(cfg, p["val"])
    protocol = "stream" if task == "t1" else "plain"
    mcfg, tcfg = bconfig.model_config(name, task, "frozen")
    t_start = time.time()
    dv = train.fold_data(corpus, fold, "val", t0, cfg, cfg.H, cfg.use_title, mcfg.phi_norm)
    assert getattr(dv, "norm_mode", None) == mode
    assert tuple(dv.fit_congresses) == tuple(p["sup_val"]) and max(dv.fit_congresses) < p["val"]
    assert max(dv.congresses) <= MAX_EVAL_CONGRESS
    fv = train.fit(name, task, mcfg, tcfg, dv, p["sup_val"], p["val"], fold, protocol, seed=seed, log=log)
    tag = bconfig.selection_tag(getattr(mcfg, "tuned_on", ()), fold)
    rname = run_name(name, mode)
    common = dict(kind="learned_ref" if name == "pair_mlp" else "gnn", config_set=config_set, seed=seed,
                  sup=f"{min(p['sup_val'])}-{max(p['sup_val'])}", selection=tag)
    if task == "t1":
        S = train.predict_t1(fv.model, dv, p["val"], phi_columns(protocol))
        res = train.t1_result(rname, S, dv, p["val"], fold, "val", protocol, **common)
    else:
        res = train.t2_result(rname, train.predict_t2(fv.model, dv, p["val"]), dv, p["val"], fold, "val", **common)
    res.runtime_s = time.time() - t_start
    res.extra = dict(best_epoch=fv.best_epoch, val_metric=fv.val_metric, val_curve=list(fv.val_curve),
                     epochs_run=fv.epochs_run, fit_seconds=fv.seconds, norm=mode, base_model=name,
                     n_params=n_params(fv.model), model_cfg=bconfig.config_dict(mcfg),
                     train_cfg=bconfig.config_dict(tcfg))
    if getattr(res, "new_hits", None) is not None:
        res.extra["new_hits"] = res.new_hits
    return ValRun(res, fv.best_epoch, fv)


def main_value(r: EvalResult) -> float:
    """Recall@20 (Task 1) or AUROC (Task 2) of an EvalResult."""
    return float(r.per_bill[:, 1].mean()) if r.task == "t1" else auroc(r.scores, r.rows.y.to_numpy())


# --- Resumable grid -----------------------------------------------------------------------------------------------
def job_key(fold: int, task: str, model: str, mode: str, seed: int) -> str:
    return f"{fold}|{task}|{model}|{mode}|{seed}"


def job_sig(task: str, model: str, mode: str, cfg) -> str:
    """sha1 of everything a finished run depends on beyond its key: the FROZEN model + train config, the
    normaliser spec and the rank-map constants, H, the title flag and the quick flag. A logged run whose signature
    differs from the current one is stale and is re-run (a changed config never reuses an old row)."""
    import hashlib
    m, t = bconfig.model_config(model, task, "frozen")
    blob = dict(model_cfg=bconfig.config_dict(m), train_cfg=bconfig.config_dict(t), mode=mode,
                spec=MODE_SPEC.get(mode), consts=[ZERO_SHARE_MIN, NODE_MAX_ROWS, PHI_MAX_ROWS, MAX_KNOTS, Z_CLIP, SD_EPS],
                H=int(cfg.H), use_title=bool(cfg.use_title), quick=bool(cfg.quick))
    return hashlib.sha1(json.dumps(blob, sort_keys=True, default=str).encode()).hexdigest()


# Run caches are pickled EvalResults written by this module into the notebook's own results folder (trusted,
# local files); they are only read back by load_result for resuming, never from an external source.
def load_done(log_path: Path) -> dict:
    """{key: record} of finished runs in a jsonl log (lines whose pickle exists)."""
    log_path = Path(log_path)
    done = {}
    if log_path.exists():
        for line in log_path.read_text().splitlines():
            if line.strip():
                rec = json.loads(line)
                if (log_path.parent / rec["file"]).exists():
                    done[rec["key"]] = rec
    return done


def _save_run(out_dir: Path, key: str, res: EvalResult, extra: dict) -> dict:
    runs = out_dir / "runs"
    runs.mkdir(parents=True, exist_ok=True)
    fname = "runs/" + key.replace("|", "__") + ".pkl"
    with open(out_dir / fname, "wb") as fh:
        pickle.dump(res, fh)
    rec = dict(key=key, file=fname, **extra)
    with open(out_dir / "runs.jsonl", "a") as fh:
        fh.write(json.dumps(rec, default=str) + "\n")
    return rec


def load_result(out_dir: Path, rec: dict) -> EvalResult:
    with open(Path(out_dir) / rec["file"], "rb") as fh:
        return pickle.load(fh)


def run_grid(jobs, cfg, corpus, out_dir, fold: int = 117, after_mode=None, needs_after=None,
             log=print) -> list[EvalResult]:
    """Run validation jobs [(mode, task, model, seed), ...] grouped by mode (one use_normalizer context and one
    FoldData build per mode, skipped when every job of the mode is done and `needs_after(mode)` is False).
    Every finished run is pickled to out_dir/runs/ and appended to out_dir/runs.jsonl, so a restart skips it.
    after_mode(mode, fits) runs inside the context (fits: {key: FitResult} trained in this session).
    Returns the EvalResults of every job, in job order."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    done = load_done(out_dir / "runs.jsonl")
    sigs = {(t, m, md): job_sig(t, m, md, cfg) for md, t, m, _ in jobs}
    done = {k: r for k, r in done.items() if r.get("sig") == sigs.get((r.get("task"), r.get("model"), r.get("mode")))}
    modes = list(dict.fromkeys(j[0] for j in jobs))
    for mode in modes:
        todo = [j for j in jobs if j[0] == mode and job_key(fold, j[1], j[2], mode, j[3]) not in done]
        want_after = after_mode is not None and (needs_after is None or needs_after(mode))
        if not todo and not want_after:
            continue
        fits = {}
        with use_normalizer(mode):
            for _, task, model, seed in todo:
                key = job_key(fold, task, model, mode, seed)
                vr = run_val(model, task, fold, mode, seed, cfg, corpus, log=None)
                r = vr.result
                v = main_value(r)
                done[key] = _save_run(out_dir, key, r, dict(
                    fold=fold, task=task, model=model, mode=mode, seed=seed, metric=MAIN[task], val=v,
                    best_epoch=vr.best_epoch, seconds=round(r.runtime_s, 1), n_params=r.extra["n_params"],
                    n_eval=len(r.codes), quick=bool(cfg.quick), sig=sigs[(task, model, mode)]))
                fits[key] = vr.fit
                if log:
                    log(f"{task} {model:12s} {mode:9s} seed {seed}: val {MAIN[task]} {v:.4f}, E* = {vr.best_epoch}, "
                        f"{r.extra['n_params']:,} params, {r.runtime_s:.0f}s")
            if want_after:
                after_mode(mode, fits)
        del fits
        gc.collect()
    return [load_result(out_dir, done[job_key(fold, t, m, md, s)]) for md, t, m, s in jobs]


# --- Checks -----------------------------------------------------------------------------------------------------
def check_z_bitwise(cfg, corpus, fold: int = 117, seed: int = 0) -> dict:
    """Quick-mode PairMLP Task-1 validation fit (seed 0, threads = 1) with unpatched code vs inside
    use_normalizer('z'): scores and weights must be bitwise equal. Raises otherwise."""
    assert active_mode() is None, "check_z_bitwise runs outside any use_normalizer context"
    qcfg = dataclasses.replace(cfg, quick=True)
    p = fold_plan(fold)
    cols = phi_columns("stream")

    def one():
        d = train.fold_data(corpus, fold, "val", 0, qcfg)
        m, t = bconfig.model_config("pair_mlp", "t1", "frozen")
        f = train.fit("pair_mlp", "t1", m, t, d, p["sup_val"], p["val"], fold, "stream", seed=seed, log=None)
        return train.predict_t1(f.model, d, p["val"], cols), f.model.state_dict(), f.val_curve

    old = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        train.clear_cache()
        S0, w0, c0 = one()
        train.clear_cache()
        with use_normalizer("z"):
            S1, w1, c1 = one()
    finally:
        torch.set_num_threads(old)
        train.clear_cache()
    same_s = len(S0) == len(S1) and all(np.array_equal(a, b) for a, b in zip(S0, S1))
    same_w = w0.keys() == w1.keys() and all(torch.equal(w0[k], w1[k]) for k in w0)
    out = dict(check="mode 'z' == unpatched (quick PairMLP t1, seed 0, threads 1)", scores_equal=bool(same_s),
               weights_equal=bool(same_w), val_curve=list(c0), ok=bool(same_s and same_w and c0 == c1))
    assert out["ok"], f"mode 'z' is not bitwise equal to unpatched code: {out}"
    return out


def refit_invariance_check(data, corpus) -> dict:
    """Rebuild the node mappers from raw graphs with and without the evaluation Congress in the raw dict, and
    the phi mapper from the supervision blocks only: knot tables must equal each other and data's mappers."""
    mode = data.norm_mode
    sup = list(data.fit_congresses)
    raw_all = {k: build_graph(corpus, k, data.t0, data.H, data.title) for k in data.congresses}
    raw_sup = {k: raw_all[k] for k in sup}
    a = fit_rank_mappers(raw_all, sup, mode, data.ind_from)
    b = fit_rank_mappers(raw_sup, sup, mode, data.ind_from)
    node_ok = {t: bool(a[t].same_fit(b[t]) and a[t].same_fit(data.stds[t])) for t in NODE_TYPES}
    phi_ok = None
    if data.phi_mapper is not None:
        raw_phi = [block_phi(corpus, bl, data.H) for k in sup for bl in data.blocks[k]]
        ex = [bl.Excl for k in sup for bl in data.blocks[k]]
        phi_ok = bool(fit_phi_mapper(raw_phi, ex, data.fit_congresses).same_fit(data.phi_mapper))
    out = dict(check="refit invariance (with / without the evaluation Congress)", mode=mode, fitted_on=sup,
               evaluation=[k for k in data.congresses if k not in sup], node=node_ok, phi=phi_ok,
               ok=bool(all(node_ok.values()) and phi_ok in (None, True)))
    assert out["ok"], f"mappers depend on the evaluation Congress: {out}"
    return out


def monotonicity_check(data, n_random: int = 2000, seed: int = 0) -> dict:
    """Every mapped column is non-decreasing in its raw value (knots, random points inside and outside the
    supervision range), and every z-scored column has a positive slope."""
    rng = np.random.default_rng(seed)
    mappers = {t: data.stds[t] for t in NODE_TYPES}
    if data.phi_mapper is not None:
        mappers["phi"] = data.phi_mapper
    n_cols, bad = 0, []
    for t, m in mappers.items():
        for j, (n, kind) in enumerate(zip(m.names, m.kinds)):
            lo, hi = m.sup_min[j], m.sup_max[j]
            span = max(hi - lo, 1.0)
            grid = np.sort(np.r_[m.kx[j], rng.uniform(lo - span, hi + span, n_random), lo, hi])
            z = m.map_column(grid, j)
            n_cols += 1
            ok = kind == "const" or (bool(np.all(np.diff(z) >= 0)) and bool(np.isfinite(z).all())
                                     and (kind != "rank" or float(np.abs(z).max()) <= Z_CLIP + 1e-9))
            if not ok:
                bad.append(f"{t}.{n}")
            if kind == "rank" and not z[-1] > z[0]:
                bad.append(f"{t}.{n} (flat)")
    out = dict(check="per-column monotonicity", columns=n_cols, bad=bad, ok=not bad)
    assert out["ok"], f"non-monotone mapped columns: {bad}"
    return out


def allowlist_check(data) -> dict:
    """features.assert_allowed on every node output name (incl. the zero__ indicators) and on PHI_ALL."""
    names = [n for t in NODE_TYPES for n in data.stds[t].out_names]
    new = [n for n in names if n.startswith(IND_PREFIX)]
    assert_allowed(names)
    assert_allowed(new)
    assert_allowed(list(PHI_ALL))
    return dict(check="allowlist (FORBIDDEN_PATTERNS)", new_names=new, ok=True)


def perturbation_test(model, data, corpus, k: int, task: str, protocol: str) -> list[dict]:
    """checks.perturbation_test that also rank-maps the perturbed pair features (data.phi_mapper), so the
    perturbed scores go through exactly the transform the stored phi went through. Threads = 1 inside."""
    mapper = getattr(data, "phi_mapper", None)
    if task != "t1" or mapper is None:
        return checks.perturbation_test(model, data, corpus, k, task, protocol)
    orig = checks.pair_features

    def mapped_pair_features(*a, **kw):
        phi, names = orig(*a, **kw)
        assert list(names) == list(PHI_ALL)
        return mapper.transform_nd(phi), names

    checks.pair_features = mapped_pair_features
    try:
        return checks.perturbation_test(model, data, corpus, k, task, protocol)
    finally:
        checks.pair_features = orig


def perturbation_checks(data, corpus, cfg, fold: int = 117, fits: dict | None = None, model: str = "pair_mlp",
                        seed: int = 0) -> list[dict]:
    """Perturbation test (threads = 1) of a trained `model` under data's normaliser, Task 1 '+stream' and Task 2,
    on the validation Congress. Reuses the seed's validation fit from `fits` when present, else fits one."""
    p = fold_plan(fold)
    mode = data.norm_mode
    out = []
    old = torch.get_num_threads()
    for task in ("t1", "t2"):
        prot = "stream" if task == "t1" else "plain"
        f = (fits or {}).get(job_key(fold, task, model, mode, seed))
        if f is None:
            mcfg, tcfg = bconfig.model_config(model, task, "frozen")
            f = train.fit(model, task, mcfg, tcfg, data, p["sup_val"], p["val"], fold, prot, seed=seed, log=None)
        torch.set_num_threads(1)
        try:
            res = perturbation_test(f.model, data, corpus, p["val"], task, prot)
        finally:
            torch.set_num_threads(old)
        out.append(dict(check="perturbation", model=run_name(model, mode), task=task, protocol=prot,
                        congress=p["val"], days=[r["day"] for r in res], bills=int(sum(r["bills"] for r in res)),
                        ok=bool(all(r["ok"] for r in res))))
    assert all(o["ok"] for o in out)
    return out


# --- Diagnostics (descriptive) ------------------------------------------------------------------------------------
def _skew(x: np.ndarray) -> float:
    x = np.asarray(x, np.float64)
    sd = x.std()
    return float(((x - x.mean()) ** 3).mean() / sd ** 3) if sd > SD_EPS else float("nan")


def diagnostics(data, corpus, phi_val_stride: int = 7) -> pd.DataFrame:
    """Per node type and for phi, one row per column of the supervision fit: class, supervision skew and zero
    share, indicator flag, and the share of evaluation-Congress rows outside the supervision range (clipped at
    the extremes = drift). Raw values; phi supervision rows = the phi_moments rows."""
    sup = list(data.fit_congresses)
    ev = [k for k in data.congresses if k not in sup]
    assert len(ev) == 1
    ev = ev[0]
    rows = []

    def add(t, m, Xs, Xv):
        for j, n in enumerate(m.names):
            col, v = Xs[:, j], Xv[:, j]
            lo, hi = (m.kx[j][0], m.kx[j][-1]) if m.kinds[j] == "rank" else (m.sup_min[j], m.sup_max[j])
            below, above = float((v < lo).mean()) if len(v) else np.nan, float((v > hi).mean()) if len(v) else np.nan
            rows.append(dict(node_type=t, column=n, cls=m.kinds[j], indicator=n in m.ind_names, sup_rows=len(col),
                             sup_skew=_skew(col), sup_zero_share=float((col == 0).mean()), val_rows=len(v),
                             val_zero_share=float((v == 0).mean()) if len(v) else np.nan, val_below_sup=below,
                             val_above_sup=above, val_clipped=below + above))

    raw = {k: build_graph(corpus, k, data.t0, data.H, data.title) for k in sup + [ev]}   # built once, not per type
    for t in NODE_TYPES:
        Xs = np.vstack([raw[k][t].x.cpu().numpy() for k in sup])
        Xv = raw[ev][t].x.cpu().numpy()
        add(t, data.stds[t], Xs.astype(np.float64), Xv.astype(np.float64))
    del raw
    if data.phi_mapper is not None:
        raw = [block_phi(corpus, b, data.H) for k in sup for b in data.blocks[k]]
        ex = [b.Excl for k in sup for b in data.blocks[k]]
        Xs = phi_fit_rows(raw, ex)
        Xv = np.concatenate([block_phi(corpus, b, data.H)[~b.Excl][::phi_val_stride] for b in data.blocks[ev]], 0)
        add("phi", data.phi_mapper, Xs, Xv.astype(np.float64))
    return pd.DataFrame(rows)


def diagnostics_summary(diag: pd.DataFrame) -> pd.DataFrame:
    """Columns per (node type, class), mean |skew|, mean zero share, indicators, and the worst drift column."""
    out = []
    for (t, c), g in diag.groupby(["node_type", "cls"], sort=False):
        w = g.loc[g.val_clipped.idxmax()] if g.val_clipped.notna().any() else None
        out.append(dict(node_type=t, cls=c, columns=len(g), mean_abs_skew=float(g.sup_skew.abs().mean()),
                        max_abs_skew=float(g.sup_skew.abs().max()), mean_zero_share=float(g.sup_zero_share.mean()),
                        indicators=int(g.indicator.sum()), mean_val_clipped=float(g.val_clipped.mean()),
                        worst_drift=(f"{w.column} ({w.val_clipped:.3f})" if w is not None else "")))
    return pd.DataFrame(out).set_index(["node_type", "cls"])


def save_fit_records(path: Path) -> dict:
    """Merge FIT_RECORDS of this process into a JSON file keyed by (mode, fit Congresses, Congresses, quick)."""
    path = Path(path)
    old = json.loads(path.read_text()) if path.exists() else {}
    for r in FIT_RECORDS:
        key = "|".join([r["mode"], "fit " + "-".join(map(str, r["fit_congresses"])),
                        "cong " + "-".join(map(str, r["congresses"])), "quick" if r["quick"] else "full"])
        old[key] = r
    path.write_text(json.dumps(old, indent=1, default=str))
    return old


# --- Zero-training checks: TabGBDT / TabLogReg on raw vs rank-mapped x_b -------------------------------------------
def tabular_check(data, corpus, fold: int = 117, seeds=(0, 1, 2)) -> tuple[list[EvalResult], pd.DataFrame]:
    """TabGBDT / TabLogReg (heuristics.t2_tabular, unchanged settings) on the validation Congress with x_b raw,
    rank-mapped (incl. indicators) and rank-mapped without the indicator columns, fitted on the supervision rows
    of `data` (an rm FoldData). TabGBDT raw vs rm_noind must agree within TAB_TOL per seed (monotone invariance).
    Returns (EvalResults named TabGBDT__raw / __rm / __rm_noind and TabLogReg__raw / __rm, seed 0 for LogReg
    because it has no randomness, table)."""
    from baselines.models.heuristics import t2_tabular
    p = fold_plan(fold)
    sup, ev = list(p["sup_val"]), p["val"]
    assert tuple(data.fit_congresses) == tuple(sup) and ev in data.congresses
    raw = {k: build_graph(corpus, k, data.t0, data.H, data.title)["tbill"].x.cpu().numpy() for k in sup + [ev]}
    rm = {k: data.graphs[k]["tbill"].x.cpu().numpy() for k in sup + [ev]}
    F = raw[ev].shape[1]
    variants = {"raw": (raw, None), "rm": (rm, None), "rm_noind": (rm, F)}
    y_tr = np.concatenate([data.t2[k]["y"] for k in sup])
    out, rows = [], []
    span = f"{min(sup)}-{max(sup)}"
    for var, (src, ncol) in variants.items():
        Xtr = np.vstack([src[k][data.t2[k]["tb"]][:, :ncol] for k in sup]).astype(np.float32)
        Xev = src[ev][data.t2[ev]["tb"]][:, :ncol].astype(np.float32)
        for seed in seeds:
            ts = time.time()
            sc = t2_tabular(Xtr, y_tr, Xev, seed)
            secs = time.time() - ts
            for name, s in sc.items():
                if name == "TabLogReg" and (var == "rm_noind" or seed != seeds[0]):
                    continue
                r = train.t2_result(f"{name}__{var}", s, data, ev, fold, "val", kind="learned_ref",
                                    config_set="round2", sup=span, seed=seed)
                r.runtime_s = secs
                r.extra = dict(norm=var, base_model=name, x_dim=int(Xtr.shape[1]))
                out.append(r)
                rows.append(dict(model=name, x_b=var, seed=seed, x_dim=int(Xtr.shape[1]), AUROC=main_value(r)))
    tab = pd.DataFrame(rows)
    g = tab[tab.model == "TabGBDT"].pivot_table(index="seed", columns="x_b", values="AUROC")
    diff = (g["rm_noind"] - g["raw"]).abs()
    tab.attrs["gbdt_max_abs_diff"] = float(diff.max())
    tab.attrs["ok"] = bool((diff <= TAB_TOL).all())
    return out, tab


# --- Tables ------------------------------------------------------------------------------------------------------
def cached_frame() -> pd.DataFrame:
    """Cached validation rows of fold 117 (baselines reference + round-1 lineage_memory and coalition_cascade)."""
    parts = [pd.read_csv(f) for f in CACHED_FILES if f.exists()]
    d = pd.concat(parts, ignore_index=True)
    return d[(d.fold == 117) & (d.t0 == 0) & (d.role == "val")]


def _main_rows(df: pd.DataFrame, task: str) -> pd.DataFrame:
    d = df[(df.task == task) & (df.metric == MAIN[task]) & (df.role == "val")]
    return d[d.protocol == ("stream" if task == "t1" else "plain")]


def cached_stats(cached: pd.DataFrame, task: str, model: str) -> dict:
    """{mean, sd, n, n_eval, per_seed} of a cached model's validation headline metric."""
    d = _main_rows(cached, task)
    d = d[d.model == model]
    if d.empty:
        return dict(mean=np.nan, sd=np.nan, n=0, n_eval=None, per_seed={})
    return dict(mean=float(d.value.mean()), sd=float(d.value.std()) if len(d) > 1 else np.nan, n=int(len(d)),
                n_eval=int(d.n_eval.iloc[0]), per_seed={int(s): float(v) for s, v in zip(d.seed, d.value) if s == s})


def reproduction_table(results: list[EvalResult], cached: pd.DataFrame, quick: bool = False) -> pd.DataFrame:
    """In-session z controls vs cached validation values, per seed (flag |diff| > REPRO_TOL; n_eval equal)."""
    rows = []
    for r in results:
        base, mode = split_name(r.model)
        if mode != "z":
            continue
        cs = cached_stats(cached, r.task, base)
        c = cs["per_seed"].get(int(r.seed), np.nan)
        v = main_value(r)
        rows.append(dict(task=r.task, model=base, seed=r.seed, val_session=v, val_cached=c, diff=v - c,
                         n_eval=len(r.codes), n_eval_cached=cs["n_eval"],
                         flag=("quick run" if quick else ("no cached value" if c != c else
                               ("DIFFERS > 0.002" if abs(v - c) > REPRO_TOL else "")))))
    return pd.DataFrame(rows)


def assert_population(results: list[EvalResult], cached: pd.DataFrame, quick: bool = False) -> dict:
    """Every session result of a task scores the same bills (element-wise code equality); in a full run
    n_eval also equals the cached n_eval of the task."""
    out = {}
    for task in ("t1", "t2"):
        rs = [r for r in results if r.task == task]
        if not rs:
            continue
        for r in rs[1:]:
            assert np.array_equal(r.codes, rs[0].codes), f"evaluation population differs: {r.model} ({task})"
        n_cached = cached_stats(cached, task, REFERENCE[task])["n_eval"]
        if not quick:
            assert len(rs[0].codes) == n_cached, f"{task}: n_eval {len(rs[0].codes)} != cached {n_cached}"
        out[task] = dict(results=len(rs), n_eval=len(rs[0].codes), n_eval_cached=n_cached)
    return out


def val_table(results: list[EvalResult], cached: pd.DataFrame) -> pd.DataFrame:
    """One row per (task, model, normaliser): 3-seed validation mean +- sd, parameters, paired delta vs the
    in-session z control of the same model, delta vs the in-session reference (t1 lineage_g3__z, t2 rgcn__z) and
    vs its cached value, deltas vs the cached best plain baseline and best improvement, and the screen verdict
    ('passes screen' iff delta vs the in-session reference > D_TOL; informational, adoption happens in 08)."""
    recs = []
    for r in results:
        base, mode = split_name(r.model)
        recs.append(dict(task=r.task, model=base, norm=mode, seed=r.seed, value=main_value(r),
                         n_params=(r.extra or {}).get("n_params", np.nan)))
    d = pd.DataFrame(recs)
    out = []
    for (task, base, mode), g in d.groupby(["task", "model", "norm"], sort=False):
        z = d[(d.task == task) & (d.model == base) & (d.norm == "z")].set_index("seed").value
        ref = d[(d.task == task) & (d.model == REFERENCE[task]) & (d.norm == "z")].set_index("seed").value
        gv = g.set_index("seed").value
        pz = gv.reindex(z.index).dropna() - z.reindex(gv.index).dropna()
        pr = gv.reindex(ref.index).dropna() - ref.reindex(gv.index).dropna()
        cref = cached_stats(cached, task, REFERENCE[task])
        cpl = cached_stats(cached, task, BEST_PLAIN[task])
        bi, bi_label = BEST_IMPROVEMENT[task]
        cbi = cached_stats(cached, task, bi)
        tol = D_TOL[task]
        if mode == "z":
            verdict = "control"
        elif mode not in ADOPTABLE_MODES or base.startswith("Tab"):
            verdict = "descriptive"
        else:
            verdict = "passes screen" if float(pr.mean()) > tol + 1e-12 else "does not pass"
        out.append({"task": task, "metric": MAIN[task], "model": base, "normaliser": mode, "seeds": len(g),
                    "val mean": gv.mean(), "val sd": gv.std() if len(g) > 1 else np.nan,
                    "params": g.n_params.mean(),
                    "d vs own z (paired)": pz.mean() if len(pz) else np.nan,
                    "seeds better than z": int((pz > 0).sum()) if len(pz) else 0,
                    "d vs ref (session)": pr.mean() if len(pr) else np.nan,
                    "d vs ref (cached)": gv.mean() - cref["mean"],
                    "d vs best plain (cached)": gv.mean() - cpl["mean"],
                    "d vs best impr. (cached)": gv.mean() - cbi["mean"],
                    "best impr.": f"{bi} ({bi_label}) {cbi['mean']:.4f}",
                    "D_TOL": tol, "screen": verdict})
    return pd.DataFrame(out).set_index(["task", "metric", "model", "normaliser"])


def paired_vs_controls(results: list[EvalResult], corpus) -> pd.DataFrame:
    """Sponsor-clustered paired bootstrap per seed of every rank-mapped run vs (a) its own z control and (b) the
    in-session reference z run, aggregated over seeds with report.paired_seed_summary ('real' flag)."""
    from baselines import report
    by = {(r.task, r.model, r.seed): r for r in results}
    pairs = []
    for r in results:
        base, mode = split_name(r.model)
        if mode == "z" or base.startswith("Tab"):
            continue
        for other in {run_name(base, "z"), run_name(REFERENCE[r.task], "z")}:
            b = by.get((r.task, other, r.seed))
            if b is not None and b is not r and np.array_equal(r.codes, b.codes):
                pairs.append((r, b))
    if not pairs:
        return pd.DataFrame()
    return report.paired_seed_summary(report.show_paired(results, corpus, pairs=pairs, role="val"))
