"""The locked holdout: score every baseline once on Congress 118.

Fold 118 follows the same protocol as fold 117, one Congress later: heuristics fit on 108-116 / 108-117; learned
models fit on 109-116 with early stopping on 117, then refit on 109-117 for the chosen number of epochs and are
scored once on 118. Congress 119 is never loaded. Nothing in the project was chosen while looking at 118.
"""
from __future__ import annotations

from . import config, report, train
from .models import heuristics

HOLDOUT = config.LOCKED_FOLD   # 118


def run(cfg, corpus, models=None) -> list:
    """EvalResults (validation 117 and test 118) of the heuristics, tabular models and learned models."""
    res = []
    if "t1" in cfg.tasks:
        for t0 in cfg.t0_list:
            res += heuristics.t1_reference_results(corpus, HOLDOUT, t0, protocols=("stream", "plain"), H=cfg.H)
    if "t2" in cfg.tasks:
        res += heuristics.t2_reference_results(corpus, HOLDOUT)
    for m in (models if models is not None else cfg.models):
        res += train.run_models(m, cfg, corpus, log=None, folds=[HOLDOUT])
    if "t2" in cfg.tasks and cfg.tabular_refs:
        for seed in cfg.seeds:
            res += heuristics.t2_tabular_results(corpus, HOLDOUT, cfg.tab_sup_start, cfg.H, cfg.use_title, seed)
    for r in res:
        assert r.fold == HOLDOUT
    return res


def show(df) -> None:
    """The holdout comparison tables (validation = Congress 117, test = Congress 118)."""
    for task, name in (("t1", "Cosponsor prediction: Recall@20"), ("t2", "Bill advancement: AUROC")):
        if (df.task == task).any():
            report.show(report.comparison_table(df, task, HOLDOUT, 0), f"\nHoldout Congress 118, {name}")
