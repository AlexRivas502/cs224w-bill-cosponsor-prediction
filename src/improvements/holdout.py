"""The locked holdout for the final cosponsor model: score it once on Congress 118.

The final model is lineage_g3 trained on prefixes {0, 7, 14, 30} with day 0 at half the loss (pfx_d4_bal). Fold 118
follows the protocol of fold 117 one Congress later: fit on 109-116 with early stopping on day-0 Congress 117,
refit on 109-117 for the chosen number of epochs, test once on 118. The reference lineage_g3 and the heuristics
are scored on the same bills. Congress 119 is never loaded. Nothing was chosen while looking at 118.
"""
from __future__ import annotations

import contextlib
import io
from pathlib import Path

import pandas as pd

import improvements.lineage_memory as LM
import improvements.prefix_supervision as PS
from baselines import config, models, report, train
from baselines.features import phi_columns
from baselines.models import heuristics

HOLDOUT = config.LOCKED_FOLD   # 118
FINAL = "pfx_d4_bal"
REPO = Path(__file__).resolve().parents[2]
BASELINE_HOLDOUT = REPO / "src" / "baselines_results" / "holdout_118" / "results.csv"


def _check(d, fit: str) -> None:
    p = config.fold_plan(HOLDOUT)
    sup = p["sup_val"] if fit == "val" else p["sup_refit"]
    ev = p["val"] if fit == "val" else HOLDOUT
    assert tuple(d.fit_congresses) == tuple(sup), d.fit_congresses
    assert tuple(d.congresses) == tuple(sup) + (ev,), d.congresses
    assert 119 not in d.congresses and max(d.title.fitted_on) <= max(d.fit_congresses)
    assert tuple(d.phi_fitted_on) == tuple(d.fit_congresses)


@contextlib.contextmanager
def _allow_refit_on_117():
    old = PS.MAX_FIT
    PS.MAX_FIT = 117                  # the holdout refit trains on 109-117; 118 and 119 stay forbidden
    try:
        yield
    finally:
        PS.MAX_FIT = old


def _final_model(seed: int, cfg, corpus) -> list:
    """pfx_d4_bal on fold 118: validation fit (early stopping on 117), then refit for E* epochs and test on 118."""
    p, cols = config.fold_plan(HOLDOUT), phi_columns(PS.PROTOCOL)
    mcfg, tcfg = config.model_config(FINAL, "t1", "frozen")
    common = dict(kind="gnn", config_set=PS.CONFIG_SET, seed=int(seed),
                  selection=config.selection_tag((), HOLDOUT))
    d = train.fold_data(corpus, HOLDOUT, "val", 0, cfg)
    _check(d, "val")
    pdatas = {t: PS.prefix_data(d, t) for t in mcfg.prefixes if t > 0}
    fr, _ = PS.fit_prefix(FINAL, mcfg, tcfg, d, pdatas, p["sup_val"], p["val"], HOLDOUT, seed=seed)
    rv = train.t1_result(FINAL, train.predict_t1(fr.model, d, p["val"], cols), d, p["val"], HOLDOUT, "val",
                         PS.PROTOCOL, sup=f"{p['sup_val'][0]}-{p['sup_val'][-1]}", **common)
    PS.release_prefix_data(d)
    with _allow_refit_on_117():
        d = train.fold_data(corpus, HOLDOUT, "refit", 0, cfg)
        _check(d, "refit")
        pdatas = {t: PS.prefix_data(d, t) for t in mcfg.prefixes if t > 0}
        horizon = 2 if d.quick else tcfg.max_epochs
        fr2, _ = PS.fit_prefix(FINAL, mcfg, tcfg, d, pdatas, p["sup_refit"], None, HOLDOUT,
                               stop_epoch=int(fr.best_epoch), horizon_epochs=horizon, seed=seed)
        rt = train.t1_result(FINAL, train.predict_t1(fr2.model, d, HOLDOUT, cols), d, HOLDOUT, HOLDOUT, "test",
                             PS.PROTOCOL, sup=f"{p['sup_refit'][0]}-{p['sup_refit'][-1]}", **common)
        PS.release_prefix_data(d)
    return [rv, rt]


def run(cfg, corpus, seeds=(0,)) -> list:
    """EvalResults on fold 118 (validation 117, test 118): heuristics, lineage_g3 and the final model."""
    PS.register(models, config)
    models.DISPLAY[FINAL] = "Final: G3+lineage + prefix training"
    res = heuristics.t1_reference_results(corpus, HOLDOUT, 0, protocols=("stream",), H=cfg.H)
    for s in seeds:
        with contextlib.redirect_stdout(io.StringIO()):          # run_seeds prints its own progress line
            res += LM.run_seeds("lineage_g3", "t1", cfg, corpus, (int(s),), HOLDOUT, PS.PROTOCOL)[0]
        res += _final_model(int(s), cfg, corpus)
        print(f"seed {s} done")
    for r in res:
        assert r.fold == HOLDOUT
    return res


def table(res, corpus) -> pd.DataFrame:
    """Holdout comparison for cosponsor prediction, with the GNN baselines of notebook 03 if they were run."""
    df = report.results_frame(res, corpus)
    if BASELINE_HOLDOUT.exists():
        base = pd.read_csv(BASELINE_HOLDOUT)
        base = base[(base.task == "t1") & (base.kind != "heuristic")]
        df = pd.concat([df, base[df.columns.intersection(base.columns)]], ignore_index=True)
    else:
        print("(Run the holdout section of notebook 03 to add the GNN baselines to this table.)")
    return report.comparison_table(df, "t1", HOLDOUT, 0)
