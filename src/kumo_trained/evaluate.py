"""Score Kumo Engine's predictions with our metrics, on all evaluation bills, next to our baselines."""
from __future__ import annotations

import numpy as np
import pandas as pd

from baselines.data import Corpus, t1_blocks
from baselines.evaluate import rank_metrics, summarize_t1
from baselines.models import heuristics
from kumo_relational import tasks as kt

KUMO = "Kumo Engine (trained GNN)"


def advancement(corpus: Corpus, ev: int, pred: pd.DataFrame) -> pd.DataFrame:
    """AUROC, AP and Recall@{20, 100, 500} with sponsor-cluster CIs, with our committee heuristic and
    gradient-boosted trees recomputed on the same bills (all of them)."""
    rows = kt.adv_rows(corpus, [ev])
    s = pred.set_index("bill_id").score.reindex(rows.bill_id)
    assert s.notna().all(), f"{int(s.isna().sum())} test bills have no Kumo score"
    scores = {KUMO: s.to_numpy(), **kt.adv_references(corpus, ev)}
    return kt.adv_summary(scores, rows, (ev, "t2", 0, "eval", "test")).assign(task="advancement", congress=ev)


def cosponsor(corpus: Corpus, ev: int, pred: pd.DataFrame) -> tuple[pd.DataFrame, float]:
    """Recall@10, Recall@20 and NDCG@20 on every evaluation bill and its eligible pool (same chamber, in office,
    not the sponsor, not a day-0 cosponsor), with our sponsor-history heuristic on the same bills. Pool members
    outside Kumo's top 500 rank last. Returns the summary and the share of pool members Kumo scored."""
    leg_pos = pd.Series(np.arange(len(corpus.leg_index)), index=corpus.leg_index)
    code_of = pd.Series(np.arange(len(corpus.billix)), index=corpus.billix)
    p = pred.assign(code=code_of.reindex(pred.bill_id).to_numpy(), leg=leg_pos.reindex(pred.bioguide_id).to_numpy())
    p = p.dropna(subset=["code", "leg"])
    by_bill = {c: g for c, g in p.groupby("code")}
    hc = heuristics.HistCounts(corpus, list(range(108, ev)))
    per = {KUMO: [], "Sponsor history (+ current Congress)": []}
    codes, scored, eligible = [], 0, 0
    for b in t1_blocks(corpus, ev, 0):
        col = pd.Series(np.arange(len(b.cand)), index=b.cand)
        S = np.full(b.Pos.shape, -np.inf)
        for i, code in enumerate(b.codes):
            g = by_bill.get(code)
            if g is not None:
                j = col.reindex(g.leg.astype(int)).to_numpy()
                ok = ~np.isnan(j)
                S[i, j[ok].astype(int)] = g.score.to_numpy()[ok]
        S = np.where(np.isfinite(S), S, -1e30) + 1e-9 * b.tieb[None, :]
        scored += int((np.isfinite(S) & (S > -1e29) & ~b.Excl).sum())
        eligible += int((~b.Excl).sum())
        sh = heuristics.t1_block_scores(corpus, b, hc, True, names=("sponsor_hist",))["sponsor_hist"]
        for name, M in ((KUMO, S), ("Sponsor history (+ current Congress)", sh)):
            M = np.array(M, float)
            M[b.Excl] = -np.inf
            per[name].append(rank_metrics(M, b.Pos))
        codes.append(b.codes)
    per = {k: np.vstack(v) for k, v in per.items()}
    summ = pd.DataFrame(summarize_t1(per, np.concatenate(codes), corpus, (ev, "t1", 0, "eval", "test")))
    return summ.assign(task="cosponsor", congress=ev), scored / max(eligible, 1)
