"""Both tasks for Kumo Relational, built from our pipeline so every number is comparable with notebook 03:
the same bills, labels, candidate pools, pair-feature cutoffs, metrics and sponsor-cluster bootstrap."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from baselines.counts import stream_mats
from baselines.data import Corpus, t1_blocks, t2_rows
from baselines.evaluate import rank_metrics, summarize_t1, summarize_t2
from baselines.models import heuristics

from .icl import balanced_context, predict_bills, predict_pairs

ADV_COLS = ["bill_id", "code", "congress", "day", "y", "cluster"]


# --- Bill advancement ------------------------------------------------------------------------------------------
def adv_rows(corpus: Corpus, congresses) -> pd.DataFrame:
    """Our Task-2 rows: law-capable, uncensored bills, label = reported out of committee within 180 days."""
    return t2_rows(corpus, list(congresses))[ADV_COLS].reset_index(drop=True)


def run_advancement(model, tables, corpus: Corpus, ev: int, hops: int, seeds, per_class: int, batch: int,
                    device, max_query: int | None = None, log=print) -> pd.DataFrame:
    """Kumo scores for every bill of Congress `ev`, one column per context seed. The context is drawn from the
    two Congresses before `ev` (labels known by then)."""
    query = adv_rows(corpus, [ev])
    if max_query:
        query = query.sample(min(max_query, len(query)), random_state=0).reset_index(drop=True)
    pool = adv_rows(corpus, [ev - 2, ev - 1])
    out = query[["bill_id", "code", "y", "cluster"]].copy()
    for s in seeds:
        ctx = balanced_context(pool, per_class, s)
        out[f"seed_{s}"] = predict_bills(model, tables, ctx, query, hops, s, batch, device)
        if log:
            log(f"  Congress {ev}, {hops} hop(s), context seed {s}: AUROC {_auroc(out.y, out[f'seed_{s}']):.4f}")
    return out


def adv_references(corpus: Corpus, ev: int, gbdt_seeds=(0, 1, 2)) -> dict[str, np.ndarray]:
    """Our committee report rate and gradient-boosted trees on Congress `ev` (fit on the Congresses before it,
    as in notebook 03), in adv_rows order."""
    rows = adv_rows(corpus, [ev])
    ref = {r.model: r.scores for r in heuristics.t2_reference_results(corpus, ev, roles=("test",))}
    gb = [next(r.scores for r in heuristics.t2_tabular_results(corpus, ev, seed=s, roles=("test",)) if r.model == "TabGBDT")
          for s in gbdt_seeds]
    out = {"Committee report rate": ref["eb_committee"], "Gradient-boosted trees": np.mean(gb, 0)}
    base = t2_rows(corpus, [ev])
    assert (base.bill_id.to_numpy() == rows.bill_id.to_numpy()).all()
    return out


def adv_summary(scores: dict[str, np.ndarray], rows: pd.DataFrame, key) -> pd.DataFrame:
    """AUROC, AP and Recall@{20, 100, 500} with sponsor-cluster bootstrap CIs (paired across models)."""
    df = pd.DataFrame(summarize_t2(scores, rows, key))
    return df[df.metric != "AP_lift"]


def _auroc(y, s) -> float:
    from baselines.evaluate import auroc

    return auroc(np.asarray(s, float), np.asarray(y, float))


# --- Cosponsor prediction --------------------------------------------------------------------------------------
def _states(corpus: Corpus, congress: int) -> pd.Series:
    m = corpus.members[corpus.members.congress == congress]
    return m.drop_duplicates("bioguide_id").set_index("bioguide_id")["state"]


def block_pair_features(corpus: Corpus, block, hc) -> dict[str, np.ndarray]:
    """[nb, M] pair features, all dated <= the bill's introduction:
    n_prior_cosponsorships = cosponsorships of the sponsor's bills in earlier Congresses plus the current
    Congress up to the cutoff (the counts behind our sponsor-history heuristic), same_party (caucus), same_state."""
    spv = block.spon
    hs, spi = spv >= 0, np.where(spv >= 0, spv, 0)
    _, Hst = stream_mats(corpus, block.congress, block.day, spv, block.cand, block.t0)
    h = hc.hist[spi][:, block.cand]
    h = h.toarray() if hasattr(h, "toarray") else np.asarray(h)
    n_prior = h * hs[:, None] + Hst
    st = _states(corpus, block.congress)
    cand_state = st.reindex(corpus.leg_index[block.cand]).to_numpy()
    sp_state = st.reindex(corpus.leg_index[spi]).to_numpy()
    same_state = (cand_state[None, :] == sp_state[:, None]) & hs[:, None]
    same_party = block.cparty[None, :] == block.sp_caucus[:, None]
    return {"n_prior_cosponsorships": np.asarray(n_prior, float), "same_party": same_party, "same_state": same_state}


def _pairs(corpus, block, feats, rows, cols, labels) -> pd.DataFrame:
    bill = corpus.billix[block.codes[rows]]
    leg = corpus.leg_index[block.cand[cols]]
    return pd.DataFrame({"pair_id": bill + "_" + leg, "bill_id": bill, "bioguide_id": leg,
                         "same_party": feats["same_party"][rows, cols].astype(int).astype(str),
                         "same_state": feats["same_state"][rows, cols].astype(int).astype(str),
                         "n_prior_cosponsorships": feats["n_prior_cosponsorships"][rows, cols],
                         "label": labels.astype(int)})


def sample_eval_bills(corpus: Corpus, ev: int, n_bills: int, seed: int = 0) -> list[tuple[int, np.ndarray]]:
    """A random sample of our evaluation bills of Congress `ev` (bills with at least one new cosponsor in 30 days),
    as (block index, row indices) per chamber."""
    blocks = t1_blocks(corpus, ev, 0)
    flat = np.concatenate([np.c_[np.full(b.nb, i), np.arange(b.nb)] for i, b in enumerate(blocks)])
    pick = np.random.default_rng(seed).choice(len(flat), min(n_bills, len(flat)), replace=False)
    sel = flat[np.sort(pick)]
    return [(int(i), sel[sel[:, 0] == i, 1]) for i in np.unique(sel[:, 0])]


def cosponsor_query(corpus: Corpus, ev: int, sample) -> tuple[pd.DataFrame, list]:
    """Every eligible (bill, candidate) pair of the sampled bills: same chamber, in office at introduction, not the
    sponsor, not a day-0 cosponsor. label = cosponsored within 30 days (our Task-1 label)."""
    blocks = t1_blocks(corpus, ev, 0)
    hc = heuristics.HistCounts(corpus, list(range(108, ev)))
    parts, meta = [], []
    for bi, rows in sample:
        b = blocks[bi]
        feats = block_pair_features(corpus, b, hc)
        rr, cc = np.nonzero(~b.Excl[rows])
        parts.append(_pairs(corpus, b, feats, rows[rr], cc, b.Pos[rows[rr], cc]).assign(block=bi, row=rows[rr], col=cc))
        meta.append((bi, rows, hc))
    return pd.concat(parts, ignore_index=True), meta


def cosponsor_context(corpus: Corpus, ev: int, per_class: int, seed: int) -> pd.DataFrame:
    """`per_class` positive and negative pairs drawn uniformly from all eligible pairs of the two Congresses before
    `ev`, with the same features and cutoffs as the query pairs."""
    rng = np.random.default_rng(seed)
    out = []
    for c in (ev - 2, ev - 1):
        blocks = t1_blocks(corpus, c, 0)
        hc = heuristics.HistCounts(corpus, list(range(108, c)))
        sizes = np.array([b.Pos.sum() for b in blocks])
        n_pos = rng.multinomial(per_class // 2 + (c == ev - 1) * (per_class % 2), sizes / sizes.sum())
        n_elig = np.array([(~b.Excl & ~b.Pos).sum() for b in blocks])
        n_neg = rng.multinomial(per_class // 2 + (c == ev - 1) * (per_class % 2), n_elig / n_elig.sum())
        for b, kp, kn in zip(blocks, n_pos, n_neg):
            feats = block_pair_features(corpus, b, hc)
            pr, pc = np.nonzero(b.Pos)
            nr, nc = np.nonzero(~b.Excl & ~b.Pos)
            ip, ineg = rng.choice(len(pr), kp, replace=False), rng.choice(len(nr), kn, replace=False)
            out.append(_pairs(corpus, b, feats, pr[ip], pc[ip], np.ones(kp)))
            out.append(_pairs(corpus, b, feats, nr[ineg], nc[ineg], np.zeros(kn)))
    return pd.concat(out, ignore_index=True).sample(frac=1.0, random_state=seed).reset_index(drop=True)


def run_cosponsor(model, tables, corpus: Corpus, ev: int, n_bills: int, hops: int, seeds, per_class: int,
                  batch_rows: int, device, log=print) -> tuple[pd.DataFrame, list]:
    """Kumo scores for every eligible pair of `n_bills` sampled evaluation bills, one column per context seed."""
    sample = sample_eval_bills(corpus, ev, n_bills)
    query, meta = cosponsor_query(corpus, ev, sample)
    for s in seeds:
        ctx = cosponsor_context(corpus, ev, per_class, s)
        query[f"seed_{s}"] = predict_pairs(model, tables, ctx, query, hops, s, batch_rows, device)
        if log:
            log(f"  Congress {ev}, context seed {s}: done ({len(query):,} pairs, {query.bill_id.nunique()} bills)")
    return query, meta


def cosponsor_per_bill(corpus: Corpus, ev: int, query: pd.DataFrame, meta, seeds) -> tuple[dict, np.ndarray]:
    """Per-bill [Recall@10, Recall@20, NDCG@20] on the sampled bills for Kumo (context seeds averaged), our
    sponsor-history heuristic (+ current Congress) and the prior-cosponsorship count of notebook 04, all on the
    same pools. Kumo ties are broken like our learned models (1e-9 x the block's fixed random tie-break)."""
    blocks = t1_blocks(corpus, ev, 0)
    kumo = query[[f"seed_{s}" for s in seeds]].mean(1).to_numpy()
    per, codes = {"Kumo Relational (frozen, ICL)": [], "Sponsor history (+ current Congress)": [],
                  "Prior-cosponsorship count (notebook 04)": []}, []
    for bi, rows, hc in meta:
        b = blocks[bi]
        q = query[query.block == bi]
        S = np.full(b.Pos.shape, -np.inf)
        S[q.row.to_numpy(), q.col.to_numpy()] = kumo[q.index.to_numpy()]
        S = S + 1e-9 * b.tieb[None, :]
        feats = block_pair_features(corpus, b, hc)
        sh = heuristics.t1_block_scores(corpus, b, hc, True, names=("sponsor_hist",))["sponsor_hist"]
        cnt = feats["n_prior_cosponsorships"] * 1e3 + feats["same_party"] + 1e-6 * b.tieb[None, :]
        for name, M in (("Kumo Relational (frozen, ICL)", S), ("Sponsor history (+ current Congress)", sh),
                        ("Prior-cosponsorship count (notebook 04)", cnt)):
            M = np.array(M, float)
            M[b.Excl] = -np.inf
            per[name].append(rank_metrics(M[rows], b.Pos[rows]))
        codes.append(b.codes[rows])
    return {k: np.vstack(v) for k, v in per.items()}, np.concatenate(codes)


def full_heuristic_recall(corpus: Corpus, ev: int) -> float:
    """Sponsor-history Recall@20 over all evaluation bills of `ev`, to show how representative the sample is."""
    per, _ = heuristics.t1_heuristics(corpus, list(range(108, ev)), ev, 0, True, names=("sponsor_hist",))
    return float(per["sponsor_hist"][:, 1].mean())


def cosponsor_summary(per_bill: dict, codes: np.ndarray, corpus: Corpus, key) -> pd.DataFrame:
    """Recall@10, Recall@20 and NDCG@20 with sponsor-cluster bootstrap CIs (paired across models)."""
    return pd.DataFrame(summarize_t1(per_bill, codes, corpus, key))


# --- Saved baseline results (notebook 03, 10 seeds) ------------------------------------------------------------
SAVED_RUNS = {117: "gpu_10seeds_fold117", 118: "gpu_10_seeds_holdout118"}
SAVED_NAMES = {"lightgcn": "LightGCN-feat", "hetero_sage": "HeteroSAGE", "rgcn": "R-GCN", "pair_mlp": "PairMLP",
               "TabGBDT": "Gradient-boosted trees", "eb_committee": "Committee report rate",
               "sponsor_hist": "Sponsor history (+ current Congress)"}


def saved_baselines(results_dir, ev: int, task: str, metric: str) -> pd.Series:
    """Mean over seeds of our saved test results on Congress `ev` (all evaluation bills, not the Kumo sample)."""
    df = pd.read_csv(Path(results_dir) / SAVED_RUNS[ev] / "results.csv")
    df = df[(df.fold == ev) & (df.role == "test") & (df.task == task) & (df.metric == metric) & (df.t0 == 0)]
    if task == "t1":
        df = df[df.protocol == "stream"]
    s = df[df.model.isin(SAVED_NAMES)].groupby("model").value.mean()
    return s.rename(index=SAVED_NAMES).sort_values(ascending=False)


# --- One call per task and Congress (used by the notebook) -----------------------------------------------------
KUMO = "Kumo Relational (frozen, ICL)"


def seed_metric(scores: pd.DataFrame, seeds, label: str = "y") -> list[float]:
    """AUROC of each context sample separately (their spread shows how much the context matters)."""
    return [_auroc(scores[label], scores[f"seed_{s}"]) for s in seeds]


def advancement_eval(model, tables, corpus: Corpus, ev: int, hops: int, seeds, per_class: int, batch: int,
                     device, max_query=None, out_dir=None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Kumo on Congress `ev` plus our committee heuristic and gradient-boosted trees on the same bills.
    Returns (per-bill scores, summary with sponsor-cluster CIs). Kumo's score is the mean over context samples."""
    s = run_advancement(model, tables, corpus, ev, hops, seeds, per_class, batch, device, max_query)
    if out_dir is not None:
        s.to_parquet(Path(out_dir) / f"advancement_scores_{ev}.parquet", index=False)
    full = adv_rows(corpus, [ev])
    pos = pd.Index(full.bill_id).get_indexer(s.bill_id)
    ref = adv_references(corpus, ev)
    scores = {KUMO: s[[f"seed_{x}" for x in seeds]].mean(1).to_numpy(), **{k: v[pos] for k, v in ref.items()}}
    summ = adv_summary(scores, full.iloc[pos].reset_index(drop=True), (ev, "t2", 0, "eval", "test"))
    return s, summ.assign(task="advancement", congress=ev, hops=hops)


def cosponsor_eval(model, tables, corpus: Corpus, ev: int, n_bills: int, hops: int, seeds, per_class: int,
                   batch_rows: int, device, out_dir=None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Kumo on `n_bills` random evaluation bills of Congress `ev`, with our heuristics on the same bills and pools.
    Returns (pair scores, summary with sponsor-cluster CIs)."""
    q, meta = run_cosponsor(model, tables, corpus, ev, n_bills, hops, seeds, per_class, batch_rows, device)
    if out_dir is not None:
        q.drop(columns=["block", "row", "col"]).to_parquet(Path(out_dir) / f"cosponsor_scores_{ev}.parquet", index=False)
    per, codes = cosponsor_per_bill(corpus, ev, q, meta, seeds)
    summ = cosponsor_summary(per, codes, corpus, (ev, "t1", 0, "eval", "test"))
    return q, summ.assign(task="cosponsor", congress=ev, hops=hops)
