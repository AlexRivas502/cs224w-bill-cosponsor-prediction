"""Running the frozen Kumo Relational model: balanced context sampling, seeded and batched in-context prediction."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .tables import subset, to_related_tables


def load_model(device: str, pretrained: bool | None = None):
    """The frozen model. `pretrained=False` (or KUMO_RANDOM_WEIGHTS=1) gives random weights, only for smoke tests
    without Hugging Face access: its scores are meaningless."""
    import os

    from sdm.models import KumoRelational

    if pretrained is None:
        pretrained = os.environ.get("KUMO_RANDOM_WEIGHTS") != "1"

    model = KumoRelational(pretrained=pretrained, device=device)
    model.eval()
    return model


def balanced_context(rows: pd.DataFrame, per_class: int, seed: int, label: str = "y") -> pd.DataFrame:
    """`per_class` positive and `per_class` negative rows, shuffled (notebook 04's context recipe)."""
    pos, neg = rows[rows[label] == 1], rows[rows[label] == 0]
    if len(pos) < per_class or len(neg) < per_class:
        raise ValueError(f"only {len(pos)} positives / {len(neg)} negatives for a {per_class}-per-class context")
    ctx = pd.concat([pos.sample(per_class, random_state=seed), neg.sample(per_class, random_state=seed)])
    return ctx.sample(frac=1.0, random_state=seed)


def _id_tensor(values, column: str, device):
    from sdm import TableTensor

    return TableTensor.from_columns({column: list(values)}, stypes={column: "id"}, device=device)


def _label_tensor(values, device):
    from sdm import TableTensor

    return TableTensor.from_columns({"label": [int(v) for v in values]}, stypes={"label": "categorical"},
                                    device=device)["label"]


def _call(model, seed: int, device, **kw):
    """One forward pass with a seeded generator on the model's device, so a context sample always gives the same
    scores."""
    import torch

    torch.manual_seed(seed)
    with torch.no_grad():
        out = model(**kw, generator=torch.Generator(device=device).manual_seed(seed))
    df = out.to_pandas()
    return df["1"].to_numpy(float) if "1" in df.columns else df[1].to_numpy(float)


def predict_bills(model, tables, context: pd.DataFrame, query: pd.DataFrame, hops: int, seed: int,
                  batch: int, device) -> np.ndarray:
    """P(advance) for every `query` bill (rows need bill_id and day). Query bills are scored in batches of bills
    introduced close together: at 2+ hops a bill can reach the other bills of its batch (their day-0 rows only),
    so date-ordered batches keep that window to a few weeks."""
    ctx_rel = to_related_tables(subset(tables, context.bill_id), device)
    x_ctx, y_ctx = _id_tensor(context.bill_id, "bill_id", device), _label_tensor(context.y, device)
    order = np.argsort(query.day.to_numpy(), kind="stable")
    scores = np.full(len(query), np.nan)
    for i in range(0, len(order), batch):
        idx = order[i:i + batch]
        q = query.iloc[idx]
        scores[idx] = _call(model, seed, device, x_context=x_ctx, y_context=y_ctx, x_query=_id_tensor(q.bill_id, "bill_id", device),
                            related_context_tables=ctx_rel,
                            related_query_tables=to_related_tables(subset(tables, q.bill_id), device), num_hops=hops)
    assert not np.isnan(scores).any()
    return scores


def predict_pairs(model, tables, context: pd.DataFrame, query: pd.DataFrame, hops: int, seed: int,
                  batch_rows: int, device) -> np.ndarray:
    """P(cosponsor) for every `query` (bill, legislator) pair, scored bill by bill in groups of about
    `batch_rows` pairs. Context and query pairs carry the same leak-free pair features."""
    ctx_rel = to_related_tables(subset(tables, context.bill_id, context.bioguide_id), device, pairs=context)
    x_ctx, y_ctx = _id_tensor(context.pair_id, "pair_id", device), _label_tensor(context.label, device)
    scores = np.full(len(query), np.nan)
    pos = np.arange(len(query))
    groups, cur, n = [], [], 0
    for _, g in query.groupby("bill_id", sort=False):
        cur.append(pos[query.index.get_indexer(g.index)])
        n += len(g)
        if n >= batch_rows:
            groups.append(np.concatenate(cur)); cur, n = [], 0
    if cur:
        groups.append(np.concatenate(cur))
    for idx in groups:
        q = query.iloc[idx]
        rel = to_related_tables(subset(tables, q.bill_id, q.bioguide_id), device, pairs=q)
        scores[idx] = _call(model, seed, device, x_context=x_ctx, y_context=y_ctx, x_query=_id_tensor(q.pair_id, "pair_id", device),
                            related_context_tables=ctx_rel, related_query_tables=rel, num_hops=hops)
    assert not np.isnan(scores).any()
    return scores
