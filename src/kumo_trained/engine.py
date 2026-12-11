"""Kumo Engine graph, training and prediction for both tasks."""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd

QUERIES = {
    # The query fixes the task type and the entity. The labels come from our training rows (TARGET1), not from it.
    "advancement": "PREDICT COUNT(actions.*, 0, 180, days) > 0 FOR EACH bills.bill_id",
    "cosponsor": "PREDICT LIST_DISTINCT(cosponsorships.bioguide_id, 0, 30, days) RANK TOP 20 FOR EACH bills.bill_id",
}
TOP_K = 500                  # legislators returned per bill (Kumo's maximum): covers a whole House or Senate pool


def configure(scratch_dir: Path) -> None:
    import kumo.engine as kumo

    Path(scratch_dir).mkdir(parents=True, exist_ok=True)
    kumo.configure(scratch_dir=str(Path(scratch_dir).resolve()))


def build_graph(tables_dir: Path):
    """The Kumo graph over the exported tables, every foreign key typed as an ID and every table with its time."""
    import kumo.engine as kumo
    from kumo.engine import Edge
    from kumoapi.typing import Stype

    con = kumo.FileConnector(root_dir=str(Path(tables_dir).resolve()))
    T = kumo.Table.from_source_table
    bills = (T(con["bills"], primary_key="bill_id", time_column="introduced")
             .with_column("sponsor_id", stype=Stype.ID).with_column("bill_type", stype=Stype.categorical)
             .with_column("chamber", stype=Stype.categorical).with_column("title_emb", stype=Stype.sequence))
    legislators = T(con["legislators"], primary_key="bioguide_id").with_column("birth_year", stype=Stype.numerical)
    memberships = (T(con["memberships"], primary_key="membership_id", time_column="start")
                   .with_column("bioguide_id", stype=Stype.ID)
                   .with_column("party", stype=Stype.categorical).with_column("caucus", stype=Stype.categorical)
                   .with_column("state", stype=Stype.categorical).with_column("chamber", stype=Stype.categorical))
    cosponsorships = (T(con["cosponsorships"], primary_key="cosponsorship_id", time_column="date")
                      .with_column("bill_id", stype=Stype.ID).with_column("bioguide_id", stype=Stype.ID)
                      .with_column("original", stype=Stype.categorical))
    actions = (T(con["actions"], primary_key="action_id", time_column="date").with_column("bill_id", stype=Stype.ID)
               .with_column("type", stype=Stype.categorical).with_column("code", stype=Stype.categorical))
    referrals = (T(con["referrals"], primary_key="referral_id", time_column="date")
                 .with_column("bill_id", stype=Stype.ID).with_column("committee_code", stype=Stype.ID))
    committees = (T(con["committees"], primary_key="committee_code")
                  .with_column("chamber", stype=Stype.categorical).with_column("committee_type", stype=Stype.categorical))
    graph = kumo.Graph(
        tables=[bills, legislators, memberships, cosponsorships, actions, referrals, committees],
        edges=[Edge(src_table="bills", fkey="sponsor_id", dst_table="legislators"),
               Edge(src_table="memberships", fkey="bioguide_id", dst_table="legislators"),
               Edge(src_table="cosponsorships", fkey="bill_id", dst_table="bills"),
               Edge(src_table="cosponsorships", fkey="bioguide_id", dst_table="legislators"),
               Edge(src_table="actions", fkey="bill_id", dst_table="bills"),
               Edge(src_table="referrals", fkey="bill_id", dst_table="bills"),
               Edge(src_table="referrals", fkey="committee_code", dst_table="committees")])
    graph.validate()
    return graph


def query(graph, task: str):
    import kumo.engine as kumo

    pq = kumo.PredictiveQuery(graph=graph, query=QUERIES[task])
    pq.validate()
    return pq


def train(pq, snapshot, rows_dir: Path, run_mode: str = "normal", max_epochs: int | None = None,
          num_experiments: int | None = None, log=print):
    """Fit on our training rows: AutoML trials chosen on the validation split (SPLIT 1), then a refit on train plus
    validation, as in notebook 03. The test split (SPLIT 2) is only evaluated, never trained on."""
    import kumo.engine as kumo
    from kumoapi.model_plan import RunMode
    from kumoapi.train import TrainingTableSpec

    rows = kumo.TrainingTable.from_source_table(kumo.FileConnector(root_dir=str(Path(rows_dir).resolve()))["rows"],
                                                TrainingTableSpec(split_col="SPLIT"), pq=pq, snapshot=snapshot)
    plan = pq.suggest_model_plan(snapshot, run_mode=RunMode(run_mode))
    plan.training_job.refit_trainval = True
    plan.training_job.refit_full = False
    if max_epochs:
        plan.optimization.max_epochs = max_epochs
    if num_experiments:
        plan.training_job.num_experiments = num_experiments
    t = time.time()
    trainer = kumo.Trainer(plan)
    result = trainer.fit(rows, snapshot=snapshot)
    if log:
        log(f"trained in {(time.time() - t) / 60:.1f} min")
    return trainer, result, plan


def _rows_table(df: pd.DataFrame, work_dir: Path, pq, snapshot):
    import kumo.engine as kumo

    work_dir = Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    df.to_parquet(work_dir / "rows.parquet", index=False)
    return kumo.PredictionTable.from_source_table(kumo.FileConnector(root_dir=str(work_dir.resolve()))["rows"],
                                                  pq=pq, snapshot=snapshot)


def _read(result) -> pd.DataFrame:
    return pd.concat([pd.read_parquet(f) for f in result.files], ignore_index=True)


def predict_advancement(trainer, pq, snapshot, rows: pd.DataFrame, work_dir: Path) -> pd.DataFrame:
    """P(advance) for the test bills, each scored at its own introduction date."""
    test = rows[rows.SPLIT == 2][["ENTITY1", "TIMESTAMP"]]
    out = _read(trainer.predict(_rows_table(test, work_dir, pq, snapshot), snapshot=snapshot))
    return pd.DataFrame({"bill_id": out.ENTITY, "score": out.True_PROB.astype(float)})


def predict_cosponsor(trainer, pq, snapshot, rows: pd.DataFrame, work_dir: Path, max_dates: int | None = None,
                      log=print) -> pd.DataFrame:
    """Top-500 legislators with scores for every test bill. Kumo scores link prediction one anchor time per call,
    so the test bills are grouped by introduction date."""
    test = rows[rows.SPLIT == 2][["ENTITY1", "TIMESTAMP"]]
    groups = list(test.groupby("TIMESTAMP"))[:max_dates] if max_dates else list(test.groupby("TIMESTAMP"))
    parts, t = [], time.time()
    for i, (_, g) in enumerate(groups):
        res = trainer.predict(_rows_table(g, Path(work_dir) / f"day_{i}", pq, snapshot), snapshot=snapshot,
                              num_classes_to_return=TOP_K)
        parts.append(_read(res))
        if log and (i + 1) % 25 == 0:
            log(f"  {i + 1}/{len(groups)} introduction dates scored ({(time.time() - t) / 60:.1f} min)")
    out = pd.concat(parts, ignore_index=True)
    return pd.DataFrame({"bill_id": out.ENTITY, "bioguide_id": out.CLASS.astype(str), "score": out.SCORE.astype(float)})
