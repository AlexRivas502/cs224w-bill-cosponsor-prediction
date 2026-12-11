"""Synthetic check that Kumo Engine never lets a training row see graph rows dated after its anchor time.

Every user has three events before their anchor. Positives (random half) also get two events after it: 12 hours
and 1 day later. Nothing else separates the classes, so a model that could read past its anchor would score a test
AUROC near 1.0, and one that cannot scores about 0.5.
"""
from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import pandas as pd


def run(work_dir: Path, n: int = 1200, epochs: int = 4, seed: int = 1) -> dict:
    import kumo.engine as kumo
    from kumo.engine import Edge
    from kumoapi.model_plan import RunMode
    from kumoapi.train import TrainingTableSpec
    from kumoapi.typing import Stype
    from sklearn.metrics import roc_auc_score

    work_dir = Path(work_dir)
    shutil.rmtree(work_dir, ignore_errors=True)
    for d in ("data", "rows", "predict"):
        (work_dir / d).mkdir(parents=True)
    rng = np.random.default_rng(seed)
    anchor = pd.Timestamp("2021-01-01") + pd.to_timedelta(rng.integers(0, 200, n), unit="D")
    y = rng.integers(0, 2, n)
    ev = []
    for i in range(n):
        ev += [(i, anchor[i] - pd.Timedelta(days=int(rng.integers(1, 300))), 0.0) for _ in range(3)]
        if y[i]:
            ev += [(i, anchor[i] + pd.Timedelta(hours=12), 77.0), (i, anchor[i] + pd.Timedelta(days=1), 99.0)]
    events = pd.DataFrame(ev, columns=["user_id", "ts", "amount"])
    events.insert(0, "event_id", np.arange(len(events)))
    pd.DataFrame({"user_id": np.arange(n), "noise": rng.normal(size=n), "created": anchor - pd.Timedelta(days=400)}
                 ).to_parquet(work_dir / "data" / "users.parquet")
    events.to_parquet(work_dir / "data" / "events.parquet")
    split = np.where(np.arange(n) < 2 * n // 3, 0, np.where(np.arange(n) < 5 * n // 6, 1, 2))
    pd.DataFrame({"ENTITY1": np.arange(n), "TARGET1": y.astype(bool), "TIMESTAMP": anchor, "SPLIT": split}
                 ).to_parquet(work_dir / "rows" / "rows.parquet")
    pd.DataFrame({"ENTITY1": np.arange(n)[split == 2], "TIMESTAMP": anchor[split == 2]}
                 ).to_parquet(work_dir / "predict" / "rows.parquet")

    con = kumo.FileConnector(root_dir=str((work_dir / "data").resolve()))
    users = kumo.Table.from_source_table(con["users"], primary_key="user_id", time_column="created")
    events_t = (kumo.Table.from_source_table(con["events"], primary_key="event_id", time_column="ts")
                .with_column("user_id", stype=Stype.ID).with_column("amount", stype=Stype.numerical))
    graph = kumo.Graph(tables=[users, events_t], edges=[Edge(src_table="events", fkey="user_id", dst_table="users")])
    graph.validate()
    pq = kumo.PredictiveQuery(graph=graph, query="PREDICT COUNT(events.*, 0, 30, days) > 0 FOR EACH users.user_id")
    pq.validate()
    snap = graph.snapshot()
    rows = kumo.TrainingTable.from_source_table(kumo.FileConnector(root_dir=str((work_dir / "rows").resolve()))["rows"],
                                                TrainingTableSpec(split_col="SPLIT"), pq=pq, snapshot=snap)
    plan = pq.suggest_model_plan(snap, run_mode=RunMode.FAST)
    plan.training_job.num_experiments, plan.optimization.max_epochs = 1, epochs
    trainer = kumo.Trainer(plan)
    trainer.fit(rows, snapshot=snap)
    table = kumo.PredictionTable.from_source_table(
        kumo.FileConnector(root_dir=str((work_dir / "predict").resolve()))["rows"], pq=pq, snapshot=snap)
    out = pd.concat([pd.read_parquet(f) for f in trainer.predict(table, snapshot=snap).files])
    p = out.set_index("ENTITY").True_PROB.reindex(np.arange(n)[split == 2])
    auc = float(roc_auc_score(y[split == 2], p))
    return {"test AUROC": round(auc, 3), "passed": auc < 0.65}
