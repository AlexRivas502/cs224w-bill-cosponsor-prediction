"""Tables and training rows for Kumo Engine, written as Parquet from our corpus.

Every table keeps its full history with a time column, so a bill introduced on day d can read everything dated on
or before d (earlier bills, their cosponsors, actions and outcomes) and nothing later. Kumo enforces that cutoff
from each training row's TIMESTAMP. Columns that are written or updated after introduction (policy area, subjects,
summaries, latest action, final counts) are left out, as in our baselines.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from baselines.data import Corpus, congress_start, t1_blocks, t2_rows
from baselines.features import fit_title_svd

EXPORT_VERSION = "1"
TITLE_FIT_MAX = 115          # title TF-IDF + SVD fitted on Congresses 108-115 (our fold-117 training Congresses)
FOLDS = (117, 118)           # test Congress; validation is the one before, training 109 up to the one before that


def _et_day(ts: pd.Series) -> pd.Series:
    if getattr(ts.dt, "tz", None) is None:
        ts = ts.dt.tz_localize("UTC")
    return ts.dt.tz_convert("America/New_York").dt.tz_localize(None).dt.normalize()


def _day(s) -> pd.Series:
    return pd.to_datetime(s).dt.normalize().astype("datetime64[ns]")


def graph_tables(corpus: Corpus) -> dict[str, pd.DataFrame]:
    """The seven graph tables (law-capable bills of Congresses 108-118)."""
    parsed = corpus.load.parsed
    b = corpus.bills[corpus.bills.law_capable & corpus.bills.congress.between(108, 118)]
    keep = pd.Index(b.bill_id)
    title = fit_title_svd(corpus, TITLE_FIT_MAX).emb[corpus.billix.get_indexer(b.bill_id)]
    legs = pd.read_parquet(parsed / "legislators.parquet", columns=["bioguide_id", "birth_year"]).drop_duplicates("bioguide_id")
    bills = pd.DataFrame({
        "bill_id": b.bill_id.to_numpy(), "bill_type": b.bill_type.to_numpy(), "chamber": b.origin_chamber.to_numpy(),
        "sponsor_id": b.sponsor_bioguide_id.where(b.sponsor_bioguide_id.isin(legs.bioguide_id)).to_numpy(),
        "introduced": _day(b.introduced_date).to_numpy(), "title_emb": list(title.astype(np.float32))})
    intro = bills.set_index("bill_id").introduced

    m = corpus.members[corpus.members.congress.between(108, 118)]
    memberships = pd.DataFrame({
        "membership_id": m.bioguide_id + "_" + m.congress.astype(str), "bioguide_id": m.bioguide_id,
        "party": m.party_code_asof.fillna(m.party_code).astype(str), "caucus": m.caucus.astype(str),
        "state": m.state.astype(str), "chamber": m.chamber.astype(str),
        "start": _day(m.congress.map(lambda c: congress_start(int(c))))}).drop_duplicates("membership_id")

    c = corpus.cosp[corpus.cosp.bill_id.isin(keep)]
    cosponsorships = pd.DataFrame({
        "cosponsorship_id": c.bill_id + "_" + c.bioguide_id, "bill_id": c.bill_id, "bioguide_id": c.bioguide_id,
        "date": _day(c.sponsorship_date), "original": c.is_original.fillna(False).astype(str)}
    ).drop_duplicates("cosponsorship_id")
    cosponsorships = cosponsorships[cosponsorships.bioguide_id.isin(legs.bioguide_id)]

    a = pd.read_parquet(parsed / "bill_actions.parquet",
                        columns=["bill_id", "action_seq", "action_date", "action_type", "action_code", "text"])
    a = a[a.bill_id.isin(keep)].assign(action_date=lambda d: _day(d.action_date))
    # a report dated on the introduction day itself would be visible at the bill's own anchor: drop it (rare)
    label_like = (a.action_type.isin(["Committee", "Calendars"]) & a.text.str.contains(r"\bReported\b", na=False)
                  & ~a.text.str.contains("Ordered to be", na=False))
    a = a[~(label_like & (a.action_date <= a.bill_id.map(intro)))]
    actions = pd.DataFrame({"action_id": a.bill_id + "_" + a.action_seq.astype(str), "bill_id": a.bill_id,
                            "date": a.action_date, "type": a.action_type.fillna("unknown"),
                            "code": a.action_code.fillna("unknown").astype(str)}).drop_duplicates("action_id")

    r = pd.read_parquet(parsed / "bill_committees.parquet",
                        columns=["bill_id", "committee_code", "parent_committee_code", "activity", "activity_ts"])
    r = r[(r.activity.str.lower() == "referred to") & r.parent_committee_code.isna() & r.bill_id.isin(keep)]
    referrals = pd.DataFrame({"referral_id": r.bill_id + "_" + r.committee_code, "bill_id": r.bill_id,
                              "committee_code": r.committee_code, "date": _et_day(r.activity_ts).astype("datetime64[ns]")}
                             ).sort_values("date").drop_duplicates("referral_id")
    cm = pd.read_parquet(parsed / "committees.parquet", columns=["committee_code", "chamber", "committee_type"])
    committees = cm.drop_duplicates("committee_code").astype(str)
    referrals = referrals[referrals.committee_code.isin(committees.committee_code)]
    legislators = legs.assign(birth_year=legs.birth_year.astype(float))
    return {"bills": bills, "legislators": legislators, "memberships": memberships, "cosponsorships": cosponsorships,
            "actions": actions, "referrals": referrals, "committees": committees}


def advancement_rows(corpus: Corpus, fold: int) -> pd.DataFrame:
    """Our Task-2 rows: train 109..fold-2, validation fold-1, test fold (label = reported within 180 days)."""
    rows = t2_rows(corpus, range(109, fold + 1))
    split = np.select([rows.congress <= fold - 2, rows.congress == fold - 1], [0, 1], 2)
    return pd.DataFrame({"ENTITY1": rows.bill_id.to_numpy(), "TARGET1": rows.y.astype(bool).to_numpy(),
                         "TIMESTAMP": _day(rows.introduced_date).to_numpy(), "SPLIT": split.astype("int64")})


def cosponsor_rows(corpus: Corpus, fold: int) -> pd.DataFrame:
    """Our Task-1 rows: each evaluation bill (at least one new cosponsor within 30 days) with the list of its new
    cosponsors. Day-0 cosponsors are inputs, not targets, exactly as in our pipeline."""
    out = []
    for c in range(109, fold + 1):
        for blk in t1_blocks(corpus, c, 0):
            r, col = np.nonzero(blk.Pos)
            tgt = pd.Series(corpus.leg_index[blk.cand[col]]).groupby(r).agg(list)
            bill = corpus.billix[blk.codes]
            out.append(pd.DataFrame({"ENTITY1": bill[tgt.index], "TARGET1": tgt.to_numpy(),
                                     "TIMESTAMP": _day(pd.Series(corpus.BL.introduced_date.reindex(blk.codes[tgt.index]).to_numpy())).to_numpy(),
                                     "SPLIT": 0 if c <= fold - 2 else (1 if c == fold - 1 else 2)}))
    return pd.concat(out, ignore_index=True)


def export(corpus: Corpus, out_dir: Path, force: bool = False) -> Path:
    """Write tables/ and training_rows/ under out_dir (skipped if already written for this data version)."""
    out_dir = Path(out_dir)
    stamp = out_dir / "export.json"
    key = {"version": EXPORT_VERSION, "data_key": corpus.info["data_key"]}
    if not force and stamp.exists() and json.loads(stamp.read_text()) == key:
        return out_dir
    (out_dir / "tables").mkdir(parents=True, exist_ok=True)
    for name, df in graph_tables(corpus).items():
        df.to_parquet(out_dir / "tables" / f"{name}.parquet", index=False)
    for fold in FOLDS:
        for task, fn in (("advancement", advancement_rows), ("cosponsor", cosponsor_rows)):
            d = out_dir / "training_rows" / f"{task}_{fold}"
            d.mkdir(parents=True, exist_ok=True)
            fn(corpus, fold).to_parquet(d / "rows.parquet", index=False)
    stamp.write_text(json.dumps(key))
    return out_dir


def summary(out_dir: Path) -> pd.DataFrame:
    """Row counts of every exported table and training table, by split."""
    out_dir = Path(out_dir)
    rows = [{"table": p.stem, "rows": len(pd.read_parquet(p, columns=None).index)} for p in sorted((out_dir / "tables").glob("*.parquet"))]
    for d in sorted((out_dir / "training_rows").iterdir()):
        t = pd.read_parquet(d / "rows.parquet", columns=["SPLIT"])
        rows.append({"table": f"training rows: {d.name}", "rows": len(t),
                     **{f"split {k}": int((t.SPLIT == k).sum()) for k in (0, 1, 2)}})
    return pd.DataFrame(rows)
