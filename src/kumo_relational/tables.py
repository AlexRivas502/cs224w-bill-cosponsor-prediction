"""Day-0 relational tables for Kumo Relational, built from our parsed Congress.gov data.

Same tables and links as notebook 04 (bill, legislator, committee, action, cosponsorship, committee_referral), but
every row a bill can reach is dated on or before its introduction, the same cutoff our baselines use:

- committee referrals: full-committee "Referred to" rows dated <= introduction (notebook 04 kept every referral,
  including other-chamber referrals that only happen after the bill passed its own chamber);
- actions: dated <= introduction, and no text mentioning "reported";
- cosponsorships: dated <= introduction, withdrawn cosponsorships removed (as in our pipeline);
- bill columns: no `status` (the bill's latest action, which can state the outcome), no Congress number and no
  absolute dates (values never seen in the context flip predictions). The day of the Congress replaces them.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from baselines.data import Corpus, congress_start

BILL_STYPES = {"bill_id": "id", "bill_type": "categorical", "sponsor_bioguide_id": "id", "day_of_congress": "numerical"}
LEG_STYPES = {"bioguide_id": "id", "name": "text"}
COMM_STYPES = {"committee_code": "id", "name": "text"}
ACT_STYPES = {"action_id": "id", "bill_id": "id", "action_code": "categorical", "text": "text", "type": "categorical"}
COS_STYPES = {"bill_id": "id", "bioguide_id": "id", "original_cosponsor": "categorical"}
REF_STYPES = {"bill_id": "id", "committee_code": "id"}
PAIR_STYPES = {"pair_id": "id", "bill_id": "id", "bioguide_id": "id", "same_party": "categorical",
               "same_state": "categorical", "n_prior_cosponsorships": "numerical"}
STYPES = {"bill": BILL_STYPES, "legislator": LEG_STYPES, "committee": COMM_STYPES, "action": ACT_STYPES,
          "cosponsorship": COS_STYPES, "committee_referral": REF_STYPES, "task_pair": PAIR_STYPES}

# notebook 04's relationships, plus the pair table of the cosponsor task
RELATIONSHIPS = [
    {"left_table": "action", "left_columns": "bill_id", "right_table": "bill", "right_columns": "bill_id"},
    {"left_table": "cosponsorship", "left_columns": "bill_id", "right_table": "bill", "right_columns": "bill_id"},
    {"left_table": "cosponsorship", "left_columns": "bioguide_id", "right_table": "legislator", "right_columns": "bioguide_id"},
    {"left_table": "committee_referral", "left_columns": "bill_id", "right_table": "bill", "right_columns": "bill_id"},
    {"left_table": "committee_referral", "left_columns": "committee_code", "right_table": "committee", "right_columns": "committee_code"},
    {"left_table": "bill", "left_columns": "sponsor_bioguide_id", "right_table": "legislator", "right_columns": "bioguide_id"},
]
PAIR_RELATIONSHIPS = [
    {"left_table": "task_pair", "left_columns": "bill_id", "right_table": "bill", "right_columns": "bill_id"},
    {"left_table": "task_pair", "left_columns": "bioguide_id", "right_table": "legislator", "right_columns": "bioguide_id"},
]


def _et_day(ts: pd.Series) -> pd.Series:
    """UTC timestamps -> Eastern-time calendar dates (the convention of our referral cutoffs)."""
    if getattr(ts.dt, "tz", None) is None:
        ts = ts.dt.tz_localize("UTC")
    return ts.dt.tz_convert("America/New_York").dt.tz_localize(None).dt.normalize()


def build_day0_tables(corpus: Corpus, congresses=range(108, 119)) -> dict[str, pd.DataFrame]:
    """The six Kumo tables for every law-capable bill of `congresses`, each row dated <= the bill's introduction."""
    parsed = corpus.load.parsed
    b = corpus.bills
    b = b[b.law_capable & b.congress.isin(list(congresses))]
    intro = b.set_index("bill_id")["introduced_date"]
    start = b.congress.map(lambda c: congress_start(int(c)))
    bill = pd.DataFrame({"bill_id": b.bill_id.to_numpy(), "bill_type": b.bill_type.to_numpy(),
                         "sponsor_bioguide_id": b.sponsor_bioguide_id.fillna("unknown").to_numpy(),
                         "day_of_congress": (b.introduced_date - start).dt.days.to_numpy().astype(float)})

    a = pd.read_parquet(parsed / "bill_actions.parquet",
                        columns=["bill_id", "action_seq", "action_date", "action_type", "action_code", "text"])
    a = a[a.bill_id.isin(intro.index)].assign(action_date=lambda d: pd.to_datetime(d.action_date))
    a = a[(a.action_date <= a.bill_id.map(intro)) & ~a.text.str.contains("reported", case=False, na=False)]
    action = pd.DataFrame({"action_id": a.bill_id + "_" + a.action_seq.astype(str), "bill_id": a.bill_id,
                           "action_code": a.action_code.fillna("unknown"), "text": a.text.fillna(""),
                           "type": a.action_type.fillna("unknown")}).reset_index(drop=True)

    c = corpus.cosp
    c = c[c.bill_id.isin(intro.index) & (c.sponsorship_date <= c.bill_id.map(intro))]
    cosponsorship = pd.DataFrame({"bill_id": c.bill_id, "bioguide_id": c.bioguide_id,
                                  "original_cosponsor": c.is_original.fillna(False).astype(str)}).reset_index(drop=True)

    r = pd.read_parquet(parsed / "bill_committees.parquet",
                        columns=["bill_id", "committee_code", "parent_committee_code", "activity", "activity_ts"])
    r = r[(r.activity.str.lower() == "referred to") & r.parent_committee_code.isna() & r.bill_id.isin(intro.index)]
    r = r[_et_day(r.activity_ts) <= r.bill_id.map(intro)]
    committee_referral = r[["bill_id", "committee_code"]].drop_duplicates().reset_index(drop=True)

    cm = pd.read_parquet(parsed / "committees.parquet", columns=["committee_code", "name"])
    committee = cm.drop_duplicates("committee_code").assign(name=lambda d: d.name.fillna("")).reset_index(drop=True)
    lg = pd.read_parquet(parsed / "legislators.parquet", columns=["bioguide_id", "direct_order_name"])
    legislator = (lg.drop_duplicates("bioguide_id").rename(columns={"direct_order_name": "name"})
                  .assign(name=lambda d: d.name.fillna("")).reset_index(drop=True))
    return {"bill": bill, "legislator": legislator, "committee": committee, "action": action,
            "cosponsorship": cosponsorship, "committee_referral": committee_referral}


def leak_checks(corpus: Corpus, tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Rows dated after their bill's introduction (all must be 0), recomputed from the raw tables."""
    parsed = corpus.load.parsed
    intro = corpus.bills.set_index("bill_id")["introduced_date"]
    a = pd.read_parquet(parsed / "bill_actions.parquet", columns=["bill_id", "action_seq", "action_date"])
    a = a.assign(action_id=a.bill_id + "_" + a.action_seq.astype(str),
                 action_date=pd.to_datetime(a.action_date)).set_index("action_id")
    kept_a = a.reindex(tables["action"].action_id)
    cs = corpus.cosp.set_index(["bill_id", "bioguide_id"])["sponsorship_date"]
    cs = cs[~cs.index.duplicated()]
    kept_c = cs.reindex(pd.MultiIndex.from_frame(tables["cosponsorship"][["bill_id", "bioguide_id"]]))
    r = pd.read_parquet(parsed / "bill_committees.parquet", columns=["bill_id", "committee_code", "activity", "activity_ts"])
    r = r[r.activity.str.lower() == "referred to"].assign(day=lambda d: _et_day(d.activity_ts))
    first_ref = r.groupby(["bill_id", "committee_code"]).day.min()
    kept_r = first_ref.reindex(pd.MultiIndex.from_frame(tables["committee_referral"]))
    rows = {
        "actions after introduction": int((kept_a.action_date.to_numpy() > kept_a.bill_id.map(intro).to_numpy()).sum()),
        "actions mentioning 'reported'": int(tables["action"].text.str.contains("reported", case=False).sum()),
        "cosponsorships after introduction": int((kept_c.to_numpy() > intro.reindex(kept_c.index.get_level_values(0)).to_numpy()).sum()),
        "withdrawn cosponsorships": int(tables["cosponsorship"].merge(
            pd.read_parquet(parsed / "bill_cosponsors.parquet", columns=["bill_id", "bioguide_id", "withdrawn_date"])
            .dropna(subset=["withdrawn_date"]), on=["bill_id", "bioguide_id"]).shape[0]),
        "committee referrals after introduction": int((kept_r.to_numpy() > intro.reindex(kept_r.index.get_level_values(0)).to_numpy()).sum()),
        "leaky bill columns (status, congress, dates)": int(len({"status", "congress", "introduced_at", "number"} & set(tables["bill"].columns))),
    }
    return pd.DataFrame({"check": list(rows), "rows found (expected 0)": list(rows.values())})


def subset(tables: dict[str, pd.DataFrame], bill_ids, extra_legislators=()) -> dict[str, pd.DataFrame]:
    """The rows reachable from `bill_ids` (plus `extra_legislators`, the candidates of the cosponsor task)."""
    ids = pd.Index(pd.unique(np.asarray(list(bill_ids))))
    out = {k: tables[k][tables[k].bill_id.isin(ids)] for k in ("bill", "action", "cosponsorship", "committee_referral")}
    legs = set(out["bill"].sponsor_bioguide_id) | set(out["cosponsorship"].bioguide_id) | set(extra_legislators)
    out["legislator"] = tables["legislator"][tables["legislator"].bioguide_id.isin(legs)]
    out["committee"] = tables["committee"][tables["committee"].committee_code.isin(set(out["committee_referral"].committee_code))]
    return out


def to_related_tables(sub: dict[str, pd.DataFrame], device, pairs: pd.DataFrame | None = None):
    """sdm RelatedTables for one context or query set. With `pairs`, the task rows are (bill, legislator) pairs."""
    from sdm import RelatedTables, TableTensor

    frames = dict(sub)
    rel, link = list(RELATIONSHIPS), {"task_columns": "bill_id", "table": "bill", "table_columns": "bill_id"}
    if pairs is not None:
        frames["task_pair"] = pairs[list(PAIR_STYPES)]
        rel += PAIR_RELATIONSHIPS
        link = {"task_columns": "pair_id", "table": "task_pair", "table_columns": "pair_id"}
    tables = {}
    for name, df in frames.items():
        cols = STYPES[name]
        tables[name] = TableTensor.from_columns({c: df[c].tolist() for c in cols}, stypes=cols, device=device)
    return RelatedTables(tables=tables, relationships=rel, task_links=[link])
