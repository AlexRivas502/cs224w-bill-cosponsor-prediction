"""Download the parsed tables from BigQuery into the local data/parsed/ layout the notebooks read.

The ETL (parsers.py) writes one Parquet dataset per table, Hive-partitioned by Congress
(data/parsed/<table>.parquet/congress=117/part-*.parquet). If those tables were loaded into a
BigQuery dataset (one BigQuery table per Parquet table, same names), this module rebuilds the
same layout from BigQuery, so every notebook works unchanged.

Usage (Colab, after google.colab.auth.authenticate_user()):
    from bigquery_io import download_tables
    download_tables("my-gcp-project", "congress", out_dir="data/parsed")
"""
from __future__ import annotations

import shutil
from pathlib import Path

# The 21 tables the notebooks can read (parsers.py --list).
TABLES = (
    "bill_actions", "bill_cbo_estimates", "bill_committees", "bill_cosponsors", "bill_recorded_votes",
    "bill_related", "bill_subjects", "bill_summaries", "bill_text_versions", "bill_titles", "bills",
    "committee_history", "committees", "congress_sessions", "congresses", "house_vote_members", "house_votes",
    "legislators", "member_party_history", "member_terms", "members",
)


def download_tables(project: str, dataset: str, out_dir="data/parsed", tables=TABLES, billing_project: str | None = None,
                    overwrite: bool = False, log=print) -> dict:
    """Copy `project.dataset.<table>` for each table into out_dir/<table>.parquet/ (partitioned by congress when
    the table has a congress column). Returns {table: rows}. Tables that already exist locally are skipped
    unless overwrite=True. `billing_project` is the project that pays for the queries (default: `project`)."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    from google.cloud import bigquery

    client = bigquery.Client(project=billing_project or project)
    available = {t.table_id for t in client.list_tables(f"{project}.{dataset}")}
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = {}
    for t in tables:
        dest = out_dir / f"{t}.parquet"
        if t not in available:
            log(f"  {t}: not in {project}.{dataset}, skipped")
            continue
        if dest.exists() and not overwrite:
            log(f"  {t}: already in {dest}, skipped")
            continue
        tbl = client.query(f"SELECT * FROM `{project}.{dataset}.{t}`").result().to_arrow()
        if dest.exists():
            shutil.rmtree(dest) if dest.is_dir() else dest.unlink()
        if "congress" in tbl.column_names:
            tbl = tbl.set_column(tbl.column_names.index("congress"), "congress", tbl["congress"].cast(pa.int64()))
            pq.write_to_dataset(tbl, dest, partition_cols=["congress"])
        else:
            dest.mkdir(parents=True)
            pq.write_table(tbl, dest / "part-0.parquet")
        rows[t] = tbl.num_rows
        log(f"  {t}: {tbl.num_rows:,} rows -> {dest}")
    return rows


def upload_tables(project: str, dataset: str, parsed_dir="data/parsed", tables=TABLES, location: str = "US",
                  log=print) -> dict:
    """Load each parsed_dir/<table>.parquet into project.dataset.<table> (replacing it); the congress partition
    folder becomes an integer column. Creates the dataset if needed. Returns {table: rows}."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    from google.cloud import bigquery

    client = bigquery.Client(project=project)
    client.create_dataset(bigquery.Dataset(f"{project}.{dataset}"), exists_ok=True)
    rows = {}
    for t in tables:
        src = Path(parsed_dir) / f"{t}.parquet"
        if not src.exists():
            log(f"  {t}: no {src}, skipped")
            continue
        tbl = pq.read_table(src)
        if "congress" in tbl.column_names:
            tbl = tbl.set_column(tbl.column_names.index("congress"), "congress", tbl["congress"].cast(pa.int64()))
        job = client.load_table_from_dataframe(
            tbl.to_pandas(), f"{project}.{dataset}.{t}",
            job_config=bigquery.LoadJobConfig(write_disposition="WRITE_TRUNCATE"), location=location)
        job.result()
        rows[t] = tbl.num_rows
        log(f"  {t}: {tbl.num_rows:,} rows -> {project}.{dataset}.{t}")
    return rows
