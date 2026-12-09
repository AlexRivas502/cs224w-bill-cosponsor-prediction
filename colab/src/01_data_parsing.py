# %% [markdown]
# # 01 · Data: from Congress.gov to Parquet tables
#
# CS224W final project: *Predicting Bill Advancement and Cosponsorship with Graph Deep Learning* (Andrew Lawlor,
# Alex Rivas).
#
# This notebook rebuilds the 21 Parquet tables the other two notebooks read. **You do not need it to run them**:
# the tables already ship with the repository in `data/parsed/`, and notebooks 02 and 03 can also load them from
# BigQuery. Use this notebook to see where the data comes from, or to rebuild it.
#
# **The pipeline**
#
# | Step | Source | Output | Time |
# |---|---|---|---|
# | 1. Bulk bill records | GovInfo BILLSTATUS XML, one zip per Congress and bill type | `data/billstatus_bulk/<congress>/<type>/*.xml` (173k files for 108-119) | ~2-5 min per Congress |
# | 2. Legislators and committees | Congress.gov API (needs a free API key) | `data/congress_api/**.json` | ~1 h for every Congress (5,000 calls/hour limit) |
# | 3. ETL | Spark parses both sources into tables | `data/parsed/<table>.parquet/congress=<c>/...` | ~2 min per Congress |
# | 4. Check | Row counts per table and Congress | | seconds |
# | 5. Optional | Upload the tables to BigQuery | one BigQuery table per Parquet table | minutes |
#
# The bill tables (`bills`, `bill_cosponsors`, `bill_committees`, `bill_actions`, `bill_titles`, ...) come from step
# 1. The legislator and committee tables (`members`, `member_terms`, `member_party_history`, `committees`, ...)
# come from step 2. Run both for the same Congresses.
#
# **Tip:** start with one Congress (the default below, about 10 minutes end to end), then rerun with `108-118`
# for the full dataset.

# %% include _setup

# %% [markdown]
# ## 1. Options
#
# - `CONGRESSES`: a range like `108-118` or a list like `117 118`. Congress 119 is still in session, so the project
#   excludes it from training, but you can download it.
# - `RAW_STORAGE` / `OUTPUT_STORAGE`: `session` keeps files in this Colab session (lost when the runtime
#   disconnects); `drive` writes to your Google Drive so they persist. The raw XML is about 1-2 GB per few
#   Congresses, so keep it in the session unless you plan to re-parse often.
# - Each step can be switched off.

# %%
# @title Options { display-mode: "form" }
CONGRESSES = "118"  # @param {type:"string"}
RAW_STORAGE = "session"  # @param ["session", "drive"]
OUTPUT_STORAGE = "session"  # @param ["session", "drive"]
DRIVE_RAW = "/content/drive/MyDrive/cs224w-data/raw"  # @param {type:"string"}
DO_BULK_DOWNLOAD = True  # @param {type:"boolean"}
DO_API_FETCH = True  # @param {type:"boolean"}
DO_ETL = True  # @param {type:"boolean"}
DO_BIGQUERY_UPLOAD = False  # @param {type:"boolean"}

def parse_congresses(s: str) -> list[int]:
    out = []
    for part in s.replace(",", " ").split():
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b or a) + 1))
    return sorted(set(out))

CONG = parse_congresses(CONGRESSES)
if IN_COLAB and "drive" in (RAW_STORAGE, OUTPUT_STORAGE):
    from google.colab import drive
    drive.mount("/content/drive")

# The scripts read and write <repo>/data/{billstatus_bulk, congress_api}; on Drive we link those folders.
RAW = Path(DRIVE_RAW) if RAW_STORAGE == "drive" else REPO / "data"
for sub in ("billstatus_bulk", "congress_api"):
    (RAW / sub).mkdir(parents=True, exist_ok=True)
    link = REPO / "data" / sub
    if RAW != REPO / "data" and not link.exists():
        link.symlink_to(RAW / sub, target_is_directory=True)
OUT = Path(DRIVE_DATA) if OUTPUT_STORAGE == "drive" else REPO / "data" / "parsed_rebuilt"
OUT.mkdir(parents=True, exist_ok=True)
print(f"Congresses {CONG[0]}-{CONG[-1]} ({len(CONG)}) | raw files: {RAW} | output tables: {OUT}")

# %% [markdown]
# ## 2. Step 1: bulk bill records (GovInfo BILLSTATUS)
#
# GovInfo publishes one zip per Congress and bill type with the full status record of every bill: title,
# sponsor, every cosponsor with the date they signed on, committee referrals and reports, and every action. We
# download all eight bill types; the project later keeps only the four that can become law (HR, S, HJRES,
# SJRES). Files that are already there are skipped, so the cell can be re-run after an interruption.

# %%
import time
import urllib.request
import zipfile

BILL_TYPES = ("hr", "s", "hres", "sres", "hjres", "sjres", "hconres", "sconres")

def download_bulk(congress: int, bill_type: str) -> int:
    """Download and unzip BILLSTATUS-<congress>-<type>.zip; returns the number of XML files."""
    folder = REPO / "data" / "billstatus_bulk" / str(congress) / bill_type
    if folder.is_dir() and any(folder.rglob("*.xml")):
        return sum(1 for _ in folder.rglob("*.xml"))
    folder.mkdir(parents=True, exist_ok=True)
    url = f"https://www.govinfo.gov/bulkdata/BILLSTATUS/{congress}/{bill_type}/BILLSTATUS-{congress}-{bill_type}.zip"
    zpath = folder.parent / f"{bill_type}.zip"
    for attempt in range(3):
        try:
            urllib.request.urlretrieve(url, zpath)
            break
        except Exception as e:                     # transient network errors: retry
            if attempt == 2:
                print(f"  failed {congress}/{bill_type}: {e}")
                return 0
            time.sleep(5)
    with zipfile.ZipFile(zpath) as z:
        z.extractall(folder)
    zpath.unlink()
    return sum(1 for _ in folder.rglob("*.xml"))

if DO_BULK_DOWNLOAD:
    for c in CONG:
        n = {t: download_bulk(c, t) for t in BILL_TYPES}
        print(f"Congress {c}: {sum(n.values()):,} XML files ({', '.join(f'{t} {k:,}' for t, k in n.items())})")

# %% [markdown]
# ## 3. Step 2: legislators and committees (Congress.gov API)
#
# The bulk files describe bills. Who served in which Congress, their party over time, and the committee list
# come from the Congress.gov API. Get a free key at <https://api.congress.gov/sign-up/> and add it as a Colab
# secret named `CONGRESS_API_KEY` (key icon in the left sidebar). The script keeps under the 5,000 calls/hour
# limit by itself and skips files it already has.
#
# Phases: `congresses`, `members` and `committees` are the per-Congress lists (a few calls per Congress);
# `member_details` (about 2,000 calls, one per legislator) gives party history and terms, which the models need;
# `committee_details` gives committee name history.

# %%
if DO_API_FETCH:
    key = os.environ.get("CONGRESS_API_KEY", "")
    if IN_COLAB and not key:
        from google.colab import userdata
        key = userdata.get("CONGRESS_API_KEY")
    assert key, "add your Congress.gov API key as the Colab secret CONGRESS_API_KEY (or set the environment variable)"
    env = dict(os.environ, CONGRESS_API_KEY=key)
    cmd = [sys.executable, str(REPO / "data_processing" / "fetch_congress.py"), "--congresses", *map(str, CONG),
           "--phases", "congresses", "members", "committees", "member_details", "committee_details"]
    subprocess.run(cmd, env=env, check=True)

# %% [markdown]
# ## 4. Step 3: ETL with Spark
#
# `data_processing/parsers.py` parses every XML file once into a staging table (one nested row per bill), then
# derives the 11 bill tables from it, and reads the API JSON for the 10 legislator and committee tables. Each
# table is written as Parquet, partitioned by Congress. PySpark needs Java 17, which this cell installs on Colab.
#
# Cleaning happens here and in the models' data loader: withdrawn cosponsorships are flagged, legislators are
# described as they were in each Congress, and fields written after introduction (subjects, summaries, later
# text versions) are kept in their own tables so the models can leave them out.

# %%
if DO_ETL:
    if IN_COLAB:
        subprocess.run(["apt-get", "-qq", "install", "-y", "openjdk-17-jre-headless"], check=True, stdout=subprocess.DEVNULL)
        os.environ["JAVA_HOME"] = "/usr/lib/jvm/java-17-openjdk-amd64"
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "pyspark>=4.0,<4.1", "defusedxml>=0.7"], check=True)
    have_api = any((REPO / "data" / "congress_api").rglob("*.json"))
    tables = ["all"] if have_api else ["billstatus"]
    if not have_api:
        print("No API files found: building the 11 bill tables only (run step 2 for the other 10).")
    mem = "6g" if IN_COLAB else "8g"                # Colab's standard runtime has ~12 GB of RAM
    cmd = [sys.executable, str(REPO / "data_processing" / "parsers.py"), "--table", *tables,
           "--congresses", *map(str, CONG), "--out", str(OUT), "--driver-memory", mem]
    subprocess.run(cmd, check=True)

# %% [markdown]
# ## 5. Step 4: check the tables
#
# Row counts per table and Congress. If the repository's own copy of `data/parsed/` is present, the last column
# compares against it (the rebuilt counts should match for the Congresses you rebuilt).

# %%
import pandas as pd
import pyarrow.parquet as pq

def counts(root: Path) -> pd.DataFrame:
    """Rows per table and Congress, read from the Parquet footers (no data is loaded)."""
    rows = []
    for d in sorted(root.glob("*.parquet")):
        parts = sorted(d.glob("congress=*"))
        if parts:
            for part in parts:
                c = int(part.name.split("=")[1])
                if c in CONG:
                    n = sum(pq.ParquetFile(f).metadata.num_rows for f in part.glob("*.parquet"))
                    rows.append(dict(table=d.stem, congress=c, rows=n))
        else:
            n = sum(pq.ParquetFile(f).metadata.num_rows for f in d.rglob("*.parquet"))
            rows.append(dict(table=d.stem, congress=None, rows=n))
    df = pd.DataFrame(rows)
    if len(df):
        df["congress"] = df["congress"].astype("Int64")
    return df

new = counts(OUT)
if len(new):
    ref_root = REPO / "data" / ("parsed_repo" if (REPO / "data" / "parsed_repo").exists() else "parsed")
    if ref_root.resolve() != OUT.resolve() and ref_root.exists():
        ref = counts(ref_root).rename(columns={"rows": "repository copy"})
        new = new.merge(ref, on=["table", "congress"], how="left")
    pd.set_option("display.max_rows", 300)
    print(new.to_string(index=False))
else:
    print(f"no tables in {OUT} yet")

# %% [markdown]
# ## 6. Optional: upload to BigQuery
#
# Notebooks 02 and 03 can read the tables from BigQuery instead of the repository (`DATA_SOURCE = "bigquery"`).
# This cell loads every table in `OUT` into `BQ_PROJECT.BQ_DATASET` (set them in the setup cell), one BigQuery
# table per Parquet table, replacing existing ones.

# %%
if DO_BIGQUERY_UPLOAD:
    assert BQ_PROJECT and BQ_DATASET, "set BQ_PROJECT and BQ_DATASET in the setup cell"
    if IN_COLAB:
        from google.colab import auth
        auth.authenticate_user()
    sys.path.insert(0, str(REPO / "data_processing"))
    from bigquery_io import upload_tables
    upload_tables(BQ_PROJECT, BQ_DATASET, OUT)

# %% [markdown]
# ## Use the rebuilt tables
#
# - **Drive:** in notebooks 02 and 03, set `DATA_SOURCE = "drive"` and `DRIVE_DATA` to the folder you wrote here.
# - **BigQuery:** set `DATA_SOURCE = "bigquery"` and the project and dataset.
# - **Locally:** copy the tables into `<repo>/data/parsed/`.
