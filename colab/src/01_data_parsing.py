# %% [markdown]
# # 01 · Data: from Congress.gov to Parquet tables
#
# This notebook builds the 21 Parquet tables the other notebooks read. Everything is stored in your Drive
# project folder, and every step checks Drive first: anything already there is skipped. If `data/parsed/` is
# already complete (it ships with the project), the notebook only checks it.
#
# | Step | Source | Stored in Drive |
# |---|---|---|
# | 1. Bill records | GovInfo BILLSTATUS bulk zips (one per Congress and bill type) | `data/raw/billstatus/<congress>/<type>.zip` |
# | 2. Legislators and committees | Congress.gov API (free key) | `data/congress_api/` |
# | 3. Tables | Spark ETL over steps 1 and 2 | `data/parsed/<table>.parquet/` |

# %% include _setup

# %%
# @title Options { display-mode: "form" }
CONGRESSES = "108-118"  # @param {type:"string"}
REBUILD_TABLES = False  # @param {type:"boolean"}

import json
import pandas as pd
import pyarrow.parquet as pq

def parse_congresses(s: str) -> list[int]:
    out = []
    for part in s.replace(",", " ").split():
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b or a) + 1))
    return sorted(set(out))

CONG = parse_congresses(CONGRESSES)
ZIPS = REPO / "data" / "raw" / "billstatus"
API = REPO / "data" / "congress_api"
TABLES = {  # table -> source (data_processing/parsers.py --list)
    **{t: "billstatus" for t in ("bills", "bill_cosponsors", "bill_committees", "bill_subjects", "bill_actions",
                                 "bill_recorded_votes", "bill_related", "bill_titles", "bill_summaries",
                                 "bill_text_versions", "bill_cbo_estimates")},
    **{t: "api" for t in ("congresses", "congress_sessions", "members", "member_terms", "committees",
                          "house_votes", "house_vote_members", "legislators", "member_party_history",
                          "committee_history")},
}
MANIFEST = PARSED / "_built.json"   # table -> Congresses built by this notebook

def tables_to_build() -> list[str]:
    if REBUILD_TABLES:
        return sorted(TABLES)
    built = json.loads(MANIFEST.read_text()) if MANIFEST.exists() else {}
    todo = []
    for t in sorted(TABLES):
        if not (PARSED / f"{t}.parquet").exists():
            todo.append(t)                              # missing
        elif t in built and not set(CONG) <= set(built[t]):
            todo.append(t)                              # built before, but for other Congresses
    return todo                                         # tables uploaded with the project count as complete

TODO = tables_to_build()
print(f"Congresses {CONG[0]}-{CONG[-1]} | tables to build: {TODO or 'none (all in Drive)'}")

# %% [markdown]
# ## 1. Bill records (GovInfo bulk files)
#
# One zip per Congress and bill type holds the full status of every bill: title, sponsor, cosponsors with the
# date they joined, committee referrals and actions. Only needed if a bill table is missing; zips already in
# Drive are skipped.

# %%
import time
import urllib.request

BILL_TYPES = ("hr", "s", "hres", "sres", "hjres", "sjres", "hconres", "sconres")

def fetch_zip(congress: int, bill_type: str) -> str:
    dest = ZIPS / str(congress) / f"{bill_type}.zip"
    if dest.exists() and dest.stat().st_size > 0:
        return "in Drive"
    dest.parent.mkdir(parents=True, exist_ok=True)
    url = f"https://www.govinfo.gov/bulkdata/BILLSTATUS/{congress}/{bill_type}/BILLSTATUS-{congress}-{bill_type}.zip"
    for attempt in range(3):
        try:
            urllib.request.urlretrieve(url, dest.with_suffix(".part"))
            dest.with_suffix(".part").rename(dest)
            return "downloaded"
        except Exception as e:
            if attempt == 2:
                return f"failed: {e}"
            time.sleep(5)

if any(TABLES[t] == "billstatus" for t in TODO):
    status = pd.DataFrame([dict(congress=c, type=t, status=fetch_zip(c, t)) for c in CONG for t in BILL_TYPES])
    print(status.groupby("status").size().to_string())
else:
    print("bill tables complete: no download needed")

# %% [markdown]
# ## 2. Legislators and committees (Congress.gov API)
#
# Who served in each Congress, their party over time, and the committee lists. Only needed if one of these
# tables is missing. It needs a free API key (<https://api.congress.gov/sign-up/>) stored as a Colab secret
# named `CONGRESS_API_KEY` (key icon in the left sidebar). The script skips files already in Drive and stays
# under the 5,000 calls/hour limit; a full fetch takes about an hour.

# %%
def api_missing() -> list[str]:
    need = [API / "congresses.json"]
    need += [API / kind / "by-congress" / f"{c}.json" for kind in ("members", "committees") for c in CONG]
    missing = [str(p.relative_to(API)) for p in need if not p.exists()]
    missing += [d + "/" for d in ("members/details", "committees/details") if not any((API / d).glob("*.json"))]
    return missing

if any(TABLES[t] == "api" for t in TODO):
    missing = api_missing()
    if not missing:
        print("API files: all in Drive")
    else:
        print(f"{len(missing)} API files missing (e.g. {missing[:3]}); fetching")
        key = os.environ.get("CONGRESS_API_KEY", "")
        if IN_COLAB and not key:
            from google.colab import userdata
            key = userdata.get("CONGRESS_API_KEY")
        assert key, "add the Colab secret CONGRESS_API_KEY"
        subprocess.run([sys.executable, str(REPO / "data_processing" / "fetch_congress.py"), "--out", str(API),
                        "--congresses", *map(str, CONG),
                        "--phases", "congresses", "members", "committees", "member_details", "committee_details"],
                       env=dict(os.environ, CONGRESS_API_KEY=key), check=True)
else:
    print("legislator and committee tables complete: no API calls needed")

# %% [markdown]
# ## 3. Build the missing tables (Spark ETL)
#
# Spark reads many small XML files, which is slow on Drive, so the zips are unpacked to the session's local
# disk first; only the finished tables are copied to Drive.

# %%
import shutil
import zipfile

if TODO:
    WORK = Path("/content/etl") if IN_COLAB else Path("/tmp/cs224w_etl")
    shutil.rmtree(WORK, ignore_errors=True)
    shutil.copytree(REPO / "data_processing", WORK / "data_processing")   # parsers.py reads <its folder>/../data
    for c in CONG:
        for z in sorted((ZIPS / str(c)).glob("*.zip")):
            with zipfile.ZipFile(z) as f:
                f.extractall(WORK / "data" / "billstatus_bulk" / str(c) / z.stem)
    if API.exists():
        shutil.copytree(API, WORK / "data" / "congress_api")
    if IN_COLAB:
        subprocess.run(["apt-get", "-qq", "install", "-y", "openjdk-17-jre-headless"], check=True, stdout=subprocess.DEVNULL)
        os.environ["JAVA_HOME"] = "/usr/lib/jvm/java-17-openjdk-amd64"
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "pyspark>=4.0,<4.1", "defusedxml>=0.7"], check=True)
    out = WORK / "parsed"
    subprocess.run([sys.executable, str(WORK / "data_processing" / "parsers.py"), "--table", *TODO,
                    "--congresses", *map(str, CONG), "--out", str(out), "--driver-memory", "6g"], check=True)
    built = json.loads(MANIFEST.read_text()) if MANIFEST.exists() else {}
    for t in TODO:                                    # copy each finished table to Drive
        src, dst = out / f"{t}.parquet", PARSED / f"{t}.parquet"
        if not src.exists():
            continue
        parts = list(src.glob("congress=*"))
        if parts:
            for p in parts:
                shutil.rmtree(dst / p.name, ignore_errors=True)
                shutil.copytree(p, dst / p.name)
        else:
            shutil.rmtree(dst, ignore_errors=True)
            shutil.copytree(src, dst)
        built[t] = sorted(set(built.get(t, [])) | set(CONG))
    PARSED.mkdir(parents=True, exist_ok=True)
    MANIFEST.write_text(json.dumps(built, indent=1))
    print(f"{len(TODO)} tables written to {PARSED}")

# %% [markdown]
# ## 4. Check
#
# Rows per table, read from the Parquet file footers.

# %%
def row_counts() -> pd.DataFrame:
    rows = []
    for t in sorted(TABLES):
        d = PARSED / f"{t}.parquet"
        parts = [p for p in d.glob("congress=*") if int(p.name.split("=")[1]) in CONG]
        files = [f for p in parts for f in p.glob("*.parquet")] if parts else list(d.rglob("*.parquet"))
        rows.append(dict(table=t, source=TABLES[t], congresses=len(parts) or "-",
                         rows=sum(pq.ParquetFile(f).metadata.num_rows for f in files)))
    return pd.DataFrame(rows)

print(row_counts().to_string(index=False))
