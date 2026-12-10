"""Statistics and charts of the data exploration notebook (CS224W - 02 Data Exploration.ipynb).

Every chart in the notebook is one pair of functions here: a statistic (returns a DataFrame or dict computed
from the parsed tables) and a `plot_*` function (returns a matplotlib Figure). The data comes from the
`baselines` package (`baselines.data.load_corpus`), so labels, censoring and point-in-time definitions are the
ones the models use. The computations are ported from the split study (tools/split_notebook/cells/) and from
the lineage module (src/improvements/lineage_memory.py).

Section D (what led to the improvements) only reads the training Congresses 109-115, and its title TF-IDF is
fitted on Congresses <= 115: everything it shows could have been known without looking at validation or test.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib

if "ipykernel" not in sys.modules and "google.colab" not in sys.modules:
    matplotlib.use("Agg")                     # headless runs (no notebook kernel): render off-screen
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

from baselines import config as bconfig
from baselines import data as bdata

CONGRESSES = list(range(108, 119))
TRAIN = list(range(109, 116))
H = 3                                          # history window of the graphs and of the lineage edges
ROLE = {108: "history only", **{k: "train" for k in TRAIN}, 116: "validation", 117: "test", 118: "locked test"}

# --- Style -------------------------------------------------------------------------------------------------------
BLUE, ORANGE, AQUA, YELLOW, VIOLET, RED = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#4a3aa7", "#e34948"
GRAY, LIGHT, INK, INK2 = "#9a9893", "#d3d1cb", "#0b0b0b", "#52514e"
ROLE_COLOR = {"history only": LIGHT, "train": BLUE, "validation": ORANGE, "test": AQUA, "locked test": VIOLET}


def style() -> None:
    """One small, consistent style for every chart (no seaborn)."""
    plt.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 110, "figure.facecolor": "white", "axes.facecolor": "white",
        "font.size": 9.5, "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left",
        "axes.labelsize": 9.5, "axes.labelcolor": INK2, "axes.edgecolor": LIGHT, "axes.linewidth": 0.8,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "axes.axisbelow": True,
        "grid.color": "#ecebe7", "grid.linewidth": 0.8, "xtick.color": INK2, "ytick.color": INK2,
        "xtick.labelsize": 8.5, "ytick.labelsize": 8.5, "legend.fontsize": 8.5, "legend.frameon": False,
        "lines.linewidth": 2.0, "lines.markersize": 5, "text.color": INK,
    })


style()


def _fig(w: float = 7.5, h: float = 3.4, ncols: int = 1):
    fig, ax = plt.subplots(1, ncols, figsize=(w, h), layout="constrained")
    return fig, ax


def _title(ax, title: str, subtitle: str | None = None) -> None:
    ax.set_title(title, pad=18 if subtitle else 6)
    if subtitle:
        ax.annotate(subtitle, xy=(0, 1), xycoords="axes fraction", xytext=(0, 4), textcoords="offset points",
                    fontsize=8.5, color=INK2, va="bottom")      # a fixed gap in points, whatever the chart height


def _pct(ax, axis: str = "y", decimals: int = 0) -> None:
    from matplotlib.ticker import PercentFormatter
    (ax.yaxis if axis == "y" else ax.xaxis).set_major_formatter(PercentFormatter(1.0, decimals=decimals))


def _role_legend(ax, roles=("history only", "train", "validation", "test", "locked test"), **kw) -> None:
    ax.legend(handles=[Patch(color=ROLE_COLOR[r], label=r) for r in roles], ncols=len(roles), **kw)


def _role_bands(ax, congresses) -> None:
    """Light background bands for validation / test / locked Congresses on a Congress x axis."""
    for k in congresses:
        r = ROLE.get(int(k))
        if r in ("validation", "test", "locked test"):
            ax.axvspan(k - 0.5, k + 0.5, color=ROLE_COLOR[r], alpha=0.12, lw=0)


def _wilson(k, n, z: float = 1.96):
    k, n = np.asarray(k, float), np.asarray(n, float)
    p = k / np.maximum(n, 1)
    d = 1 + z ** 2 / n
    c = (p + z ** 2 / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / d
    return c - h, c + h


def show(fig, dpi: int = 220) -> None:
    """Display a figure inline at twice the screen resolution (sharp on high-DPI screens) and close it; headless
    runs only close it."""
    if "ipykernel" in sys.modules:
        import io
        from IPython.display import Image, display
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight", facecolor="white")
        display(Image(data=buf.getvalue(), retina=True))
    plt.close(fig)


# --- Data ---------------------------------------------------------------------------------------------------------
def load(repo: Path, threads: int | None = None):
    """The baselines Corpus of the repository at `repo` (tables, labels, censoring flags, point-in-time pools).
    Its roster table is cached under data/cache/baselines/ after the first run."""
    cfg = bconfig.RunConfig(verbose=False, threads=threads or 4)
    return bdata.load_corpus(cfg, root=Path(repo))


def cache_dir(corpus) -> Path:
    d = Path(corpus.root) / "data" / "cache" / "exploration"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _lawcap_cosp(corpus) -> pd.DataFrame:
    c = corpus.cosp
    return c[c.law_capable & c.congress.isin(CONGRESSES)]


def _all_cosp(corpus) -> pd.DataFrame:
    """Active cosponsorships on bills of every type (resolutions included), Congresses 108-118: the population of
    the proposal's and the report's descriptive numbers (same-party share, repeat support, timing)."""
    c = corpus.cosp
    return c[c.congress.isin(CONGRESSES)]


# === A. The data at a glance =========================================================================================
def raw_counts(parsed: Path) -> pd.DataFrame:
    """Rows in the parsed tables before any filtering (Congresses 108-118), next to what the project keeps."""
    b = pd.read_parquet(Path(parsed) / "bills.parquet", columns=["bill_id", "bill_type", "congress"])
    c = pd.read_parquet(Path(parsed) / "bill_cosponsors.parquet", columns=["bill_id", "withdrawn_date", "congress"])
    for d in (b, c):
        d["congress"] = d["congress"].astype(int)
    b, c = b[b.congress.isin(CONGRESSES)], c[c.congress.isin(CONGRESSES)]
    law = set(b.bill_id[b.bill_type.str.upper().isin(["HR", "S", "HJRES", "SJRES"])])
    kept = c[c.withdrawn_date.isna() & c.bill_id.isin(law)]
    df = pd.DataFrame({"bills (all types)": b.groupby("congress").size(),
                       "law-capable bills (kept)": b[b.bill_id.isin(law)].groupby("congress").size(),
                       "cosponsorships (all)": c.groupby("congress").size(),
                       "active, on law-capable bills (kept)": kept.groupby("congress").size()}).loc[CONGRESSES]
    df.loc["total"] = df.sum()
    return df.astype(int)


def volume(corpus) -> pd.DataFrame:
    """Per Congress: law-capable bills, cosponsorships on them, and cosponsorships per bill."""
    b = corpus.BL.groupby("congress").size()
    c = _lawcap_cosp(corpus).groupby("congress").size()
    df = pd.DataFrame({"bills": b, "cosponsorships": c}).loc[CONGRESSES]
    df["cosp_per_bill"] = df.cosponsorships / df.bills
    df["role"] = [ROLE[k] for k in df.index]
    return df


def plot_volume(df: pd.DataFrame):
    fig, (a1, a2) = _fig(9.0, 3.3, 2)
    col = [ROLE_COLOR[r] for r in df.role]
    for ax, col_name, ttl, scale in ((a1, "bills", "Law-capable bills", 1e3), (a2, "cosponsorships", "Cosponsorships on them", 1e3)):
        ax.bar(df.index, df[col_name] / scale, color=col, width=0.8)
        ax.set_xticks(df.index)
        ax.set_xlabel("Congress")
        ax.set_ylabel("thousands")
        ax.grid(axis="x", visible=False)
        _title(ax, ttl)
    a1.set_title("Law-capable bills (HR, S, HJRES, SJRES)")
    _role_legend(fig, loc="outside lower center")
    fig.suptitle("Congresses 108-118 and their role in the split", x=0.01, ha="left", fontsize=11.5, fontweight="bold")
    return fig


# === B. What shaped the evaluation protocol ==========================================================================
def advancement_rate(corpus) -> pd.DataFrame:
    """Task-2 base rate per Congress (law-capable, uncensored bills reported within 180 days), overall and by
    chamber, with 95% Wilson intervals for the overall rate."""
    a = corpus.ADV[corpus.ADV.congress.isin(CONGRESSES)]
    g = a.groupby("congress").y.agg(["sum", "size"])
    lo, hi = _wilson(g["sum"], g["size"])
    df = pd.DataFrame({"bills": g["size"], "rate": g["sum"] / g["size"], "lo": lo, "hi": hi})
    for ch, name in (("House of Representatives", "house"), ("Senate", "senate")):
        df[name] = a[a.chamber == ch].groupby("congress").y.mean()
    return df


def plot_advancement_rate(df: pd.DataFrame):
    fig, ax = _fig(7.5, 3.4)
    _role_bands(ax, df.index)
    ax.plot(df.index, df.house, color=BLUE, marker="o", label="House bills")
    ax.plot(df.index, df.senate, color=ORANGE, marker="o", label="Senate bills")
    ax.errorbar(df.index, df.rate, yerr=[df.rate - df.lo, df.hi - df.rate], color=INK, marker="s", ms=4, lw=1.4,
                capsize=2.5, label="all bills (95% interval)")
    ax.set_xticks(df.index)
    ax.set_xlabel("Congress (shaded: validation 116, test 117, locked 118)")
    ax.set_ylabel("reported within 180 days")
    ax.set_ylim(0, 0.13)
    _pct(ax, decimals=0)
    ax.legend(loc="upper right", ncols=3)
    _title(ax, "Task 2 base rate changes from one Congress to the next",
           "Share of uncensored law-capable bills reported out of committee within 180 days")
    return fig


def _norm_titles(titles: pd.Series) -> pd.Series:
    return titles.str.lower().str.replace(r"\s+", " ", regex=True).str.strip().str.rstrip(".")


def random_split_leakage(corpus) -> pd.DataFrame:
    """Port of split-study checks C19-C20: for each evaluation unit, the share of evaluation bills linked to a
    bill in the training portion. Links ("twins") = `bill_related` links in both directions plus identical
    introduced titles (titles shared by more than 30 bills are generic and dropped). Random split = the study's
    70/15/15 draw of law-capable bills of 108-118 (seed 5), mean of its val and test units; by-Congress split =
    fold 117 (val 116 with train 108-115, test 117 with train 108-116)."""
    BL = corpus.BL
    F = corpus.bills[corpus.bills.law_capable & corpus.bills.congress.isin(CONGRESSES)][
        ["bill_id", "congress", "introduced_date"]].reset_index(drop=True)
    pos_of = pd.Series(F.index, index=F.bill_id)
    codes = corpus.billix.get_indexer(F.bill_id)
    ti = pd.DataFrame({"bill_id": F.bill_id, "norm": _norm_titles(corpus.titles.iloc[codes].reset_index(drop=True))})
    ti = ti[ti.norm != ""]
    ti = ti[ti.groupby("norm").bill_id.transform("size").between(2, 30)]
    tp = ti.merge(ti, on="norm", suffixes=("_a", "_b"))
    tp = tp[tp.bill_id_a != tp.bill_id_b][["bill_id_a", "bill_id_b"]]
    rl = corpus.load("bill_related", ("bill_id", "related_bill_id"))
    rl = rl[rl.bill_id.isin(pos_of.index) & rl.related_bill_id.isin(pos_of.index)]
    rel = pd.concat([rl.set_axis(["bill_id_a", "bill_id_b"], axis=1),
                     rl[["related_bill_id", "bill_id"]].set_axis(["bill_id_a", "bill_id_b"], axis=1)])
    tp = tp.assign(title=True)
    pairs = pd.concat([rel.assign(title=False), tp]).groupby(["bill_id_a", "bill_id_b"], as_index=False).title.max()
    pa, pb = pos_of[pairs.bill_id_a].to_numpy(), pos_of[pairs.bill_id_b].to_numpy()
    cong, day = F.congress.to_numpy(), F.introduced_date.to_numpy()
    ca, cb, da, db = cong[pa], cong[pb], day[pa], day[pb]
    same = ca == cb
    is_title = pairs.title.to_numpy()
    draw = np.random.default_rng(5).random(len(F))
    s5 = np.where(draw < 0.70, "train", np.where(draw < 0.85, "val", "test"))
    units = [("random split", "val", s5 == "train", s5 == "val"),
             ("random split", "test", s5 != "test", s5 == "test"),
             ("by Congress (fold 117)", "val", cong <= 115, cong == 116),
             ("by Congress (fold 117)", "test", cong <= 116, cong == 117)]
    conds = {"same-Congress twin introduced later": same & (db > da),
             "twin introduced in a later Congress": ~same & (cb > ca),
             "reintroduction from an earlier Congress": ~same & (cb < ca) & is_title}
    rows = []
    for split, role, tr, ev in units:
        sel = ev[pa] & tr[pb]
        row = dict(split=split, role=role, eval_bills=int(ev.sum()))
        for name, cnd in conds.items():
            hit = np.zeros(len(F), bool)
            hit[pa[sel & cnd]] = True
            row[name] = float(hit[ev].mean())
        hit = np.zeros(len(F), bool)
        hit[pa[sel & (conds["same-Congress twin introduced later"] | conds["twin introduced in a later Congress"])]] = True
        row["any later twin"] = float(hit[ev].mean())
        rows.append(row)
    df = pd.DataFrame(rows)
    return df.groupby("split", sort=False).mean(numeric_only=True)


def plot_random_split_leakage(df: pd.DataFrame):
    fig, ax = _fig(7.5, 3.4)
    cats = ["same-Congress twin introduced later", "twin introduced in a later Congress", "any later twin",
            "reintroduction from an earlier Congress"]
    labels = ["same-Congress twin\nintroduced later", "twin in a\nlater Congress", "either\n(future leak)",
              "reintroduction from an\nearlier Congress (legitimate)"]
    x = np.arange(len(cats))
    w = 0.38
    for i, (split, colr) in enumerate((("random split", RED), ("by Congress (fold 117)", BLUE))):
        v = df.loc[split, cats].to_numpy(float)
        bars = ax.bar(x + (i - 0.5) * w, v, w * 0.94, color=colr, label=split)
        for b_, val in zip(bars, v):
            ax.text(b_.get_x() + b_.get_width() / 2, val + 0.007, f"{val:.0%}", ha="center", fontsize=8, color=INK2)
    ax.set_xticks(x, labels)
    ax.grid(axis="x", visible=False)
    ax.set_ylabel("share of evaluation bills")
    _pct(ax)
    ax.legend(loc="upper left")
    _title(ax, "A random split puts the future in the training set",
           "Evaluation bills with a related or identically titled bill in the training portion")
    return fig


def censoring_by_month(corpus) -> tuple[pd.DataFrame, dict]:
    """Per month of the Congress (1-24, pooled over 108-118): share of law-capable bills whose 180-day (Task 2) or
    30-day (Task 1, t0 = 0) window runs past the end of the Congress. Plus the share of the last 20% of each
    Congress's introductions that is censored (the test slice of a within-Congress split)."""
    a = corpus.adv[corpus.adv.congress.isin(CONGRESSES)].copy()
    start = a.congress.map(bdata.congress_start)
    a["month"] = ((a.introduced_date.dt.year - start.dt.year) * 12 + a.introduced_date.dt.month).clip(1, 24)
    a["cens30"] = a.introduced_date + pd.Timedelta(days=bdata.WINDOW_DAYS) > a.congress.map(bdata.congress_end)
    df = a.groupby("month").agg(bills=("bill_id", "size"), cens180=("censored", "mean"), cens30=("cens30", "mean"))
    q80 = a.groupby("congress").introduced_date.transform(lambda s: s.quantile(0.8))
    last = a[a.introduced_date >= q80]
    by_k = last.groupby("congress").censored.mean()
    info = dict(last20_cens180=float(by_k.mean()), last20_cens180_116_118=float(by_k.loc[[116, 117, 118]].mean()),
                last20_cens30=float(last.groupby("congress").cens30.mean().mean()),
                last20_start_month=float(a.loc[a.introduced_date >= q80].groupby("congress").month.min().median()),
                overall_cens180=float(a.censored.mean()), overall_cens30=float(a.cens30.mean()))
    return df, info


def plot_censoring_by_month(df: pd.DataFrame, info: dict):
    fig, ax = _fig(7.5, 3.5)
    n = df.bills / 1e3
    both = n * df.cens30
    t2 = n * (df.cens180 - df.cens30)
    ok = n - both - t2
    ax.bar(df.index, ok, 0.8, color=BLUE, label="both windows observable")
    ax.bar(df.index, t2, 0.8, bottom=ok, color=YELLOW, label="Task 2 (180 days) censored")
    ax.bar(df.index, both, 0.8, bottom=ok + t2, color=RED, label="both censored (30 days too)")
    m0 = info["last20_start_month"]
    ax.annotate("", xy=(24.4, n.max() * 1.02), xytext=(m0 - 0.4, n.max() * 1.02),
                arrowprops=dict(arrowstyle="<->", color=INK2, lw=1))
    ax.text((m0 + 24.4) / 2, n.max() * 1.06, f"last 20% of introductions\n(the test slice of a within-Congress split):\n"
                                           f"{info['last20_cens180_116_118']:.0%} censored for Task 2 in 116-118",
            ha="center", va="bottom", fontsize=8, color=INK2)
    ax.set_xticks(range(1, 25))
    ax.set_xlim(0.4, 24.6)
    ax.set_ylim(0, n.max() * 1.45)
    ax.grid(axis="x", visible=False)
    ax.set_xlabel("month of the Congress in which the bill was introduced")
    ax.set_ylabel("law-capable bills (thousands,\npooled over 108-118)")
    ax.legend(loc="upper left")
    _title(ax, "Bills introduced late never get an observable outcome",
           f"Overall {info['overall_cens180']:.0%} of bills are censored for Task 2 and {info['overall_cens30']:.0%} for Task 1 (t0 = 0)")
    return fig


def _active(corpus) -> pd.DataFrame:
    """(congress, leg) pairs of every legislator who sponsored or cosponsored any bill in a Congress."""
    CD, B = corpus.CD, corpus.bills
    sp = corpus.leg_index.get_indexer(B.sponsor_bioguide_id.fillna("?"))
    act = pd.concat([pd.DataFrame({"congress": CD["cong"], "leg": CD["leg"]}),
                     pd.DataFrame({"congress": B.congress.to_numpy(), "leg": sp})])
    return act[(act.leg >= 0) & act.congress.isin(CONGRESSES)].drop_duplicates()


def new_legislators(corpus) -> pd.DataFrame:
    """Per Congress 109-118: share of active legislators with no sponsorship or cosponsorship in any earlier
    Congress (from 108), and the share of the Congress's cosponsorships (law-capable bills) they make."""
    act = _active(corpus)
    first = act.groupby("leg").congress.min()
    CD = corpus.CD
    m = np.isin(CD["cong"], CONGRESSES) & (CD["leg"] >= 0) & corpus.bills.law_capable.to_numpy()[CD["bill"]]
    c = pd.DataFrame({"congress": CD["cong"][m], "leg": CD["leg"][m]})
    c["new"] = c.leg.map(first).to_numpy() == c.congress.to_numpy()
    act["new"] = act.leg.map(first).to_numpy() == act.congress.to_numpy()
    df = pd.DataFrame({"legislators": act.groupby("congress").size(),
                       "new_share": act.groupby("congress").new.mean(),
                       "new_cosp_share": c.groupby("congress").new.mean()}).loc[CONGRESSES[1:]]
    return df


def plot_new_legislators(df: pd.DataFrame):
    fig, ax = _fig(7.5, 3.3)
    _role_bands(ax, df.index)
    ax.plot(df.index, df.new_share, color=BLUE, marker="o", label="legislators who are new")
    ax.plot(df.index, df.new_cosp_share, color=ORANGE, marker="o", label="cosponsorships made by new legislators")
    ax.set_xticks(df.index)
    ax.set_xlabel("Congress (new = no sponsorship or cosponsorship in any earlier Congress)")
    ax.set_ylim(0, 0.25)
    _pct(ax)
    ax.legend(loc="upper left", ncols=2)
    _title(ax, "Every Congress brings new legislators the model has never seen",
           "Share of active legislators, and of their Congress's cosponsorships, from members new to the data")
    return fig


# === C. What shaped the baselines ====================================================================================
def party_and_repeat(corpus) -> pd.DataFrame:
    """Per Congress (bills of every type): share of cosponsorships where the cosponsor has the sponsor's party, and
    share made by someone who had already cosponsored a bill of the same sponsor on an earlier date of the same
    Congress (repeat support)."""
    c = _all_cosp(corpus)[["congress", "bioguide_id", "party", "sponsor_bioguide_id", "sponsor_party",
                              "sponsorship_date"]].dropna(subset=["sponsor_bioguide_id", "sponsorship_date"])
    c = c.assign(same_party=c.party == c.sponsor_party)
    first = c.groupby(["congress", "sponsor_bioguide_id", "bioguide_id"]).sponsorship_date.transform("min")
    c = c.assign(repeat=c.sponsorship_date > first)
    df = c.groupby("congress").agg(cosponsorships=("party", "size"), same_party=("same_party", "mean"),
                                   repeat=("repeat", "mean"))
    df.attrs["pooled"] = dict(same_party=float(c.same_party.mean()), repeat=float(c.repeat.mean()))
    return df


def plot_party_and_repeat(df: pd.DataFrame):
    fig, ax = _fig(7.5, 3.3)
    p = df.attrs.get("pooled", {})
    ax.plot(df.index, df.same_party, color=BLUE, marker="o",
            label=f"cosponsor has the sponsor's party (all: {p.get('same_party', np.nan):.1%})")
    ax.plot(df.index, df.repeat, color=ORANGE, marker="o",
            label=f"cosponsor already backed this sponsor earlier in the Congress (all: {p.get('repeat', np.nan):.1%})")
    ax.set_xticks(df.index)
    ax.set_xlabel("Congress")
    ax.set_ylim(0, 1)
    _pct(ax)
    ax.legend(loc="lower left")
    _title(ax, "Support follows party lines and repeats", "Share of cosponsorships (bills of every type)")
    return fig


def cosponsor_timing(corpus, max_day: int = 180) -> tuple[pd.Series, dict]:
    """Cumulative share of cosponsorships (bills of every type, 108-118) by days since introduction. Original
    cosponsors (flagged original or signed on day 0) count as day 0."""
    c = _all_cosp(corpus)
    lag = c.lag_days.to_numpy(float)
    orig = c.is_original.fillna(False).astype(bool).to_numpy() | (lag <= 0)
    lag = np.where(orig, 0, lag)
    lag = lag[~np.isnan(lag)]
    cnt = np.bincount(np.minimum(lag, max_day + 1).astype(int), minlength=max_day + 2)
    cum = pd.Series(np.cumsum(cnt)[:max_day + 1] / len(lag), index=np.arange(max_day + 1), name="cum_share")
    info = {f"day{d}": float(cum[d]) for d in (0, 7, 14, 30, 60, 180)}
    return cum, info


def plot_cosponsor_timing(cum: pd.Series, info: dict):
    fig, ax = _fig(7.5, 3.3)
    ax.plot(cum.index, cum.values, color=BLUE)
    ax.axvspan(0, 30, color=ORANGE, alpha=0.10, lw=0)
    ax.text(15, 0.08, "Task 1 label window\n(days 1-30)", ha="center", fontsize=8, color=INK2)
    for d, dx, dy in ((0, 6, -0.06), (7, 6, -0.03), (30, 6, -0.04), (180, -4, -0.07)):
        v = cum[d]
        ax.plot([d], [v], "o", color=INK, ms=5)
        ax.annotate(f"day {d}: {v:.1%}", (d, v), xytext=(d + dx, v + dy), fontsize=8, color=INK,
                    ha="right" if dx < 0 else "left")
    ax.set_xlim(-3, cum.index.max() + 2)
    ax.set_ylim(0, 1)
    ax.set_xlabel("days since introduction")
    ax.set_ylabel("cumulative share of cosponsorships")
    _pct(ax)
    _title(ax, "Most support arrives on day 0 or within the first month",
           "Cosponsorships on bills of every type, 108-118 (original cosponsors count as day 0)")
    return fig


def activity_distribution(corpus) -> tuple[pd.Series, pd.Series, dict]:
    """How uneven activity is on both sides of the cosponsor graph: cosponsorships per legislator and Congress
    (bills of every type) and cosponsors per law-capable bill (108-118)."""
    c = _all_cosp(corpus)
    leg = c.groupby(["congress", "bioguide_id"]).size()
    lc = c[c.law_capable].groupby("bill_id").size()
    deg = lc.reindex(corpus.BL.bill_id).fillna(0).astype(int)
    v = np.sort(deg.to_numpy())[::-1]
    info = dict(leg_p10=float(leg.quantile(0.1)), leg_median=float(leg.median()), leg_p90=float(leg.quantile(0.9)),
                leg_max=int(leg.max()), bill_zero=float((deg == 0).mean()), bill_median=float(deg.median()),
                bill_p99=float(deg.quantile(0.99)), bill_max=int(deg.max()),
                bill_top10_share=float(v[:len(v) // 10].sum() / v.sum()))
    return leg, deg, info


def plot_activity_distribution(leg: pd.Series, deg: pd.Series, info: dict):
    fig, (a1, a2) = _fig(9.0, 3.4, 2)
    a1.hist(leg.to_numpy(), bins=np.arange(0, leg.max() + 50, 50), color=BLUE, edgecolor="white", linewidth=0.6)
    top = a1.get_ylim()[1] * 1.22                  # headroom so the labels sit above the bars
    a1.set_ylim(0, top)
    for q, lab, ha, y in (("leg_p10", "10th pct", "right", 0.97), ("leg_median", "median", "left", 0.97),
                          ("leg_p90", "90th pct", "left", 0.80)):
        a1.axvline(info[q], color=INK, lw=1, ls="--")
        a1.text(info[q] + (12 if ha == "left" else -12), top * y, f"{lab}\n{info[q]:.0f}", fontsize=7.5, color=INK2,
                va="top", ha=ha, bbox=dict(fc="white", ec="none", alpha=0.85, pad=1))
    a1.set_xlim(0, float(leg.quantile(0.998)))
    a1.text(0.98, 0.5, f"max {info['leg_max']:,}\n(axis cut at the\n99.8th percentile)", transform=a1.transAxes,
            ha="right", fontsize=7.5, color=INK2)
    a1.set_xlabel("cosponsorships by one legislator in one Congress")
    a1.set_ylabel("legislator-Congresses")
    _title(a1, "Legislators: some sign 4x more than others")
    d = deg[deg > 0].to_numpy()
    xs = np.unique(d)
    ccdf = 1 - np.searchsorted(np.sort(deg.to_numpy()), xs, side="left") / len(deg)
    a2.loglog(xs, ccdf, "o", color=ORANGE, ms=3)
    a2.set_xlabel("cosponsors of a law-capable bill (log scale)")
    a2.set_ylabel("share of bills with at least\nthis many (log scale)")
    a2.text(0.97, 0.95, f"{info['bill_zero']:.0%} of bills have no cosponsor\nmedian {info['bill_median']:.0f}, "
                        f"99th pct {info['bill_p99']:.0f}, max {info['bill_max']}\n"
                        f"top 10% of bills hold {info['bill_top10_share']:.0%}\nof all cosponsorships",
            transform=a2.transAxes, ha="right", va="top", fontsize=8, color=INK2)
    _title(a2, "Bills: a heavy tail")
    fig.suptitle("Activity is uneven on both sides of the cosponsor graph (108-118)", x=0.01, ha="left",
                 fontsize=11.5, fontweight="bold")
    return fig


def committee_report_rates(corpus, congresses=TRAIN, min_bills: int = 300) -> pd.DataFrame:
    """Task-2 report rate by first full-committee referral on day 0 (the committee of the eb_committee heuristic),
    over uncensored law-capable bills of the training Congresses; committees with >= min_bills bills."""
    from baselines.models.heuristics import first_referral_committee
    a = corpus.ADV[corpus.ADV.congress.isin(list(congresses))]
    comm = first_referral_committee(corpus, a.code.to_numpy(), 0)
    d = pd.DataFrame({"comm": comm, "y": a.y.to_numpy(), "chamber": a.chamber.to_numpy()})
    d = d[d.comm >= 0]
    g = d.groupby("comm").agg(bills=("y", "size"), rate=("y", "mean"), chamber=("chamber", "first"))
    g = g[g.bills >= min_bills]
    code = corpus.committees[g.index]
    bc = corpus.load("bill_committees", ("committee_code", "committee_name", "congress"))
    names = bc.sort_values("congress").drop_duplicates("committee_code", keep="last").set_index("committee_code").committee_name
    g.index = pd.Index(code, name="committee_code")
    g["name"] = names.reindex(g.index).fillna(pd.Series(g.index, index=g.index)).str.replace(" Committee", "", regex=False)
    g["chamber"] = np.where(g.index.str.startswith("s"), "Senate", "House")
    g.attrs["overall"] = float(a.y.mean())
    return g.sort_values("rate")


def plot_committee_report_rates(df: pd.DataFrame):
    fig, ax = _fig(7.5, 0.17 * len(df) + 1.3)
    colr = [BLUE if c == "House" else ORANGE for c in df.chamber]
    y = np.arange(len(df))
    ax.barh(y, df.rate, color=colr, height=0.75)
    ax.set_yticks(y, [f"{n} ({c[0]})" for n, c in zip(df.name, df.chamber)], fontsize=7.5)
    ax.axvline(df.attrs.get("overall", np.nan), color=INK, lw=1, ls="--")
    ax.text(df.attrs.get("overall", 0) + 0.003, -1.2, f"all bills {df.attrs.get('overall', np.nan):.1%}", fontsize=7.5)
    ax.set_ylim(-1.8, len(df) - 0.4)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("share of bills reported within 180 days (training Congresses 109-115)")
    _pct(ax, "x")
    ax.legend(handles=[Patch(color=BLUE, label="House committee"), Patch(color=ORANGE, label="Senate committee")],
              loc="lower right")
    _title(ax, "The committee a bill is referred to sets its odds",
           "Report rate by first committee of referral (committees with 300+ bills)")
    return fig


# === D. What led to the improvements (training Congresses only) =====================================================
BASE_CSV = Path(__file__).resolve().parents[1] / "baselines_results" / "reference_fold117_3seeds" / "results.csv"
DIAG_MODELS = [("party+pop", "plain", "party + popularity", "heuristic"),
               ("sponsor_hist", "plain", "sponsor history", "heuristic"),
               ("svd_r512_hl1", "plain", "learned embeddings (SVD)", "heuristic"),
               ("rw2hop", "stream", "2-hop random walk (+ current Congress)", "heuristic"),
               ("sponsor_hist", "stream", "sponsor history (+ current Congress)", "heuristic"),
               ("pair_mlp", "stream", "PairMLP (no message passing)", "pair"),
               ("hetero_sage", "stream", "G1 HeteroSAGE", "gnn"),
               ("rgcn", "stream", "G2 R-GCN", "gnn"),
               ("lightgcn", "stream", "G3 LightGCN-feat", "gnn")]


def diagnosis(path: Path = BASE_CSV) -> pd.DataFrame:
    """Saved Task-1 Recall@20 on validation Congress 116 (fold 117, t0 = 0): heuristics, PairMLP and the three
    GNNs; learned models have 3 seeds."""
    r = pd.read_csv(path)
    r = r[(r.task == "t1") & (r.role == "val") & (r.fold == 117) & (r.t0 == 0) & (r.metric == "Recall@20")]
    rows = []
    for model, prot, label, kind in DIAG_MODELS:
        v = r[(r.model == model) & (r.protocol == prot)].sort_values("seed")["value"].to_numpy()
        rows.append(dict(model=label, kind=kind, mean=float(v.mean()), seeds=list(np.round(v, 4)), n=len(v)))
    return pd.DataFrame(rows).set_index("model")


def plot_diagnosis(df: pd.DataFrame):
    fig, ax = _fig(8.0, 3.7)
    colr = {"heuristic": LIGHT, "pair": BLUE, "gnn": ORANGE}
    y = np.arange(len(df))[::-1]
    ax.barh(y, df["mean"], color=[colr[k] for k in df.kind], height=0.7)
    for yy, (name, r) in zip(y, df.iterrows()):
        if r.n > 1:
            ax.plot(r.seeds, [yy] * r.n, "o", color=INK, ms=3.5)
        ax.text(max([r["mean"], *r.seeds]) + 0.004, yy, f"{r['mean']:.3f}", va="center", fontsize=8, color=INK2)
    ax.set_yticks(y, df.index)
    ax.grid(axis="y", visible=False)
    pm = df.loc["PairMLP (no message passing)", "mean"]
    ax.axvline(pm, color=BLUE, lw=1, ls=":")
    gain = df[df.kind == "gnn"]["mean"] - pm
    ax.set_xlim(0, max(df["mean"]) * 1.12)
    ax.set_xlabel("Recall@20, validation Congress 116 (dots: 3 seeds)")
    fig.legend(handles=[Patch(color=LIGHT, label="heuristic"), Patch(color=BLUE, label="no message passing"),
                        Patch(color=ORANGE, label=f"GNN: {gain.min():+.3f} to {gain.max():+.3f} over PairMLP")],
               loc="outside lower center", ncols=3)
    _title(ax, "Message passing adds little over PairMLP", "Cosponsor prediction at introduction (t0 = 0), fold 117")
    return fig


# --- Lineage: history bill -> new bill, matched by introduced-title TF-IDF -------------------------------------------
def lineage_matches(corpus, congresses=TRAIN, fit_max: int = 115, K_lin: int = 3, tau: float = 0.5,
                    max_exact: int = 5, use_cache: bool = True) -> pd.DataFrame:
    """Lineage edges of the final model, for the law-capable bills of `congresses`: same chamber, candidates are
    all bills of the previous 3 Congresses, top K_lin by title cosine (>= tau) plus up to max_exact exact title
    matches, TF-IDF fitted on Congresses <= fit_max (lineage_memory.lineage_context / _similar). Also returns the
    degree-preserving shuffled control of lineage_memory.build_lineage(shuffle=True): each new bill keeps its
    number of edges, but the sources are drawn at random from the same-chamber history bills.
    One row per edge: k, dst (new bill code), src, src_shuf (history bill codes), sim, exact. Cached as Parquet."""
    import improvements.lineage_memory as LM
    key = f"lineage_{corpus.info['data_key']}_fit{fit_max}_K{K_lin}_tau{tau}_x{max_exact}_{min(congresses)}-{max(congresses)}.parquet"
    path = cache_dir(corpus) / key
    if use_cache and path.exists():
        return pd.read_parquet(path)
    ctx = LM._CTX[LM.lineage_context(corpus, fit_max)]
    B = corpus.bills
    chamber, cong = B.chamber.to_numpy(), B.congress.to_numpy()
    day = B.introduced_date.to_numpy().astype("datetime64[D]").astype(np.int64)
    norm = ctx["norm"]
    out = []
    for k in congresses:
        tc = np.sort(corpus.BL.index[corpus.BL.congress == k].to_numpy())
        hc = np.flatnonzero(np.isin(cong, bdata.hist_window(k, H)))
        rng = np.random.default_rng(10_000 + k)
        for ch in pd.unique(chamber[tc]):
            ti, hi = tc[chamber[tc] == ch], hc[chamber[hc] == ch]
            if not len(ti) or not len(hi):
                continue
            rank = np.lexsort((-day[hi], -cong[hi]))
            d, s, v = LM._similar(ctx, ti, hi, K_lin, tau, max_exact, rank)
            dst, src = ti[d], hi[s]
            shuf = src.copy()
            order = np.argsort(d, kind="stable")
            bounds = np.flatnonzero(np.r_[True, np.diff(d[order]) != 0, True])
            for a, b in zip(bounds[:-1], bounds[1:]):
                e = order[a:b]
                shuf[e] = hi[rng.choice(len(hi), size=len(e), replace=False)]
            ex = (norm[dst] == norm[src]) & (norm[dst] != "")
            out.append(pd.DataFrame({"k": k, "dst": dst, "src": src, "src_shuf": shuf, "sim": v, "exact": ex}))
    df = pd.concat(out, ignore_index=True)
    df.to_parquet(path)
    return df


def reintroduction(corpus, lin: pd.DataFrame) -> pd.DataFrame:
    """Per training Congress: share of new law-capable bills with >= 1 predecessor (similar title, cosine >= 0.5,
    or identical title) and with an identical-title predecessor in the same chamber's previous 3 Congresses."""
    n = corpus.BL.groupby("congress").size()
    has = lin.groupby("k").dst.nunique()
    ex = lin[lin.exact].groupby("k").dst.nunique()
    ks = sorted(lin.k.unique())
    return pd.DataFrame({"bills": n.reindex(ks), "with_pred": (has / n).reindex(ks), "exact": (ex / n).reindex(ks)})


def plot_reintroduction(df: pd.DataFrame):
    fig, ax = _fig(7.5, 3.3)
    x = np.asarray(df.index)
    ax.bar(x - 0.2, df.with_pred, 0.38, color=BLUE, label="similar or identical title (cosine >= 0.5)")
    ax.bar(x + 0.2, df.exact, 0.38, color=AQUA, label="identical title")
    for xx, a, b in zip(x, df.with_pred, df.exact):
        ax.text(xx - 0.2, a + 0.01, f"{a:.0%}", ha="center", fontsize=7.5, color=INK2)
        ax.text(xx + 0.2, b + 0.01, f"{b:.0%}", ha="center", fontsize=7.5, color=INK2)
    ax.set_xticks(x)
    ax.grid(axis="x", visible=False)
    ax.set_xlabel("training Congress (109 has only one earlier Congress, 108)")
    ax.set_ylim(0, 0.8)
    _pct(ax)
    ax.legend(loc="upper left", ncols=2)
    _title(ax, "Many new bills are reintroductions",
           "Share of new bills with a predecessor among the same chamber's bills of the previous 3 Congresses")
    return fig


def _backer_keys(corpus, codes: np.ndarray) -> pd.DataFrame:
    """(code, leg) of the sponsor and every cosponsor (any date) of each bill code."""
    CD = corpus.CD
    m = (CD["leg"] >= 0) & np.isin(CD["bill"], codes)
    sp = corpus.leg_index.get_indexer(corpus.bills.sponsor_bioguide_id.iloc[codes].fillna("?"))
    df = pd.concat([pd.DataFrame({"code": CD["bill"][m], "leg": CD["leg"][m]}),
                    pd.DataFrame({"code": codes, "leg": sp})])
    return df[df.leg >= 0].drop_duplicates()


def backers_return(corpus, lin: pd.DataFrame) -> pd.DataFrame:
    """Per training Congress, over new law-capable bills with >= 1 predecessor and >= 1 cosponsor: share of their
    (eventual) cosponsorships made by someone who sponsored or cosponsored one of their predecessors, for the true
    lineage edges and for the shuffled control."""
    NL = corpus.NL
    CD = corpus.CD
    rows = []
    for k, g in lin.groupby("k"):
        dsts = np.unique(g.dst.to_numpy())
        m = (CD["leg"] >= 0) & np.isin(CD["bill"], dsts)
        cos = pd.DataFrame({"code": CD["bill"][m], "leg": CD["leg"][m]}).drop_duplicates()
        ckey = cos.code.to_numpy(np.int64) * NL + cos.leg.to_numpy(np.int64)
        row = dict(congress=int(k), bills=int(cos.code.nunique()), cosponsorships=len(cos))
        for col, name in (("src", "true"), ("src_shuf", "shuffled")):
            bk = _backer_keys(corpus, np.unique(g[col].to_numpy()))
            e = g[["dst", col]].rename(columns={col: "code"}).merge(bk, on="code")
            keys = np.unique(e.dst.to_numpy(np.int64) * NL + e.leg.to_numpy(np.int64))
            row[name] = float(np.isin(ckey, keys).mean())
        rows.append(row)
    return pd.DataFrame(rows).set_index("congress")


def plot_backers_return(df: pd.DataFrame):
    fig, ax = _fig(7.5, 3.3)
    x = np.asarray(df.index)
    ax.bar(x - 0.2, df["true"], 0.38, color=BLUE, label="its predecessors (lineage edges)")
    ax.bar(x + 0.2, df["shuffled"], 0.38, color=LIGHT, label="random same-chamber history bills (shuffled control)")
    for xx, a, b in zip(x, df["true"], df["shuffled"]):
        ax.text(xx - 0.2, a + 0.01, f"{a:.0%}", ha="center", fontsize=7.5, color=INK2)
        ax.text(xx + 0.2, b + 0.01, f"{b:.0%}", ha="center", fontsize=7.5, color=INK2)
    ax.set_xticks(x)
    ax.grid(axis="x", visible=False)
    ax.set_xlabel("training Congress")
    ax.set_ylim(0, max(0.7, float(df["true"].max()) + 0.12))
    _pct(ax)
    ax.legend(loc="upper left")
    _title(ax, "The predecessor's backers come back",
           "Share of a new bill's cosponsors who sponsored or cosponsored one of these bills")
    return fig


def predecessor_outcome(corpus, lin: pd.DataFrame) -> pd.DataFrame:
    """Task-2 rate (uncensored law-capable bills of the training Congresses in `lin`) by predecessor status: no
    predecessor, predecessors none of which was reported within 180 days, at least one reported predecessor.
    A history bill counts as reported if it is law-capable, uncensored and reported within 180 days."""
    adv = corpus.adv
    rep_codes = corpus.billix.get_indexer(adv.bill_id[(adv.label == 1) & ~adv.censored])
    reported = np.zeros(len(corpus.billix), bool)
    reported[rep_codes[rep_codes >= 0]] = True
    any_rep = pd.Series(reported[lin.src.to_numpy()]).groupby(lin.dst.to_numpy()).max()
    a = corpus.ADV[corpus.ADV.congress.isin(sorted(lin.k.unique()))]
    st = any_rep.reindex(a.code.to_numpy())
    group = np.where(st.isna(), "no predecessor", np.where(st.fillna(False).astype(bool),
                                                            "a predecessor was reported", "no predecessor was reported"))
    d = pd.DataFrame({"group": group, "y": a.y.to_numpy()})
    g = d.groupby("group").y.agg(["sum", "size"])
    lo, hi = _wilson(g["sum"], g["size"])
    out = pd.DataFrame({"bills": g["size"], "rate": g["sum"] / g["size"], "lo": lo, "hi": hi})
    return out.loc[["no predecessor", "no predecessor was reported", "a predecessor was reported"]]


def plot_predecessor_outcome(df: pd.DataFrame):
    fig, ax = _fig(7.0, 3.2)
    x = np.arange(len(df))
    ax.bar(x, df.rate, 0.6, color=[LIGHT, BLUE, ORANGE], yerr=[df.rate - df.lo, df.hi - df.rate],
           error_kw=dict(ecolor=INK, capsize=3, lw=1))
    for xx, (name, r) in zip(x, df.iterrows()):
        ax.annotate(f"{r.rate:.1%}\n({int(r.bills):,} bills)", xy=(xx, r.hi), xytext=(0, 4), textcoords="offset points",
                    ha="center", va="bottom", fontsize=8, color=INK2)
    ax.set_xticks(x, ["no predecessor", "predecessor(s),\nnone reported", "a predecessor\nwas reported"])
    ax.grid(axis="x", visible=False)
    ax.set_ylim(0, float(df.hi.max()) * 1.35)
    ax.set_ylabel("reported within 180 days")
    _pct(ax)
    _title(ax, "The predecessor's outcome carries over",
           "Task 2 rate of new bills by what happened to their predecessors (training Congresses 109-115)")
    return fig


def support_growth(corpus, congresses=TRAIN) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Training bills (law-capable, Congresses 109-115, whose day-60 falls inside the Congress): mean number of
    new cosponsors per window (0,7], (7,14], (14,30], (30,60]; and for each prefix day t in 0, 7, 14, 30 the share
    of bills that gain at least one new cosponsor in (t, t+30] (the label of a prefix-t training example)."""
    BL = corpus.BL[corpus.BL.congress.isin(list(congresses))]
    BL = BL[BL.introduced_date + pd.Timedelta(days=60) <= BL.congress.map(bdata.congress_end)]
    c = corpus.cosp
    c = c[c.bill_id.isin(BL.bill_id)]
    lag = c.lag_days.to_numpy(float)
    orig = c.is_original.fillna(False).astype(bool).to_numpy() | (lag <= 0)
    lag = np.where(orig, 0, lag)
    pos = pd.Index(BL.bill_id).get_indexer(c.bill_id)
    n = len(BL)
    win = []
    for a, b in ((0, 7), (7, 14), (14, 30), (30, 60)):
        m = (lag > a) & (lag <= b)
        win.append(dict(window=f"days {a + 1}-{b}", days=b - a, mean_new=m.sum() / n,
                        per_day=m.sum() / n / (b - a)))
    gain = []
    for t in (0, 7, 14, 30):
        m = (lag > t) & (lag <= t + 30)
        has = np.zeros(n, bool)
        has[pos[m]] = True
        gain.append(dict(prefix_day=t, window=f"({t}, {t + 30}]", share_gaining=float(has.mean()),
                         mean_new=float(m.sum() / n)))
    w = pd.DataFrame(win).set_index("window")
    w.attrs["bills"] = n
    return w, pd.DataFrame(gain).set_index("prefix_day")


def plot_support_growth(win: pd.DataFrame, gain: pd.DataFrame):
    fig, (a1, a2) = _fig(9.0, 3.3, 2)
    x = np.arange(len(win))
    a1.bar(x, win.mean_new, 0.6, color=BLUE)
    for xx, v in zip(x, win.mean_new):
        a1.text(xx, v + 0.01, f"{v:.2f}", ha="center", fontsize=8, color=INK2)
    a1.set_xticks(x, [f"{w}\n({d} days)" for w, d in zip(win.index, win.days)])
    a1.grid(axis="x", visible=False)
    a1.set_ylabel("new cosponsors per bill")
    _title(a1, "New cosponsors keep arriving")
    x = np.arange(len(gain))
    a2.bar(x, gain.share_gaining, 0.6, color=[BLUE, AQUA, AQUA, AQUA])
    for xx, v in zip(x, gain.share_gaining):
        a2.text(xx, v + 0.006, f"{v:.0%}", ha="center", fontsize=8, color=INK2)
    a2.set_xticks(x, [f"day {t}\n(days {t + 1}-{t + 30})" for t in gain.index])
    a2.grid(axis="x", visible=False)
    a2.set_ylabel("bills gaining >= 1 cosponsor")
    a2.set_ylim(0, float(gain.share_gaining.max()) * 1.3)
    a2.legend(handles=[Patch(color=BLUE, label="day 0: the evaluation prefix"),
                       Patch(color=AQUA, label="days 7, 14, 30: added in training")], loc="upper right")
    _pct(a2)
    _title(a2, "Bills still gaining in the next 30 days")
    fig.suptitle(f"Support keeps growing after the first week (training bills 109-115, n = {win.attrs.get('bills', 0):,})",
                 x=0.01, ha="left", fontsize=11.5, fontweight="bold")
    return fig
