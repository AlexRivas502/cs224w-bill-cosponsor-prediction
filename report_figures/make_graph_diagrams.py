import json
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
C = json.loads((Path(__file__).parent / "graph_counts_117.json").read_text())   # counts of the Congress-117 graph
N, E = C["nodes"], C["edges"]
BLUE, ORANGE, AQUA, GRAY, VIOLET, INK, INK2, GREEN = "#2a78d6", "#eb6834", "#1baf7a", "#7d7b76", "#7b2fd0", "#0b0b0b", "#52514e", "#137a56"
W, H = 1.35, 0.72                      # box half-width / half-height
POS = {"leg": (1.5, 1.6), "hbill": (5.0, 5.0), "comm": (9.0, 5.0), "tbill": (9.0, 1.6)}
NODE = {"leg": ("Legislators", f"{N['leg']:,}", BLUE),
        "hbill": ("History bills", f"{N['hbill']:,}\nCongresses 114-116", GRAY),
        "comm": ("Committees", f"{N['comm']:,}", ORANGE),
        "tbill": ("Target bills", f"{N['tbill']:,}\nCongress 117", AQUA)}

def edge_point(a, b, pad=0.08):
    """Point where the segment from box a's centre towards b's centre leaves box a."""
    (x1, y1), (x2, y2) = POS[a], POS[b]
    dx, dy = x2 - x1, y2 - y1
    t = min((W + pad) / abs(dx) if dx else 1e9, (H + pad) / abs(dy) if dy else 1e9)
    return x1 + t * dx, y1 + t * dy

def arrow(ax, a, b, both, color, lw):
    p = FancyArrowPatch(edge_point(a, b), edge_point(b, a), arrowstyle="<|-|>" if both else "-|>",
                        mutation_scale=17, lw=lw, color=color, zorder=2)
    ax.add_patch(p)

def label(ax, x, y, text, color=INK2, weight="normal", ha="center"):
    ax.text(x, y, text, ha=ha, va="center", fontsize=9, color=color, weight=weight, linespacing=1.4,
            bbox=dict(fc="white", ec="none", pad=2, alpha=0.95), zorder=3)

def node(ax, k):
    name, sub, col = NODE[k]
    x, y = POS[k]
    ax.add_patch(FancyBboxPatch((x - W, y - H), 2 * W, 2 * H, boxstyle="round,pad=0,rounding_size=0.22",
                                fc=col, ec="white", lw=2, zorder=4))
    ax.text(x, y + 0.25, name, ha="center", va="center", fontsize=11.5, color="white", weight="bold", zorder=5)
    ax.text(x, y - 0.22, sub, ha="center", va="center", fontsize=8.6, color="white", zorder=5, linespacing=1.3)

def draw(lineage: bool, path: Path):
    fig, ax = plt.subplots(figsize=(10.5, 7.2))
    ax.set_xlim(-0.1, 10.6); ax.set_ylim(0.45, 7.4); ax.axis("off"); ax.set_aspect("equal")
    arrow(ax, "leg", "hbill", True, INK2, 2.2)
    arrow(ax, "hbill", "comm", True, INK2, 2.2)
    arrow(ax, "leg", "tbill", False, AQUA, 2.2)
    arrow(ax, "comm", "tbill", False, AQUA, 2.2)
    label(ax, 1.55, 3.75, f"sponsored  {E['leg__sponsors__hbill']:,}\noriginal cosponsor  {E['leg__cosp_orig__hbill']:,}\n"
                          f"later cosponsor  {E['leg__cosp_later__hbill']:,}")
    label(ax, 7.0, 5.95, f"referred to\n{E['hbill__referred__comm']:,}")
    label(ax, 5.25, 1.02, f"sponsor  {E['leg__sponsors_t__tbill']:,}     cosponsors by day 0  {E['leg__cosp_t__tbill']:,}", color=GREEN)
    label(ax, 10.05, 3.3, f"referred to\n{E['comm__referred_t__tbill']:,}", color=GREEN)
    if lineage:
        arrow(ax, "hbill", "tbill", False, VIOLET, 3.6)
        label(ax, 6.0, 2.85, f"precedes (lineage)\n{C['lineage_edges']:,} edges into\n"
                              f"{C['target_bills_with_predecessor']:,} target bills", color=VIOLET, weight="bold")
    for k in NODE:
        node(ax, k)
    title = "The graph for target Congress 117, with lineage edges" if lineage else "The graph for target Congress 117"
    sub = ("New: each target bill also receives edges from its own earlier versions (same chamber, previous 3\n"
           "Congresses, similar or identical introduced title). Like every target edge, they point into the new bill only."
           if lineage else
           "History bills (the 3 previous Congresses) have edges in both directions. Target bills only receive edges\n"
           "dated on or before their cutoff (day 0), so they cannot see each other or the future. Labels are never edges.")
    ax.text(0.0, 7.3, title, fontsize=13.5, weight="bold", color=INK, va="top")
    ax.text(0.0, 6.82, sub, fontsize=9.2, color=INK2, va="top", linespacing=1.45)
    handles = [Line2D([], [], color=INK2, lw=2.2, label="history edge (both directions)"),
               Line2D([], [], color=AQUA, lw=2.2, label="edge into target bills only")]
    if lineage:
        handles.append(Line2D([], [], color=VIOLET, lw=3.6, label="new lineage edge"))
    ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, -0.02), ncol=len(handles), frameon=False, fontsize=9)
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)

out = Path(__file__).parent
draw(False, out / "fig_graph_baseline.png")
draw(True, out / "fig_graph_lineage.png")
print("ok")
