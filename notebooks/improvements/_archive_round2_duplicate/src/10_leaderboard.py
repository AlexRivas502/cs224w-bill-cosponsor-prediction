# %% [markdown]
# # 10 Leaderboard: every baseline and improvement, one table per task
#
# **Expected runtime:** under 1 minute (reads small CSV and JSON files; no training, no corpus).
#
# **What it is.** `improvements.leaderboard` discovers every `results/<slug>/results.csv`, the cached baselines and
# `results/registry.json` (labels, rounds, idea ids, status, adoption flags), and builds one table per task:
# best heuristic, PairMLP, G1, G2, G3, TabGBDT (t2), then the active improvements by round and idea. Round-2
# adoption flags are read from the decision files of notebooks 06-09 (verdict.json, selection.json, recipe.json);
# a missing file is skipped with a note. Later rounds reuse the module unchanged and only append slugs to the
# registry.
#
# **Protocol.** Fold 117, t0 = 0; t1 "+stream" (a heuristic without a stream run falls back to "plain", marked),
# t2 "plain". Mean +- sd over seeds and the 95% t interval on test. Deltas are shown against the best learned
# baseline and against the current reference (best val mean among the learned baselines and the improvements
# adopted in earlier rounds: lineage_g3 for t1, R-GCN for t2).
#
# **Selection rule.** Nothing is selected here. Validation 116 decides (in the notebooks that wrote the files);
# test 117 is reported only. Adoption = val gain vs the reference of the round > `config.D_TOL`, plus the 115 guard
# for round-2 picks. Fold-116 rows (the 115 guard) never enter the tables.

# %%
import sys
from pathlib import Path

import pandas as pd

for _p in [Path.cwd().resolve(), *Path.cwd().resolve().parents]:     # make `import baselines` work from any folder
    if (_p / "baselines" / "__init__.py").exists():
        sys.path.insert(0, str(_p)); break
    if (_p / "notebooks" / "baselines" / "__init__.py").exists():
        sys.path.insert(0, str(_p / "notebooks")); break

from baselines import config, report
import improvements.leaderboard as LB

pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 30)
pd.set_option("display.max_colwidth", 80)

# %%
INCLUDE_SUPERSEDED = False        # True = also show the round-2 pilots (rank_map) and hidden 115-guard rows
WRITE = True                      # write results/LEADERBOARD.md

# %% [markdown]
# ## 1. Build

# %%
LBD = LB.build(include_superseded=INCLUDE_SUPERSEDED, write=WRITE, log=None)
report.show(LBD["sources"].set_index("source"), "sources (rows per file):")
for n in LBD["notes"]:
    print(f"note: {n}")

# %% [markdown]
# ## 2. Checks
# Each check raises if it fails (the guards inside `build` already raise on a fold-118 row or a test row off
# Congress 117); unregistered slugs and unequal seed counts are warnings.

# %%
CHK = LBD["checks"]
assert (CHK.fold118_rows == 0).all(), "fold-118 rows"
for t in ("t1", "t2"):
    num = LBD["numeric"][t]
    assert not num.empty, f"{t}: empty table"
    assert num.reference.sum() == 1 and num.best_baseline.sum() == 1 and num.best_now.sum() == 1
print(f"no fold-118 rows; every test row is on Congress 117 (guarded in build for {len(CHK)} files)")
print(f"fold-116 rows excluded from the tables: {LBD['fold116_excluded']}")
unreg = LBD["footnotes"]["unregistered"]
print("every discovered slug is registered" if not unreg else f"WARNING: unregistered slugs {unreg}")
seed_w = [w for w in LBD["warnings"] if "seeds" in w]
print("every improvement row has equal val and test seed counts" if not seed_w else "WARNING:\n  " + "\n  ".join(seed_w))

# %% [markdown]
# ## 3. Cosponsor prediction (t1, Recall@20)

# %%
print(LBD["headline"]["t1"])
report.show(LBD["t1"].set_index("Model"))

# %% [markdown]
# ## 4. Bill advancement (t2, AUROC)

# %%
print(LBD["headline"]["t2"])
report.show(LBD["t2"].set_index("Model"))

# %% [markdown]
# ## 5. Selection notes and footnotes
# The 115-guard results of the round-2 picks (fold-116 rows, not in the tables) and the entries left out.

# %%
for line in LBD["selection_notes"] or ["no selection.json / recipe.json yet"]:
    print(line)
fn = LBD["footnotes"]
print(f"superseded (excluded unless INCLUDE_SUPERSEDED): {fn['superseded'] or 'none'}")
print(f"hidden: {sorted(set(fn['hidden'])) or 'none'}")
print(f"D_TOL: {config.D_TOL}; test 117 is reported only and never used for selection")
print(f"wrote {LBD['path']}" if LBD["path"] else "not written (WRITE = False)")
