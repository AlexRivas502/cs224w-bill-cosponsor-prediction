"""Committee report rate and gradient-boosted trees on Kumo notebook 04's development label
(any action text containing 'reported', case-insensitive, within 180 days), everything else as in our pipeline."""
import sys, json
import numpy as np, pandas as pd
sys.path.insert(0, sys.argv[1])
from baselines import data, config
from baselines.models import heuristics
from baselines.evaluate import auroc

orig = data.build_advancement_labels
def dev_labels(load, bills, window=data.ADV_WINDOW_DAYS):
    b = orig(load, bills, window)
    a = load("bill_actions", ("bill_id", "action_date", "action_type", "text", "congress"))
    rep = a[a.text.str.contains("reported", case=False, na=False)]
    first = b["bill_id"].map(rep.groupby("bill_id")["action_date"].min())
    b["label"] = ((first - b["introduced_date"]).dt.days <= window).astype(int)   # notebook 04: date <= intro + 180
    return b
data.build_advancement_labels = dev_labels

cfg = config.RunConfig(); cfg.cache_dir = "/tmp/devlabel/cache"
corpus = data.load_corpus(cfg)
for c in (117, 118):
    r = data.t2_rows(corpus, [c]); print(c, "bills", len(r), "positives", int(r.y.sum()), f"rate {r.y.mean():.4f}")
out = []
for c in (117, 118):
    for r in heuristics.t2_reference_results(corpus, c):
        out.append((c, r.role, r.model, auroc(r.scores, r.rows.y.to_numpy())))
    for seed in range(3):
        for r in heuristics.t2_tabular_results(corpus, c, seed=seed):
            out.append((c, r.role, r.model, auroc(r.scores, r.rows.y.to_numpy())))
df = pd.DataFrame(out, columns=["fold", "role", "model", "auroc"])
print(df.groupby(["fold", "role", "model"]).auroc.agg(["mean", "std", "count"]).round(4).to_string())
df.to_csv("/tmp/devlabel/results.csv", index=False)
