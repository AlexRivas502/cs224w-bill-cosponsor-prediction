# Kumo Relational notebook: preprocessing and leakage audit

These notes check whether `CS224W - 04 Kumo Relational.ipynb` builds the same tasks as our pipeline (`src/baselines/data.py`, `features.py`, `graphs.py`) and whether anything leaks or biases the reported numbers. Cell numbers are the 0-based cell indices of the notebook (the same numbering as the text dump in `/tmp/report_sources/kumo_notebook.txt`).

To check the claims I re-implemented Andrew's SQL rules in pandas on our `data/parsed` tables. The raw source is different but we confirmed the data is identical, and the re-implementation reproduces his numbers exactly (12,953 test bills and 1,033 positives in Congress 117), so the counts below should carry over to his database. No model was trained or run.

Risk levels: **serious** means the reported number is wrong, not comparable to ours, or the claim is false. **Moderate** means a methodological flaw that biases the numbers by an unknown but probably small amount. **Minor** means a small difference that should be fixed or disclosed.

| # | Check | Risk |
|---|---|---|
| 1 | Advancement label is not our label (2.8 times more positives) | **serious** |
| 2 | Committee referrals are not time-filtered (future information) | **serious** |
| 3 | "Fine-tuned" Kumo was never trained | **serious** |
| 4 | Reported numbers do not match the stored outputs | **serious** (for reporting) |
| 5 | Hop depth, context size and tables chosen on test Congress 117 | moderate |
| 6 | Other inputs (absolute date, `status`, 2-hop neighbours) | minor |
| 7 | Context set and cohort edges | minor |
| 8 | Confidence intervals are of a different kind than ours | minor |
| 9 | Cosponsor task: pool, pair feature, heuristic, sample | minor to moderate |
| 10 | Holdout 118 was already scored once (V1) | minor |

---

## 1. Advancement label and cohort

**What the notebook does (cell 31, repeated in cell 100).** Label = 1 if any action whose text contains "reported" (case-insensitive, any action type) is dated within 180 days of introduction. Cohort = HR, S, HJRES, SJRES bills with `introduced + 180 days <= last action date of that Congress`.

**Ours (`build_advancement_labels`, `data.py` lines 176-197).** Only `Committee` or `Calendars` actions, the word "Reported" (case-sensitive, word boundary), and **excluding "Ordered to be"**. Censored if `introduced + 180 > Jan 3 of the next Congress`.

**Finding (confirmed on our data).**
- The cohort is the same: Andrew's rule and ours select exactly the same 12,953 bills in Congress 117 (0 differences).
- The label is not the same. On those 12,953 bills, his rule gives 1,033 positives (7.97%) and ours gives 364 (2.81%). All 364 of our positives are positive under his rule, and he adds 669 more. These are mostly markup votes, not reports: "Ordered to be Reported (Amended) by Voice Vote", "Ordered to be Reported by Unanimous Consent", and so on (630 Committee actions). There are also 39 Floor actions, and even "Request to order reported by unanimous consent failed" (10 bills).
- Cell 39 explains the 7.97% base rate as an effect of the expanded cohort. It is actually the label. The report's Section 5.4 says "Label: reported out of committee within 180 days", which is not what was run.

**Impact.** Every Kumo advancement number (ICL, ablations, "fine-tuned") is on a different, easier, more frequent target. AUROC and AP cannot be compared with our Section 5.3 table. Random AP is 0.080 for Kumo and 0.028 for us, and the max Recall@20 is 20/1,033 against 20/364.

**Fix.** Use our label definition in DuckDB, or better, join our labels (`corpus.ADV`) by bill id:
```sql
WHERE type IN ('Committee', 'Calendars')
  AND regexp_matches(text, '\bReported\b')
  AND text NOT LIKE '%Ordered to be%'
```
Apply the same pattern to the `filtered_action_v2` exclusion.

## 2. Inputs and their timestamps (advancement)

| Table / column | Filter in the notebook | Status |
|---|---|---|
| `action` (cell 32) | `acted_at <= introduction`, drops texts with "reported" | OK. Day-0 actions are not a leak: the 756 test bills with a day-0 action other than IntroReferral advance less often (6.9% against 8.0%). |
| `cosponsorship` (cell 32) | `sponsored_at <= introduction` | OK (original cosponsors). Withdrawn cosponsors are kept, which is correct at day 0. |
| `committee_referral` (cell 32) | **only `bill_id IN task_table`, no date filter** | **Leak** (below) |
| `bill.status` = `latest_action` (cells 22, 33, 100, 102) | none | Forbidden in our pipeline (`latest_action`). It is inert only because Kumo drops `text` columns (warning in cell 23). Remove it anyway. |
| `bill.introduced_at` (absolute datetime) | none | Not a leak, but it is the same out-of-range problem as `congress` (see 6) |
| `bill.number`, `bill_type`, `legislator.gender` | static | OK |
| policy area, subjects, summaries, text versions, related bills, final counts | not loaded | OK |

**The committee referral leak (confirmed on our data).** Cell 2 creates one `committee_referral` row for **every committee that ever appears on the bill**, whatever its activity or date, and cell 32 does not filter by date. Our pipeline only keeps full-committee "Referred to" rows dated on or before the cutoff (`_referrals`, `graphs.py` check `referred_t edge dated after the cutoff`). In Congress 117:
- 4.7% of test bills get a committee **after** day 0.
- 4.2% get a committee of the **other chamber**. That only happens after the bill passed its own chamber, so it gives the outcome away. Under Andrew's label, 64.0% of these bills are positive against 5.5% of the rest (30.6% against 1.6% under ours).
- The number of committees a bill ever had scores AUROC 0.608 on his label (0.635 on ours) by itself. The day-0 count scores 0.464.

The model sees at least the number of referral rows per bill. It is consistent with the ablation in which the committee tables are "the most valuable single table" (cell 56). I could not measure how much of Kumo's 0.67 AUROC comes from this, but it is a real look-ahead.

**Fix.** Parse the `activities` JSON of each committee and keep only "Referred to" activities dated on or before the introduction date (full committees only), then rerun.

## 3. "Fine-tuned" Kumo was never trained (cells 99-115)

**What the notebook does.** `model_train.fit(..., num_epochs=3)` on Congresses 108-114, then predicts 117. Cell 115 reports "Fine-tuned (3 seeds)" AUROC 0.679, AP 0.317, significantly better than ICL on AP and Recall@k.

**Finding (confirmed by the notebook's own checks).**
- `fit` only "Fit[s] and cache[s] in-context examples" (its docstring, cell 108).
- Cell 104: "Model Parameters Differ: False". Cell 105: "0 of 835 tensors changed". Cell 109: "Tensors differing ...: 0". No optimizer exists (cell 107).
- So the "fine-tuned" model is the pretrained model used as ICL with **all 62,747 bills of Congresses 108-114 as context** (natural class balance, 1 hop). The comparison in cell 115 is therefore "large unbalanced 108-114 context, 1 hop" against "2,000 balanced 115-116 context, 2 hops", not training against no training.
- The same weights and inputs give AUROC 0.683 (cell 102), 0.619 (cell 104, "Pretrained") and 0.633 (cell 113, "Pretrained"). So the run-to-run noise alone is about 0.06 AUROC.
- Cell 115 says `congress` and `introduced_at` were excluded. `introduced_at` is in the tables of cells 100 and 102. The "Sanity Check A" in cell 104 is a loop that does nothing (`pass`), yet it writes "Excluded Columns Confirmed: True".
- The training tables in cell 100 have no cosponsorship table, but the query tables in cell 102 do. That is a schema mismatch between context and query.

**Fix.** Drop the word "fine-tuned". Report it, if at all, as "ICL with the full 108-114 context". Section 7.2 of the draft (training needs an enterprise licence) is consistent with this.

## 4. Do the reported numbers come from the stored runs?

For most advancement results, the stored cell outputs come from code that still includes `congress`, and they differ from the markdown tables the report quotes. The markdown says they come from "reruns, congress removed", but that code is not in the notebook.

| Result | Stored output | Markdown / report |
|---|---|---|
| 1 hop, 5 seeds (cells 34, 37 vs 36, 40) | AUROC 0.640, AP 0.202 | 0.627, 0.189 |
| 2 hops (cell 42 vs 44) | 0.640 | 0.619 (and "original with congress" 0.657) |
| 3 hops (cell 46 vs 47) | 0.673 | 0.661 |
| Context 2,000 (cell 49 vs 51) | AUROC 0.678, AP 0.198 | 0.600, 0.284 |
| Table ablation, full (cell 55 vs 56) | 0.679, 0.274 | 0.698, 0.320 |
| Table ablation, bill only (cell 55 vs 56) | 0.472 | 0.536 |

Cell 55's code matches its description (no `congress`, seed 42), and its stored output still differs from cell 56. Together with section 3, this shows that Kumo is not deterministic between runs, even with a fixed context sample. Single-sample differences below about 0.05 AUROC (most of the context-size and table ablations) are within that noise. Cells marked "old run, ignore" (43, 50) and "buggy code" (53, 54) are not quoted in the report, which is correct. Cell 27 also hard-codes its AUROCs by hand.

**Fix.** Seed everything (`torch.manual_seed`, the `generator` argument of `fit`), restart, run all cells, and quote only stored outputs. Report the spread over repeated runs.

## 5. Model selection on the test Congress

Hop depth (cells 34-47), context size (cells 49-51), the table set (cells 55-56), the cosponsor hop depth and the pair features (cells 76-92) were all chosen while looking at Congress 117 results. That is selection on test. The draft says this openly ("ablations ... on Congress 117").

**Bias.** The final ICL number (cell 112, 2 hops, 2,000 context, 5 seeds, AUROC 0.671, AP 0.271) is a fresh run of a configuration picked on test, so the optimism is limited. Still, we chose among about 3 hops × 5 sizes × 5 table sets using single noisy samples, and the 2,000 context was picked for its AP. That pushes the reported AP up by an amount we cannot measure (probably a few hundredths). It also breaks the rule we used for every other model ("nothing chosen on test").

**Clean version.** Run the ablations with Congress 116 as query and 114-115 (or 109-115) as context, pick on 116, then score 117 once with context 115-116, and later 118 once. For cosponsors, pick on 50 bills of Congress 116.

## 6. Other input issues (minor)

- **Absolute dates.** `introduced_at` (and `acted_at`, `sponsored_at`) are absolute datetimes. Test dates (2021-22) never appear in the context (2017-20), which is the same out-of-range problem the report describes for `congress`. The report's lesson says the introduction date was removed, but the code keeps it in every cell. Our models use `day_of_congress`. Fix: drop it or replace it with the day of the Congress.
- **2-hop and 3-hop neighbourhoods within a query batch.** Query tables are built per batch of 1,000 Congress 117 bills, so at 2 or more hops a bill can reach other bills of the batch through its sponsor or committee, including bills introduced later. That is not label leakage (only their day-0 rows are present), but it is information from after the bill's cutoff, and predictions depend on batch composition. Fix: limit neighbours to bills introduced on or before the target bill, or use 1 hop.

## 7. Context set (minor)

- The context comes from Congresses 115-116, sampled class-balanced with `random_state = seed`. No context bill is from 117 or later. Balancing changes calibration, not AUROC or AP. OK.
- Andrew's cohort rule (last action date of the Congress, for example 2021-01-13 for 116) keeps 178 bills of 115 and 170 of 116 that our rule censors. Their 180-day windows run past the end of the Congress, so their negatives are partly censored. The effect is small and only in the context. For the holdout, the same rule gives 14,044 bills in 118 against our 13,844. Fix: use `introduced + 180 <= Jan 3 of the next Congress`.

## 8. Metrics and confidence intervals (minor)

- AUROC, AP and Recall@{20, 100, 500} are computed with sklearn and `argsort` on the same 12,953 bills, with continuous scores, so ties are not an issue. The computation is correct. Only the label differs (check 1).
- The 95% intervals are t-intervals over 5 context samples (n = 5). They measure context-sampling variation only, not test-set sampling. Our intervals are sponsor-cluster bootstraps over bills. The paired tests in cells 81-83 and 113 resample bills, not sponsors, which gives intervals that are too narrow when sponsors repeat. Fix: average the seed scores and run `summarize_t2` / `paired_diff_t2` from `src/baselines/evaluate.py` on them.

## 9. Cosponsor task (cells 57-95; trained pipeline cells 96-98)

**Label and window (cell 58).** A cosponsorship dated in (introduction, introduction + 30 days]. This matches our window. Differences:
- **Day-0 cosponsors stay in the pool as negatives.** We exclude them (`Excl` in `t1_blocks`). They average 5.4 per bill and have a high prior-cosponsorship count, so they crowd the top 20. On all 5,101 test bills, the plain prior-count heuristic scores Recall@20 0.251 with them in the pool and 0.277 without them. Kumo's Recall@k is biased **down** relative to our table.
- Withdrawn cosponsorships count as positives (we drop them). No censoring of windows that run past the Congress end. The pool comes from term dates rather than our monthly point-in-time roster. All minor.
- Pair rows are duplicated by the term joins (cell 58 has 4,818,738 pairs for 117, cell 59 has 4,839,184). Later cells deduplicate on `pair_id`, but cell 98's training positives (189,266 against 180,169 in cell 58 for 108-114, and 55,385 against 38,208 for 116) show the duplicates were still there in the trained pipeline. I could not fully explain the 116 count.

**Pair feature leak (confirmed, small).** `n_prior_cosponsorships` (cells 59, 60, 97) counts the candidate's cosponsorships of the sponsor's bills **introduced** before the prediction time, but it does not filter on the **cosponsorship date**. It therefore counts cosponsorships made after the target bill's introduction. The draft says "using only records dated before the bill's prediction time", which is not what the code does. On Congress 117, 2.2% of the count comes from the future. Positives are inflated twice as often as negatives (22.7% against 11.3%), but the effect on the count heuristic is only +0.002 Recall@20 (0.2514 to 0.2534). Fix: add `AND CAST(c_hist.sponsored_at AS DATE) < tb.prediction_time`.

**The "heuristic" in the Kumo tables is not our sponsor-history baseline.** It is `n_prior_cosponsorships + 0.01 * same_party` (cell 81), the same leaky all-history count. The report's Section 6.3 row "Sponsor history (+ current Congress)† 0.297" should be renamed (for example "prior-cosponsorship count (Kumo pipeline)"). The fairer alternative is to score our actual heuristic on the same 50 bills. Kumo against this count is an internally fair comparison, because both share the feature and the pool.

**Sample.** 50 bills drawn from 117 bills with at least one positive (our rule is the same), against our 5,101. The draft already marks this. Hop depth and the feature ablations were chosen on these same 50 test bills (see check 5).

**Trained cosponsor pipeline (cells 96-98).** It builds train 108-114 and val 116 with 10 negatives per positive (half "hard": same party or prior cosponsorship) and val per-bill AP for early stopping. It is **never trained or evaluated**: nothing downstream uses `train_sampled` or `val_sampled`. Cell 100 trains the advancement task, and per check 3 no training happens anyway. Cell 103's heading ("Cosponsor advancement task on trained Kumo relational") is about advancement. If it is ever run, it would inherit the leaky `n_prior` feature, and the evaluation must use the full eligible pool, not the sampled negatives.

## 10. Holdout Congress 118 (minor)

The V1 runs (cells 18-29) used Congress 118 as the query set (HR only, Calendars label, day 7, AUROC 0.754). That task was different and nothing was chosen from it, but the locked holdout has been looked at once in this notebook. We should disclose it. When we score 118 for real, we should use our cohort rule (13,844 bills) and our label.

---

## What I could not verify

- How Kumo uses `id` columns and neighbour counts internally, so I can't say how much of its AUROC comes from the committee leak.
- The code behind the markdown "rerun" tables (check 4). It is not in the notebook.
- The exact cause of the inflated positive counts in cell 98.
- Field names of the hyperdemocracy `activities` JSON (needed for the referral fix).

## Prioritized fixes

1. **Relabel advancement with our definition** (check 1) and **time-filter committee referrals** (check 2). Rerun the main ICL configuration. Until then, Kumo advancement numbers should not sit next to ours as a like-for-like comparison.
2. **Remove the "fine-tuned" claims** (check 3). Describe it as ICL with the full 108-114 context, or drop it.
3. **Make the runs reproducible and quote stored outputs only** (check 4). Seed the model, run all cells, and report the run-to-run spread.
4. **Select on 116, report 117 once** (check 5), for both tasks.
5. **Cosponsor fixes** (check 9): exclude day-0 cosponsors from the pool, filter `n_prior` by cosponsorship date, rename the heuristic row, deduplicate pairs at the source.
6. **Drop `status`, replace `introduced_at` with the day of the Congress, censor with our rule** (checks 2, 6, 7).
7. **Use our sponsor-cluster bootstrap** on seed-averaged scores (check 8), and disclose the V1 look at 118 (check 10).
8. **Fix the report text**: Section 5.4 "Label" and "Inputs ... dated on or before the bill's introduction", the lesson about removing the introduction date, and the 6.4 description of the pair features. Each currently describes something the code does not do.
