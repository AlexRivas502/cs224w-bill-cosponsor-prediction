# Mentor meeting, 2026-12-05: baselines, improvements, and where to go next

Andrew Lawlor and Alex Rivas. Project: predicting U.S. Congress bill advancement and cosponsorship with graph ML.
Report due Thursday 2026-12-10.

**One-line status.** We have a leak-free benchmark with strong baselines. One improvement (lineage memory) clearly
lifts cosponsor prediction: +0.039 Recall@20 on validation and +0.060 on test over the best baseline. Nothing has
beaten the baselines on bill advancement yet. **The main question for you: is this enough, or should we push
further, and in which direction?**

---

## 1. Setup in 30 seconds

| | Cosponsor prediction (Task 1) | Bill advancement (Task 2) |
|---|---|---|
| Question | Who will cosponsor this bill in the next 30 days? | Will this bill be reported out of committee within 180 days? |
| ML task | Temporal link prediction (rank legislators per bill) | Node classification |
| Prediction time | Day of introduction (t0 = 0) | Day of introduction, policy area hidden |
| Headline metric | Recall@20 over the full eligible pool (~100 senators / ~440 House members) | AUROC (also AP, Recall@20/100/500) |
| Test Congress 117 | 5,101 bills with at least one new cosponsor | 12,953 bills, 364 positive (2.8%) |

**Split.** Train by Congress, never within one: fit on 109-115, validate on 116, refit on 109-116, test on 117.
Congress 118 is a locked final test, scored once at the end. Every choice is made on validation. Test is
reported, never used to choose.

**Graph.** One graph per target Congress: legislators, committees and the bills of the 3 previous Congresses
(edges in both directions), plus the target bills, which only *receive* edges dated on or before their cutoff
(sponsor, cosponsors so far, committee referrals). Same-Congress information for Task 1 enters through 22
point-in-time pair features (for example "how often l backed this sponsor this Congress, up to today").

---

## 2. Baselines: what, why, and how they were configured

### 2.1 Heuristics (the bars a learned model must clear)

| Model | Task | What it does | Why it is the right bar |
|---|---|---|---|
| Popularity, same party + popularity | T1 | Rank by overall cosponsoring rate (optionally sponsor's party first) | 77% of cosponsorships are same-party: the obvious floor |
| **Sponsor history** | T1 | How often the candidate backed this sponsor before | 55% of cosponsorships come from someone who already backed the sponsor: the strongest single signal in the split study |
| 2-hop random walk, SVD embeddings, co-support | T1 | Graph proximity to the sponsor / day-0 cosponsors | Classic link-prediction heuristics (common neighbours / Katz family) |
| Committee report rate | T2 | Historical share of bills the committee reported | Committees are the gatekeepers: a bill only advances if its committee reports it |

### 2.2 Learned models

All GNNs share the same input encoders, heads, losses, optimizer and selection rule, so the comparisons are
controlled. Each model answers one question.

| Model | Question it answers | Configuration |
|---|---|---|
| **PairMLP** | How far do the features get without any graph? | Same model as HeteroSAGE with 0 message-passing layers. The gap to the GNNs is "what the graph adds" |
| **G1 HeteroSAGE** | Does a learned, inductive, heterogeneous encoder beat the heuristics? | One SAGEConv per relation (11 relations), mean aggregation with root weight, summed per node type; 2 layers, d = 128, residual + LayerNorm, dropout 0.2, DropEdge 0.1 |
| **G2 R-GCN** | Do relation-specific weights help? | Schlichtkrull et al. 2018 with basis decomposition (4 shared bases), per-relation mean, 2 layers, d = 128, DropEdge 0.2 |
| **G3 LightGCN-feat** | Is learned message passing needed at all, or is fixed diffusion enough? | Parameter-free normalized diffusion of node *features* (A_hat^k X, k = 0..2, concatenated; SGC/SIGN style), then MLPs; dropout 0.2 (0.5 for T2) |
| **Gradient-boosted trees / logistic regression** | T2: how strong is a tabular model on the bill's own features? | HistGradientBoosting (300 iterations, lr 0.05, 31 leaves, early stopping) on the bill feature vector |

**Shared heads and training.**
- Task 1 score: two-tower dot product between [bill state ; sponsor state] and the legislator state, plus a small
  MLP over the 22 pair features. One matrix product scores the whole pool.
- Task 1 loss: listwise softmax over each bill's *full* eligible pool (no negative sampling; the pool already
  contains hard negatives). BPR was 0.003-0.005 Recall@20 worse.
- Task 2 loss: BCE, no class weights (AUROC/AP are rank-based, so reweighting does not change the ranking).
- AdamW, lr 3e-3 (1e-3 for G3), weight decay 1e-4, gradient clipping 1.0, 5% warmup then cosine decay.
- Early stopping on the validation Congress (3-epoch moving average), then refit on train + validation for the
  same number of epochs, score test once. 3 seeds; 95% CIs from a bootstrap clustered by sponsor.

### 2.3 Why these choices (the reasoning, not the tuning)

| Choice | Reason | Could we have known in advance? |
|---|---|---|
| **Inductive models only** (features, no per-node ID embeddings) | Every target bill is new, and 13% of test positives come from legislators with no earlier cosponsorship. ID models (node2vec, MF, plain LightGCN) cannot score them | Yes: it follows from the data (measured before modelling) |
| **Mean aggregation + root weight** | A prolific cosponsor with 1,000 history edges stays on the same scale as a freshman with 10; the root weight keeps a member's own party/tenure separate | Partly: a design argument from the degree distribution |
| **2 layers** | The needed receptive field is legislator -> bill -> legislator; the papers we build on use 2 | Yes, and confirmed: 1 layer -0.002, 3 layers no gain |
| **LayerNorm, not BatchNorm** | Degree statistics differ between Congress graphs | Design argument (round 2 is testing BatchNorm now) |
| **Listwise softmax over the full pool** | Optimizes the per-bill ranking directly and matches Recall@K; pools are small enough to score exactly | Yes: confirmed against BPR |
| **Rejected: GIN, GAT, HGT, SEAL/NBFNet, graph transformers** | GIN's structure-counting is not what these feature-rich tasks need; GAT/HGT add parameters and seed variance we could not tune; pair subgraphs mean ~2M pairs per Congress | Judgment calls; HGT is the natural "stronger model" we never ran |

**Hyperparameters.** Defaults were set from the lectures and papers *before* seeing any score. A
one-factor-at-a-time search on validation (about 85 runs over lr, width, depth, dropout, DropEdge, history window,
loss, recency weighting) could adopt a change only if it beat the default by more than the tolerance
(0.005 Recall@20, 0.01 AUROC). **The validation surface was flat**: seeds of the defaults differ by 0.001-0.006
and no single factor gained more than that. Only one change was adopted (G3 dropout 0.5 for Task 2).

### 2.4 Baseline results (test Congress 117, mean of 3 seeds)

**Cosponsor prediction**

| Model | Val Recall@20 (116) | Test Recall@20 (117) | Test Recall@10 | Test NDCG@20 |
|---|---|---|---|---|
| Popularity | 0.167 | 0.140 | 0.088 | 0.091 |
| Same party + popularity | 0.211 | 0.195 | 0.117 | 0.122 |
| Sponsor history | 0.288 | 0.307 | 0.204 | 0.193 |
| 2-hop random walk | 0.286 | 0.308 | 0.199 | 0.192 |
| PairMLP (no graph) | 0.367 | 0.386 | 0.251 | 0.241 |
| G1 HeteroSAGE | **0.375** | 0.393 | 0.254 | 0.245 |
| G2 R-GCN | 0.374 | 0.394 | 0.257 | 0.245 |
| G3 LightGCN-feat | 0.371 | **0.400** | 0.260 | 0.249 |

**Bill advancement**

| Model | Val AUROC (116) | Test AUROC (117) [95% CI] | Test AP | Test Recall@20 / @100 / @500 |
|---|---|---|---|---|
| Random | 0.500 | 0.500 | 0.028 | 0.002 / 0.008 / 0.039 |
| Committee report rate | 0.771 | 0.726 [0.688, 0.761] | 0.079 | 0.006 / 0.045 / 0.194 |
| Logistic regression | 0.771 | 0.797 [0.765, 0.824] | 0.128 | 0.016 / 0.080 / 0.239 |
| Gradient-boosted trees | 0.792 | 0.820 [0.792, 0.846] | 0.152 | 0.016 / 0.081 / 0.274 |
| PairMLP (no graph) | 0.792 | 0.801 [0.768, 0.829] | 0.135 | 0.016 / 0.082 / 0.251 |
| G1 HeteroSAGE | 0.801 | 0.805 [0.770, 0.833] | 0.151 | 0.019 / 0.083 / 0.271 |
| G2 R-GCN | **0.804** | 0.810 [0.776, 0.838] | 0.154 | 0.017 / 0.082 / 0.289 |
| G3 LightGCN-feat | 0.801 | **0.825** [0.797, 0.850] | **0.162** | 0.017 / 0.092 / 0.295 |

Recall@k for advancement ranks all test bills in one list; with 364 positives the maximum is 0.055 at k = 20 and
0.275 at k = 100.

**What the baselines told us (this drove everything after):**
1. GNNs beat the best heuristic by ~0.09 Recall@20 (about 30%).
2. **But message passing adds little over PairMLP**: +0.007 to +0.014 Recall@20, and +0.004 to +0.024 AUROC.
   The pair features already contain most of what the GNN computes.
3. **For advancement, the signal sits in the bill's own features**: gradient-boosted trees alone reach 0.820.
4. The best model is the one with the *least* learned message passing (G3, fixed diffusion).

So the project question became: **"how can we make message passing matter?"**, i.e. what information is the
graph not giving the model yet?

---

## 3. Improvements we tried

### 3.1 How the ideas were generated and judged

Each round: three researcher roles (GNN architecture, political/social science, cross-domain ML) proposed ideas
aimed at the diagnosis above; one judge picked a portfolio. Every idea was implemented as its own notebook on the
same protocol (same folds, seeds 0-2, same metrics, a leakage check, and one ablation that isolates the new
component). An independent audit before running caught two real leaks (see 3.3). **Decision rule: an idea is
adopted only if its 3-seed validation mean beats the best baseline by more than the tolerance.**

### 3.2 Round 1 results (all 3 seeds; validation 116 / test 117)

Best baseline by validation: HeteroSAGE for T1 (0.375 / 0.393), R-GCN for T2 (0.804 / 0.810).

| # | Idea | Inspiration | T1 Recall@20 val / test | T2 AUROC val / test | Verdict |
|---|---|---|---|---|---|
| 01 | Tree-model score as a fixed offset, GNN learns the residual | BGNN (Ivanov & Prokhorenkova 2021), stacking with cross-fitting | 0.364 / 0.389 | 0.807 / 0.798 | Not better |
| **02** | **Lineage memory**: a new bill links to its earlier versions (title match in the 3 previous Congresses) and reads who backed them and whether they advanced | Bill reintroduction research (Krutz 2005; Wilkerson et al. 2015); retrieval models (TabR, RETRO, UniMP) | **0.413 / 0.454** | 0.800 / 0.829 | **Adopted for T1** (+0.039 val, ~8x the tolerance); not better for T2 |
| 03 | Survival (hazard) model + multi-task funnel targets, censored bills enter training | DeepHit, ESMM/MMoE | 0.373 / 0.397 | 0.802 / 0.826 | Not better |
| 04 | Coalition cascade: support spreads from the day-0 cosponsors (noisy-OR) | Independent cascade (Kempe et al.), NBFNet | 0.375 / 0.403 | 0.808 / 0.829 | Not better (T2 +0.004, below tolerance; unstable across seeds) |
| 05 | Monthly snapshots of the current Congress with a GRU memory | ROLAND, TGN | 0.377 / 0.406 | (not allowed for T2) | Not better |

**Lineage memory in more detail (the one win):**
- Test Recall@20 0.454 vs 0.393 (+15% relative); Recall@10 0.324 vs 0.254; NDCG@20 0.303 vs 0.245.
- New-legislator Hit@20 0.261 vs 0.220 for G3.
- Bills with a predecessor: Recall@20 0.496; without one: 0.392. The gain is where the mechanism says it should be.
- Ablation: **most of the gain comes from the information itself, not from message passing**. PairMLP with plain
  "backed the predecessor" counts already reaches 0.408 on validation; attention/message passing adds +0.005.
- Leakage check: links only to bills of the 3 previous Congresses (asserted), matches on the official title *as
  introduced*, and passes the perturbation test.

### 3.3 Round 2: ideas from lectures 16 and 19

| Idea | Lecture | Status | Result so far (validation 116) |
|---|---|---|---|
| **Rank-transformed features**: map every numeric feature through its empirical distribution to a normal (fitted on training Congresses only), plus zero/missing indicators | 16 (PluRel: real tables are skewed, zero-inflated, with outliers; trees are invariant to this, neural nets are not) | Done | **No gain.** Validation: lineage-G3 0.4105 (-0.003), PairMLP 0.3674 (+0.000); AUROC: R-GCN 0.8043 (+0.000), LightGCN-feat 0.8049 (+0.001). Gradient-boosted trees unchanged, as they must be |
| **GraphGym design-space search**: aggregation mean/max/sum, BatchNorm, dropout incl. 0, activation, pre/post-processing layers, skip connections, depth; controlled random search (2 base designs x 20 variations per task), confirmed on fresh seeds and a second validation Congress (115) before one test run | 19 (GraphGym: GNNs tend to underfit, sum aggregation / BatchNorm / skip connections often win, best design is task-dependent) | Done | **T1: borderline.** Best design (layer norm, dropout 0.3, swish, sum, 4 layers, skip-sum) + rank features: val 0.4194 vs lineage 0.4131 (+0.0063, just above the 0.005 tolerance), but val-115 only +0.0032, paired difference not significant, and **test 0.4427 vs 0.4535 (-0.011)**. **T2: nothing passed** (best +0.0057 AUROC vs 0.01 tolerance) |

Two leaks were caught by the audit before anything ran (round 1): a cascade that used legislators who joined
*after* the bill's cutoff, and a snapshot model that passed other same-Congress bills into the target bill.

### 3.4 Summary: where we stand

| | Best baseline (by validation) | Best improvement | Gain (val / test) |
|---|---|---|---|
| Cosponsor Recall@20 | HeteroSAGE 0.375 / 0.393 | Lineage memory 0.413 / 0.454 | **+0.039 / +0.060** |
| (round 2, borderline) | | GraphGym design + lineage counts + rank features 0.419 / 0.443 | +0.045 / +0.049 (vs lineage: +0.006 / -0.011) |
| Advancement AUROC | R-GCN 0.804 / 0.810 | none adopted (closest: GraphGym F1 + rank features 0.810 / 0.815; cascade 0.808 / 0.829) | +0.006 / +0.005 (not significant) |

---

## 4. Why we expected these ideas to help, and could we have known?

| Idea | The diagnosis it targeted | The prior evidence | Did a cheap check predict the outcome? |
|---|---|---|---|
| **Lineage memory (worked)** | Target bills have no edge to any history bill, so a reintroduced bill's predecessor reaches it only through the sponsor, averaged with ~60 other bills | Political-science literature on reintroduction. Before building it we *measured* it: about a third of bills reuse an earlier title exactly; among bills with a predecessor, 46% of the new cosponsors had backed it; bills whose predecessor was reported are reported again 36.5% of the time, vs 6.7% otherwise (caveat: these descriptive checks were computed on Congresses 116-117 and should be redone on training Congresses only) | **Yes.** The descriptive check showed a large, *new* signal that neither the pair features nor the bill features contained |
| Tree offset + GNN residual | Trees beat neural nets on tabular features | BGNN results on tabular-feature graphs | No check was done; the GBDT offset was weaker than PairMLP on T1 |
| Survival / multi-task | More supervision (censored bills, intermediate steps) | Survival analysis, funnel multi-task in recommendation | No check; the encoder, not the amount of labels, seems to be the bottleneck |
| Coalition cascade | Cosponsorship spreads through coalitions | Diffusion models (independent cascade) | Partly: the pair features already encode co-support with day-0 cosponsors, so most of the signal was not new |
| Snapshots | Current-Congress dynamics are missing from message passing | Temporal GNNs | Partly: the stream pair features already carry current-Congress counts exact to the day |
| Rank features | Trees are invariant to skew; neural nets are not | PluRel / TabPFN priors | A cheap check would have been to compare z-scored vs rank-scored PairMLP first; it showed no gap |
| GraphGym search | Our tuning never tried sum/max, BatchNorm, dropout 0, pre/post layers | GraphGym's large-scale findings | Pending |

**The lesson we want to check with you:** the idea that worked was the one where we first verified, *in the data*,
that the model was missing a strong signal (an "information gap" check). The ideas that failed were
mechanism-based guesses whose information the pair features already contained. Our working rule is now:
*before building a model, measure how much new signal it would add (for example, add it as a raw count to PairMLP
or a GBDT, which takes minutes); only build the GNN version if that check moves validation.*

---

## 5. Questions for the mentor

### 5.1 Is this enough?
1. Is **+0.06 test Recall@20 (+15% relative) on cosponsor prediction** a strong enough result for the final
   report, given that most of it comes from a new information source rather than from message passing?
2. On advancement no idea beat the baselines. Is a well-supported **negative result** ("the graph adds ~0.005-0.02
   AUROC over a tabular model, and here is why") acceptable as a main finding, or should we keep pushing?
3. How should we **frame lineage memory** in a graph-ML course report: as a new relation type
   (history bill -> target bill) in the relational graph, or as feature engineering?

### 5.2 Evaluation and rigor
4. Should we confirm lineage memory on **more folds** (validate 115 / test 116, validate 114 / test 115) before
   claiming it, or is fold 117 with 3 seeds enough for the report?
5. Several ideas score much higher on test than on validation (for example +0.020 test AUROC with -0.005
   validation). We treat validation as the only decider. Is that the right call, or should we average
   validation over several Congresses (114-116) for advancement, where 3 seeds cannot resolve 0.01 AUROC?
6. When should we score the **locked Congress 118**: once, on the final lineage model and the baselines, after
   all choices are frozen?
7. Fairness: should the heuristics and the gradient-boosted trees also get the **lineage counts**, so the
   comparison is "same information, different model"?

### 5.3 Pushing cosponsor prediction further
8. Lineage now links only to the previous 3 Congresses by title. Is it worth extending to **all past
   Congresses** and to **similar (not identical) titles** with a similarity weight?
9. Would you expect a **path-based link predictor** (NBFNet / GNN-RAG-style propagation from the sponsor and day-0
   cosponsors, conditioned on the bill) to beat the pair features, given the cascade came close but was unstable?
10. Is **training on every prefix of the cosponsor sequence** (given the cosponsors up to day 0, 7, 14, 30, who
    comes next?) a sound way to multiply supervision, or does it bias the model toward later, easier steps?

### 5.4 Pushing bill advancement further
11. Every model tops out around 0.80-0.83 AUROC. Is this a **feature ceiling**? Which leak-free data would you
    add first:
    - committee membership, with whether the sponsor sits on the referred committee or chairs it;
    - leadership roles and seniority;
    - majority party on the committee;
    - the **introduced** bill text (available at introduction from Congress 113 on; we excluded all text because
      later versions leak, but the introduced version alone should be safe)?
12. Is our label sensible? "Reported out of committee" misses bills that pass the House under suspension of the
    rules without a report. Should we switch to "reported **or** passed a chamber"? Our data has it as
    `label_alt`.
13. Is a **relational foundation model** (fine-tuning the pretrained Relational Transformer, RT-PluRel; Kumo in
    context, which Andrew is aligning) a worthwhile comparison for advancement in the time left, or a distraction?
14. Would **HGT or a relational graph transformer** be expected to help when the signal is mostly in the bill's
    own features, or is that the wrong direction?

### 5.5 Process and the write-up
15. Round 2's Task-1 design passed our adoption rule by +0.0063 against a 0.005 tolerance, but did not hold on the second validation Congress and was 0.011 lower on test. Should we tighten the rule (tolerance on *both* validation Congresses, or a significant paired difference) and report that change openly, or keep the pre-registered rule and its outcome?
16. The validation surface was flat for every tuning knob we tried. Is there a standard way to tell **"the model is
    saturated"** from **"we searched the wrong space"**?
17. For the Medium post, which result matters most to show: the leak-free protocol, the lineage gain, or the
    "message passing barely helps here, and why" analysis?
18. With 5 days left, what would you **prioritize**: more folds and seeds for the existing win, or one more idea
    for advancement?
19. Are Google Cloud credits available for a GPU? Our searches run about 3 minutes per configuration on a laptop
    CPU, which limits how much we can explore.
