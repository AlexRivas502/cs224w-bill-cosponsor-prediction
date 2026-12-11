# Predicting Bill Advancement and Cosponsorship with Graph Deep Learning on Congress.gov Data

*By Andrew Lawlor and Alex Rivas as part of the Stanford CS224W course project.*

*Code: every result in this post can be reproduced from our [GitHub repository](https://github.com/AlexRivas502/cs224w-bill-cosponsor-prediction), which opens directly in [Google Colab](https://colab.research.google.com/github/AlexRivas502/cs224w-bill-cosponsor-prediction/blob/main/CS224W%20-%2003%20Heuristic%20%26%20Graph%20Baselines.ipynb).*

## Introduction

In each recent Congress, more than 14,000 bills that could become law were introduced, and only about 6% are reported out of committee (approved by a committee and sent to the full chamber, the first real hurdle) within six months. Legislative staff, advocacy groups and government-affairs platforms (Quorum, FiscalNote, GovTrack) want two answers on the day a bill appears: *will it move?* and *whom should we ask for support next?* We built graph neural networks to answer both from public Congress.gov data, and learned as much about what the graph could not tell a model as about what it could.

Both questions are relational. In our data, 76.6% of cosponsorships are same-party, and 54.7% come from a legislator who already backed the same sponsor earlier in that Congress. Earlier work has used cosponsorship networks to explain which bills pass [1] and to distinguish kinds of cosponsorship [2], which makes Congress a natural, public, timestamped graph benchmark in the spirit of RelBench [3].

The story has four parts. First, a leak-free setup: we split by whole Congresses and build every graph as of the day a bill is introduced. Second, features beat message passing: most of the gain comes from what a model sees without the graph. Third, the graph was missing something real, a bill's earlier versions, and adding those links is our largest gain. Fourth, the gains held on Congress 118, which nothing was tuned on. Along the way we compare against Kumo, an off-the-shelf system for learning on relational databases, both as a pretrained model that predicts from labeled examples without training (Kumo Relational [4, 5]) and as a GNN trained on our tables (Kumo Engine [29]).

## Data

### Sources

All data comes from the Congress.gov API [6]: legislators, committees, and every bill with its sponsor, cosponsors (and the date each signed on), committee referrals and actions. For bills we used the bulk BILLSTATUS files on GovInfo [7]. Figure 1 shows the resulting tables.

![Figure 1](https://hackmd.io/_uploads/SJlvuvOeXx.png)

*Figure 1: Relational schema for Congresses 108-118 (row counts per table, arrows point from foreign key to primary key).*

### What we used, and how we cleaned it

![How we cleaned the data](report_figures/tables/t01_data_cleaning.png)

## Evaluation protocol

Both tasks predict at the moment a bill is introduced, using only information dated on or before that moment.

### A temporal split by Congress

A random split would leak the future: for 40% of evaluation bills, a near-identical bill introduced later would sit in the training set. A split within a Congress fails differently, because bills introduced late in a session never get an observable outcome (67% of the last fifth are censored for the 180-day label). So we split by whole Congresses, in time order (Figure 2): train on Congresses up to *c*-2, tune on *c*-1, then retrain on everything up to *c*-1 and score Congress *c* once.

Most results use fold 117: train on 109-115, validate on 116, retrain on 109-116, test on 117 (Congress 108 serves only as history). A change is adopted only if it gains at least 0.005 Recall@20 (or 0.01 AUROC) on two validation Congresses, 116 and 115, because one is too noisy to pick among many candidates. **Congress 118 is locked**: never used for any choice, and scored once at the end. Kumo follows the same protocol, with our labels, bills and censoring rule, tables cut at each bill's introduction, and settings chosen on validation only.

![](https://hackmd.io/_uploads/SyK5dDOlQe.png)

*Figure 2: Rolling-origin evaluation folds.*

### Graphs built as of the prediction time

For each target Congress *k* we build one graph (Figure 3). Legislators, committees and the bills of the three previous Congresses form the history part, with edges in both directions. Each new bill of Congress *k* receives only incoming edges dated on or before its cutoff (its sponsor, cosponsors so far and committee referrals), so target bills cannot see each other or the future. Automated tests delete every event after the cutoff and confirm that no model input changes.

In PyG this is a `HeteroData` graph with 11 relations, where no relation ever starts at a target bill (`tbill`):

```python
HIST_RELS = [("leg", "sponsors", "hbill"), ("leg", "cosp_orig", "hbill"),
             ("leg", "cosp_later", "hbill"), ("hbill", "referred", "comm")]
REV_RELS = [("hbill", "rev_sponsors", "leg"), ("hbill", "rev_cosp_orig", "leg"),
            ("hbill", "rev_cosp_later", "leg"), ("comm", "rev_referred", "hbill")]
TARGET_RELS = [("leg", "sponsors_t", "tbill"), ("leg", "cosp_t", "tbill"),
               ("comm", "referred_t", "tbill")]      # incoming only, dated <= cutoff
EDGE_TYPES = HIST_RELS + REV_RELS + TARGET_RELS      # 11 relations
```

![](https://hackmd.io/_uploads/BJho_Dde7x.png)

*Figure 3: Leak-free graph for target Congress k. History edges run both ways, target bills only receive edges dated on or before their cutoff, and labels are never edges.*

## Models and training

### What the models see

Each node type gets features describing it *as of* the prediction time, standardized using the training Congresses only.

![What each node knows](report_figures/tables/t02_node_features.png)

The title embedding is TF-IDF over the title *as introduced*, reduced to 64 dimensions. The cosponsor head also reads 22 leak-free (bill, legislator) pair features: 15 from the three previous Congresses (how often the candidate backed this sponsor and the reverse, popularity, 1- and 2-hop random-walk proximity, co-support with the day-0 cosponsors, same caucus or state, and a few flags) and 7 that repeat the main ones for the current Congress up to the cutoff day.

### Three GNN encoders and a no-graph control

All three GNNs mix in information from each node's neighbors, two hops deep, but differ in how:

- **HeteroSAGE** (GraphSAGE [8] per relation): averages neighbors separately for each edge type. It works from features, not IDs, so it handles unseen nodes.
- **R-GCN** [9]: learns a separate transformation per edge type, with the 11 types sharing 4 basis matrices.
- **LightGCN-feat** [10]: uses LightGCN's fixed, weight-free propagation, but on node features rather than ID embeddings, and learns only an MLP on the result. It tests whether *learned* message passing is needed at all.

Each HeteroSAGE layer sums one `SAGEConv` per relation with PyG's `HeteroConv`:

```python
conv = HeteroConv({rel: SAGEConv((d, d), d, aggr="mean", root_weight=True)
                    for rel in EDGE_TYPES}, aggr="sum")

def message_passing(h, edge_index_dict):
    m = conv(h, edge_index_dict)                  # one SAGEConv per relation
    return {t: norm[t](h[t] + F.dropout(F.relu(m[t]), p, training))
            for t in m}                          # residual + LayerNorm per type
```

**PairMLP** is the same model with message passing switched off, so comparing against it isolates what the graph adds. We skipped GIN, whose extra expressiveness matters for distinguishing graph structures, and HGT, whose per-type attention adds parameters that seven training Congresses are unlikely to support. All models share the same input encoders and output heads (Figure 4).

![](https://hackmd.io/_uploads/ryunODOg7l.png)

*Figure 4: Shared pipeline. One encoder per model, a node head for bill advancement and a link head (two-tower dot product plus a pair-feature MLP) for cosponsor prediction.*

### A different approach: Kumo Relational

Kumo Relational [4, 5] is a foundation model pretrained on many relational databases, in the relational deep learning setting [11]. We do not train it. Instead, at prediction time we give it a set of labeled examples, the *context*, alongside the rows to score, much like giving a large language model a few worked examples in its prompt. Its weights never change.

Figure 5 shows this for bill advancement. (1) The context is a set of bills from earlier Congresses, each labeled advanced or stalled. (2) For each test bill, the model reads its neighborhood up to `num_hops` hops: at one hop its sponsor, cosponsors, committee referrals and day-0 actions, and at two hops also the sponsor's earlier bills, the cosponsors' other bills and the committee's past bills, all dated on or before introduction. (3) The frozen model compares the test bill with the context and outputs a probability that it advances.

![](https://hackmd.io/_uploads/ByqoKrOlmx.png)

*Figure 5: How Kumo Relational predicts bill advancement with in-context learning. Labeled context bills (1) and the test bill's neighborhood up to `num_hops` (2) are given to the frozen model (3), which scores the test bill. The score shown is illustrative.*

Because the context changes the scores, we average over five seeded context samples per test Congress. Kumo Relational is quick to set up but cannot specialize to our data, so it is a reference point: how far a general-purpose relational model gets without task-specific training.

### Training and hyperparameters

All trained models share one training loop: two layers, hidden size 128, dropout 0.2, AdamW (learning rate 3e-3, or 1e-3 for LightGCN-feat) with warmup and cosine decay. Advancement uses binary cross-entropy. We stop early on validation, retrain on train plus validation for the same number of epochs, and score the test Congress once. Baselines and the two adopted improvements use 10 seeds, the other ideas 3. We resample 95% bootstrap confidence intervals by sponsor, for Kumo too.

The cosponsor head scores every eligible legislator at once with a two-tower dot product plus a small MLP on the pair features. The loss is a listwise softmax over the bill's whole pool, so every non-cosponsor is a negative and no negative sampling is needed:

```python
def score(h_bill, h_sponsor, h_leg, pair_feats):
    q = q_tower(torch.cat([h_bill, h_sponsor], 1))    # [bills, 64]
    k = k_tower(h_leg)                                 # [legislators, 64]
    return q @ k.T / 8 + pair_mlp(pair_feats).squeeze(-1)

def listwise_softmax_loss(S, Pos, Excl):
    neg = ~(Pos | Excl)                                # the rest of the eligible pool
    lse = torch.logsumexp(S.masked_fill(~neg, float("-inf")), 1, keepdim=True)
    Sp = torch.where(Pos, S, torch.zeros_like(S))
    term = (Sp - torch.logaddexp(Sp, lse.expand_as(S))) * Pos
    return -term.sum(1) / Pos.sum(1).clamp(min=1)
```

**How we chose the hyperparameters.** We set every default before seeing any score, from the lectures, the papers we build on [2, 8, 9, 10] and the data. Two layers, because the signal runs legislator to bill to legislator, and both [2] and [9] use two. Mean aggregation, so a prolific cosponsor with 1,000 history edges stays on the same scale as a freshman with 10. LayerNorm, because degree statistics differ between Congress graphs. Learning rate 3e-3, between the 1e-4 of [2] and the 1e-2 of [9]. We then varied one setting at a time on validation only (about 85 runs, with advancement judged on mean AUROC over Congresses 114 to 116).

![Hyperparameter search](report_figures/tables/t03_hyperparameter_search.png)

The default seeds already differed by 0.001 to 0.006, and no setting gained more than that. Only dropout 0.5 for LightGCN-feat on advancement was kept, winning all 6 seed-by-Congress checks. The four models therefore differ in only a few settings:

![The four models differ in only a few settings](report_figures/tables/t04_model_configs.png)

Full configurations and every search result are in the [technical appendix](https://github.com/AlexRivas502/cs224w-bill-cosponsor-prediction/blob/main/TECHNICAL_APPENDIX.md).

## Bill advancement

### Task and metrics

**Will a law-capable bill be reported out of committee within 180 days of introduction?** Most are not, as committees winnow most bills early [18]: 5.6% of uncensored bills overall, and 2.8% (364 of 12,953) in test Congress 117.

Predicting "no" for every bill is 97% accurate, so accuracy is useless. Our headline metric is **AUROC**, the probability that a random advancing bill is scored above a random stalled one (random = 0.5). **AP** focuses on the top of the ranking (random = 0.028), and **Recall@k** asks what share of advancing bills land in a top-*k* watch list (at most 0.055 at k = 20 and 0.275 at k = 100).

### Baselines

Committees are the gatekeepers: by first committee, the training-Congress report rate runs from 0.3% (Senate Agriculture) to 23.5% (House Science), against 6.3% overall (Figure 6). So our heuristic is each committee's historical report rate. Logistic regression and gradient-boosted trees on the bill's 88 features, the standard baseline in relational benchmarks [3], show how much signal exists without any graph.

![](https://hackmd.io/_uploads/ryvROvdeme.png)

*Figure 6: Share of bills reported within 180 days by first committee of referral (training Congresses 109-115, committees with 300+ bills).*

### Results

Test Congress 117, mean over 10 seeds, 95% bootstrap CIs in brackets.

![Bill advancement, test Congress 117](report_figures/tables/t05_advancement_results.png)

*\* Same bills and label, mean of 5 context samples, 1 hop chosen on validation. Setup below.*

The trained models beat the committee heuristic by 0.07 to 0.10 AUROC, and LightGCN-feat's top 100 bills include about 35 of the 364 that advance, against 16 for the heuristic and 3 at random. But most of the signal sits in the bill's own features: gradient-boosted trees reach 0.820, HeteroSAGE and R-GCN stay about 0.015 below them, and LightGCN-feat only ties them (+0.005, within noise). **For this task, a tabular model is the bar the graph has to clear.**

### Kumo Relational on advancement

**Setup.** Kumo scores every bill of the Congress with our 180-day label and censoring rule. It reads six of our parsed tables (bill, legislator, committee, action, cosponsorship, committee referral), every reachable row is dated on or before the bill's introduction, and automated leak checks find nothing later. Kumo does not read text, so it never sees titles. The context holds 800 advancing and 800 stalled bills from the two previous Congresses. On validation Congress 116, one hop scored 0.528 and two hops 0.488, so we use one hop.

![Kumo Relational on bill advancement](report_figures/tables/t06_kumo_advancement.png)

*Random AP equals the base rate: 0.028 in 117 and 0.044 in 118. Kumo is the mean of 5 context samples. Single samples range from 0.552 to 0.599 (117) and from 0.568 to 0.605 (118).*

Kumo is stable across Congresses and above chance, but 0.14 to 0.15 AUROC below the committee heuristic, with about 6 advancing bills in its top 100. Committee gatekeeping is exactly the kind of pattern a model has to learn from this database, and a frozen model reading 1,600 labeled bills does not recover it.


## Cosponsor prediction

### Task and metrics

**Given a new bill, rank every legislator who could still sign on (same chamber, in office, not the sponsor, not already a cosponsor) by how likely they are to cosponsor within the next 30 days.** The window follows how support arrives: 41.6% of cosponsorships are original cosponsors on day 0, which the model gets as input, and 62.0% are in by day 30 (Figure 7).

![](https://hackmd.io/_uploads/S1_JKPuxXl.png)

*Figure 7: Cumulative share of cosponsorships by days since introduction, Congresses 108-118 (original cosponsors count as day 0).*

Our headline metric is **Recall@20**, the share of a bill's new cosponsors in the model's top 20, a realistic shortlist for staff deciding whom to contact. It weights every bill equally, which matters because the top 10% of bills hold 63% of all cosponsorships. We rank the full pool (about 440 House members or 100 senators), never a sample.

### Baselines

Party and repeat support give our heuristics: party plus popularity, *sponsor history* (rank candidates by how many of the sponsor's earlier bills they cosponsored), a 2-hop random walk, and versions that also count activity earlier in the same Congress. SVD matrix factorization adds a classic recommender baseline, though it cannot score unseen legislators, and each Congress brings 9.5% to 19.3% new ones. That is why our models build legislators from features rather than IDs.

### Results

Test Congress 117 has 5,101 bills with at least one new cosponsor. Learned models show the mean over 10 seeds.

![Cosponsor prediction, test Congress 117](report_figures/tables/t07_cosponsor_results.png)

*Kumo Relational is scored on a 200-bill sample, so it is compared separately below.*

Every GNN beats the best heuristic by about 0.09 Recall@20, roughly 28%: the model's top 20 holds about 40% of a bill's future cosponsors, against 31%. But most of that gain is already in PairMLP, from combining leak-free pair features with legislator features. Message passing adds at most about 0.01, and the three GNNs cannot be ranked against each other. When a legislator with no earlier cosponsorship in our data signs on, the learned models have ranked them in the top 20 about 23% of the time, against 5% for the heuristics.

### Kumo Relational on cosponsorship

Each (legislator, bill) candidate is a row with three pair features dated on or before introduction: same party as the sponsor, same state, and prior cosponsorships of the sponsor's bills (a small subset of the 22 our models read). The context is 250 positive and 250 negative pairs from the two previous Congresses. On 50 validation bills, two hops beat one (Recall@20 0.235 against 0.163). Per-pair scoring is slow, so we score every eligible candidate of 200 random bills per Congress, and score our heuristics on the same bills and pools.

![Kumo Relational on cosponsor prediction](report_figures/tables/t08_kumo_cosponsor.png)

Kumo trails both heuristics on both Congresses, reaching about 87% (117) and 90% (118) of sponsor history. The prior-cosponsorship count simply sorts candidates by one of Kumo's own three features, and it beats the frozen model. These samples are somewhat easier than average (sponsor history scores 0.307 and 0.297 on all bills), so we compare Kumo only with heuristics on the same bills.

## Improvements: making the graph earn its keep

### Where the gains came from

Both tasks left the same question: if the graph adds so little beyond features, what is it failing to tell the models? Reading more of the same graph, through better message passing or Kumo's two-hop neighborhoods, was not enough. We tried eight ideas, judged on validation against the best baseline (HeteroSAGE for cosponsor prediction, LightGCN-feat for advancement). Two were adopted, both for cosponsor prediction.

### Lineage edges: a bill reads its earlier versions

**Motivation.** Many bills are reintroductions, a pattern political scientists have traced through text reuse [19]: in the training Congresses, 46% to 62% of new bills have a close title match among the same chamber's bills of the previous three Congresses, and 24% to 35% reuse an earlier title word for word. And supporters come back: among bills with a predecessor, 44% to 52% of the new bill's cosponsors had backed a predecessor, against 7% to 8% for random history bills (Figure 8). Yet no edge connected a bill to its earlier version.

![](https://hackmd.io/_uploads/r1ONYPOxml.png)

*Figure 8: Share of a new bill's cosponsors who sponsored or cosponsored one of its predecessors, compared with random same-chamber history bills (shuffled control).*

**The edges.** We add a new relation from history bills to each new bill: its top 3 same-chamber title matches (cosine similarity at least 0.5, on the training-fitted title TF-IDF) plus up to 5 exact title matches, with 8 edge features (title similarity, exact match, same sponsor, same sponsor party, one, two or three Congresses back, same bill type). The edges only point from finished bills into the new bill, so they are leak-free. In Congress 117, 59% of target bills get at least one predecessor (Figure 9).

![](https://hackmd.io/_uploads/HJoSYw_xXg.png)

*Figure 9: The leak-free graph with the new lineage edges (purple), from earlier versions of a bill to the new bill.*

**How the model reads them.** A small module on top of LightGCN-feat (about 35,600 extra parameters, untuned) reads the relation two ways. The new bill *attends over its predecessors*, whose outcomes travel inside the message as in retrieval-augmented models [20, 21], and each candidate gets *counts of how often they backed a predecessor*, which feed the cosponsor score. The attention read, simplified from our code, includes a learned "no predecessor" slot:

```python
src, e = lineage_src[edge_ids], lineage_attr[edge_ids]    # predecessor bills, edge features
m = msg(torch.cat([enc(torch.cat([x_hbill[src], e], 1)), e], 1))
logit = (q(h_tbill)[seg] * key(m)).sum(1) / d ** 0.5 + w_e(e).squeeze(-1)
alpha = softmax(logit, seg)                               # over each bill's predecessors
r = scatter(alpha.unsqueeze(1) * m, seg, reduce="sum")    # what the bill reads
h_tbill = h_tbill + out(r)
```

**Result (10 seeds): against the best baseline, HeteroSAGE, LightGCN-feat with lineage raises Recall@20 from 0.374 to 0.412 on validation (+0.038) and from 0.393 to 0.454 on test (+0.061).** We used LightGCN-feat as host because its propagation is computed once before training, which makes adding a module cheap, and the ablation shows the host barely matters:

![Where the lineage gain comes from](report_figures/tables/t09_lineage_ablation.png)

Lineage adds about +0.04 whether or not the model passes messages, and message passing adds about +0.005 either way. **The win came from exposing a relation the data always had, not from a more powerful propagation rule.** Adding a candidate signal as plain counts to PairMLP takes minutes and proved a cheap, reliable test (PairMLP with lineage counts reaches 0.440 on test).

### Prefix training: learning from every day of a bill's support

A bill's cosponsor list grows over time, but our models used each training bill only once, at day 0, even though 30%, 28% and 24% of bills still gain a cosponsor in the 30 days after day 7, 14 and 30. Following graph generative models such as GraphRNN [24], which train on every prefix of a sequence, each training bill now gives one example per prefix day *t* in {0, 7, 14, 30}: given everything known at day *t*, who joins in the next 30 days? This gives 3.3 times as many examples from the same data, built with the same leak-free code. Day-0 examples carry half the loss, and each epoch keeps the same number of steps, so any gain comes from data, not longer training.

**Result.** Over the lineage model, prefix training adds +0.005 Recall@20 on validation 116 (10 seeds, all ten positive) and +0.011 on validation 115 (3 seeds), passing our two-Congress rule. On test it adds little: +0.001 on 117 and +0.0005 on 118. Lineage is the real gain.

### Training Kumo instead of prompting it

Kumo Relational never learns from our data, so its gap could simply mean it was never trained. To test this, we used Kumo Engine [29], NVIDIA's open-source local runtime for relational deep learning [11], which trains a relational GNN on our tables with a small AutoML search over architectures.

**Setup.** The graph has seven timestamped tables: bills (with our title embedding), legislators, Congress-by-Congress memberships, cosponsorships, actions, committee referrals and committees, without columns written after introduction. Training rows are exactly ours. Each bill's introduction date is its anchor time, and Kumo only lets a row read graph rows dated on or before it. A synthetic leak check, where positives differ only by events after the anchor, scored chance (test AUROC 0.54). We ran up to 8 AutoML trials for advancement and 16 for cosponsor prediction, picked one on validation, refit it on train plus validation, and scored all evaluation bills with our metric code.

![Training Kumo instead of prompting it](report_figures/tables/t10_kumo_trained.png)

*\* Frozen Kumo was scored on 200-bill samples only. Trained Kumo is a single run per task and Congress.*

**Reading.** Training lifts Kumo by +0.08 (117) and +0.10 (118) AUROC on advancement, but it stays below the committee heuristic. On cosponsor prediction it reaches only 74% (117) and 60% (118) of sponsor history. It never sees our engineered pair features, such as how often a candidate backed this sponsor, and learns them from the raw tables worse than a simple count. A general architecture is no substitute for task-specific features and relations, the same lesson our own models taught.

### What else we tried

![What else we tried](report_figures/tables/t11_what_else.png)

*Lineage and prefix training use 10 seeds on cosponsor prediction (prefix training's change is over lineage). All advancement values and the other ideas use 3 seeds. Seed standard deviations are 0.002 to 0.009, so no advancement idea is distinguishable from the reference.*

The GraphGym design gained +0.006 on Congress 116 but only +0.003 on 115, below the bar, and lost 0.011 on test: the winner's curse of picking the best of many candidates on one validation set. This is why every change must beat the reference on **both** validation Congresses.

On advancement, nothing beat LightGCN-feat beyond seed noise. Even lineage failed there, although 28.6% of bills whose predecessor was reported advance themselves, against 6.6% overall, likely because the sponsor's and committees' past report rates already carry much of that signal. Advancement looks feature-limited: committee gatekeeping depends on information our graph lacks, such as committee membership and chairs, leadership priorities and bill text.

**The lesson:** the changes that worked first confirmed, in the data, that the model was missing a strong signal. Ideas that re-encoded information already in the pair features added at most a few thousandths.

## Final results

The table brings together the best model of each kind on fold 117 and on **Congress 118, the locked test**, scored once with every choice frozen. For Congress 118, Congress 117 only sets the number of epochs (and, for trained Kumo, the AutoML trial), and we retrain on 109-117.

![Final results](report_figures/tables/t12_final_results.png)

*† Scored on 200 random bills per Congress with the same pools. These bills are easier than average, so compare this row only with sponsor history on the same sample. Every other row is scored on all bills.*

The findings hold on the Congress nothing was tuned on. On cosponsor prediction, the final model's top 20 holds almost half of a bill's future cosponsors (Recall@20 0.455 on 117 and 0.448 on 118), about +0.06 (16%) over the best baseline on both test Congresses and about 51% over the best heuristic on 118. Lineage alone also scores 0.448 on 118, so the gain is lineage's. On advancement, LightGCN-feat stays best (0.815), with gradient-boosted trees close behind (0.811). Kumo, frozen or trained, stays below the heuristics on both tasks. Locked-test results for every trained baseline are in the [technical appendix](https://github.com/AlexRivas502/cs224w-bill-cosponsor-prediction/blob/main/TECHNICAL_APPENDIX.md).

## Conclusion

We set out to predict, on the day a bill is introduced, whether it will leave committee and who will sign on next, and much of the work went into making that question leak-free. Four lessons stand out.

- **Strong features come first.** On both tasks, most of the gain over heuristics comes from what a model sees without the graph: the bill's own features for advancement and the pair features for cosponsor prediction.
- **The graph helps when it carries new information.** Better message passing on the same graph added a few thousandths, while a relation the data always had, a bill's earlier versions, added +0.04. Checking that a signal is missing, then testing it cheaply as plain counts, best predicted what would work.
- **Validation needs care at this resolution.** Seed noise is the size of the effects we chased, and requiring gains on two validation Congresses kept a lucky design out.
- **A general relational model is a reference, not a shortcut.** Kumo, frozen or trained on our tables, stayed below simple heuristics on both tasks. Like the small gains from better message passing, its gap says the signal lives in task-specific features and relations.

**Limitations and next steps.** Our results come from one fold plus the locked test, so running all six rolling folds would firm them up, and ideas we did not adopt were run with 3 seeds. Advancement likely needs new information rather than new models: committee membership and chairs, leadership roles, and bill text as introduced. Lineage could match on bill text to catch renamed reintroductions, and an extended label (reported *or* passed a chamber) would capture bills passed without a committee report.

## Code

- `CS224W - 01 Data Parsing.ipynb` and `src/data_processing/`: data download and the XML-to-Parquet ETL. Parsed tables are in `data/parsed/`.
- `CS224W - 02 Data Exploration.ipynb` and `src/exploration/`: the evidence for the split and the exploration charts.
- `CS224W - 03 Heuristic & Graph Baselines.ipynb` and `src/baselines/`: every baseline in this post.
- `CS224W - 04 Kumo Relational.ipynb` (frozen Kumo), and `local_notebooks/CS224W - 04 Kumo Engine (trained GNN, local GPU).ipynb` with `src/kumo_trained/` (trained Kumo).
- `CS224W - 05 Graph Based Improvements.ipynb` and `src/improvements/`: lineage edges, prefix training and the other ideas. The 10-seed GPU runs and the locked-test scoring are in `local_notebooks/`.

## References

[1] Sotoudeh, S., et al. (2026) A network-based measure of cosponsorship influence on bill passage in the United States House of Representatives. *EPJ Data Science*.
[2] Russo, G., et al. (2023) Helping a friend or supporting a cause? Disentangling active and passive cosponsorship in the U.S. Congress. *ACL 2023*, pp. 2952-2969.
[3] Robinson, J., et al. (2024) RelBench: A benchmark for deep learning on relational databases. *arXiv:2407.20060*.
[4] Hudovernik, V., et al. (2026) KumoRFM-2: Scaling foundation models for relational learning. *arXiv:2604.12596*.
[5] NVIDIA (2026) Kumo Relational model card, version 1.0.0.
[6] Library of Congress. Congress.gov API. https://github.com/LibraryOfCongress/api.congress.gov
[7] U.S. Government Publishing Office. GovInfo bulk data repository. https://www.govinfo.gov/bulkdata
[8] Hamilton, W., Ying, R. & Leskovec, J. (2017) Inductive representation learning on large graphs. *NeurIPS*.
[9] Schlichtkrull, M., et al. (2018) Modeling relational data with graph convolutional networks. *The Semantic Web*, pp. 593-607.
[10] He, X., et al. (2020) LightGCN: Simplifying and powering graph convolution network for recommendation. *SIGIR*.
[11] Fey, M., et al. (2023) Relational deep learning: Graph representation learning on relational databases. *arXiv:2312.04615*.
[12] Ying, R., He, R., Chen, K., Eksombatchai, P., Hamilton, W. & Leskovec, J. (2018) Graph convolutional neural networks for web-scale recommender systems. *KDD*.
[13] Rendle, S., Freudenthaler, C., Gantner, Z. & Schmidt-Thieme, L. (2009) BPR: Bayesian personalized ranking from implicit feedback. *UAI*.
[14] Loshchilov, I. & Hutter, F. (2019) Decoupled weight decay regularization. *ICLR*.
[15] Rong, Y., Huang, W., Xu, T. & Huang, J. (2020) DropEdge: Towards deep graph convolutional networks on node classification. *ICLR*.
[16] Wu, F., Souza, A., Zhang, T., Fifty, C., Yu, T. & Weinberger, K. (2019) Simplifying graph convolutional networks. *ICML*.
[17] Frasca, F., Rossi, E., Eynard, D., Chamberlain, B., Bronstein, M. & Monti, F. (2020) SIGN: Scalable inception graph neural networks. *arXiv:2004.11198*.
[18] Krutz, G. S. (2005) Issues and institutions: "Winnowing" in the U.S. Congress. *American Journal of Political Science*, 49(2), 313-326.
[19] Wilkerson, J., Smith, D. & Stramp, N. (2015) Tracing the flow of policy ideas in legislatures: A text reuse approach. *American Journal of Political Science*, 59(4), 943-956.
[20] Gorishniy, Y., et al. (2024) TabR: Tabular deep learning meets nearest neighbors. *ICLR*.
[21] Shi, Y., et al. (2021) Masked label prediction: Unified message passing model for semi-supervised classification. *IJCAI*.
[22] You, J., Ying, R. & Leskovec, J. (2020) Design space for graph neural networks. *NeurIPS*.
[23] Kothapalli, V., Ranjan, R., Hudovernik, V., Dwivedi, V. P., Hoffart, J., Guestrin, C. & Leskovec, J. (2026) PluRel: Synthetic data unlocks scaling laws for relational foundation models. *ICML*. arXiv:2602.04029.
[24] You, J., Ying, R., Ren, X., Hamilton, W. & Leskovec, J. (2018) GraphRNN: Generating realistic graphs with deep auto-regressive models. *ICML*.
[25] Kempe, D., Kleinberg, J. & Tardos, E. (2003) Maximizing the spread of influence through a social network. *KDD*.
[26] Ivanov, S. & Prokhorenkova, L. (2021) Boost then convolve: Gradient boosting meets graph neural networks. *ICLR*.
[27] Lee, C., Zame, W., Yoon, J. & van der Schaar, M. (2018) DeepHit: A deep learning approach to survival analysis with competing risks. *AAAI*.
[28] You, J., Du, T. & Leskovec, J. (2022) ROLAND: Graph learning framework for dynamic graphs. *KDD*.
[29] NVIDIA (2026) Kumo Engine 1.2.0. https://pypi.org/project/kumo-engine/
