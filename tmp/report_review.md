# Review of the shortened report

Compares the long version (`..._1796932215673.md`, 11,839 words, 16 figures) with the short one (`Predicting Bill Advancement ... Congress.gov Data.md`, 6,017 words, 8 figures). Line numbers refer to the short version.

**Reading time.** At Medium's 265 words per minute plus image time, the short version is about 24 minutes, or about 22 without the references. The +5 minute budget is therefore roughly 1,100 to 1,300 words. The proposals below add about 370 words and one figure (about +2 minutes), which leaves room for one of the optional items at the end.

**Overall.** The cut is well judged. The story is clearer, the Kumo sections are tighter and more honest than before, and most of the removed figures only illustrated numbers that are still in the text. My pushback is on three things: the hyperparameter section, which the mentor asked for by name; the evidence behind lineage, our main contribution; and a set of broken references and comparisons that a grader would notice.

---

## 1. Must fix (correctness, no reading-time cost)

**Broken figure references.** The figures were renumbered but the text was not.

| Line | Says | Should say |
|---|---|---|
| 34 | "(Figure 3)" for censoring | The censoring figure was removed. Use "(Section 3)" |
| 84 | "(Figure 6)" | Figure 4 |
| 94 | "Figure 7 shows this" | Figure 5 |
| 118 | "(Figure 9)" | Figure 6 |
| 154 | "echoing Figure 9" | Figure 6 |
| 160 | "(Figure 10)" | Figure 7 |
| 220 | "(Figure 16)" | Figure 8 |

**"[technical appendix](link)" appears twice (lines 106 and 282) and links to nothing.** Proposal: commit the long version to the repo as `TECHNICAL_APPENDIX.md` and link to it on GitHub. That keeps every cut detail (full configurations, every baseline on Congress 118, the ablations) one click away. It also lets the short report say "details in the appendix" with a clear conscience.

**Kumo advancement is still compared across labels.**
- Line 152 puts Kumo's AUROC (0.671 and 0.667, broader label) next to the committee heuristic (0.726 and 0.721, our label). The abstract says "trails the trained models", and the conclusion makes a similar claim.
- Line 145 says the comparison is "approximate", but AUROC on a different set of positives is a different task, not an approximation.
- Options, best first:
  1. Rerun Kumo's final configuration on our label. This is a one-cell change in cells 31 and 100 of notebook 04.
  2. Score the committee heuristic and gradient-boosted trees on Andrew's development label. That gives Kumo a fair comparison on its own label, and Alex can run it in minutes.
  3. Failing both, reword line 152 and the abstract to describe Kumo only on its own terms, without the "below the heuristic" comparison. For example: "Kumo reached AUROC 0.67 on a broader label in both Congresses."

**The abstract overclaims the locked test.** "The results hold on a locked test Congress" is true for the baselines, but the final model's Congress 118 score is still "[to be added]" (line 273). Until it is filled in, say "The baseline results hold on a locked test Congress".

**Mixed ranges.** Line 192, "message passing adds only +0.004 to +0.012", merges the validation range (+0.004 to +0.007) with the test range (+0.006 to +0.012). Say "+0.004 to +0.007 on validation and +0.006 to +0.012 on test", as the long version did.

**Uncited references.** [12] to [19] are no longer cited.
- Restoring section 2 below cites [12] to [17] again.
- [19] (Wilkerson et al., text reuse) belongs in the lineage motivation (line 218). It is prior work for exactly our idea.
- [18] (Krutz, "winnowing") fits the low base rate sentence in 5.1.
- Otherwise drop them.

**Style rules from the earlier pass were reintroduced.** There are 20 semicolons and 6 en dashes (the abstract, lines 92, 94, 104, 126, 141, 174, 190, 192, 242, 257, 259, 261, 290, 293, and ranges such as "109–115"). The rest of the report uses hyphens in ranges and avoids semicolons. Spelling is also mixed ("neighbours" and "neighbourhood" against "labeled" and "neighborhood" elsewhere). Standardize to US spelling. These are mechanical, and Alex can fix them in one pass when merging.

**Markdown.** The abstract (line 6) is followed directly by `---` with no blank line. Some renderers treat that as a heading underline. Add a blank line.

## 2. Bring back: hyperparameter tuning and the model configurations (+~330 words)

The mentor's notes asked, word for word: "How were the hyperparameters fine-tuned? Include information about augmented features." The short version answers in three sentences (line 106) and moves the rest to an appendix that does not exist yet. This is the one cut I would reverse. It is cheap to restore in compact form. Suggested replacement for the second paragraph of 4.4:

> **How we chose the hyperparameters.** Validation decides and test is only reported. We set every default before seeing any score, from the lectures, the papers we build on [2, 8, 9, 10] and the structure of the data. Two layers, because the signal runs legislator to bill to legislator, and both [2] and [9] use two. Mean aggregation, so a prolific cosponsor with 1,000 history edges stays on the same scale as a freshman with 10. LayerNorm, because degree statistics differ between Congress graphs. Learning rate 3e-3, between the 1e-4 of [2] and the 1e-2 of [9]. We then varied one setting at a time around these defaults on validation only (about 85 runs). Advancement used the mean AUROC over validation Congresses 114 to 116, a steadier signal than one Congress.
>
> | Setting | Values tried | Outcome |
> |---|---|---|
> | Learning rate | 1e-3, 3e-3 (3e-4 to 3e-3 for LightGCN-feat) | Defaults best |
> | Width | 64, 128, 256 | Equal within noise |
> | Dropout | 0.2, 0.3, 0.5 | 0.5 adopted for LightGCN-feat on advancement only |
> | DropEdge [15] | 0, 0.1, 0.2 | Equal within noise |
> | History window | 2 or 3 Congresses | 2 worse |
> | Cosponsor loss | Listwise softmax, BPR [13] | BPR 0.003 to 0.005 worse |
> | Weight decay (AdamW [14]) | 1e-4, 1e-3, 1e-2 | Larger equal or worse |
> | R-GCN bases | 4, 8 | 8 gave +0.005 AUROC, below the bar |
>
> A change had to beat the default by more than 0.005 Recall@20 or 0.01 AUROC, about two seed standard deviations. The surface was flat. The seeds of the defaults already differed by 0.001 to 0.006, and no setting gained more than that. Only dropout 0.5 for LightGCN-feat on advancement was adopted, because it won in all 6 seed-by-Congress checks even though its +0.004 gain was below the bar. Section 7.4 tests whether the flat surface was real with a GraphGym design search.

Also keep a five-row version of the old configuration table, showing only what differs between the models. Full parameter details can live in the appendix.

| | HeteroSAGE | R-GCN | LightGCN-feat | PairMLP |
|---|---|---|---|---|
| Message passing | One SAGEConv per relation (11) | 11 relations, 4 shared bases | Fixed Â^j X, hops concatenated as in SIGN [17] | None |
| DropEdge | 0.1 | 0.2 | None | None |
| Learning rate | 3e-3 | 3e-3 | 1e-3 | 3e-3 |
| Dropout | 0.2 | 0.2 | 0.2 cosponsor, 0.5 advancement | 0.2 |
| Parameters (cosponsor) | 686k | 291k | 463k | 125k |

## 3. Bring back: what the pair features are (+~60 words)

This is the "augmented features" half of the mentor's note, and it is also our central finding: "most of the gain comes from the pair features". Yet line 74 describes them in one sentence. Restore the long version's description at the end of 4.1:

> Fifteen come from the three previous Congresses: how often the candidate backed this sponsor and the reverse, popularity, 1- and 2-hop random-walk proximity, co-support with the day-0 cosponsors, same caucus or state, and a few flags. Seven repeat the main ones for the current Congress up to the cutoff day. All are computed only from events dated on or before the bill's cutoff.

## 4. Figures

| Cut figure | Verdict |
|---|---|
| Random-split leakage | Fine. The 40% stays in the text |
| Censoring | Fine (fix the line 34 reference) |
| Advancement rate by Congress | Fine |
| Party and repeat cosponsors | Fine. The numbers are in 1 and 6.2 |
| New legislators | Fine. The numbers are in 6.2 |
| Diagnosis (GNNs against PairMLP) | Fine. The 6.3 table carries it |
| Reintroduction share | Fine, if the next one comes back |
| **Former backers return** | **Bring back in 7.2.** Lineage is our main novel contribution, and this figure is the evidence that the missing signal exists (44% to 52% of cosponsors backed a predecessor, against 7% to 8% for random bills). Without it, the only figure in Section 7 is the graph diagram, and the "the change that worked first confirmed the signal in the data" lesson (line 263) has nothing visual behind it |
| Predecessor outcome (advancement) | Fine. The number is in the text |
| Support growth (prefix training) | Fine. The numbers are in the text |

## 5. Reduce to compensate (−~60 words)

- **Kumo cosponsor rows appear three times:** the 6.3 table, the 6.4 table and the final table. Drop the two Kumo rows and the dagger note from the 6.3 table, and keep the sentence at the end of 6.3. 6.4 already has the full comparison on the same 50 bills, which is the only fair place for it.
- Optionally merge 9's "A frozen foundation model is a useful reference" bullet into the Kumo sentence of 8. Nothing else needs cutting at this budget.

## 6. Optional, if there is room left

In order of value:
1. **Diagnosis figure in 7.1** (Recall@20 for heuristics, PairMLP and the GNNs). It is the visual pivot from "baselines" to "improvements", but the 6.3 table already makes the point.
2. **One sentence per baseline on why it fits the task**, back in 5.2 and 6.2. The long version justified every baseline. Graders often look for that, and the short version only implies it.
3. **The 118 baseline table** in 8, if the appendix link is not ready by submission.

## Net change

| Change | Words |
|---|---|
| Tuning paragraph and search table | +250 |
| Short configuration table | +80 |
| Pair-feature detail | +60 |
| Backers-return figure and caption | +40 (plus about 10 s of image time) |
| Kumo rows out of the 6.3 table | −60 |
| **Total** | **about +370 words, about +1.5 to 2 minutes** |
