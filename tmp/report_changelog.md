# Report changelog

Hi Andrew. These are the changes made to your shortened report. It goes from 6,017 to 6,554 words, about 2 minutes more reading time, within our 5-minute limit. Everything else in your version is unchanged.

**Files**
- `final_report.md`: your short version with the changes below. It uses local figure paths.
- `final_report_hackmd.md`: the same text with hackmd image links. The two files differ only in the 9 image lines, so paste this one into hackmd.
- `TECHNICAL_APPENDIX.md` (new): the previous long version. Both "technical appendix" links now point to it on GitHub.
- `report_figures/fig_kumo_icl.png.png` was renamed to `fig_kumo_icl.png`.
- `src/baselines_results/kumo_dev_label_reference/` (new): the script and results for the same-label comparison described under Kumo below.

## Kumo

**Same-label comparison for advancement.** Section 5.4 compared Kumo's AUROC, scored on the broader development label, with our committee heuristic, scored on our label. So we scored our committee heuristic and gradient-boosted trees on your label and the same bills. Your label rule and cohort reproduce exactly: 1,033 positives in Congress 117, and a 9.2% base rate in 118, which matches your random AP of 0.093.

| Development label, AUROC | Congress 117 | Congress 118 |
|---|:---:|:---:|
| Kumo Relational (frozen, ICL) | 0.671 | 0.667 |
| Committee report rate | 0.759 | 0.741 |
| Gradient-boosted trees (3 seeds) | 0.847 | 0.825 |

The conclusion holds on Kumo's own label: below the heuristic and well below the trees. This table replaces the old Kumo table in 5.4. The "AUROC only, and even that is approximate" sentence is now "absolute numbers are not comparable with Section 5.3", followed by the fair comparison.

**Other Kumo edits**
- 5.4: Kumo's interval is labeled as over context samples, not our sponsor bootstrap.
- 5.4: added that the undated committee referrals can only help Kumo, so its numbers are if anything optimistic.
- 5.4 ablations: added that Kumo is not fully deterministic between runs, so single-sample ablations are read only for large effects.
- Section 3: disclosed that an early exploratory run (V1: House bills, calendar label) had already scored Congress 118 once, with nothing chosen from it. "Its clean test" is now "its cleaner test".
- 6.3: removed the two Kumo rows and their footnote from the results table. The same 50-bill comparison is in 6.4 and in the final table. The closing sentence of 6.3 now points to 6.4.
- 8: the ‡ footnote now gives the heuristic's score on the development label instead of "approximate comparison only".
- 9, limitations: added the undated committee referrals to the list of things a Kumo rerun should fix.
- Abstract: "trails the trained models on advancement" became "scores below a committee heuristic on advancement (both scored on a broader label)".

## Content brought back

- **Hyperparameter tuning (4.4).** Our mentor asked for this by name ("How were the hyperparameters fine-tuned?"). It's back as a compact paragraph covering how the defaults were chosen, an 8-row table of values tried and outcomes, the adoption rule and the flat surface.
- **Short configuration table (4.4).** Shows only what differs between the four models.
- **Pair features (4.1).** The full description is back: 15 features from the previous three Congresses and 7 for the current Congress. The mentor asked about the augmented features, and the report's main finding is that these features carry most of the gain.
- **Former-backers figure (7.2, new Figure 8).** This is the evidence for lineage, our main contribution. The lineage graph is now Figure 9.

## Fixes

- Seven figure references pointed to old numbers or to removed figures (lines 34, 84, 94, 118, 154, 160 and 220 of your version). All now point to the right figure. The censoring reference now points to Section 3.
- **Abstract**
  - "The results hold on a locked test Congress" became "The baseline results hold". The final model's Congress 118 score is still a placeholder.
  - Added a blank line before `---`, which some renderers otherwise read as a heading underline.
- 6.3: "+0.004 to +0.012" mixed the validation and test ranges. It now reads "+0.004 to +0.007 on validation and +0.006 to +0.012 on test".
- References [12] to [19] were no longer cited. They are cited again:
  - PinSAGE [12] and SGC [16] in the features and configuration tables.
  - BPR [13], AdamW [14], DropEdge [15] and SIGN [17] in the tuning tables.
  - Krutz [18] in 5.1 (winnowing).
  - Wilkerson et al. [19] in the lineage motivation (text reuse).
- **Style**
  - Removed 20 semicolons and 6 en dashes.
  - Changed "neighbour" spelling to US "neighbor".

## Still open

1. **Rerun Kumo on our label** (notebook 04, cells 31 and 100), with committee referrals cut by date. That would let 5.4 sit next to 5.3 directly, and the same-label table could go.
2. **Check the quoted ablation numbers against stored outputs.** Several 5.4 numbers come from markdown tables whose code isn't in the notebook, and the stored outputs differ. For example, the full-table ablation shows 0.679 / 0.274 stored against 0.698 / 0.320 quoted. Either quote numbers a cell produced, or confirm the reruns. The list is in `kumo_notes.md`, check 4.
3. **Final model on Congress 118 (Alex).** The "[to be added]" in Section 8 gets filled once the 10-seed improvements run finishes. The improvement numbers also get updated to 10 seeds then.
4. **Appendix Kumo sections.** `TECHNICAL_APPENDIX.md` still has the older Kumo text, including the "to be added" placeholder in its 5.4. The main report takes precedence, as its header says, but it's worth a sync before submission.
