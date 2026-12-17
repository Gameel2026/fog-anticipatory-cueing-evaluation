# Anticipatory cue controllers for freezing of gait: code and results

This repository holds the analysis code and the result tables for the manuscript "Most apparent anticipation of freezing of gait by wearable cue controllers arises from evaluation choices: a six-cohort study with validated chance references". It contains code (`code/`) and result files (`results/`) only. No participant data are included.

## Citation

Please cite the archived release using `CITATION.cff`.

## Requirements

Python 3.8 with NumPy (1.24.3 or 1.19.2), SciPy 1.5.2, scikit-learn 1.3.2, pandas 1.1.3 and Matplotlib. PyTorch 1.13.1 is needed only for the self-supervised encoder (`devcheck_ssl.py`).

## Data

All six cohorts are public and must be downloaded from their sources:

| Cohort | Source |
|---|---|
| Twente | 4TU.ResearchData, doi:10.4121/40e06061-f441-43b5-9235-006829206509 |
| tdcsfog, defog | Zenodo, doi:10.5281/zenodo.12565292 |
| FoG-STAR (version 3.0) | Zenodo, doi:10.5281/zenodo.17838806 |
| Multimodal (version 3) | Mendeley Data, doi:10.17632/r8gmbtv7w2.3 |
| DAPHNET | UCI Machine Learning Repository, doi:10.24432/C56K78 |

## Folder layout and data locations

The scripts read and write their result folders (`results_mx3`, `results_mx4`, `results_mx5`, `results_devcheck`) next to themselves. Copy the contents of `code/` and of `results/` into one working folder and run every command below from that folder:

```bat
xcopy code work /E /I
xcopy results work /E /I
cd work
mkdir paper_v2\data
```

`devcheck_table1.py` writes `paper_v2\data\table1_cohorts.csv` (shipped as `results/paper_v2_data/table1_cohorts.csv`) and `paper_figures.py` writes `paper_v2\figures\`.

Data locations:

- Twente: the downloaded files in a folder `Twente dataset` inside the working folder.
- FoG-STAR: `FoG STAR\sensor_data.csv` inside the working folder.
- tdcsfog and defog: the competition files in `kaggle_fog\Competition Dataset` inside the working folder, or in `<folder>\Competition Dataset` with `set FOG_KAGGLE=<folder>`. Set `ROOT` and `OUT` at the top of `kaggle_convert.py` to `<folder>\Competition Dataset` and `<folder>\daphnet_format`.
- Multimodal: `set FOG_LI_RAW=<the "Filtered Data" folder of the release>`.
- DAPHNET: `set FOG_DAPHNET=<folder with the S*R*.txt files>` and `set FOG_DAPHNET_RAW=<the same folder>` (the second is read by `devcheck_info.py`).

## Commands, in the order to run them

The commands are written for the Anaconda Prompt; in a `.bat` file write `%%c` instead of `%c`. Seeds are 42, 1, 2, 3 and 4. Each stage reads the outputs and checkpoints of the stages before it. The commands of stages 1 to 5 are taken from the run logs; those of stage 6 are the ones rerun for the release check.

Stage 1, conversion. Only `kaggle_convert.py` is needed later (it writes the subject mapping read by `mx4_reeval.py`); the other two write DAPHNET-format copies that no later stage reads.

```bat
python kaggle_convert.py
python fogstar_convert.py
python li_convert.py
```

Stage 2, defog labels. The 46 defog recordings released without FoG type are relabelled inside `mx4_reeval.py` when the defog cohort is built: a row is FoG when it falls inside an event of `events.csv`. `devcheck_notype.py` checks the released files against `events.csv` and `tasks.csv`.

```bat
python devcheck_notype.py
```

Stage 3, chance references and their validation. `recompute_merged.py` checks that the folder `reference_selection` (shipped in `results/`) is present.

```bat
for %c in (twente tdcsfog fogstar multimodal daphnet) do python recompute_merged.py refs %c
python mx4_reeval.py refs --cohort defog
python mx4_reeval.py align --cohort defog
python mx4_reeval.py gtimeval --cohort defog
```

Stage 3, detection controller D, and the defog fits. `defog_refit.py` runs, for one seed at a time, the defog fits of stages 3 to 5 (D, A, H, the controllers at equal cue-on time and HGB-D) after checking the hash of the rebuilt labels. The check needs the defog cohort file, written by the `refs` stage, and the feature files, written by the `gtime` stage before it. The stage commands that follow reuse its checkpoints for defog.

```bat
python mx3_twente.py primary
python mx3_twente.py seeds
python mx3_twente.py secondary
python mx5_anticipation.py gtime --cohort defog
python defog_refit.py check
for %c in (42 1 2 3 4) do python defog_refit.py %c
python defog_refit.py secondary
for %c in (tdcsfog defog fogstar multimodal daphnet) do python mx4_reeval.py primary --cohort %c
for %c in (tdcsfog defog fogstar multimodal daphnet) do python mx4_reeval.py seeds --cohort %c
for %c in (tdcsfog defog fogstar multimodal daphnet) do python mx4_reeval.py secondary --cohort %c
```

Stage 4, random forest controllers D* and A, gradient boosting controller H, equal cue-on time, burden curves and chance tests.

```bat
for %c in (twente tdcsfog defog fogstar multimodal daphnet) do python mx5_anticipation.py run --cohort %c
for %c in (twente tdcsfog defog fogstar multimodal daphnet) do python mx5_anticipation.py budget --cohort %c
for %c in (twente tdcsfog fogstar multimodal daphnet) do python mx5_anticipation.py gtime --cohort %c
for %c in (twente tdcsfog defog fogstar multimodal daphnet) do python mx5_anticipation.py context --cohort %c
for %c in (twente tdcsfog defog fogstar multimodal daphnet) do python mx5_anticipation.py chance --cohort %c
```

Stage 5, gradient boosting controller on the detection target (HGB-D; for defog fitted by `defog_refit.py`), the tests on D and the Holm families, and the per-participant terms at equal realised cue-on time.

```bat
for %c in (twente tdcsfog fogstar multimodal daphnet) do python devcheck_learner.py %c 42,1,2,3,4
for %c in (tdcsfog defog fogstar multimodal daphnet) do python mx4_reeval.py kmerged --cohort %c --seeds 42
python mx4_reeval.py final
python mx5_anticipation.py final
for %c in (twente tdcsfog defog fogstar multimodal daphnet) do python devcheck_ctl.py base %c 42,1,2,3,4
```

Further models for Table 4 (hybrid, soft targets, stacking) and Figure 4c (self-supervised encoder).

```bat
for %c in (twente tdcsfog daphnet multimodal fogstar) do python devcheck_hybrid2.py %c 42,1,2,3,4
python devcheck_soft.py twente 42
python devcheck_soft.py tdcsfog 42
python devcheck_soft_eval.py cues
python devcheck_stack.py twente 42
python devcheck_stack.py tdcsfog 42
python devcheck_ssl.py all
python devcheck_ssl.py pretrain 0
python devcheck_ssl.py pretrain 1
```

Stage 6, analyses behind the tables and figures. These commands were rerun for the release check (see "What can be regenerated").

```bat
python devcheck_chancecorr.py run
python devcheck_chancecorr.py cohort
python devcheck_onsetchance.py run
python devcheck_inflation.py capped
python devcheck_inflation.py capped twente
python devcheck_inflation.py terms
python devcheck_inflation.py summary
python devcheck_table1.py
python devcheck_episodes.py
python devcheck_anchor.py
python devcheck_table3.py
python devcheck_fig3data.py
python devcheck_seeds.py
python devcheck_lopo_main.py
python devcheck_onset.py
python devcheck_d_secondary.py
python devcheck_zone.py
python devcheck_onoff.py
python devcheck_onoffchance.py
python devcheck_matchedchance.py
python devcheck_n10.py
python devcheck_n15.py
python devcheck_hybrid2_eval.py seeds5 42,1,2,3,4
python devcheck_soft_eval.py
python devcheck_stack_eval.py 42 twente,tdcsfog dev
python devcheck_learnerfd.py
python devcheck_learnerchance.py
python devcheck_bca.py
for %c in (twente tdcsfog daphnet multimodal) do python devcheck_info.py %c
for %c in (twente tdcsfog defog fogstar multimodal daphnet) do python devcheck_bound_all.py %c
python devcheck_screen_defog.py
for %c in (twente tdcsfog) do python devcheck_stride.py %c
python devcheck_turn.py multimodal
python devcheck_physio.py
python devcheck_ssl.py eval
python paper_figures.py 1 2 3 4
```

Robustness analyses added in version 1.0.2: p values of the tests against chance from 10,000 surrogates and the Holm families recomputed with them (Table 3), and the Table 4 rows "Five cohorts", "Cohort weighting", "Learner without defog", "Start lead", "Between-participant variation" and "Personal calibration". `devcheck_eqterms.py` is a module read by `devcheck_fivecohort.py` and `devcheck_cueon_range.py`. `devcheck_het.py` uses the conservative null (deviations of each seed pooled); with `set NULL=indep` it uses a null with independent seeds instead and writes `participant_variation_indep.csv`. `devcheck_personal.py` reads the scores of controller A written by `devcheck_target.py`.

```bat
python devcheck_surr10k.py
python devcheck_surr10k_holm.py
python devcheck_surr10k_mde.py
python devcheck_fivecohort.py
python devcheck_cueon_range.py
python devcheck_lead.py tdcsfog,daphnet,multimodal 42,1,2,3,4
python devcheck_lead_summary.py
python devcheck_het.py
for %c in (twente tdcsfog) do python devcheck_target.py %c
for %c in (twente tdcsfog) do python devcheck_personal.py %c
python devcheck_personal_eval.py
```

`devcheck_episodes.py` reads the coverage references in `reference_selection/<cohort>/refs_primary.json`, chosen in a first pass before the merged timely rule and the defog label rebuild. They set only the per-episode chance columns of its outputs (`null_det`, `null_tim`), not the FoG types used in Table 1.

## Where each table and figure comes from

| Item | Script | Result file(s) in `results/` |
|---|---|---|
| Table 1, cohorts | `devcheck_table1.py`, `devcheck_episodes.py` | `paper_v2_data/table1_cohorts.csv`; FoG types: `results_devcheck/episodes/episodes_<cohort>_seed42.csv`; references: `results_mx3/refs_primary.json`, `results_mx4/<cohort>/refs_primary.json`, `results_mx3/refs_validation.csv`, `results_mx4/<cohort>/refs_raw_pvalues.csv` |
| Table 2, conventional performance | `devcheck_anchor.py` | `results_devcheck/controllers/conventional_anchor_seed42.csv` |
| Table 3, upper part | `devcheck_chancecorr.py run`, then `devcheck_table3.py`; four-cohort column: `devcheck_fig3data.py`, `devcheck_seeds.py` | `results_devcheck/controllers/equal_cueon_chance_corrected_pooled3_table.csv`, `equal_cueon_by_cohort_seed.csv`, `seed_aggregated_decomposition_merged.csv`; per-participant terms: `results_devcheck/chancecorr/` is not shipped (binary); rerun `devcheck_chancecorr.py run` |
| Table 3, per cohort | `devcheck_chancecorr.py cohort`, `devcheck_fig3data.py` | `results_devcheck/controllers/equal_cueon_chance_corrected_by_cohort.csv`, `equal_cueon_by_cohort_seed.csv` |
| Table 3, Holm p values | `mx4_reeval.py` (stages `kmerged` and `final`) and `mx5_anticipation.py` (stage `final`) with 1000 surrogates, then `devcheck_surr10k.py` and `devcheck_surr10k_holm.py` (p values of the tests against chance from 10,000 surrogates; expected counts from 1000) | `results_devcheck/surr10k/holm_families_seed42_10000.csv` (column `p_holm_10000`; per cohort: `results_devcheck/surr10k/<cohort>_seed42.csv`); 1000-surrogate files: columns on D `results_mx4/hypotheses_all_cohorts_seed42.csv` (from `results_mx4/<cohort>/hypotheses_seed42_k.csv`), columns on A and H `results_mx5/hypotheses_all_cohorts_seed42.csv`, `results_mx5/hypotheses_hgb_all_cohorts_seed42.csv` |
| Table 4, seeds | `devcheck_chancecorr.py`, `devcheck_fig3data.py` | `results_devcheck/controllers/equal_cueon_chance_corrected.csv`, `equal_cueon_by_cohort_seed.csv` |
| Table 4, leave one participant out | `devcheck_lopo_main.py` | `results_devcheck/controllers/lopo_main_claim_pooled3.csv` |
| Table 4, onset annotation | `devcheck_onset.py`, `devcheck_onsetchance.py` | `results_devcheck/controllers/onset_shift_contrasts_seed42.csv`, `onset_shift_chance_corrected_pooled3.csv` |
| Table 4, specificity floor and pre-FoG length | `mx4_reeval.py` (stage `secondary`), `devcheck_d_secondary.py` | `results_mx4/<cohort>/secondary_metrics.csv`, `results_mx4/<cohort>/metrics_seed42.csv`, `results_devcheck/controllers/d_floor_prefog_seed42.csv` |
| Table 4, tolerance zone | `devcheck_zone.py` | `results_devcheck/controllers/tolerance_zone_main_claim.csv` |
| Table 4, medication state | `devcheck_onoff.py`, `devcheck_onoffchance.py` | `results_devcheck/controllers/on_off_main_claim.csv`, `on_off_chance_corrected.csv` |
| Table 4, FoG type | `devcheck_chancecorr.py` | `results_devcheck/controllers/equal_cueon_chance_corrected.csv` (scope "tdcsfog start hesitation") |
| Table 4, matched false-delivery rate | `devcheck_seeds.py`, `devcheck_matchedchance.py` | `results_devcheck/controllers/seed_aggregated_decomposition_merged.csv`, `matched_fd_chance_seed42_pooled3.csv` |
| Table 4, equal smoothing | `devcheck_n10.py` | `results_devcheck/controllers/n10_forced_smoothing_seed42.csv` |
| Table 4, reproducibility | `devcheck_n15.py` | printed comparison of one refitted fold with its saved checkpoint |
| Table 4, computation | stages 3 to 5 | `results/runtime_summary.csv` |
| Table 4, hybrid, soft targets, stacking | `devcheck_hybrid2.py`, `devcheck_hybrid2_eval.py`, `devcheck_soft.py`, `devcheck_soft_eval.py`, `devcheck_stack.py`, `devcheck_stack_eval.py` | `results_devcheck/controllers/hybrid2_contrasts_seeds5.csv`, `soft_contrasts_seed42.csv`, `stack_contrasts_dev.csv` |
| Table 4, five cohorts, cohort weighting, learner without defog | `devcheck_fivecohort.py` | `results_devcheck/robustness/five_cohorts_and_weighting.csv`, `learner_without_defog.csv` |
| Table 4, start lead | `devcheck_lead.py`, `devcheck_lead_summary.py` | `results_devcheck/robustness/lead_split.csv` |
| Table 4, between-participant variation | `devcheck_het.py` | `results_devcheck/robustness/participant_variation_corr.csv` (null with independent seeds: `participant_variation_indep.csv`) |
| Table 4, personal calibration | `devcheck_target.py`, `devcheck_personal.py`, `devcheck_personal_eval.py` | `results_devcheck/twente__personal_inclusion.csv`, `tdcsfog__personal_inclusion.csv`, `results_devcheck/robustness/personal_calibration.csv` |
| Figure 1 | `paper_figures.py 1` | schematic, no data |
| Figure 2 | `devcheck_inflation.py`, `devcheck_bca.py`, `paper_figures.py 2` | `results_devcheck/controllers/inflation_seed42.csv`, `bca_intervals.csv` |
| Figure 3 | `devcheck_fig3data.py`, `devcheck_chancecorr.py`, `devcheck_learnerfd.py`, `devcheck_learnerchance.py`, `devcheck_bca.py`, `paper_figures.py 3` | `results_devcheck/controllers/equal_cueon_by_cohort_seed.csv`, `equal_cueon_chance_corrected_by_cohort.csv`, `equal_cueon_chance_corrected.csv`, `learner_equal_cueon_5seeds.csv`, `learner_above_chance_by_cohort.csv`, `bca_intervals.csv` |
| Figure 4 | `devcheck_info.py`, `devcheck_bound_all.py`, `devcheck_stride.py`, `devcheck_turn.py`, `devcheck_physio.py`, `devcheck_ssl.py` (MiniRocket and the encoder, panel c), `paper_figures.py 4` | `results_devcheck/<cohort>__bound_all.csv`, `<cohort>__info_bound.csv`, `<cohort>__stride_bound.csv`, `multimodal__turn_bound.csv`, `multimodal__info_bound_physio.csv`, `results_devcheck/ssl/ssl_probe_results.csv` |
| Results text, learner comparison | `devcheck_learnerfd.py`, `devcheck_bca.py`, `devcheck_learnerchance.py` | `results_devcheck/controllers/learner_equal_cueon_5seeds.csv`, `bca_intervals.csv`, `learner_above_chance_by_cohort.csv` |
| Results text, minimum detectable difference in FoG-STAR | `devcheck_surr10k_mde.py` | `results_devcheck/surr10k/fogstar_k1_mde_10000.csv` |
| Discussion, false-delivery rates at a cue-on target of 10% | `devcheck_cueon_range.py` | `results_devcheck/robustness/cueon_target_range.csv` |

## What can be regenerated

- From the result files in this release alone, without data or checkpoints: Figures 1 to 4 (`paper_figures.py`; PNG and TIFF byte-identical to the submitted figures, PDF identical apart from its creation date), the Holm tables (`mx4_reeval.py final`, `mx5_anticipation.py final`, `devcheck_surr10k_holm.py`), `devcheck_inflation.py summary`, `devcheck_d_secondary.py` and `devcheck_matchedchance.py`. The numbers in Tables 1 to 4 are taken from the result files listed above; the reproducibility row of Table 4 is a printed comparison.
- Everything else needs the six public datasets (DOIs above) and the checkpoints of stages 3 to 5: fitted folds, held-out scores and cues, about 12 GB. The checkpoints are not included because of their size; they are rebuilt by running the commands above. With the checkpoints in place, the stage 6 commands, the `primary`, `secondary`, `kmerged` and `final` stages of `mx4_reeval.py`, the `primary` and `seeds` stages of `mx3_twente.py` and `mx5_anticipation.py final` were rerun for this release, and every table and figure file listed above was regenerated byte-identically, apart from the cases below. No model was refitted for this check, except the single fold of `devcheck_n15.py`; the chance references (stage 3) were not recomputed.
- Approximate computing time on the Intel Core i7-8750H laptop (12 threads):

| Stage | Time |
|---|---|
| 1 and 2, conversion and label check | not timed |
| 3, chance references | about 0.5 h per cohort (DAPHNET, FoG-STAR, Multimodal), 1 to 2 h (Twente, tdcsfog, defog) |
| 3, controller D, per seed | about 5 min (DAPHNET, FoG-STAR, Multimodal), 1.5 to 2.5 h (tdcsfog), 3 h (Twente), 2.5 to 5 h (defog) |
| 3 to 5, all defog fits, per seed (`defog_refit.py`) | about 11 h (D 4.6 h, A and H 4.6 h, controllers 0.5 h, HGB-D 1.3 h) |
| 4 and 5, other cohorts | not timed separately |
| Further models (hybrid, soft targets, stacking, encoder) | not timed |
| 6, analyses from checkpoints | about 3 h in total, of which `devcheck_n10.py` takes about 1 h |

  A full refit therefore takes several days on one laptop of this kind; the seeds were divided between two laptops (see "Computers").
- Numbers that depend on run time and cannot be reproduced exactly: `results/runtime_summary.csv` and the `runtime_seed*.json` files (Table 4, computation), and the rows "ms per window" in `twente__stride_bound.csv`, `tdcsfog__stride_bound.csv` and `multimodal__turn_bound.csv`.
- The scripts added in version 1.0.2 were rerun in a separate working folder from the checkpoints, and every result file they write was regenerated byte-identically. `devcheck_target.py` and `devcheck_personal.py` were not rerun; `devcheck_personal_eval.py` was rerun from their saved scores. The score and surrogate files of `devcheck_lead.py`, `devcheck_het.py` and `devcheck_personal.py` (`.npz`, `.npy`) are not shipped (binary).
- The `runtime_seed*.json` files written by stages 3 to 5 are not included because they record machine details; the run times are summarised in the manuscript (Table 4).
- `devcheck_screen_defog.py` repeats the screening bound that set the cohorts of the pooled tests for defog with the rebuilt labels (`results_precheck_chance/B1_bounds_defog_rebuilt_labels.csv`, and `B1_bounds_defog_rebuilt_labels_patientboot.csv` with a participant bootstrap). It reads the window features of the original screening from `results_mx2_external/cache_defog/cache_Trunk.pkl` when that file is present (not shipped) and otherwise extracts them from the converted files. Extracted again, the features differ in about 2% of windows (minimum, maximum and harmonic mean), and the 1–2 s rows change slightly; the lower 95% limit of D stays 0 in both files.
- Differences below the printed precision when rerun: six files (`equal_cueon_by_cohort_seed.csv`, `seed_aggregated_decomposition_merged.csv`, `equal_cueon_chance_corrected_by_cohort.csv`, `hybrid2_contrasts_seeds5.csv`, `soft_contrasts_seed42.csv`, `stack_contrasts_dev.csv`) differ by about 1e-14; `ssl_probe_results.csv` (PyTorch) by at most 8e-5; `tdcsfog__info_bound.csv`, computed with NumPy 1.19.2, shifts in the bootstrap limits and in the shuffled-null rows, while the net gain shown in Figure 4b is unchanged (0.02 [-0.12, 0.16]). Figure 4 drawn from rerun files therefore differs slightly from the submitted figure; drawn from the shipped files it is identical.

## Participant-level results

Per-participant counts for every controller, cohort and seed are in `results_mx3/per_patient_seed*.csv`, `results_mx4/<cohort>/per_patient_seed*.csv`, `results_mx5/<cohort>/burden_per_patient_seed*.csv`, `results_mx5/<cohort>/dual_per_patient_seed*.csv` and `results_devcheck/controllers/<cohort>/seed<seed>/terms_*.csv`. Every pooled estimate in the manuscript is a ratio of sums of these per-participant terms.

## Computers

Each seed of each cohort ran on one of two laptops under Windows 11 Pro (Intel Core i7-8750H with NumPy 1.24.3; Intel Core i5-1235U with NumPy 1.19.2; scikit-learn 1.3.2, SciPy 1.5.2 and pandas 1.1.3 on both). Fitted models are not shipped; saved scores and cues are reproduced by rerunning stages 3 to 5.

## Licence

The code (`code/`) is licensed under the MIT License (`LICENSE`); the result tables (`results/`) are licensed under CC BY 4.0 (`LICENSE-data`).
