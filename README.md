# Anticipatory cue controllers for freezing of gait: code and results

This repository holds the analysis code and the result tables for the manuscript "Published scoring rules for freezing of gait prediction mostly reward cueing time and provoking situations rather than the approach of an episode: a multi-cohort study". It contains code (`code/`) and result files (`results/`) only. No recordings, window labels or episode times are included. The result files hold counts, rates, thresholds and model results; some are given per participant, under the codes of this analysis or of the public release.

## Controller names

The code and the result files use short names. The manuscript uses names that state the learner and the training target.

| Name in code and result files | Name in the manuscript | Learner | Training target |
|---|---|---|---|
| `D*` | RF-detect | random forest | detection |
| `HGB-D` | GB-detect | gradient boosting | detection |
| `A` | RF-preFoG | random forest | pre-FoG |
| `H` | GB-preFoG | gradient boosting | pre-FoG |

`target` is the pre-FoG minus the detection target averaged over both learners, and `learner` is gradient boosting minus random forest averaged over both targets. `three_windows_6s` is the three-window rule, `single_window_2s` the single-window rule and `timely` a timely start of a merged delivery. Points are `own` (operating point of each controller), `eq` (equal realised cue-on time) and `0.05` to `0.40` (realised cue-on time).

Version 1.0.6, archived at Zenodo, doi:10.5281/zenodo.25301688 (all versions).

In the result files `chance`, `null`, `matched` and `expected by chance` name the same quantity: the credit obtained at matched control times without an episode. The manuscript divides it into general cueing and the situation.

## Weight of the cohorts

The main pooled values give every cohort equal weight. They are written with `set WEIGHT=cohorts` before `devcheck_v19main.py`, `devcheck_v19rest.py`, `devcheck_v19where.py`, `devcheck_v19zone.py`, `devcheck_v20main.py`, `devcheck_v21main.py`, `devcheck_v21share.py`, `devcheck_v21time.py`, `ratios6.py` and `final_spec_score.py tables`, and the result files then start with `equal_`. With `set WEIGHT=episodes` the values follow the number of episodes and the files have no prefix.

## Cue-credit decomposition for other data

`code/chance_share.py` is a standalone script (NumPy, SciPy and pandas). It needs only FoG labels and cue decisions and divides the share of credited episodes into general cueing (credit at any moment of the same participant without FoG), the situation (further credit at matched control times) and the approach of the episode (credit above matched control times). It reads one row per 0.5 s window in time order with the columns `participant`, `segment`, `fog` (0 or 1) and one or more cue columns (0 or 1), and optionally `element` (protocol element) and `activity`:

```bat
python chance_share.py windows.csv --out shares.csv
python chance_share.py windows.csv --cue cue_a cue_b --out shares.csv
```

`examples` holds a small synthetic recording set with three cues and the expected output:

```bat
cd examples
python make_example.py
python ../code/chance_share.py example_windows.csv --cue cue_random cue_situation cue_approach --out output.csv
```

`output.csv` should equal `expected_output.csv`. The credit of `cue_random` lies in general cueing, that of `cue_situation` in general cueing and the situation, and `cue_approach` shows a clear part for the approach of the episode.

`devcheck_chance_share.py <cohort>` checks the script against the code of the main analysis.

## Citation

Please cite the archived release using `CITATION.cff`.

## Requirements

Python 3.8 with NumPy (1.24.3 or 1.19.2), SciPy 1.5.2, scikit-learn 1.3.2, pandas 1.1.3 and Matplotlib. PyTorch 1.13.1 is needed only for the self-supervised encoder (`devcheck_ssl.py`).

## Data

All eight cohorts are public and must be downloaded from their sources:

| Cohort | Source |
|---|---|
| Twente | 4TU.ResearchData, doi:10.4121/40e06061-f441-43b5-9235-006829206509 |
| tdcsfog, defog | Zenodo, doi:10.5281/zenodo.12565292 |
| FoG-STAR (version 3.0) | Zenodo, doi:10.5281/zenodo.17838806 |
| Multimodal (version 3) | Mendeley Data, doi:10.17632/r8gmbtv7w2.3 |
| DAPHNET | UCI Machine Learning Repository, doi:10.24432/C56K78 |
| Stanford | https://github.com/stanfordnmbl/imu-fog-detection |
| ABC (version 7) | figshare, doi:10.6084/m9.figshare.14984667 |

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
- tdcsfog and defog: the competition files in `kaggle_fog\Competition Dataset` inside the working folder, or in `<folder>\Competition Dataset` with `set FOG_KAGGLE=<folder>`. `kaggle_convert.py` writes to `<folder>\daphnet_format`.
- Multimodal: `set FOG_LI_RAW=<the "Filtered Data" folder of the release>`.
- DAPHNET: `set FOG_DAPHNET=<folder with the S*R*.txt files>` and `set FOG_DAPHNET_RAW=<the same folder>` (the second is read by `devcheck_info.py`).
- Stanford: the repository of the original study in `Stanford dataset\imu-fog-detection-main` inside the working folder.
- ABC: the folder `imu\IMU` of the release in `ABC turning dataset` inside the working folder.

## Commands, in the order to run them

The commands are written for the Anaconda Prompt; in a `.bat` file write `%%c` instead of `%c`. Seeds are 42, 1, 2, 3 and 4. Each stage reads the outputs and checkpoints of the stages before it. The commands of stages 1 to 5 are taken from the run logs; those of stages 6 and 7 are listed in the order of the analysis.

Stage 1, conversion. Only `kaggle_convert.py` is needed later (it writes the subject mapping read by `mx4_reeval.py`); the other two write DAPHNET-format copies that no later stage reads.

```bat
python kaggle_convert.py
python fogstar_convert.py
python li_convert.py
```

Stage 2, event times of the defog recordings. The event list and the defog recordings of the contest page (https://kaggle.com/competitions/tlvmc-parkinsons-freezing-gait-prediction) are used; its event list differs from the list in the archived release of the signals. A user obtains these files there under the rules of the contest and places them in `<folder>\Competition Dataset` with `set FOG_KAGGLE=<folder>`. No event time, label or signal is part of this repository. `python build_home.py 42,1,2,3,4 5` builds the credited episodes, the matched moments and the counts of the home cohort for every check, after the fits of stages 3 to 5. `final_base_seed.py` and `seed_home.py` prepare the cues and the terms of each seed of this cohort.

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

Further models (hybrid, soft targets, stacking) and the self-supervised encoder.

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

Stage 6, analyses of releases 1.0.1 to 1.0.3. The manuscript uses the files of this stage that are named in the table below; the others are kept for completeness.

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
```

Robustness analyses: p values of the tests against chance from 10,000 surrogates and the Holm families recomputed with them, and further checks of cohorts, learner, start lead, variation between participants and personal calibration. `devcheck_eqterms.py` is a module read by `devcheck_fivecohort.py` and `devcheck_cueon_range.py`. `devcheck_het.py` uses the conservative null (deviations of each seed pooled); with `set NULL=indep` it uses a null with independent seeds instead and writes `participant_variation_indep.csv`. `devcheck_personal.py` reads the scores of controller A written by `devcheck_target.py`.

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

Further analyses: Shapley shares of the inflation, learner ratios without the screened cohorts and with typed defog labels only, the cue-on target of 10% and the merge gap, D_HP against unmatched windows, bias and power of the D_HP estimate by simulation, the Twente filter extent, gradient boosting on the 23 random-forest features (learner and feature set), the false-delivery frontier over the 19 cue-on targets and its summary, the start-sustain controller, held-out pair AUC in all six cohorts and the learner comparison at every realised cue-on time.

```bat
python devcheck_shapley.py
python devcheck_learner_ext.py a2
python devcheck_learner_ext.py a8
python devcheck_fixgap.py run tdcsfog,daphnet,multimodal 42,1,2,3,4
python devcheck_fixgap.py summary
python devcheck_twente_filter.py
python devcheck_characteristics.py
for %c in (twente tdcsfog defog fogstar multimodal daphnet) do python devcheck_bound_unmatched.py %c
set REPS=40
for %c in (twente tdcsfog defog fogstar multimodal daphnet) do python devcheck_bound_power.py %c
python devcheck_bound_power_summary.py
for %c in (twente tdcsfog defog fogstar multimodal daphnet) do python devcheck_pairauc_all.py %c
python devcheck_separability_rank.py
for %c in (twente tdcsfog defog fogstar multimodal daphnet) do python devcheck_g23.py %c 42,1,2,3,4
for %c in (twente tdcsfog defog fogstar multimodal daphnet) do python devcheck_g23.py cues %c 42,1,2,3,4 check
for %c in (tdcsfog defog fogstar multimodal daphnet) do python devcheck_g23.py chance %c 42,1,2,3,4
python devcheck_g23.py summary
python devcheck_frontier.py run tdcsfog,daphnet,multimodal 42,1,2,3,4
python devcheck_frontier.py summary
python devcheck_frontier_cueon.py
python devcheck_frontier_plot.py
python devcheck_startsustain.py
python devcheck_learner_burden.py
```

`devcheck_g23.py` fits the gradient boosting controllers on the 23 features of the random forest in each fold and checks that its operating-point search reproduces the saved H cues in every fold. `devcheck_frontier.py run` writes `results_devcheck/frontier/<cohort>_seed<seed>.npz` (about 25 MB, not included), from which the summary files are built.

`devcheck_episodes.py` reads the coverage references in `reference_selection/<cohort>/refs_primary.json`, chosen in a first pass before the merged timely rule and the defog label rebuild. They set only the per-episode chance columns of its outputs (`null_det`, `null_tim`), not the FoG types used in Table 1. Its tables with one row per episode are written locally and are not part of this repository.

Stage 7, main analysis of the manuscript. The credit without an episode is estimated here at matched control times with regression adjustment (`devcheck_newref.py`), one reference for all cohorts, rules and controllers; the surrogate references of stages 3 to 6 are kept for completeness and give no value of the manuscript. The stage starts with the two further cohorts and the additional feature and learner configurations.

```bat
for %c in (stanford abc) do python devcheck_external_feas.py %c
for %c in (stanford abc) do python devcheck_replication.py prep %c
for %c in (stanford abc) do python devcheck_replication.py fit %c 42,1,2,3,4
for %c in (stanford abc) do python devcheck_replication.py infl %c 42,1,2,3,4
for %c in (stanford abc) do python devcheck_replication.py chance %c 42,1,2,3,4
python devcheck_screen_all.py tdcsfog,daphnet,multimodal,defog,fogstar,stanford,abc
python devcheck_screen_size.py 100 7
for %c in (daphnet multimodal tdcsfog) do python devcheck_ablate.py RFF %c 42
for %c in (daphnet multimodal tdcsfog) do python devcheck_ablate.py cues RFF %c 42
for %c in (daphnet multimodal tdcsfog) do python devcheck_ablate.py chance RFF %c 42
python devcheck_rff_summary.py
python devcheck_newref_val.py B5,D3 60 3 twente,tdcsfog,defog cB_lg
python devcheck_newref_val.py B5,D3 200 3 daphnet,multimodal,fogstar,stanford,abc cB_sm
python devcheck_newref_sum.py val_cB_lg.npz,val_cB_sm.npz
python devcheck_newvalues.py 8
python devcheck_newtwente.py
python devcheck_neweq.py
for %m in (pub cascade target shift misc) do python devcheck_newextra.py %m
for %c in (tdcsfog defog fogstar multimodal daphnet stanford abc twente) do python devcheck_newlead.py %c
python devcheck_refit.py run 5
python devcheck_where.py 5
python devcheck_subset.py 5
for %m in (equal published cascade matching) do python devcheck_v19main.py %m
python devcheck_v19where.py
for %m in (shifts subsets seeds frontier extra size) do python devcheck_v19rest.py %m
python devcheck_v19conv.py 2
python devcheck_v19zone.py
python devcheck_timing.py
```

Sensitivity checks on saved scores, without training: the published rules at realised cue-on times of 5 to 40%, on window decisions without smoothing or hysteresis, and with other rules for the selection of thresholds; the validation of the reference at these cue-on times; the ratios of unnecessary cues without Twente and tdcsfog; and the participant-level results.

```bat
python devcheck_v20cues.py tdcsfog,daphnet,multimodal,defog,fogstar,stanford,abc 42,1,2,3,4 5
python devcheck_v20score.py tdcsfog,daphnet,multimodal,defog,fogstar,stanford,abc 42,1,2,3,4 2
python devcheck_v20main.py levels raw select
python devcheck_v20val.py 60 5
python devcheck_v20learner.py
python devcheck_v20participants.py
```

Stage 8, division of the credited share into general cueing, situation and approach, the cue without a sensor, the exclusion of 10 s, the share of the approach by measure, and the time with the cue on outside tolerance zones. Saved cues only, no training.

```bat
python devcheck_v21parts.py validate 60 5
python devcheck_v21parts.py levels 30 5
python devcheck_v21parts10.py validate 40 5
python devcheck_v21real.py split tdcsfog,daphnet,multimodal,defog,fogstar,stanford,abc 3
python devcheck_v21real.py sensorfree tdcsfog,multimodal,defog,fogstar 4
python devcheck_v21main.py split full gap sensorfree
# controllers trained on all tdcsfog participants and applied to the home cohort without change (seed 42)
python devcheck_v22transfer.py features
python devcheck_v22transfer.py fit H          # also HGB-D, A and "D*"
python devcheck_v22transfer.py cues 128       # and 100, the native rate of the home recordings
python devcheck_v22eval.py
python devcheck_v22equal.py
# calipers of the matched reference: run for tdcsfog, daphnet, multimodal, defog and fogstar, then sum
python devcheck_v22match.py run tdcsfog
python devcheck_v22match.py sum
python devcheck_v21share.py
python devcheck_v21gapflip.py five
python devcheck_v21gapflip.py three home further
python devcheck_v21time.py
python devcheck_v21time_participants.py
```

Stage 9, model built to the published specification of the three-window rule: 1 s windows every 0.2 s, 5 or 15 selected features, boosted trees with random undersampling, leave-one-participant-out. `run` writes one checkpoint per fold and can be resumed with the same command (about 12 h on six cores). Configurations: `a` 5 published features (five seeds), `b` 15 published features, `c` 5 and `d` 30 features of the present study.

```bat
python devcheck_pardoel.py data tdcsfog,daphnet,multimodal,defog,fogstar,stanford,abc 4
python devcheck_pardoel_check.py learner
python devcheck_pardoel_ref.py 60 5
python devcheck_pardoel.py run abcd 5
python devcheck_pardoel_score.py score 3
python devcheck_pardoel_participants.py
python devcheck_pardoel_10s.py
```

Figures:

```bat
python paper_figures.py
```

## Where each table and figure comes from

Tables of earlier versions that held the home cohort with the event times of the archived release were removed. Where such a table is named below, the rows of the other cohorts were kept, and the home values are in the tables written by the present scripts (`equal_*.csv`, `anchor_defog.csv`, `defog__*.csv`, `results_mx4/defog/`, `results_mx5/defog/`).

| Item | Script | Result file(s) in `results/results_devcheck/` |
|---|---|---|
| Table 1, cohorts | `devcheck_v19conv.py`, `devcheck_characteristics.py`, `devcheck_episodes.py` | `v19/cohort_description.csv`, `participant_characteristics_metadata.csv` |
| Table 1, detection performance | `devcheck_anchor.py`, `devcheck_v19conv.py` | `controllers/conventional_anchor_seed42.csv`, `v19/conventional_two_further.csv` |
| Tables 2 and 3, all rows, including those not printed in the article | | `full_tables/Table2_all_rows.csv`, `full_tables/Table3_all_rows.csv` |
| Table 2, division of the credit | `devcheck_v21main.py split gap` | `v21/three_parts.csv`, `v21/exclusion_10s.csv` |
| Table 2, cue without a sensor | `devcheck_v21real.py sensorfree`, `devcheck_v21main.py sensorfree` | `v21/sensor_free_cue.csv` |
| Table 2 and Figure 2, published specification | `devcheck_pardoel*.py` | `pardoel/configurations.csv`, `pardoel/configurations_10s.csv` |
| Table 3, timely starts above matched moments | `devcheck_v19main.py equal` | `v19/equal_cueon.csv`, `v19/holm.csv` |
| Table 3, unnecessary cues and FoG time | `ratios6.py`, `devcheck_v20main.py select` | `v20/equal_six_ratios.csv`, `v20/equal_threshold_selection.csv` |
| Table 3, time with the cue on outside tolerance zones | `devcheck_v21time.py` | `v21/cue_time.csv`, `v21/cue_time_participants.csv` |
| Results, transfer from the laboratory to the home; pair AUC within the same recording | `pair_transfer.py`, `pair_checks.py` | printed |
| Results, complete controllers of tdcsfog applied to the home cohort without change | `devcheck_v22transfer.py`, `devcheck_v22eval.py`, `devcheck_v22equal.py` | `v22/frozen_transfer.csv`, `v22/frozen_equal_cueon.csv` |
| Robustness, calipers of the matched reference and movement level before the onset | `devcheck_v22match.py` | `v22/calipers.csv`, `v22/equal_calipers.csv`, `v22/matching_steps.csv` |
| Methods, pooled validation of the matched reference | `validation_pooled.py`, `validation_both_sets.py` | `newref/validation_pooled_new.csv`, `newref/validation_both_sets.csv` |
| Results, gain of gradient boosting from the learner and from the feature set | `devcheck_g23.py`, `learner_or_features.py` | `g23/learner_or_features.csv` |
| Limitations, smallest detectable difference with each weighting | `sample_size_equal_weight.py` | `v19/sample_size_equal_weight.csv` |
| Table 3, screening and pair AUC | `devcheck_screen_all.py`, `devcheck_pairauc_all.py` | `replication/screen_uniform_<cohort>.csv`, `<cohort>__pair_auc_halves.csv` |
| Table 3, checks and subgroups | `devcheck_v19rest.py`, `devcheck_v19main.py matching`, `devcheck_v21gapflip.py` | `v19/rest_*.csv`, `v19/matching_only.csv`, `v21/flip10_*.csv` |
| Table 3, smoothing and threshold selection | `devcheck_v20main.py select` | `v20/threshold_selection.csv` |
| Table 3, tolerance zone | `devcheck_v19zone.py` | `v19/zone_cost.csv` |
| Table 3, learner | `devcheck_v20learner.py`, `devcheck_n10.py`, `devcheck_learner_burden.py`, `devcheck_g23.py` | `v20/learner_without_selection_cohorts.csv`, `controllers/n10_forced_smoothing_seed42.csv`, `controllers/learner_by_cueon_grid.csv`, `g23/learner_or_features.csv` |
| Table 3, screening at smaller size; sample size | `devcheck_screen_size.py`, `devcheck_v19rest.py size` | `replication/screen_size_summary.csv`, `v19/rest_size.csv` |
| Table 4 | values from Tables 2 and 3 | |
| Figure 1 | `paper_figures.py` | schematic, no data |
| Figure 2 | `paper_figures.py` | `v21/three_parts.csv`, `v21/sensor_free_cue.csv`, `v21/approach_share_by_measure.csv`, `v19/cascade.csv`, `pardoel/configurations.csv` |
| Figure 3 | `paper_figures.py` | `v19/equal_cueon.csv`, `v20/equal_six_ratios.csv`, `v20/equal_threshold_selection.csv` |
| Methods, validation of the matched reference and of the division | `devcheck_newref_val.py`, `devcheck_newref_sum.py`, `devcheck_v20val.py`, `devcheck_v21parts.py`, `devcheck_v21parts10.py`, `devcheck_pardoel_ref.py` | `newref/validation_B_confirm.csv`, `v20/validation_levels_summary.csv`, `v21/parts_validation*.csv`, `pardoel/validation_all.csv` |
| Methods, Twente filter | `devcheck_twente_filter.py` | `twente_filter_extent.csv` |
| Results, credit by origin; first decision of each delivery | `devcheck_v19where.py`, `devcheck_v19rest.py subsets` | `v19/published_where.csv`, `v19/first_trigger_only.csv` |
| Results, share of each scoring choice | `devcheck_v19main.py cascade` | `v19/cascade.csv`, `v19/shapley.csv` |
| Results, window decisions without smoothing or hysteresis | `devcheck_v20main.py raw` | `v20/raw_decisions.csv` |
| Results, separability | `devcheck_pairauc_all.py`, `devcheck_bound_all.py`, `devcheck_info.py`, `devcheck_stride.py`, `devcheck_turn.py`, `devcheck_ssl.py`, `devcheck_personal.py` | `<cohort>__pair_auc_halves.csv`, `<cohort>__bound_all.csv`, `<cohort>__info_bound.csv`, `<cohort>__stride_bound.csv`, `multimodal__turn_bound.csv`, `ssl/ssl_probe_results.csv`, `robustness/personal_calibration.csv` |
| Results, computation time | `devcheck_timing.py` | `timing/per_window_ms.csv` |

## What can be regenerated

- From the result files in this release alone, without data or checkpoints: Figures 1 to 3 (`paper_figures.py`, run in a folder that holds the contents of `code/` and `results/`). The numbers of the tables are taken from the result files listed above.
- Everything else needs the public datasets and the checkpoints of the earlier stages (fitted folds, held-out scores and cues, about 12 GB), which are not included because of their size and are rebuilt by the commands above. A full refit takes several days on one laptop with an Intel Core i7-8750H processor; the final analysis and the sensitivity checks need no training.
- `devcheck_v20cues.py` rebuilds every cue of the burden curves from the saved scores and reports the number of windows that differ from the cues saved during the main analysis; this number was zero in every cohort and seed.
- `runtime_summary.csv` and `timing/per_window_ms.csv` depend on the computer and cannot be reproduced exactly.

## Participant-level results

`results_devcheck/v21/cue_time_participants.csv` adds the windows with the cue on outside tolerance zones to the same rows. `results_devcheck/pardoel/participant_level.csv` gives the counts of every participant for the model built to the published specification.

`results_devcheck/v20/participant_level.csv` gives, for every participant of the six cohorts other than defog, every controller and every operating point, the episodes credited and expected by chance under both published rules and for timely starts, the unnecessary cues, the windows with the cue on and the recording time (means of five seeds). Pooled estimates of the manuscript are ratios of sums of these columns; intervals also repeat the regression of the reference (`devcheck_refit.py`). Counts per seed are in `results_mx3/`, `results_mx4/<cohort>/`, `results_mx5/<cohort>/` (`*per_patient*.csv`) and `results_devcheck/controllers/<cohort>/seed<seed>/terms_*.csv`.

## Computers

Each seed of each cohort ran on one of two laptops under Windows 11 Pro (Intel Core i7-8750H with NumPy 1.24.3; Intel Core i5-1235U with NumPy 1.19.2; scikit-learn 1.3.2, SciPy 1.5.2 and pandas 1.1.3 on both). Fitted models are not shipped; saved scores and cues are reproduced by rerunning stages 3 to 5.

## Licence

The code (`code/`) is licensed under the MIT License (`LICENSE`); the result tables (`results/`) are licensed under CC BY 4.0 (`LICENSE-data`).
