# Do Non-Ocular Features Add Predictive Value Beyond Ocular Symptoms?
### A Feature-Group Ablation and Explanation-Stability Analysis of Dry Eye Disease Classification

Code, notebooks and result files for the paper of the same name.

## What is here

| Path | Content |
|---|---|
| `notebooks/01_main_pipeline.ipynb` | Main pipeline: data audit, five feature groups, locked 80/20 split, baselines, ablation, incremental groups, repeated CV with Wilcoxon/Holm, SHAP and SHAP stability, calibration, held-out test |
| `notebooks/02_extra_checks.ipynb` | Extra checks: label-permutation test, ocular pattern table, split sensitivity, add-one-feature test, screen-time re-run, paper figures |
| `notebooks/03_colab_verification.ipynb` | Independent Google Colab check of the revised numbers, with its output |
| `scripts/` | The extra checks as command-line scripts, and the scripts added after review (see below) |
| `results/` | Result files of the first version. Most are still quoted in the paper |
| `results/revision/` | Result files added after review |
| `figures/` | Paper figures (PDF) |
| `data/` | Put the Kaggle CSV here (not included, see `data/README.md`) |

## How to run

```bash
pip install -r requirements.txt
# 1. download the CSV from Kaggle into data/
# 2. run the notebooks in order
jupyter nbconvert --to notebook --execute notebooks/01_main_pipeline.ipynb --output-dir outputs
jupyter nbconvert --to notebook --execute notebooks/02_extra_checks.ipynb --output-dir outputs
```


## Branches

| Branch | Content |
|---|---|
| `main` | Everything needed to reproduce the current paper |
| `after-review` | The same content as `main` at the time of the revision |
| `original` | The repository as it was before the review |

## Added after review

| Script | Paper | Output in `results/revision/` |
|---|---|---|
| `revision_checks.py` step `repcv` | Table IV: corrected resampled t-test (Nadeau and Bengio) with Holm | `repeated_cv_auc_scores.csv`, `table4_corrected_tests.csv` |
| step `fig2` | Fig. 2 on the same 25 splits as Table IV | `fig2_repeated_cv.csv` |
| step `addone` | Fig. 3: add-one-feature gains with XGBoost | `add_one_feature_xgb.csv` |
| step `null` | SHAP null reference, 100 shuffles | `shap_null_summary.json`, `shap_null_reference.csv`, `shap_null_draws.csv` |
| step `nested` | Nested CV. Selected settings of every fold are in the CSV | `nested_cv.csv` |
| `make_revised_figures.py` | Redraws Fig. 2 and Fig. 3 | `figures/` |
| `ling_table3_check.py` | Subgroup check of Ling et al., Table 3 | `ling_table3_check.csv` |

```bash
pip install -r requirements_revision.txt
python scripts/revision_checks.py data/Dry_Eye_Dataset.csv results/revision
python scripts/make_revised_figures.py results/revision results figures
python scripts/ling_table3_check.py data/Dry_Eye_Dataset.csv results/revision/ling_table3_check.csv
```

`revision_checks.py` uses only the training rows. It takes about 40 minutes on two CPU cores, mostly for step `null`. Add step names at the end of the command to run only some steps.

Notebook 01 still shows the Wilcoxon test of the first version. Table IV now comes from `revision_checks.py`. `make_shap_vs_gain.py` draws the first version of Fig. 3 (gains from Logistic Regression). Run `make_revised_figures.py` after it to get the current figure.

## Reproducibility notes

* Seed 42 is used everywhere. The split is stratified 80/20.
* XGBoost results can move by about 0.001-0.002 ROC-AUC between library versions. The paper numbers come from a Kaggle notebook. A re-run with a newer XGBoost gave 0.6006 instead of 0.6016 (all features) and 0.5026 instead of 0.5045 (no ocular) on the test set. The conclusions do not change.
* Logistic Regression results reproduce exactly.
* The smoke test of this release used a synthetic stand-in file with the same columns, only to check that the code runs. It was not used for any number in the paper.
* The notebook outputs are stripped to keep the files small. Run them to regenerate tables and figures.

## Data

Kaggle Dry Eye Disease data set: https://www.kaggle.com/datasets/dakshnagra/dry-eye-disease
The origin of the data is not documented. See the Limitations section of the paper.

## Citation
.....
