# Do Non-Ocular Features Add Predictive Value Beyond Ocular Symptoms?
### A Feature-Group Ablation and Explanation-Stability Analysis of Dry Eye Disease Classification

Code and result files for the paper of the same name. This branch holds only what the current paper uses.

## Where each result comes from

| In the paper | Code | Result file |
|---|---|---|
| Data cleaning, Table II, Table III, Table V, calibration scores, Table VI | `notebooks/01_main_pipeline.ipynb` | shown in the notebook when run |
| Table IV | `scripts/revision_checks.py`, step `repcv` | `results/revision/table4_corrected_tests.csv`, `repeated_cv_auc_scores.csv` |
| Fig. 2 | step `fig2`, then `scripts/make_revised_figures.py` | `results/revision/fig2_repeated_cv.csv` |
| Fig. 3, XGBoost gains | step `addone`, then `scripts/make_revised_figures.py` | `results/revision/add_one_feature_xgb.csv`, `fig3_xgb_summary.json` |
| Add-one-feature gains with LR | `scripts/add_one_feature.py` | `results/add_one_feature.csv` |
| SHAP null reference | step `null` | `results/revision/shap_null_summary.json`, `shap_null_reference.csv`, `shap_null_draws.csv` |
| Nested CV, with the selected settings of every fold | step `nested` | `results/revision/nested_cv.csv` |
| Permutation test, symptom patterns, SHAP of the 15 refits, Fig. 4 | `scripts/extra_checks.py` | `results/extra_checks.json`, `ocular_pattern_table.csv`, `shap_stability_folds.csv` |
| 20 other random splits | `scripts/split_sensitivity.py` | `results/split_sensitivity.csv` |
| Table VII | `scripts/screen_time_check.py` | `results/screen_time_check.json` |
| Subgroup check of Ling et al., Table 3 | `scripts/ling_table3_check.py` | `results/revision/ling_table3_check.csv` |

Fig. 1 is drawn in the LaTeX file. `scripts/revision_common.py` holds the shared cleaning, splits and model settings.

## How to run

Download the CSV from Kaggle into `data/` (see `data/README.md`). Then:

```bash
pip install -r requirements.txt
D=data/Dry_Eye_Dataset.csv
jupyter nbconvert --to notebook --execute notebooks/01_main_pipeline.ipynb --output-dir outputs
python scripts/extra_checks.py $D outputs
python scripts/add_one_feature.py $D results/add_one_feature.csv
python scripts/split_sensitivity.py $D results/split_sensitivity.csv
python scripts/screen_time_check.py $D results/screen_time_check.json
python scripts/revision_checks.py $D results/revision
python scripts/ling_table3_check.py $D results/revision/ling_table3_check.csv
python scripts/make_revised_figures.py results/revision results figures
```

`revision_checks.py` takes about 40 minutes on two CPU cores, mostly for step `null`. Add step names at the end of the command to run only some steps.

## Notes

* Seed 42 is used everywhere, with a stratified 80/20 split. `revision_checks.py` uses only the training rows.
* Notebook 01 also shows the Wilcoxon test of the first version. Table IV of the current paper comes from `revision_checks.py`.
* XGBoost results move slightly between library versions: about 0.001-0.003 ROC-AUC for averages and up to 0.010 for one single split. `split_sensitivity.csv` and `shap_stability_folds.csv` were made with an earlier version than the one in `requirements.txt`. The conclusions do not change.
* The origin of the Kaggle data is not documented. See the Limitations section of the paper.

Other branches: `original` is the repository before the review, `after-review` also holds the earlier versions and extra checks.
