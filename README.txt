Breast cancer diagnosis (WDBC, 569 patients) - code and results
Software: Python 3.13, scikit-learn, NumPy, pandas, SciPy, Matplotlib

Data: WDBC_data_used.csv (diagnosis M/B, malignant 1/0, 30 features)

Order to run the scripts:
1. samplesize.py      sample size (Riley criteria)
2. descr.py           descriptive tables
3. stageA_cv.py       nested repeated 10-fold cross-validation
4. stageB_boot.py     bootstrap optimism correction
5. stageC_results.py  final model, tables, main figures
6. stageD_extra.py    splines and interaction models
7. stageE_shap.py     SHAP for ridge and SVM
8. stageF_shap_ml.py  SHAP for random forest and boosting, ROC with CI
9. stageG_dca_local.py decision curve with CI, local explanations
10. logloss.py        log-loss
common.py and shaplib.py are helper files used by the others.
predict_malignancy.py: calculator for the final ridge equation.
build_paper2.py, build_report.py, docx_helpers.py: build the Word files.
