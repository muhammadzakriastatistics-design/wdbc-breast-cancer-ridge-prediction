import json, re, numpy as np, pandas as pd
from docx_helpers import *
from docx.shared import Pt, Cm
from samplesize import required, max_params, max_r2cs
cv = pd.read_csv('cv_performance.csv').set_index('model'); cx = pd.read_csv('cv_extra.csv').set_index('model')
ll = pd.read_csv('logloss.csv').set_index('model'); boot = json.load(open('bootstrap_results.json'))
coef = pd.read_csv('final_coefficients.csv'); meta = json.load(open('final_model_meta.json')); imp = pd.read_csv('importance_svm.csv')
N, EV = 569, 212; PHI = EV / N
d = new_doc()
def P(text='', size=12, bold=False, italic=False, align='j', after=6, keep=False, ls=1.3):
    p = d.add_paragraph(); p.alignment = {'j': WD_ALIGN_PARAGRAPH.JUSTIFY, 'c': WD_ALIGN_PARAGRAPH.CENTER, 'l': WD_ALIGN_PARAGRAPH.LEFT}[align]
    p.paragraph_format.space_after = Pt(after); p.paragraph_format.line_spacing = ls
    if keep: p.paragraph_format.keep_with_next = True
    b = i = False
    for tok in re.split(r'(\*\*|~)', text):
        if tok == '**': b = not b
        elif tok == '~': i = not i
        elif tok:
            r = p.add_run(tok); set_font(r, size, bold=(bold or b), italic=(italic or i))
    return p
H = lambda t, l=1: heading(d, t, l)
tn = [0]; fn = [0]
def T(title, header, rows, widths, size=9, left=(0,), nt=None):
    tn[0] += 1; P(f'Table {tn[0]}', bold=True, align='l', after=0, keep=True, ls=1.1); P(title, italic=True, align='l', after=3, keep=True, ls=1.1)
    table(d, header, rows, widths=widths, size=size, left_cols=left)
    if nt: P('~Note.~ ' + nt, size=10, after=8, ls=1.1)
def F(path, title, w=6.0):
    fn[0] += 1; P(f'Figure {fn[0]}', bold=True, align='l', after=0, keep=True, ls=1.1); P(title, italic=True, align='l', after=3, keep=True, ls=1.1)
    p = d.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER; p.add_run().add_picture(path, width=Inches(w))
tab = lambda m, k, dd=3, df=cv: f'{df.loc[m][k]:.{dd}f} ({df.loc[m][k+"_lo"]:.{dd}f} to {df.loc[m][k+"_hi"]:.{dd}f})'
LL = lambda m: f'{ll.loc[m].logloss:.3f} ({ll.loc[m].logloss_lo:.3f} to {ll.loc[m].logloss_hi:.3f})'

P('Master Technical Report', size=18, bold=True, align='c', after=4, ls=1.15)
P('Ridge Logistic Regression Model for Diagnosing Breast Malignancy from Fine Needle Aspirate Images: The Six Project Phases', size=14, bold=True, align='c', after=12, ls=1.15)
for t in ('Muhammad Zakria, PhD Statistics', 'Course: Risk Prediction Models', 'Submitted to: Dr. Rizwan Sajid', 'Date: 3 December 2026'): P(t, align='c', after=2, ls=1.15)
P('This report belongs to the research paper "Development and Internal Validation of a Ridge Logistic Regression Model for Diagnosing Breast Malignancy from Fine Needle Aspirate Images" and gives the technical detail of every phase of the course project. It follows the project specification and the 13 steps of Efthimiou et al. (2024). The paper reports the results in TRIPOD+AI form (Collins et al., 2024).', italic=True, size=11, after=10, ls=1.2)

H('1. Summary')
P('A diagnostic model was developed for the malignancy of breast lumps from ten mean nuclear measurements of fine needle aspirate images (WDBC data, 569 patients, 212 malignant). A ridge logistic regression model was chosen as the final model. Its cross-validated AUROC was ' + tab('ridge', 'auroc') + ', its Brier score ' + tab('ridge', 'brier') + ' and its calibration slope ' + tab('ridge', 'slope', 2) + '. The model has been validated internally only.')
T('Where each project phase is reported', ['Phase', 'Topic', 'Section of this report'], [
 ['1', 'Project goal, dataset and PICOTS', '2'], ['2', 'Sample size audit', '3'], ['3', 'Preprocessing, missing data and leakage control', '4'],
 ['4', 'Comparative model development', '5'], ['5', 'Validation, performance and explainability', '6'], ['6', 'Clinical utility, FAIR-AI governance and open science', '7']], [0.8, 3.8, 1.7], left=(0, 1, 2))

H('2. Phase 1: Project goal, dataset and PICOTS')
P('~Goal.~ To build and test a diagnostic model that gives the probability that a breast lump is malignant, using measurements from a digital image of a fine needle aspirate (FNA).')
P('~Dataset.~ Breast Cancer Wisconsin (Diagnostic), UCI Machine Learning Repository (Wolberg et al., 1993), loaded from the copy inside scikit-learn. The file has 569 patients and 30 numeric variables (mean, standard error and worst value of ten nuclear features). The diagnosis is coded 0 = malignant in the source file, and it was recoded to 1 = malignant. There are no missing values. The data have no age, sex, ethnicity or date. The data card is in the paper (Appendix C).')
T('PICOTS', ['Element', 'Description'], [
 ['P', 'Patients with a breast lump having FNA; 569 patients (WDBC).'], ['I', 'Ridge logistic regression with 10 pre-specified mean features; alternatives: LASSO, elastic net, unpenalised logistic regression, random forest, gradient boosting, support vector machine.'],
 ['C', 'Unpenalised logistic regression and a size-only model (mean radius).'], ['O', 'Malignant versus benign diagnosis.'], ['T', 'At the time of FNA image analysis (diagnostic).'], ['S', 'Decision support for clinicians for the urgency of biopsy or surgery.']], [0.6, 5.7], left=(0, 1))
P('~Data rules that were followed.~ (1) Baseline predictor rule: all predictors are measured from the same sample at the time of examination, and none comes after the outcome. (2) Continuous scale rule: no predictor was split into groups. They entered as linear terms, and in a separate model as restricted cubic splines.')

H('3. Phase 2: Sample size audit')
P('~Why 10 events per variable is not enough.~ The rule ignores how common the outcome is and how strong the predictors are, and it counts only the variables in the final model. Over-fitting depends on all parameters that were examined, including spline terms, interactions and screened variables. The rule can therefore be too small for weak predictors and too large for strong ones.')
P('~The four criteria.~ Following Riley et al. (2019, 2020), for a binary outcome: (1) the overall risk is estimated with a margin of error of at most 0.05, which needs n = (1.96/0.05)² × φ(1−φ) patients; (2) the mean absolute prediction error is at most 0.05; (3) the expected shrinkage S is at least 0.90; (4) the difference between the apparent and the adjusted Nagelkerke R² is at most 0.05. Here φ is the outcome prevalence (' + f'{100*PHI:.1f}%' + '). The pmsampsize program could not be installed, so the formulas were coded in samplesize.py.')
rows = []
for lab, r2 in [('15% of max R2cs', 0.15 * max_r2cs(PHI)), ('30% of max R2cs', 0.30 * max_r2cs(PHI)), ('Nagelkerke R2 = 0.80', 0.5864269285223298)]:
    for Pn in (10, 30, 55):
        q = required(Pn, PHI, r2); rows.append([lab, str(Pn), f'{q["shrinkage"]:.0f}', f'{q["optimism"]:.0f}', f'{q["intercept"]:.0f}', f'{q["mape"]:.0f}', f'{q["final"]:.0f}', f'{EV/Pn:.1f}'])
    rows.append([lab, f'Max P for N = {N}', '', '', '', '', f'{max_params(N, PHI, r2):.1f}', ''])
T('Sample size by criterion', ['Assumed fit', 'Parameters', 'Shrinkage', 'Optimism', 'Intercept', 'MAPE', 'Required N', 'EPP'], rows, [1.4, 1.3, 0.7, 0.7, 0.7, 0.55, 0.7, 0.45], size=8.5, left=(0, 1))
P('~Fixed data set inversion.~ The data set cannot grow, so the criteria were turned around. With 569 patients the data support about 7.4 parameters (careful assumption) to 11.2 parameters (other assumptions). Ten pre-specified mean features were therefore chosen as the candidate predictors, before looking at the outcome. The 30-parameter and 55-parameter models need much more data and are reported only as sensitivity analyses.')

H('4. Phase 3: Preprocessing, missing data and leakage control')
T('What is learned from data, and where', ['Operation', 'Learned from', 'Done inside the resampling loop?'], [
 ['Standardisation (centre, scale)', 'Training part only', 'Yes'], ['Spline knots (5th, 35th, 65th, 95th percentiles)', 'Training part only', 'Yes'],
 ['Interaction products (standardised)', 'Training part only', 'Yes'], ['Penalty strength and mixing value', 'Inner 5-fold CV in the training part', 'Yes'],
 ['Machine learning hyperparameters', 'Inner 5-fold CV in the training part', 'Yes'], ['Choice of final model', 'Pre-set rule applied to outer results', 'Rule fixed before results'],
 ['Choice of the ten predictors', 'Sample size limit, not outcome', 'Fixed before analysis']], [2.7, 2.2, 1.4], left=(0, 1, 2))
P('~Missing data.~ None of the 569 patients had a missing value, so no imputation was needed. The plan in case of missing values was multiple imputation by chained equations, an imputation model with all candidate predictors, the outcome and any non-linear terms (such as spline terms), and pooling by Rubin\'s rules. Complete-case analysis would have been avoided.')
P('~Leakage.~ Each model is a pipeline (scaler, then model), and the whole pipeline is fitted again in each training fold or bootstrap sample. The test part is used only to predict. Leakage is a common cause of results that look too good (Kapoor & Narayanan, 2023).')

H('5. Phase 4: Comparative model development')
T('Models and tuning grids', ['Model', 'Predictors', 'Tuning (inner 5-fold CV, log-loss)'], [
 ['Unpenalised logistic regression', '10 linear', 'None'], ['Ridge', '10 linear', 'C: 15 values from 0.01 to about 32'], ['LASSO', '10 linear', 'Same C grid'],
 ['Elastic net', '10 linear', 'Same C grid; mixing 0.2, 0.5, 0.8'], ['Ridge with splines', '30 columns', 'Same C grid'], ['Ridge with interactions', '55 columns', 'Same C grid'],
 ['Random forest', '10 linear', '300 trees; depth 3, 6, none; minimum leaf 1, 3, 5'], ['Gradient boosting (histogram)', '10 linear', 'Learning rate 0.03, 0.1; depth 2, 3; 100 or 300 iterations; L2 = 1'],
 ['Support vector machine (RBF)', '10 linear', 'C 0.1, 1, 10; gamma 0.01, 0.03, 0.1; Platt scaling'], ['Size-only benchmark', 'Mean radius', 'None'],
 ['Ridge, LASSO, elastic net with all 30 features', '30 linear', 'Same C grid (sensitivity analysis)']], [2.3, 1.1, 2.9], size=8.5, left=(0, 1, 2))
P('~Paradigm 1 (parametric).~ Logistic regression with ridge, LASSO or elastic net. No univariable p-value screening and no stepwise selection was used. ~Paradigm 2 (machine learning).~ Random forest, gradient boosting and a support vector machine. ~Non-linear terms and interactions~ were examined with the ridge models in rows 5 and 6 of the table above. Three-way and higher interactions were not added to the regression models because the data cannot support them (Table 3); random forest and gradient boosting can capture such interactions automatically.')
P('~Final model rule (fixed in advance).~ Prefer a penalised logistic model, unless a machine learning model improves the cross-validated AUROC or lowers the Brier score by at least 0.01. Among penalised models take the lowest Brier score. Ridge was the best penalised model. The support vector machine lowered the Brier score by ' + f'{cv.loc["ridge","brier"]-cv.loc["svm","brier"]:.3f}' + ', which is above the margin, but ridge was kept because the difference is small compared with its uncertainty, the model is simpler and its equation can be published. This is a judgement and it is stated in the paper.')

H('6. Phase 5: Validation, performance and explainability')
P('~Resampling.~ (1) Repeated nested 10-fold cross-validation, 3 repeats (outer seeds 100, 101 and 102), with predictions averaged over the repeats for each patient. (2) Bootstrap optimism correction with 1,000 samples (seed 2024) for the four regression models, repeating the whole model-building procedure in each sample. Internal-external cross-validation was not possible (no cluster variable) and there was no external data.')
rows = [[lab, tab(m, 'auroc'), tab(m, 'brier'), LL(m), tab(m, 'slope', 2)] for m, lab in [('benchmark_size', 'Size-only benchmark'), ('unpenalised', 'Unpenalised'), ('ridge', 'Ridge (final)'), ('lasso', 'LASSO'), ('enet', 'Elastic net'), ('rf', 'Random forest'), ('hgb', 'Gradient boosting'), ('svm', 'Support vector machine')]]
rows += [['Ridge with splines', tab('ridge_rcs', 'auroc', 3, cx), tab('ridge_rcs', 'brier', 3, cx), '-', tab('ridge_rcs', 'slope', 2, cx)], ['Ridge with interactions', tab('ridge_inter', 'auroc', 3, cx), tab('ridge_inter', 'brier', 3, cx), '-', tab('ridge_inter', 'slope', 2, cx)]]
T('Nested cross-validation results', ['Model', 'AUROC (95% CI)', 'Brier score (95% CI)', 'Log-loss (95% CI)', 'Calibration slope (95% CI)'], rows, [1.5, 1.2, 1.2, 1.2, 1.2], size=8, nt='The log-loss was not calculated for the spline and interaction models.')
b = boot['ridge']; bu = boot['unpenalised']
P(f'~Bootstrap correction.~ For the final ridge model the apparent AUROC was {b["apparent"]["auroc"]:.4f} and the optimism-corrected AUROC {b["corrected"]["auroc"]:.4f}. The apparent calibration slope was {b["apparent"]["slope"]:.2f} and the corrected slope {b["corrected"]["slope"]:.2f}. For the unpenalised model the corrected slope was {bu["corrected"]["slope"]:.2f}, which shows over-fitting.')
F('fig3_roc_ci.png', 'ROC curves from out-of-fold predictions with 95% bootstrap bands', 4.4)
F('fig4_calibration.png', 'LOESS calibration curves from out-of-fold predictions (95% bootstrap band)', 6.2)
P(f'~Explainability.~ Mean absolute SHAP values of the ridge model were largest for concave points ({imp.ridge_exact[7]:.2f}), texture ({imp.ridge_exact[1]:.2f}), area ({imp.ridge_exact[3]:.2f}) and concavity ({imp.ridge_exact[6]:.2f}). For the support vector machine (Monte Carlo SHAP with 200 random orders) they were largest for concavity ({imp.svm_mc[6]:.2f}), texture ({imp.svm_mc[1]:.2f}) and concave points ({imp.svm_mc[7]:.2f}). The shap package could not be installed, so these methods were coded directly. Monte Carlo SHAP was also done for the random forest (60 random orders) and for gradient boosting (150 random orders), and permutation importance was used for the random forest as well. Global, dependence and local plots for all models are in the paper (Figures 8 to 14).')
F('fig_shap_svm.png', 'SHAP summary plot of the support vector machine (Monte Carlo estimate)', 6.0)

H('7. Phase 6: Clinical utility, FAIR-AI governance and open science')
P('~Decision curve analysis.~ Net benefit = TP/n − FP/n × pt/(1 − pt), computed from out-of-fold predictions at thresholds from 1% to 99% (net benefit is not defined at exactly 0% and 100%). The point estimate for the ridge model was higher than "treat all" and "treat none" at every threshold. A 95% bootstrap band (500 samples) was added to the plot. The band is above both default strategies from a threshold of 9% upwards, and overlaps the treat-all line at thresholds of 1% to 8%. At a threshold of 10% the net benefit was 0.351 against 0.303 for treat all.')
F('fig5_dca.png', 'Decision curves from out-of-fold predictions', 6.0)
T('FAIR-AI style qualitative appraisal', ['Domain', 'Judgement', 'Reason'], [
 ['Algorithmic bias', 'Cannot be judged', 'No demographic variables; data do not say who is represented (Alderman et al., 2025).'],
 ['Subgroup performance parity', 'Not tested', 'No age, sex or ethnicity in the data.'],
 ['Automation risk', 'Moderate if used alone', 'Very high AUROC could lead to too much trust; the model should support the pathologist.'],
 ['Risk of bias (PROBAST+AI domains)', 'Unclear to moderate', 'Participants, reference standard and assessors not described; sample size borderline; no external validation (Moons et al., 2025).']], [1.8, 1.3, 3.2], size=9, left=(0, 1, 2))
P('~Published equation.~ logit(p) = ' + f'{meta["intercept_orig"]:.6g}' + ' ' + ' '.join(f'{"+" if bb >= 0 else "−"} {abs(bb):.6g} × {n.replace("mean ", "").replace(" ", "_")}' for n, bb in zip(coef.predictor, coef.beta_orig)) + '; p = 1/(1 + exp(−logit(p))). The predictors are on their original scale. The script predict_malignancy.py gives the same result as the equation. The coefficients are those of the model fitted by the code in the repository (scikit-learn 1.9.1); other software or solver settings can give coefficients that differ slightly (by about 1%) with practically the same predictions.')
P('~Open science.~ All code, result tables and figures are in the supplementary zip file and in a public repository at [INSERT GITHUB OR OSF LINK HERE]. The data file used and the calculator script (predict_malignancy.py) are in the same repository. The data are public.')

H('8. Reproducibility')
T('Order of the scripts', ['Step', 'Script', 'What it does'], [
 ['1', 'descr.py, samplesize.py', 'Descriptive table and sample size tables'], ['2', 'stageA_cv.py', 'Repeated nested 10-fold CV (out-of-fold predictions)'],
 ['3', 'stageB_boot.py', 'Bootstrap optimism correction (1,000 samples)'], ['4', 'stageC_results.py', 'Performance tables, final model, DCA, main figures'],
 ['5', 'stageD_extra.py', 'Spline and interaction ridge models, EPP table'], ['6', 'stageE_shap.py', 'Monte Carlo SHAP, dependence and local plots'],
 ['7', 'logloss.py, stageF_shap_ml.py, stageG_dca_local.py', 'Log-loss with 95% CI; Monte Carlo SHAP for random forest and gradient boosting; ROC bands; DCA band; local SHAP of ML models'], ['8', 'build_paper2.py, build_report.py', 'Paper and this report'], ['9', 'predict_malignancy.py', 'Calculator for the final equation']], [0.5, 2.2, 3.6], left=(0, 1, 2))
P('Software: Python 3.13, scikit-learn 1.9.1, NumPy 2.5.3, pandas 3.0.5, SciPy 1.18.1, Matplotlib 3.11.2. Random seeds are fixed in the scripts. Package installation was not possible in the working environment, so pmsampsize, shap and statsmodels were not used.')

H('9. Decisions, deviations and limits')
for t in [
 'The ten mean features were fixed before the analysis because the sample size supports only about 7 to 11 parameters.',
 'pmsampsize and shap were not available, so the formulas and the Monte Carlo SHAP method were coded directly. The Monte Carlo SHAP for the ridge model matches the exact values with a correlation of 0.97.',
 'The bootstrap correction was applied only to the regression models because of computing time. The machine learning models rely on cross-validation.',
 'The support vector machine passed the 0.01 Brier margin of the final model rule, and ridge was kept by judgement (Section 5).',
 'Only three cross-validation repeats were used, and the confidence intervals do not include the variability from re-fitting.',
 'No protocol was registered, no clinician took part, and there was no external validation or internal-external validation.',
 'No demographic data exist in the file, so subgroup fairness could not be checked.',
 'The log-loss of the spline and interaction models was not calculated.',
 'The SHAP values of the random forest are the least stable, because its probabilities can be exactly 0 or 1.']:
    p = d.add_paragraph(style='List Bullet'); p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY; p.paragraph_format.line_spacing = 1.2
    r = p.add_run(t); set_font(r, 12)

H('References')
refs = [
 'Alderman, J. E., Palmer, J., Laws, E., McCradden, M. D., Ordish, J., Ghassemi, M., Pfohl, S. R., Rostamzadeh, N., Cole-Lewis, H., Glocker, B., Calvert, M., Pollard, T. J., Gill, J., Gath, J., Adebajo, A., Beng, J., Leung, C. H., Kuku, S., Farmer, L.-A., . . . Liu, X. (2025). Tackling algorithmic bias and promoting transparency in health datasets: The STANDING Together consensus recommendations. ~The Lancet Digital Health, 7~(1), e64–e88. https://doi.org/10.1016/S2589-7500(24)00224-3',
 'Collins, G. S., Moons, K. G. M., Dhiman, P., Riley, R. D., Beam, A. L., Van Calster, B., Ghassemi, M., Liu, X., Reitsma, J. B., van Smeden, M., Boulesteix, A.-L., Camaradou, J. C., Celi, L. A., Denaxas, S., Denniston, A. K., Glocker, B., Golub, R. M., Harvey, H., Heinze, G., . . . Logullo, P. (2024). TRIPOD+AI statement: Updated guidance for reporting clinical prediction models that use regression or machine learning methods. ~BMJ, 385~, Article e078378. https://doi.org/10.1136/bmj-2023-078378',
 'Efthimiou, O., Seo, M., Chalkou, K., Debray, T., Egger, M., & Salanti, G. (2024). Developing clinical prediction models: A step-by-step guide. ~BMJ, 386~, Article e078276. https://doi.org/10.1136/bmj-2023-078276',
 'Kapoor, S., & Narayanan, A. (2023). Leakage and the reproducibility crisis in machine-learning-based science. ~Patterns, 4~(9), Article 100804. https://doi.org/10.1016/j.patter.2023.100804',
 'Moons, K. G. M., Damen, J. A. A., Kaul, T., Hooft, L., Andaur Navarro, C., Dhiman, P., Beam, A. L., Van Calster, B., Celi, L. A., Denaxas, S., Denniston, A. K., Ghassemi, M., Heinze, G., Kengne, A. P., Maier-Hein, L., Liu, X., Logullo, P., McCradden, M. D., Liu, N., . . . van Smeden, M. (2025). PROBAST+AI: An updated quality, risk of bias, and applicability assessment tool for prediction models using regression or artificial intelligence methods. ~BMJ, 388~, Article e082505. https://doi.org/10.1136/bmj-2024-082505',
 'Riley, R. D., Ensor, J., Snell, K. I. E., Harrell, F. E., Jr., Martin, G. P., Reitsma, J. B., Moons, K. G. M., Collins, G., & van Smeden, M. (2020). Calculating the sample size required for developing a clinical prediction model. ~BMJ, 368~, Article m441. https://doi.org/10.1136/bmj.m441',
 'Riley, R. D., Snell, K. I. E., Ensor, J., Burke, D. L., Harrell, F. E., Jr., Moons, K. G. M., & Collins, G. S. (2019). Minimum sample size for developing a multivariable prediction model: Part II \u2013 binary and time-to-event outcomes. ~Statistics in Medicine, 38~(7), 1276\u20131296. https://doi.org/10.1002/sim.7992',
 'Wolberg, W., Mangasarian, O., Street, N., & Street, W. (1993). ~Breast Cancer Wisconsin (Diagnostic)~ [Data set]. UCI Machine Learning Repository. https://doi.org/10.24432/C5DW2B']
for r in refs:
    p = P(r, size=12, align='l', after=6, ls=1.15); p.paragraph_format.left_indent = Cm(1.27); p.paragraph_format.first_line_indent = Cm(-1.27)
d.save('Master_Technical_Report_Corrected.docx'); print('saved')
