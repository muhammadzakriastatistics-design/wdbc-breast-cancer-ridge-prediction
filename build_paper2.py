import json, re, numpy as np, pandas as pd
from scipy.special import expit
from docx_helpers import *
from docx.shared import Pt, Cm, Inches
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from common import load_data, make_model
from samplesize import required, max_params, max_r2cs

X, y = load_data()
cv = pd.read_csv('cv_performance.csv').set_index('model')
cx = pd.read_csv('cv_extra.csv').set_index('model')
ll = pd.read_csv('logloss.csv').set_index('model')
def LL(m): r = ll.loc[m]; return f'{r.logloss:.3f} ({r.logloss_lo:.3f} to {r.logloss_hi:.3f})'
boot = json.load(open('bootstrap_results.json'))
coef = pd.read_csv('final_coefficients.csv')
meta = json.load(open('final_model_meta.json'))
t1 = pd.read_csv('table1.csv')
imp = pd.read_csv('importance_svm.csv')
sml = json.load(open('shap_ml.json'))['out']; RFS = sml['rf']['mean_abs']; HGS = sml['hgb']['mean_abs']; NM = json.load(open('shap_ml.json'))['names']
dca = pd.read_csv('dca.csv')
epp = pd.read_csv('table_epp.csv').set_index('model')
loc = json.load(open('local_expl.json'))['local']
svmp = json.load(open('svm_final.json'))
oof = np.load('oof_predictions.npz'); pb = {m: oof[m].mean(0) for m in oof.files}
R = 'ridge'; N = len(y); EV = int(y.sum()); PHI = y.mean()

def tab(m, k, d=3, df=cv):
    r = df.loc[m]; return f'{r[k]:.{d}f} ({r[k+"_lo"]:.{d}f} to {r[k+"_hi"]:.{d}f})'
def v(m, k, d=3, df=cv): return f'{df.loc[m][k]:.{d}f}'
def nb(t): return dca.iloc[(dca.thr - t).abs().argmin()]
for m in ('ridge', 'svm', 'rf', 'hgb', 'unpenalised'):
    assert ((dca[m] > dca.treat_all) & (dca[m] > 0)).all()
Xf = X.iloc[:, :10]
fm = make_model(R).fit(Xf.values, y)
lp = meta['intercept_orig'] + Xf.values @ coef.beta_orig.values
assert np.allclose(expit(lp), fm.predict_proba(Xf.values)[:, 1], atol=1e-8)

d = new_doc()
LS = 1.5
def P(text='', size=12, bold=False, italic=False, align='j', after=6, keep=False, ls=None, indent=None):
    p = d.add_paragraph()
    p.alignment = {'j': WD_ALIGN_PARAGRAPH.JUSTIFY, 'c': WD_ALIGN_PARAGRAPH.CENTER, 'l': WD_ALIGN_PARAGRAPH.LEFT}[align]
    p.paragraph_format.space_after = Pt(after); p.paragraph_format.line_spacing = ls or LS
    if keep: p.paragraph_format.keep_with_next = True
    if indent: p.paragraph_format.first_line_indent = Cm(indent)
    b = i = False
    for tok in re.split(r'(\*\*|~)', text):
        if tok == '**': b = not b
        elif tok == '~': i = not i
        elif tok:
            r = p.add_run(tok); set_font(r, size, bold=(bold or b), italic=(italic or i))
    return p
def B(text, **k): return P(text, indent=1.0, **k)       # body paragraph with first-line indent
def H(text, lv=1): return heading(d, text, lv)
def cap(kind, n, title):
    P(f'{kind} {n}', size=12, bold=True, align='l', after=0, keep=True, ls=1.15)
    P(title, size=12, italic=True, align='l', after=4, keep=True, ls=1.15)
def note(text): P('~Note.~ ' + text, size=10, align='j', after=10, ls=1.1)
TN = {}; FN = {}
def T(key, title, header, rows, widths, size=9, left=(0,), nt=None):
    n = key if key in ('A1','B1','C1') else len(TN) + 1; TN[key] = n; cap('Table', n, title)
    table(d, header, rows, widths=widths, size=size, left_cols=left)
    if nt: note(nt)
def F(key, path, title, width=6.2, nt=None):
    n = len(FN) + 1; FN[key] = n; cap('Figure', n, title)
    p = d.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER; p.paragraph_format.keep_with_next = bool(nt)
    p.add_run().add_picture(path, width=Inches(width))
    if nt: note(nt)
    else: d.add_paragraph().paragraph_format.space_after = Pt(4)
# table / figure numbers are fixed in advance so that the text can refer to them
TT = dict(picots=1, pred=2, desc=3, ss=4, coef=5, nl=6, perf=7, boot=8, nb=9, cls=10, s30=11, appr=12)
FF = dict(flow=1, corr=2, coefs=3, roc=4, opt=5, cal=6, dca=7, shap=8, shap_svm=9, shap_ml=10, dep=11, dep_ml=12, local=13, local_ml=14)
def tr(k): return f'Table {TT[k]}'
def fr(k): return f'Figure {FF[k]}'

# ---------------------------------------------------------------- TITLE PAGE
P('Development and Internal Validation of a Ridge Logistic Regression Model for Diagnosing Breast Malignancy from Fine Needle Aspirate Images', size=15, bold=True, align='c', after=14, ls=1.15)
P('Muhammad Zakria', size=13, bold=True, align='c', after=2, ls=1.15)
P('PhD Statistics', align='c', after=2, ls=1.15)
P('Course: Risk Prediction Models', align='c', after=2, ls=1.15)
P('Submitted to: Dr. Rizwan Sajid', align='c', after=2, ls=1.15)
P('Date: 3 December 2026', align='c', after=12, ls=1.15)
P('Reporting guideline: TRIPOD+AI (Collins et al., 2024). Development framework: the 13 steps of Efthimiou et al. (2024). '
  'Study type: development of a diagnostic prediction model with internal validation only. '
  'The completed TRIPOD+AI checklist is in Appendix A and a step-by-step coverage map is in Appendix B.', size=11, italic=True, ls=1.15, after=10)

# ---------------------------------------------------------------- ABSTRACT
H('Abstract', 1)
r_ = boot[R]['corrected']
ab = [
 ('Background. ', 'Fine needle aspiration (FNA) is a quick way to take cells from a breast lump. The shape and size of the cell nuclei can be measured from a digital image, and these measurements may help to tell a malignant lump from a benign one.'),
 ('Objectives. ', 'To develop and internally validate a diagnostic model for breast tumour malignancy, to compare a penalised logistic regression model with machine learning methods, and to check calibration and clinical usefulness, following the 13-step guide of Efthimiou et al. (2024) and TRIPOD+AI.'),
 ('Data source and participants. ', f'Open data from the Wisconsin Diagnostic Breast Cancer (WDBC) study: {N} patients, {EV} with a malignant and {N-EV} with a benign diagnosis. No values were missing. Age, sex and ethnicity were not recorded.'),
 ('Outcome and predictors. ', 'The outcome was a malignant (versus benign) diagnosis. Ten pre-specified mean nuclear measurements were the candidate predictors: radius, texture, perimeter, area, smoothness, compactness, concavity, concave points, symmetry and fractal dimension.'),
 ('Sample size. ', f'Using the four Riley criteria, ten parameters needed 511 to 767 patients, so the sample was at the limit (events per parameter = {EV/10:.1f}).'),
 ('Methods. ', 'Ridge, LASSO and elastic net logistic regression were compared with unpenalised logistic regression, random forest, gradient boosting and a support vector machine. Scaling and tuning were done inside the resampling loops. Performance was measured by repeated nested 10-fold cross-validation and by bootstrap optimism correction (1,000 samples). Calibration, decision curve analysis and SHAP values were added.'),
 ('Results. ', f'The final ridge model had an AUROC of {tab(R,"auroc")}, a Brier score of {tab(R,"brier")} and a calibration slope of {tab(R,"slope",2)}. After bootstrap correction the AUROC was {r_["auroc"]:.3f} and the slope {r_["slope"]:.2f}. Unpenalised regression was over-fitted (slope {v("unpenalised","slope",2)}). The support vector machine had the lowest Brier score ({v("svm","brier")}), but its confidence interval overlapped with that of ridge. The net benefit estimate was higher than for "treat all" and "treat none" at all thresholds, and the 95% band showed a clear advantage from a threshold of 9% upwards.'),
 ('Conclusions. ', 'A simple ridge equation using ten image measurements gave excellent discrimination and good calibration in internal validation. The data come from one source and have no demographic variables, so external validation and a fairness check are needed before any clinical use.'),
 ('Registration and funding. ', 'The study was not registered. No specific funding was received.'),
]
for a, b_ in ab: P(f'**{a}**{b_}', size=11.5, after=4, ls=1.2)
P('**Keywords:** clinical prediction model; breast cancer; fine needle aspiration; penalised logistic regression; calibration; decision curve analysis; machine learning; TRIPOD+AI', size=11.5, ls=1.2)

# ---------------------------------------------------------------- 1 INTRODUCTION
H('1. Introduction', 1)
H('1.1 Background and rationale', 2)
B('Breast cancer is the second most commonly diagnosed cancer in the world, after lung cancer, with about 11.6% of all new cancer cases in 2022 (Bray et al., 2024). When a patient has a breast lump, the clinician needs to know quickly whether it is malignant. FNA takes a small sample of cells with a thin needle. The cells are then read under the microscope, and the reading depends partly on the reader. A digital image of the same cells can be processed by computer to measure the nuclei objectively. This was the idea behind the WDBC data set (Wolberg et al., 1993).')
B('A diagnostic prediction model turns such measurements into a probability that the lump is malignant. A probability is more useful than a yes or no label, because the clinician can compare it with a treatment threshold and combine it with other findings. For a model to be trusted, it must be built and tested with care. Many published models are over-fitted, use small samples, ignore calibration, or are tested only on the data on which they were built (Efthimiou et al., 2024). Data leakage is another common problem. Kapoor and Narayanan (2023) found leakage in 294 papers from 17 research fields, and it often made the results look better than they were.')
B('Recent papers that use breast cancer data of the WDBC type mostly report accuracy from a single train-test split and compare many machine learning methods. Zhou et al. (2024) reported about 99% accuracy with an AdaBoost-logistic combination on a test set of 114 cases. Zaylaa and Kourtian (2024) used a 70/30 split and reported about 97% accuracy for the best support vector machine. Neither study reported calibration, decision curve analysis or a sample size justification, and neither tested the model on an external data set. These are the gaps this study tries to fill.')
H('1.2 Target population and intended use', 2)
B('The target population is patients with a palpable breast lump who have an FNA, and for whom a malignant or benign diagnosis is needed. The model is meant to support clinicians such as cytopathologists and breast surgeons. It could help to decide how quickly a patient should be sent for biopsy or surgical planning. It is not meant to replace the pathologist. The model has not been used in practice, and this paper is a methodological demonstration.')
H('1.3 Health equity', 2)
B('Breast cancer outcomes are not the same for all groups. In the United States, for example, the breast cancer death rate in Black women is about 40% higher than in White women, although the number of new cases is about 4% lower (Giaquinto et al., 2022). A diagnostic tool should therefore be checked for equal performance across groups. The STANDING Together recommendations ask that data sets list who is in them and who is missing (Alderman et al., 2025). The WDBC data do not contain age, sex, ethnicity or any other personal characteristic, so this check could not be done here. This is stated as a limitation in Sections 4.3 and 4.4.')
H('1.4 Objectives', 2)
B('The aims were (i) to develop a diagnostic model for malignancy from pre-specified FNA image features; (ii) to compare penalised logistic regression with unpenalised logistic regression and with machine learning methods; (iii) to estimate discrimination, calibration and overall accuracy honestly, with correction for optimism; (iv) to judge clinical usefulness with decision curve analysis; and (v) to publish the full equation so that others can validate the model. This is a development study with internal validation. Updating or external validation of a model was not part of the study.')

# ---------------------------------------------------------------- 2 METHODS
H('2. Methods', 1)
B('The work follows the 13 steps of Efthimiou et al. (2024). Each heading below carries the number of the step it covers. The steps are grouped by the authors into three phases: inception (Steps 1 and 2), design (Steps 3 to 6), and development, validation and utility (Steps 7 to 13). Results are given in Section 3 under the same step numbers.')
H('2.1 Step 1: Aims, team, literature review and protocol', 2)
B('~Aims.~ The five elements that Step 1 asks for are shown in ' + tr('picots') + ': the target population (patients with a breast lump having FNA), the outcome (malignant or benign diagnosis), the setting (a specialist breast or cytology service), the intended users (cytopathologists and breast surgeons) and the decision to be informed (how urgently to proceed to biopsy or surgery).')
T('picots', 'PICOTS Framework and the Five Aims of Step 1',
  ['Element', 'Description'], [
   ['P: Population and setting', 'Patients with a breast lump who have an FNA at a specialist hospital; 569 patients in the WDBC data.'],
   ['I: Index model', 'Ridge logistic regression (main model) using 10 pre-specified mean nuclear features. Alternatives: LASSO, elastic net, unpenalised logistic regression, random forest, gradient boosting, support vector machine.'],
   ['C: Comparator', 'Unpenalised logistic regression with the same predictors, and a size-only model (mean radius). No established clinical risk score exists for this type of data.'],
   ['O: Outcome', 'Malignant versus benign diagnosis, as recorded in the data set.'],
   ['T: Timing', 'The prediction is made at the time of the FNA image analysis (diagnostic question, no waiting time).'],
   ['S: Setting and intended use', 'Decision support for clinicians; the output is a probability of malignancy used to decide the urgency of biopsy or surgical referral.'],
  ], [1.7, 4.6], left=(0, 1))
B('~Team.~ This study was carried out by one PhD student in statistics under the supervision of the course teacher. No clinician, patient or other end user took part. This is a weakness, because Efthimiou et al. (2024) recommend a team that includes clinicians, statisticians and future users. It is listed in Section 4.3. Decisions that a clinician would normally make, such as the decision threshold, were therefore not set and the results are shown over the full range of thresholds.')
B('~Literature review.~ A search of the recent literature on machine learning models for the WDBC type of data (Section 1.1) found studies that report accuracy from one split (Zhou et al., 2024; Zaylaa & Kourtian, 2024). No study with a sample size justification, a calibration assessment and a decision curve analysis was found. The review was not a full systematic review. It was used to decide the design of this study and to justify the choice of predictors in Section 2.4.')
B('~Protocol.~ No protocol was registered or published before the analysis. The analysis plan was written from the course specification and from Efthimiou et al. (2024). The predictor set and the rule for choosing the final model were fixed before the results were examined (Sections 2.4 and 2.10). This is a limitation, because a registered protocol protects against selective reporting.')
H('2.2 Step 2: New model or update of an existing model', 2)
B('Step 2 asks whether a model that is already validated could be used or updated instead of building a new one. Updating means recalibration (changing the intercept), revision (re-estimating the coefficients) or extension (adding a new predictor). The published studies on WDBC-type data that we found are of the machine learning type. We did not find a model with a published equation, a calibration assessment and a low risk of bias on the PROBAST+AI criteria (Moons et al., 2025), so there was no model to update. A new model was therefore developed. If this model is later tested in another setting and its calibration is poor, recalibration should be the first update to try.')
H('2.3 Step 3: Outcome', 2)
B('The outcome was the diagnosis recorded in the data set, coded 1 for malignant and 0 for benign. In the source file the coding is the other way round (0 = malignant), so it was recoded before any analysis. Efthimiou et al. (2024) advise against turning a continuous outcome into a binary one. This advice does not apply here, because a diagnosis is a true yes or no state and no continuous measure was split. The prediction is made at the time of the FNA examination, so the horizon is zero (a diagnostic question). The clinical reason for this outcome is that a malignant result leads to surgery or cancer treatment, and a benign result may allow follow-up only. The same outcome definition applies to all patients in the data, but we cannot check whether it was applied in the same way in different sociodemographic groups, because these are not recorded. The data documentation does not say how the final diagnosis was confirmed, who assessed it (their qualifications and characteristics), or whether the assessors knew the image measurements. The recorded diagnosis was taken as the reference standard as supplied. This is a source of uncertainty and is listed in Section 4.3.')
H('2.4 Step 4: Candidate predictors', 2)
B('For each patient, a digital image of the FNA sample was taken and the outline of each cell nucleus was marked. Ten features were computed for each nucleus. For each feature, the data set gives the mean over all nuclei, the standard error, and the "worst" value (the mean of the three largest). This gives 30 variables. All of them are measured from the same sample at the time of examination, so they are available at the moment of prediction and before the outcome is known. No predictor was recorded after the index time. The data documentation does not say who outlined the nuclei, what their qualifications were, or whether they knew the diagnosis. These details (items 9b and 9c of TRIPOD+AI) are therefore not known, and they are listed as a limitation.')
B('Before any model was fitted, the ten **mean** values were chosen as the candidate predictors. The reason is the sample size (Section 3.2): the data can support only about 7 to 11 parameters. The standard error and "worst" values are other summaries of the same ten measurements and would triple the number of parameters. They were used only in a sensitivity analysis (Section 3.8). The choice did not depend on testing the predictors against the outcome. ' + tr('pred') + ' gives the definition of each predictor and the reason for including it. All predictors stayed on their continuous scale. None was split into groups.')
T('pred', 'Candidate Predictors: Definition, Timing and Clinical Reason',
  ['Predictor (mean over nuclei)', 'What it measures', 'Reason for inclusion'], [
   ['Radius', 'Mean distance from the centre of the nucleus to points on its border', 'Malignant nuclei are often larger'],
   ['Texture', 'Standard deviation of grey-scale values inside the nucleus', 'Uneven chromatin gives a more irregular texture'],
   ['Perimeter', 'Length of the nucleus border', 'Size of the nucleus (related to radius)'],
   ['Area', 'Area inside the nucleus border', 'Size of the nucleus (related to radius)'],
   ['Smoothness', 'Local variation in radius lengths', 'Malignant borders are often less regular'],
   ['Compactness', 'Perimeter squared divided by area, minus 1', 'Shape irregularity'],
   ['Concavity', 'Severity of the inward dents of the border', 'Irregular outline of malignant nuclei'],
   ['Concave points', 'Number of inward dents of the border', 'Irregular outline of malignant nuclei'],
   ['Symmetry', 'Difference of the nucleus on two sides of its long axis', 'Shape irregularity'],
   ['Fractal dimension', 'Roughness of the border ("coastline approximation" minus 1)', 'Border complexity'],
  ], [1.5, 2.6, 2.2], left=(0, 1, 2),
  nt='All predictors come from the same specimen and are available at the time of the FNA examination. They are diagnostic features, not causal factors. The definitions follow the data set documentation (Wolberg et al., 1993).')

H('2.5 Step 5: Data source and data examination', 2)
B('~Data source and design.~ This was a retrospective secondary analysis of the open WDBC data (Wolberg et al., 1993), held in the UCI Machine Learning Repository. A copy of the same data is included in the scikit-learn library, and this copy was used. The data were created at the University of Wisconsin. The same 569 records were used for development and for internal validation. No separate test data were available. The reason for using these data is that they are open, well known and contain a clear diagnosis, which makes the work easy to repeat. How well the patients represent all patients with a breast lump is not known, because the way they were selected is not described. They come from one institution (the University of Wisconsin hospitals) and were collected in the early 1990s, so they should not be taken as representative of present-day practice.')
B('~Setting, eligibility and dates.~ The patients were examined at the University of Wisconsin hospitals in Madison, USA. The data documentation does not give the inclusion and exclusion criteria, the number of centres, the dates of the first and last patient, or the treatments given. Because of this, the dates of the study could not be reported. All 569 records were used and none was excluded. The treatments received after sampling do not affect the diagnosis at the time of FNA, so they do not matter for this diagnostic question. A summary of what is known and not known about the data is given in Appendix C.')
B('~Examination of the data.~ The measurements were computed by software from the image, with the same procedure for every patient. The documentation we used does not say how much a person was involved in outlining the nuclei, so some differences between operators cannot be excluded. The range of each predictor was checked for impossible values, and none were found. The distributions and the correlations of the predictors were examined (' + tr('desc') + ' and ' + fr('corr') + '). If the model is used in practice, the same image-analysis procedure would have to be used, so that the measurements are comparable with the development data.')

H('2.6 Step 6: Sample size', 2)
B('The sample size was checked before any model was fitted. Four criteria were used for a binary outcome (Efthimiou et al., 2024; Riley et al., 2019, 2020, 2021): (1) the overall risk is estimated with a margin of error of at most 0.05; (2) the mean absolute error of the predicted probabilities is at most 0.05; (3) the expected shrinkage factor is at least 0.90, which limits over-fitting of the coefficients to 10%; and (4) the optimism in the apparent Nagelkerke R-squared is at most 0.05. The pmsampsize program was not available in the working environment, so the formulas were coded directly. The code is part of the supplementary files and of the public repository (Section 2.13).')
B('The required sample size depends on the expected model fit, which is not known before the analysis. Three assumptions were used: a Cox-Snell R-squared equal to 15% of its maximum (the careful default), 30% of the maximum, and a Nagelkerke R-squared of 0.80. The last value was chosen because earlier work on these features reports very high accuracy (Zhou et al., 2024; Zaylaa & Kourtian, 2024). Because the sample size cannot be increased, the criteria were also turned around to find the largest number of parameters (P) that the 569 patients can support. This is the fixed-data-set inversion rule of the course guide. The events per parameter (EPP) were also calculated. Here every predictor uses one parameter, so EPP and events per variable (EPV) are the same.')
B('The old rule of 10 events per variable was not used as the main check. It does not take into account the outcome frequency, the expected strength of the predictors, or the parameters that are tried and then dropped (such as spline terms or screened variables). For this reason it can be too low or too high, and the total number of parameters examined should be counted (Efthimiou et al., 2024; Riley et al., 2021).')

H('2.7 Step 7: Missing data and data preparation', 2)
B('The data were checked for missing values. None were found, so no imputation was needed. If values had been missing, complete-case analysis would have been avoided because it throws away information and can bias the results. Multiple imputation by chained equations would have been used, with an imputation model containing all candidate predictors, the outcome and any non-linear terms (such as spline terms), and the results would have been combined with Rubin\'s rules. Single imputation based on the final model would be an alternative when the model is used in practice (Efthimiou et al., 2024).')
B('To prevent data leakage, every step that learns something from the data was done inside the training part of each resampling loop and never on the full data set before splitting. This applies to the standardisation of the predictors (centring and scaling), to the choice of spline knots, and to the tuning of the penalty and of the machine learning settings. The test part of each loop was used only to make predictions. All variables were measured and prepared in the same way for every patient, so no preprocessing differed between sociodemographic groups (which are not recorded in the data anyway). This rule is one of the main protections against over-optimistic results (Kapoor & Narayanan, 2023).')

H('2.8 Step 8: Model fitting', 2)
B('~Main model and comparators.~ The main method was logistic regression with a penalty on the coefficients. Three penalties were compared: ridge (all coefficients are shrunk, none is set to zero), LASSO (some coefficients can become exactly zero) and elastic net (a mix of the two, with a mixing value of 0.2, 0.5 or 0.8). Unpenalised logistic regression with the same ten predictors was fitted as the usual comparator. The penalty strength was chosen by an inner 5-fold cross-validation, minimising the log-loss, over 15 values of the inverse penalty C between 0.01 and about 32. Univariable screening and stepwise selection were not used, because they give biased coefficients and poor performance in new data (Efthimiou et al., 2024).')
B('~Non-linear terms and interactions.~ The course guide asks that non-linear forms and interactions are also examined. Two further ridge models were therefore fitted. The first used restricted cubic splines with four knots (at the 5th, 35th, 65th and 95th percentiles of the training data) for every predictor, which gives 3 parameters per predictor and 30 in total. The second added all 45 two-way products of the standardised predictors to the 10 main effects, which gives 55 parameters. Three-way and higher interactions were not added to the regression models, because the data cannot support them; the random forest and gradient boosting models can capture such interactions automatically. The parameter counts and sample size needs of the two regression models are in ' + tr('ss') + '.')
B('~Machine learning methods.~ Three machine learning methods were used: a random forest (300 trees; maximum depth 3, 6 or unlimited; minimum leaf size 1, 3 or 5), a histogram-based gradient boosting model (learning rate 0.03 or 0.1; depth 2 or 3; 100 or 300 iterations) and a support vector machine with a radial kernel (C = 0.1, 1 or 10; gamma = 0.01, 0.03 or 0.1) with Platt scaling to give probabilities. The settings were tuned by the same inner 5-fold cross-validation. A model with mean radius only was also fitted as a simple size benchmark. Random seeds were fixed so that the work can be repeated.')
B('~Class imbalance.~ The malignant group is 37.3% of the sample, which is not a strong imbalance. No over-sampling or under-sampling was used, so no correction of the predicted probabilities was needed. The area under the precision-recall curve (AUPRC) is reported as an additional measure.')

H('2.9 Step 9: Performance assessment and validation', 2)
B('~Validation design.~ Apparent performance (tested on the same data) is too optimistic, so two internal validation methods were used (Efthimiou et al., 2024). The first was repeated nested 10-fold cross-validation with three repeats and different random splits. Scaling and tuning were repeated inside each training fold, and the predictions for each patient from the three repeats were averaged. The second was the bootstrap optimism correction in Box 2 of Efthimiou et al. (2024) with 1,000 bootstrap samples. The complete model-building procedure, including the tuning of the penalty, was repeated in each bootstrap sample. The model was tested in that sample and in the original data, and the mean difference (the optimism) was subtracted from the apparent performance. The bootstrap was applied to the four regression models. It was not applied to the machine learning models because of computing time, so those are judged by cross-validation only. A single split into a training and a test set was not used, because it wastes data in a sample of this size.')
B('~Internal-external and external validation.~ Internal-external cross-validation needs data from several clusters, such as hospitals or countries. The data have no such variable, so it could not be done. External validation was not done. Efthimiou et al. (2024) recommend that it is carried out as a separate study, ideally by other investigators.')
B('~Measures.~ Discrimination was measured by the area under the ROC curve (AUROC) and by the AUPRC. Calibration was measured by the calibration slope, the calibration intercept (calibration-in-the-large) and the ratio of observed to expected events (O:E), and it was shown with a flexible LOESS calibration curve (span 0.75). Overall accuracy was measured by the Brier score, the scaled Brier score and the log-loss (cross-entropy). The Brier score and the log-loss are both strictly proper scoring rules, which means that they are best when the predicted probabilities are the true ones. These measures follow the core set that Van Calster et al. (2025) recommend: discrimination, calibration and net benefit. The 95% confidence intervals are percentile intervals from 1,000 bootstrap samples of the patients\' out-of-fold predictions. They show the uncertainty of the evaluation but not the extra variation from re-fitting the model, so they are a little too narrow. Predicted probabilities were limited to the range 0.0001 to 0.9999 before the logit was taken.')
B('~Fairness, clusters and differences between data sets.~ Item 14 of TRIPOD+AI asks for methods to check performance across groups. The planned method was to report AUROC, calibration and net benefit within age, sex and ethnic groups, but the data contain none of these variables, so the check could not be run. The data come from one source, so differences between clusters could not be examined. Only one data set was used, so there were no differences in methods between a development and an evaluation set.')

H('2.10 Step 10: Choice of the final model and model output', 2)
B('The rule for the final model was fixed before the results were looked at. A penalised logistic regression model was preferred, because it is simple, can be written as an equation and is easy to explain (Occam\'s razor; Efthimiou et al., 2024). It would be replaced by a machine learning model only if that model improved the cross-validated AUROC by at least 0.01 or lowered the Brier score by at least 0.01. Among the penalised models, the one with the lowest cross-validated Brier score was taken.')
B('The output of the model is a probability of malignancy between 0 and 1. No single cut-off was fixed, because the right cut-off depends on how bad a missed cancer is compared with an unnecessary biopsy, and no clinician was available to say. Results at thresholds of 10%, 30% and 50% are shown as examples only.')

H('2.11 Step 11: Decision curve analysis', 2)
B('Clinical usefulness was assessed with decision curve analysis. The net benefit at a threshold probability pt is TP/n minus FP/n times pt/(1 minus pt), where TP and FP are the numbers of true and false positives and n is the number of patients. It was calculated from the out-of-fold predictions for thresholds from 1% to 99% (net benefit is not defined at exactly 0% and 100%) and compared with "treat all" and "treat none". Since the curves come from out-of-fold predictions, they are not inflated by optimism. A 95% bootstrap band (500 samples of the patients) was drawn for the final model, as the course guide asks for confidence intervals on the plots. Vickers et al. (2023) point out that such intervals add little to the interpretation and cannot tell which threshold should be used, so the band is shown for information and the decision was not based on it.')

H('2.12 Step 12: Importance of the predictors (optional step)', 2)
B('Step 12 is optional, and its results describe how the models use the predictors, not whether the predictors cause malignancy (Efthimiou et al., 2024). Three tools were used. First, the coefficients of the standardised ridge model. Second, SHAP values (Shapley additive explanations), which split each patient\'s prediction into a contribution from each predictor on the log-odds scale. For the linear ridge model they were calculated exactly (the contribution of a predictor is its coefficient times the centred and standardised value). For the three machine learning models and as a check on the ridge model, they were estimated by Monte Carlo sampling: random orders of the predictors, each with a random background patient (200 orders for the support vector machine, 150 for gradient boosting and 60 for the random forest). The final models, tuned on all patients, were explained. The shap software package could not be installed, so this method was coded directly. Third, the drop in AUROC of the random forest when one predictor is shuffled (permutation importance). Global summary plots and dependence plots for the machine learning models, and local explanations for three patients, are given, as the course guide asks. For the tree models the SHAP values were calculated on the log-odds of the predicted probability, which was limited to 0.0001 to 0.9999.')

H('2.13 Step 13: Reporting, availability and ethics', 2)
B('This paper follows TRIPOD+AI (Collins et al., 2024). The completed checklist is in Appendix A. The full model equation is published in Section 3.3 so that others can validate the model without contacting the author. The calculator script (predict_malignancy.py) is in the public repository given below, and a worked example is given in Section 3.9. The other declarations are listed below.')
bullets(d, [
 '**Ethics.** This study used a public, anonymous data set, with no new contact with patients, so no new ethics approval was sought. The data documentation does not describe the ethics approval or consent of the original study.',
 '**Funding and role of funders.** No specific funding was received.',
 '**Competing interests.** The author declares no competing interests.',
 '**Protocol and registration.** No protocol was registered or published (see Section 2.1).',
 '**Data availability.** The data are free to download from the UCI Machine Learning Repository (https://doi.org/10.24432/C5DW2B) and are included in scikit-learn.',
 '**Code availability.** The Python code for the sample size check, model fitting, validation, figures and tables, the data file used, all result files and the calculator script (predict_malignancy.py) are available in a public repository at [INSERT GITHUB OR OSF LINK HERE].',
 '**Patient and public involvement.** There was none. No patient, member of the public or clinician took part in the design, conduct or reporting.',
 '**Software.** Python 3.13 with scikit-learn 1.9.1, NumPy 2.5.3, pandas 3.0.5, SciPy 1.18.1 and Matplotlib 3.11.2.',
], size=12)

# ---------------------------------------------------------------- 3 RESULTS
H('3. Results', 1)
H('3.1 Step 5: Participants and data', 2)
B(f'All {N} patients in the data set were analysed: {EV} ({100*EV/N:.1f}%) had a malignant and {N-EV} ({100*(N-EV)/N:.1f}%) a benign diagnosis ({fr("flow")}). No value was missing and no patient was excluded. Age, sex and other patient characteristics are not in the data. ' + tr('desc') + f' shows the ten predictors. Malignant samples had larger and more irregular nuclei. The standardised mean difference was largest for concave points ({t1.loc[7,"smd"]:.2f}), perimeter ({t1.loc[2,"smd"]:.2f}) and radius ({t1.loc[0,"smd"]:.2f}), and close to zero for fractal dimension ({t1.loc[9,"smd"]:.2f}). Radius, perimeter and area are almost perfectly correlated (0.99 to 1.00; ' + fr('corr') + '), which matters for the reading of the coefficients. There was no follow-up period, because this is a diagnostic question, and the proportion of missing data was 0% for every variable. The number of patients in each analysis phase is as follows. In each outer cross-validation fold about 512 patients (190 to 191 events) were used for training and about 57 patients (21 to 22 events) for testing. Within the training part, the inner 5-fold cross-validation used about 409 patients for fitting and 103 for tuning. Every bootstrap sample had 569 patients drawn with replacement, and the original 569 patients were used to test it. The final model was fitted on all 569 patients (212 events).')
F('flow', 'fig1_flow.png', 'Flow of Patients Through the Study', 5.0, nt='WDBC = Wisconsin Diagnostic Breast Cancer; CV = cross-validation.')
rows = []
for _, r in t1.iterrows():
    pv = '<0.001' if r.p < 0.001 else f'{r.p:.2f}'
    rows.append([r.feature.replace('mean ', '').capitalize(), r.overall, r.malignant, r.benign, f'{r.smd:.2f}', pv])
T('desc', 'Characteristics of the Ten Candidate Predictors, Mean (Standard Deviation)',
  ['Predictor (mean value per image)', 'Overall (n = 569)', 'Malignant (n = 212)', 'Benign (n = 357)', 'SMD', 'p'], rows,
  [1.6, 1.15, 1.15, 1.15, 0.5, 0.6], size=9,
  nt='SMD = standardised mean difference (malignant minus benign). The p value is from the Mann-Whitney test. It is shown for description only and was not used to select predictors.')
F('corr', 'fig2_corr.png', 'Correlation Matrix of the Ten Candidate Predictors', 4.7, nt='Radius, perimeter and area are almost perfectly correlated.')

H('3.2 Step 6: Sample size', 2)
rows = []
for lab, r2 in [('15% of maximum R2cs', 0.15 * max_r2cs(PHI)), ('30% of maximum R2cs', 0.30 * max_r2cs(PHI)), ('Nagelkerke R2 = 0.80', 0.5864269285223298)]:
    for Pn, what in [(10, 'Linear, 10 parameters'), (30, 'Splines or all 30 features, 30 parameters'), (55, 'Interactions, 55 parameters')]:
        q = required(Pn, PHI, r2)
        rows.append([lab, what, f'{q["shrinkage"]:.0f}', f'{q["optimism"]:.0f}', f'{q["intercept"]:.0f}', f'{q["mape"]:.0f}', f'{q["final"]:.0f}', f'{EV/Pn:.1f}'])
    rows.append([lab, f'Maximum P for N = {N}', '', '', '', '', f'{max_params(N, PHI, r2):.1f}', ''])
T('ss', 'Sample Size Required by the Four Criteria', ['Assumed fit', 'Model', 'Shrinkage', 'Optimism', 'Intercept', 'MAPE', 'Required N', 'EPP'], rows,
  [1.15, 1.6, 0.75, 0.7, 0.7, 0.55, 0.65, 0.4], size=8, left=(0, 1),
  nt=f'Prevalence {100*PHI:.1f}%, {EV} events, {N} patients available. The last column of the "maximum P" rows gives the largest number of parameters the data can support. R2cs = Cox-Snell R-squared; MAPE = mean absolute prediction error; EPP = events per parameter.')
mp_lo = max_params(N, PHI, 0.15 * max_r2cs(PHI)); mp_hi = max_params(N, PHI, 0.30 * max_r2cs(PHI))
B(f'For the ten linear predictors, the required sample size was 511 patients under the two stronger assumptions (the MAPE criterion decided) and 767 under the careful assumption. The available 569 patients therefore meet the requirement for a strong model but not for the careful assumption. The data can support about {mp_lo:.1f} parameters under the careful assumption and about {mp_hi:.1f} under the others. The ten pre-specified predictors (10 parameters, EPP = {EV/10:.1f}) are at the upper end of this range. All models with more parameters need much more data: the 30-parameter models need 1,414 to 2,302 patients (EPP = {EV/30:.1f}), and the 55-parameter interaction model needs 2,479 to 4,221 patients (EPP = {EV/55:.1f}). These models are beyond what the data can support, and their results are given as sensitivity analyses. Penalisation was used to lower the remaining risk of over-fitting, but it does not make up for a sample that is too small (Riley et al., 2021).')

H('3.3 Step 8: Final model and other fitted models', 2)
B(f'By the pre-set rule, ridge logistic regression had the lowest cross-validated Brier score among the penalised models and became the main model. The tuned penalty was C = {meta["tuning"]["C"]:.1f}. A ridge model keeps all ten predictors with shrunken coefficients. The probability of malignancy for a new patient is calculated as follows.')
def sig6(b):
    s = f'{abs(b):.6g}'
    return s
NAMES = ['Radius', 'Texture', 'Perimeter', 'Area', 'Smoothness', 'Compactness', 'Concavity', 'Concave points', 'Symmetry', 'Fractal dimension']
# rounded-coefficient check: the printed equation must reproduce the model
b6 = np.array([float(f'{b:.6g}') for b in coef.beta_orig]); a6 = float(f'{meta["intercept_orig"]:.6g}')
assert np.abs(expit(a6 + Xf.values @ b6) - fm.predict_proba(Xf.values)[:, 1]).max() < 1e-4
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
pg = d.add_paragraph(); pg.alignment = WD_ALIGN_PARAGRAPH.CENTER; pg.paragraph_format.space_after = Pt(4); pg.paragraph_format.keep_with_next = True
for txt, sub in [('logit(', 0), ('p', 0), (') = ', 0), ('β', 0), ('0', 1), (' + ', 0), ('β', 0), ('1', 1), ('x', 0), ('1', 1), (' + ', 0), ('β', 0), ('2', 1), ('x', 0), ('2', 1), (' + … + ', 0), ('β', 0), ('10', 1), ('x', 0), ('10', 1)]:
    rr = pg.add_run(txt); set_font(rr, 12, italic=(txt in ('p', 'x', 'β') )); rr.font.subscript = bool(sub)
P('Here β₀ is the intercept, β₁ to β₁₀ are the coefficients and x₁ to x₁₀ are the ten predictors, in the order given below. With the fitted values, the equation is:', align='l', after=6, keep=True)
NB = '\u00a0'
terms_eq = [f'{"+" if b >= 0 else "−"}{NB}{sig6(b)}{NB}×{NB}{n.replace(" ", NB)}' for n, b in zip(NAMES, coef.beta_orig)]
eq_txt = f'logit(p){NB}={NB}{"−" if a6 < 0 else ""}{sig6(a6)} ' + ' '.join(terms_eq)
pq = d.add_paragraph(); pq.alignment = WD_ALIGN_PARAGRAPH.LEFT; pq.paragraph_format.space_after = Pt(6); pq.paragraph_format.line_spacing = 1.5
pq.paragraph_format.left_indent = Cm(0.8); pq.paragraph_format.right_indent = Cm(0.8)
set_font(pq.add_run(eq_txt), 12)
pe = d.add_paragraph(); pe.alignment = WD_ALIGN_PARAGRAPH.CENTER; pe.paragraph_format.space_before = Pt(6); pe.paragraph_format.space_after = Pt(6)
for txt, sup in [('p', None), (' = 1 / (1 + e', False), ('−logit(p)', True), (')', False)]:
    rr = pe.add_run(txt); set_font(rr, 12, italic=(sup is None)); rr.font.superscript = bool(sup)
B('The predictors are entered on their original measurement scale (the units of the data set). The equation was checked in the code, and it gives exactly the same probabilities as the fitted model. The coefficients are those of the model fitted by the code in the repository (scikit-learn 1.9.1); other software or solver settings can give coefficients that differ slightly (by about 1%) with practically the same predictions. The coefficients are listed in ' + tr('coef') + '.')
rows = []
for _, r in coef.iterrows():
    rows.append([r.predictor.replace('mean ', '').capitalize(), f'{r["mean"]:.4g}', f'{r.sd:.4g}', f'{r.beta_std:.3f}', f'{r.or_per_sd:.2f}', f'{r.beta_orig:.6g}', f'{r.beta_std_unpenalised:.2f}'])
rows.append(['Intercept', '', '', '', '', f'{meta["intercept_orig"]:.6g}', ''])
page_break(d)
T('coef', 'Final Ridge Logistic Regression Model for Malignancy',
  ['Predictor', 'Mean', 'SD', 'Coefficient per SD', 'Odds ratio per SD', 'Coefficient, original scale', 'Unpenalised coefficient per SD'], rows,
  [1.15, 0.6, 0.6, 0.85, 0.8, 1.2, 1.05], size=8.5,
  nt='SD = standard deviation. "Per SD" means for an increase of one standard deviation of the predictor. The original-scale coefficients are those used in the equation. Mean and SD are on the original scale; the SD here uses the divisor n, as in the standardisation step (Table 3 uses n \u2212 1).')
B(f'The coefficients of radius, perimeter and area cannot be read one by one, because these three variables measure nearly the same thing. In the unpenalised model they take large values with opposite signs (radius {coef.beta_std_unpenalised[0]:.1f}, perimeter {coef.beta_std_unpenalised[2]:.1f}, area {coef.beta_std_unpenalised[3]:.1f} per SD). This is a typical sign of collinearity. The ridge penalty brings them to a stable range ({fr("coefs")}). Collinearity does not harm the predictions, but it makes single coefficients unreliable (Efthimiou et al., 2024).')
F('coefs', 'fig7_coefs.png', 'Standardised Coefficients of the Unpenalised and the Final Penalised Model', 5.3, nt='The penalty removes the large coefficients with opposite signs for the correlated size variables.')
B(f'~Non-linear terms and interactions.~ The ridge model with splines (30 parameters) had an AUROC of {tab("ridge_rcs","auroc",df=cx)} and a Brier score of {tab("ridge_rcs","brier",df=cx)}. The ridge model with interactions (55 parameters) had an AUROC of {tab("ridge_inter","auroc",df=cx)} and a Brier score of {tab("ridge_inter","brier",df=cx)} (' + tr('nl') + f'). Their results are slightly better than those of the linear ridge model (AUROC {v(R,"auroc")}, Brier {v(R,"brier")}), but the confidence intervals overlap almost fully and the calibration slopes are lower ({v("ridge_rcs","slope",2,cx)} and {v("ridge_inter","slope",2,cx)}), which suggests that part of the gain is over-fitting. They also use 30 and 55 parameters, which is far more than the data can support (' + tr('ss') + '). The linear terms were therefore kept in the final model.')
rows = []
for m, lab, pn in [(R, 'Ridge, linear terms (final)', 10), ('ridge_rcs', 'Ridge, restricted cubic splines', 30), ('ridge_inter', 'Ridge, with interactions', 55)]:
    df = cv if m == R else cx
    rows.append([lab, str(pn), f'{EV/pn:.1f}', tab(m, 'auroc', 3, df), tab(m, 'brier', 3, df), tab(m, 'slope', 2, df)])
T('nl', 'Linear, Non-linear and Interaction Ridge Models (Nested Cross-validation)', ['Model', 'Parameters', 'EPP', 'AUROC (95% CI)', 'Brier score (95% CI)', 'Calibration slope (95% CI)'], rows,
  [1.55, 0.9, 0.4, 1.2, 1.2, 1.2], size=8.5)

H('3.4 Step 9: Performance and internal validation', 2)
B(f'{tr("perf")} gives the cross-validated performance of the models with ten predictors. Discrimination was excellent and very similar for all models that used the full predictor set (AUROC {v("rf","auroc")} to {v("svm","auroc")}). It was clearly lower for the size-only benchmark ({v("benchmark_size","auroc")}). The final ridge model had an AUROC of {tab(R,"auroc")}, an AUPRC of {tab(R,"auprc")}, a Brier score of {tab(R,"brier")} (scaled Brier score {v(R,"scaled_brier")}) and a log-loss of {LL(R)}. In simple words: if one malignant and one benign patient are picked at random, the model gives the higher risk to the malignant patient in about 98 of 100 such pairs.')
rows = []
for m, lab in [('benchmark_size', 'Size-only benchmark'), ('unpenalised', 'Unpenalised logistic regression'), ('ridge', 'Ridge logistic regression (final)'), ('lasso', 'LASSO logistic regression'),
               ('enet', 'Elastic net logistic regression'), ('rf', 'Random forest'), ('hgb', 'Gradient boosting'), ('svm', 'Support vector machine')]:
    rows.append([lab, tab(m, 'auroc'), tab(m, 'auprc'), tab(m, 'brier'), LL(m), tab(m, 'slope', 2), tab(m, 'intercept', 2)])
T('perf', 'Out-of-fold Performance from Repeated Nested 10-fold Cross-validation (3 Repeats), Ten Predictors',
  ['Model', 'AUROC (95% CI)', 'AUPRC (95% CI)', 'Brier score (95% CI)', 'Log-loss (95% CI)', 'Calibration slope (95% CI)', 'Calibration intercept (95% CI)'], rows,
  [1.05, 0.9, 0.9, 0.9, 0.9, 0.85, 0.85], size=7.5,
  nt='AUROC = area under the ROC curve; AUPRC = area under the precision-recall curve. Lower Brier score and lower log-loss are better.')
F('roc', 'fig3_roc_ci.png', 'Receiver Operating Characteristic Curves from Out-of-fold Predictions', 4.6, nt='Shaded areas are 95% bootstrap bands (500 samples of the patients). The legend gives the AUROC with its 95% confidence interval.')
B(f'Unpenalised logistic regression was over-fitted. Its cross-validated calibration slope was {v("unpenalised","slope",2)}, and a slope below 1 means that predictions are too extreme in new patients. The penalised models had slopes close to 1 (ridge {v(R,"slope",2)}). Among the machine learning methods, the support vector machine had the best AUROC ({v("svm","auroc")}), the best Brier score ({tab("svm","brier")}) and the best log-loss ({LL("svm")}). Its confidence intervals overlap with those of the ridge model, so the evidence for a real difference is weak.')
rows = []
for m, lab in [('unpenalised', 'Unpenalised'), ('ridge', 'Ridge (final)'), ('lasso', 'LASSO'), ('enet', 'Elastic net')]:
    b = boot[m]
    for k, kl in [('auroc', 'AUROC'), ('brier', 'Brier score'), ('slope', 'Calibration slope')]:
        rows.append([lab if k == 'auroc' else '', kl, f'{b["apparent"][k]:.4f}', f'{b["optimism"][k]:.4f}', f'{b["corrected"][k]:.4f}'])
T('boot', 'Bootstrap Optimism Correction (1,000 Samples; the Whole Model-building Procedure Repeated in Each)',
  ['Model', 'Measure', 'Apparent', 'Mean optimism', 'Optimism-corrected'], rows, [1.5, 1.4, 1.1, 1.2, 1.3], size=9, left=(0, 1))
B(f'The optimism in the AUROC was small (about 0.002 to 0.003), because the models are simple compared with the sample size (' + tr('boot') + f'). The optimism-corrected AUROC of the ridge model was {r_["auroc"]:.3f} and its optimism-corrected calibration slope was {r_["slope"]:.2f}. These agree with the cross-validation results. The largest optimism was in the calibration slope of the unpenalised model (apparent 1.00, corrected {boot["unpenalised"]["corrected"]["slope"]:.2f}), which shows the benefit of the penalty ({fr("opt")}). The Brier score optimism is negative because the apparent Brier score is lower (better) than the score in new data, so the corrected value is higher.')
F('opt', 'fig8_optimism.png', 'Distribution of the Bootstrap Optimism for the Final Ridge Model', 6.0, nt='Optimism = apparent minus test performance. Black line = mean.')
B(f'~Calibration.~ The calibration curves of the ridge model, the random forest and the gradient boosting model are close to the diagonal over the full range ({fr("cal")}). The ridge model has a slope of {tab(R,"slope",2)}, an intercept of {tab(R,"intercept",2)} and an O:E ratio of {tab(R,"oe",2)}, so on average it neither clearly over-estimates nor under-estimates the risk. In the middle range (predicted risk of 0.3 to 0.5) the observed proportion is a little below the diagonal, which means a small over-estimate of risk there. The confidence band includes the diagonal, and few patients have predictions in this range, so the curve is less certain.')
F('cal', 'fig4_calibration.png', 'Flexible (LOESS) Calibration Curves from Out-of-fold Predictions', 6.3, nt='Shaded area = 95% bootstrap band. Marks on the x axis show the distribution of the predictions. The dotted line is perfect calibration.')

H('3.5 Step 10: Final model', 2)
B(f'The support vector machine crossed the pre-set margin on the Brier score only: its Brier score was lower than that of the ridge model by {cv.loc[R,"brier"]-cv.loc["svm","brier"]:.3f} (margin 0.01), while its AUROC was higher by only {cv.loc["svm","auroc"]-cv.loc[R,"auroc"]:.3f} (margin 0.01). By the strict rule this would favour the support vector machine. We kept the ridge model for three reasons. The differences are small compared with their uncertainty. The ridge model is simpler, which follows the advice of Step 10. And its complete equation can be published, which is much harder for a kernel model. This was a judgement, and it is stated openly here. The support vector machine is reported as the best-performing alternative and should be compared with ridge in external data.')

H('3.6 Step 11: Decision curve analysis', 2)
rows = []
for t in (0.05, 0.10, 0.20, 0.30, 0.50):
    r = nb(t); rows.append([f'{round(t*100)}%', f'{r.treat_all:.3f}', '0.000', f'{r.benchmark_size:.3f}', f'{r.ridge:.3f}', f'{r.rf:.3f}', f'{r.hgb:.3f}', f'{r.svm:.3f}'])
T('nb', 'Net Benefit at Selected Threshold Probabilities (Out-of-fold Predictions)',
  ['Threshold', 'Treat all', 'Treat none', 'Size-only', 'Ridge (final)', 'Random forest', 'Gradient boosting', 'SVM'], rows, [0.8, 0.7, 0.7, 0.75, 0.85, 0.85, 0.85, 0.6], size=8.5)
B(f'The point estimate of the net benefit of the ridge model was higher than that of both "treat all" and "treat none" at every threshold from 1% to 99% ({fr("dca")}). The 95% bootstrap band of the ridge model lies above both default strategies from a threshold of 9% upwards. At thresholds of 1% to 8% the band overlaps with the "treat all" line, so in that range the data do not show clearly that the model is better than treating everyone. At a threshold of 10%, for example, the net benefit was {nb(0.10).ridge:.3f} for the ridge model, against {nb(0.10).treat_all:.3f} for treating all patients and 0 for treating none. In plain words, at this threshold using the model finds the cancers while avoiding many unnecessary interventions compared with treating everyone. The size-only model was clearly worse. The other three models were similar to the ridge model, with the support vector machine and gradient boosting a little higher at higher thresholds. The threshold that a clinician would accept was not set in this study, so the curves are shown for the whole range.')
F('dca', 'fig5_dca.png', 'Decision Curves (Net Benefit) from Out-of-fold Predictions', 6.3, nt='Left: thresholds from 0% to 100%. Right: zoom on 0% to 50%. The shaded area is the 95% bootstrap band of the ridge model.')
def cls(p, t):
    pr_ = p >= t; tp = (pr_ & (y == 1)).sum(); fn = ((~pr_) & (y == 1)).sum(); fp = (pr_ & (y == 0)).sum(); tn = ((~pr_) & (y == 0)).sum()
    return [f'{round(t*100)}%', f'{100*tp/(tp+fn):.1f}', f'{100*tn/(tn+fp):.1f}', f'{100*tp/(tp+fp):.1f}', f'{100*tn/(tn+fn):.1f}', f'{fn} / {fp}']
T('cls', 'Classification Results of the Final Model at Example Thresholds', ['Threshold', 'Sensitivity (%)', 'Specificity (%)', 'PPV (%)', 'NPV (%)', 'False negatives / false positives (n)'],
  [cls(pb[R], t) for t in (0.10, 0.30, 0.50)], [0.9, 1.0, 1.0, 0.8, 0.8, 1.5], size=9, nt='Out-of-fold predictions; 212 malignant and 357 benign patients. PPV = positive predictive value; NPV = negative predictive value.')

H('3.7 Step 12: Importance of the predictors', 2)
o = imp.sort_values('ridge_exact', ascending=False)
B(f'In the ridge model, concave points had the largest mean absolute SHAP value ({imp.ridge_exact[7]:.2f} on the log-odds scale), followed by texture ({imp.ridge_exact[1]:.2f}), area ({imp.ridge_exact[3]:.2f}) and concavity ({imp.ridge_exact[6]:.2f}) ({fr("shap")}). Higher values of these features push the prediction towards malignancy. Fractal dimension and compactness have small effects. Because compactness and concavity are strongly related, the small negative coefficient of compactness should not be read as a protective effect. For the support vector machine, the Monte Carlo SHAP values gave concavity the largest contribution ({imp.svm_mc[6]:.2f}), followed by texture ({imp.svm_mc[1]:.2f}), concave points ({imp.svm_mc[7]:.2f}), compactness ({imp.svm_mc[5]:.2f}) and smoothness ({imp.svm_mc[4]:.2f}) ({fr("shap_svm")}). So the two models rank the predictors differently, although the strongest signals (concavity, concave points and texture) appear in both. The correlation between the Monte Carlo and the exact SHAP values for the ridge model was {svmp["corr"]:.2f}, so the sampling method works well, but its values are somewhat smaller for extreme patients, because of the limit placed on the predicted probabilities. In the random forest, shuffling concave points caused the largest fall in AUROC, although the SHAP ranking puts area and radius first. The two methods answer slightly different questions, and with correlated predictors they can differ. These results describe how the models use the predictors. They do not show causal effects.')
F('shap', 'fig6_shap.png', 'SHAP Summary Plot of the Final Ridge Model', 6.3, nt='Left: each dot is a patient, coloured by the value of the feature. Right: mean absolute SHAP value.')
F('shap_svm', 'fig_shap_svm.png', 'SHAP Summary Plot of the Support Vector Machine (Monte Carlo Estimate)', 6.3, nt='Left: each dot is a patient. Right: mean absolute SHAP value.')
B(f'For the random forest, area ({RFS[3]:.2f}), radius ({RFS[0]:.2f}) and concave points ({RFS[7]:.2f}) had the largest mean absolute SHAP values, followed by concavity ({RFS[6]:.2f}) ({fr("shap_ml")}). For gradient boosting, area ({HGS[3]:.2f}), concave points ({HGS[7]:.2f}), texture ({HGS[1]:.2f}) and concavity ({HGS[6]:.2f}) were the largest. Radius had very little effect in the boosting model ({HGS[0]:.2f}), probably because the model can use area instead, which carries almost the same information. The tree models spread the effect over the correlated size variables in different ways, so their rankings differ from those of the ridge model and from each other. Concave points and concavity are among the four largest predictors in all four models, and fractal dimension and symmetry have small effects in all of them. In the boosting model, higher compactness and higher fractal dimension push the risk down, which is the same direction as the small negative coefficients of the ridge model and is probably a result of the correlation with concavity and concave points. Because the tree models give probabilities that can be exactly 0 or 1, the log-odds scale is less stable for them, and the SHAP values of the random forest are only approximate.')
F('shap_ml', 'fig_shap_ml.png', 'SHAP Summary Plots of the Random Forest and the Gradient Boosting Model (Monte Carlo Estimate)', 6.3, nt='Left: each dot is a patient, coloured by the value of the feature. Right: mean absolute SHAP value.')
B(f'The dependence plots in {fr("dep")} show how the contribution of a predictor changes with its value. For the ridge model the relation is a straight line, as the model is linear on the log-odds scale. For the support vector machine the curves flatten and then bend downwards at very high values of concave points, texture and area. The few patients at the extreme end are all malignant, and the bend probably reflects the small number of patients there, not a true biological effect.')
F('dep', 'fig_shap_dependence.png', 'SHAP Dependence Plots for the Three Strongest Predictors of the Ridge Model', 6.3, nt='Top row: ridge model. Bottom row: support vector machine. Red dots = malignant, blue dots = benign.')
B(f'{fr("dep_ml")} shows the same three predictors for the random forest and the gradient boosting model. In both models the contribution rises with the value of the predictor and then flattens. The curves are step-like, as expected for models built from trees. The clearest step is seen for area in the boosting model, at about 700 units, where the contribution jumps from below zero to a high plateau.')
F('dep_ml', 'fig_shap_dependence_ml.png', 'SHAP Dependence Plots for the Random Forest and the Gradient Boosting Model', 6.3, nt='Top row: random forest. Bottom row: gradient boosting. Red dots = malignant, blue dots = benign.')
la, lb, lc = loc
B(f'~Local explanations.~ {fr("local")} below shows how the prediction is generated using the ridge model for the three patients. Patient A, who was malignant, had a predicted risk higher than 99.99%, mostly due to the large area, concave points and radius. Patient B, who was benign, had a predicted risk lower than 0.01%. All the biggest impacts were towards the benign case. Patient C, who was benign, had a predicted risk of {100*lc["predicted"]:.1f}%. This patient is a borderline case: a high texture value pushes the risk up by {lc["top"][0][1]:.1f} log-odds units, while smoothness, concave points and concavity push it down. Such an explanation helps a clinician to see why an uncertain prediction is uncertain.')
F('local', 'fig_shap_local.png', 'Local SHAP Explanations of the Ridge Model for Three Patients', 6.4, nt='Red bars push the predicted risk up and blue bars push it down. The six largest contributions are shown.')
B(f'{fr("local_ml")} gives the same three patients for the support vector machine, the random forest and gradient boosting. The contributions are measured against the average prediction of each model. For Patient A all three models push the risk up, mainly through the size and shape variables, with area, concave points and concavity among the largest contributions in the tree models and concavity in the support vector machine. For Patient B all three push the risk down. For Patient C the models agree with the ridge model on the main point: a high texture value pushes the risk up, and smoothness, concavity and concave points push it down. The models differ in which variables they use most for the same patient, which is expected because the size variables are strongly correlated.')
F('local_ml', 'fig_shap_local_ml.png', 'Local SHAP Explanations of the Three Machine Learning Models for the Same Three Patients', 6.4, nt='Red bars push the predicted risk up and blue bars push it down. The five largest contributions are shown.')

H('3.8 Sensitivity analysis: all 30 features', 2)
B(f'To see what the choice of ten predictors costs, penalised models were also fitted with all 30 features by the same nested cross-validation. They performed better: the AUROC of the ridge model was {v("ridge30","auroc")} and its Brier score {v("ridge30","brier")}, against {v(R,"auroc")} and {v(R,"brier")} for the ten-feature ridge model (' + tr('s30') + f'). However, 30 parameters need at least 1,414 patients (' + tr('ss') + f'), and the confidence interval of the calibration slope is wide ({tab("ridge30","slope",2)}). The 30-feature result is therefore a hypothesis for external validation and not the main finding. It was not made the final model, because the predictor set was fixed before the analysis, and changing it after seeing the results would make the choice data-driven.')
rows = [[lab, tab(m, 'auroc'), tab(m, 'brier'), tab(m, 'slope', 2)] for m, lab in [('ridge30', 'Ridge, 30 features'), ('lasso30', 'LASSO, 30 features'), ('enet30', 'Elastic net, 30 features'), ('ridge', 'Ridge, 10 features (final)')]]
page_break(d)
T('s30', 'Sensitivity Analysis with All 30 Features (Nested Cross-validation)', ['Model', 'AUROC (95% CI)', 'Brier score (95% CI)', 'Calibration slope (95% CI)'], rows, [2.0, 1.5, 1.5, 1.5], size=9)

H('3.9 Step 13: Using the model', 2)
c_ = loc[2]['row']; xs = Xf.iloc[c_]
lp_c = meta['intercept_orig'] + float((xs.values * coef.beta_orig.values).sum()); pc = float(expit(lp_c))
B(f'An illustrative example is provided below for the formula application. Patient C (benign tumour) has the following indicators: ' + ', '.join(f'{n.replace("mean ", "")} {xs[n]:.4g}' for n in Xf.columns) + f'. If we substitute these figures into the formula, we obtain logit(p) = {lp_c:.3f}, which means p = {pc:.3f}, or {100*pc:.1f}% probability. It is a moderate estimate that demonstrates why a marginal value needs further diagnostics. The calculator script (predict_malignancy.py) provides the same result.')

# ---------------------------------------------------------------- 4 DISCUSSION
H('4. Discussion', 1)
H('4.1 Main findings and interpretation', 2)
B(f'A ridge logistic regression model with ten pre-specified nuclear measurements separated malignant from benign samples very well (cross-validated AUROC {tab(R,"auroc")}) and its predicted probabilities agreed well with the observed frequencies (calibration slope {tab(R,"slope",2)}). Two points are worth noting. First, the model with a single size measure reached an AUROC of {v("benchmark_size","auroc")}, so tumour size alone is informative, but shape and texture add a lot, especially for the Brier score ({v(R,"brier")} against {v("benchmark_size","brier")}). Second, the machine learning methods did not clearly beat the penalised regression model. The support vector machine was somewhat better on the Brier score, and this should be checked in new data before anyone prefers it.')
B(f'The comparison with unpenalised regression shows why the methods of Efthimiou et al. (2024) matter. The unpenalised model had almost the same AUROC but a calibration slope of {v("unpenalised","slope",2)}, so its predictions would be too extreme in new patients. A study that reports only accuracy or AUROC would not have seen this. The decision curve shows that using the model is better than treating everyone or no one for thresholds from about 9% upwards, and at lower thresholds the advantage over treating everyone is not clear. We have avoided reading too much into the small differences between the better models, because their confidence intervals overlap.')
H('4.2 Comparison with other studies', 2)
B('The AUROC and accuracy found here are in the same range as those reported by Zhou et al. (2024) and Zaylaa and Kourtian (2024), who also found that simple and complex methods can reach very high accuracy on this kind of data. The difference between this paper and those studies lies in what is reported. While the aforementioned papers used one data set which was divided into training and testing samples and offered no calibration, decision curve, or sample size information, this paper has added these. It is shown that the sample is barely sufficient to estimate the ten parameters and that the unpenalised model is over-fitted, as well as that any additional gain from non-linearities, interactions, and additional features is minimal at best. Given the similarity of the data set used, these results cannot be viewed as independent verification of the previous findings.')
H('4.3 Strengths and limitations', 2)
B('The strengths are a sample size check before the analysis, predictors and a decision rule fixed in advance, no univariable screening, all preprocessing and tuning inside the resampling loops, two internal validation methods, calibration and decision curve analysis, a published equation, and a complete TRIPOD+AI checklist. The main limitations are as follows.')
bullets(d, [
 '**Internal validation only.** All patients come from one source. The model has not been tested in another hospital, with another scanner or in another period, so its transportability is unknown.',
 '**Sample size.** The sample is at the limit for ten parameters, and the careful sample size criterion (767 patients) is not met. Some over-fitting may remain despite the penalty.',
 '**Reference standard and selection.** The data do not describe how the diagnosis was confirmed, who assessed it, the inclusion criteria, or the dates, which makes selection bias and applicability hard to judge.',
 '**No demographic or clinical variables.** Fairness could not be assessed and the model cannot be combined with age or family history.',
 '**Age of the data.** The features come from an image-analysis process of the early 1990s. They would need to be checked with modern digital pathology images.',
 '**One person, no clinician.** The study had no clinical input, so the threshold choice is only illustrative and the clinical reasons for the predictors are taken from the data documentation.',
 '**Confidence intervals and repeats.** The intervals do not include the variation from re-fitting the model, and only three cross-validation repeats were used. The bootstrap correction was not applied to the machine learning models.',
 '**SHAP.** The exact SHAP values of the ridge model assume independent predictors, and several predictors are strongly correlated. The Monte Carlo values for the other models are estimates, and those of the random forest are the least stable.',
 '**No protocol.** A protocol was not registered in advance.',
], size=12)
H('4.4 Risk of bias, fairness and governance', 2)
B('The qualitative appraisal in ' + tr('appr') + ' follows the domains of PROBAST+AI (Moons et al., 2025), the points of the STANDING Together recommendations on data sets (Alderman et al., 2025) and the course specification (FAIR-AI: algorithmic bias, subgroup performance and automation risk). It is our own judgement and not a formal assessment by independent reviewers.')
T('appr', 'Qualitative Risk-of-bias and Governance Appraisal', ['Domain', 'Judgement', 'Reason'], [
  ['Participants', 'Unclear', 'Selection, inclusion criteria and setting are poorly described; one source.'],
  ['Predictors', 'Low to unclear', 'Computer-based measurement, the same for all patients; the role of a person in outlining nuclei and blinding to the outcome are not described.'],
  ['Outcome', 'Unclear', 'Reference standard and assessors are not described.'],
  ['Analysis', 'Low to moderate', 'No missing data; continuous predictors; penalisation; nested validation, bootstrap, calibration and decision curve reported; sample size borderline; no external validation.'],
  ['Algorithmic bias and subgroup parity', 'Cannot be judged', 'No demographic variables, so equal performance across groups could not be tested. The data do not state who is represented (Alderman et al., 2025).'],
  ['Automation risk', 'Moderate if used alone', 'A near-perfect AUROC could lead to too much trust; the model should support the pathologist, not replace the pathologist.'],
 ], [1.7, 1.2, 3.4], size=9, left=(0, 1, 2))
H('4.5 Implementation and usability', 2)
B('The model can be given to users as the published equation, as a calculator script, or as a web calculator built from the equation (for example with Shiny). Such a calculator can use the whole model without losing information, but it could be misused by people for whom it is not meant (Efthimiou et al., 2024). The user must be a clinically qualified expert aware that the prediction represents probability, knowing the limitations of the model, and combining it with the clinical and imaging assessment. All ten predictors are obtained through the same image analysis and are typically either present or absent at the same time. In case they are not available, the prediction cannot be made unless there is a procedure for their imputation developed along with the model. Incorporation into an electronic health record will require the same exact measurements of the image analysis as the ones performed during the development of the model. Calibration of the predictions needs to be periodically verified after the release.')
H('4.6 Future research', 2)
B('The next steps are (i) external validation in independent cohorts, ideally by other investigators, with recalibration if needed; (ii) collection of demographic variables to check fairness; (iii) testing whether the 30-feature version holds up, in a sample large enough to support it; (iv) agreement with clinicians on useful thresholds; (v) temporal and geographic validation in new periods and new centres; and (vi) an implementation study of whether the model improves decisions and patient outcomes.')
H('4.7 Conclusion', 2)
B('A simple penalised logistic regression equation based on ten FNA image measurements gave excellent discrimination, good calibration and a higher net benefit than the default strategies at thresholds from about 9% upwards in internal validation. More complex methods did not clearly improve on it. Checking the sample size, using a penalty, validating with nested resampling and examining calibration showed the over-fitting of conventional regression. The model should not be used in clinical care until it has been validated in other data, including a check for different patient groups.')

# ---------------------------------------------------------------- REFERENCES
H('References', 1)
refs = [
 'Alderman, J. E., Palmer, J., Laws, E., McCradden, M. D., Ordish, J., Ghassemi, M., Pfohl, S. R., Rostamzadeh, N., Cole-Lewis, H., Glocker, B., Calvert, M., Pollard, T. J., Gill, J., Gath, J., Adebajo, A., Beng, J., Leung, C. H., Kuku, S., Farmer, L.-A., . . . Liu, X. (2025). Tackling algorithmic bias and promoting transparency in health datasets: The STANDING Together consensus recommendations. ~The Lancet Digital Health, 7~(1), e64–e88. https://doi.org/10.1016/S2589-7500(24)00224-3',
 'Bray, F., Laversanne, M., Sung, H., Ferlay, J., Siegel, R. L., Soerjomataram, I., & Jemal, A. (2024). Global cancer statistics 2022: GLOBOCAN estimates of incidence and mortality worldwide for 36 cancers in 185 countries. ~CA: A Cancer Journal for Clinicians, 74~(3), 229–263. https://doi.org/10.3322/caac.21834',
 'Collins, G. S., Moons, K. G. M., Dhiman, P., Riley, R. D., Beam, A. L., Van Calster, B., Ghassemi, M., Liu, X., Reitsma, J. B., van Smeden, M., Boulesteix, A.-L., Camaradou, J. C., Celi, L. A., Denaxas, S., Denniston, A. K., Glocker, B., Golub, R. M., Harvey, H., Heinze, G., . . . Logullo, P. (2024). TRIPOD+AI statement: Updated guidance for reporting clinical prediction models that use regression or machine learning methods. ~BMJ, 385~, Article e078378. https://doi.org/10.1136/bmj-2023-078378',
 'Efthimiou, O., Seo, M., Chalkou, K., Debray, T., Egger, M., & Salanti, G. (2024). Developing clinical prediction models: A step-by-step guide. ~BMJ, 386~, Article e078276. https://doi.org/10.1136/bmj-2023-078276',
 'Giaquinto, A. N., Sung, H., Miller, K. D., Kramer, J. L., Newman, L. A., Minihan, A., Jemal, A., & Siegel, R. L. (2022). Breast cancer statistics, 2022. ~CA: A Cancer Journal for Clinicians, 72~(6), 524–541. https://doi.org/10.3322/caac.21754',
 'Kapoor, S., & Narayanan, A. (2023). Leakage and the reproducibility crisis in machine-learning-based science. ~Patterns, 4~(9), Article 100804. https://doi.org/10.1016/j.patter.2023.100804',
 'Moons, K. G. M., Damen, J. A. A., Kaul, T., Hooft, L., Andaur Navarro, C., Dhiman, P., Beam, A. L., Van Calster, B., Celi, L. A., Denaxas, S., Denniston, A. K., Ghassemi, M., Heinze, G., Kengne, A. P., Maier-Hein, L., Liu, X., Logullo, P., McCradden, M. D., Liu, N., . . . van Smeden, M. (2025). PROBAST+AI: An updated quality, risk of bias, and applicability assessment tool for prediction models using regression or artificial intelligence methods. ~BMJ, 388~, Article e082505. https://doi.org/10.1136/bmj-2024-082505',
 'Riley, R. D., Ensor, J., Snell, K. I. E., Harrell, F. E., Jr., Martin, G. P., Reitsma, J. B., Moons, K. G. M., Collins, G., & van Smeden, M. (2020). Calculating the sample size required for developing a clinical prediction model. ~BMJ, 368~, Article m441. https://doi.org/10.1136/bmj.m441',
 'Riley, R. D., Snell, K. I. E., Ensor, J., Burke, D. L., Harrell, F. E., Jr., Moons, K. G. M., & Collins, G. S. (2019). Minimum sample size for developing a multivariable prediction model: Part II \u2013 binary and time-to-event outcomes. ~Statistics in Medicine, 38~(7), 1276\u20131296. https://doi.org/10.1002/sim.7992',
 'Riley, R. D., Snell, K. I. E., Martin, G. P., Whittle, R., Archer, L., Sperrin, M., & Collins, G. S. (2021). Penalization and shrinkage methods produced unreliable clinical prediction models especially when sample size was small. ~Journal of Clinical Epidemiology, 132~, 88–96. https://doi.org/10.1016/j.jclinepi.2020.12.005',
 'Van Calster, B., Collins, G. S., Vickers, A. J., Wynants, L., Kerr, K. F., Barreñada, L., Varoquaux, G., Singh, K., Moons, K. G. M., Hernandez-Boussard, T., Timmerman, D., McLernon, D. J., van Smeden, M., & Steyerberg, E. W. (2025). Evaluation of performance measures in predictive artificial intelligence models to support medical decisions: Overview and guidance. ~The Lancet Digital Health, 7~(12), Article 100916. https://doi.org/10.1016/j.landig.2025.100916',
 'Vickers, A. J., Van Calster, B., Wynants, L., & Steyerberg, E. W. (2023). Decision curve analysis: Confidence intervals and hypothesis testing for net benefit. ~Diagnostic and Prognostic Research, 7~(1), Article 11. https://doi.org/10.1186/s41512-023-00148-y',
 'Wolberg, W., Mangasarian, O., Street, N., & Street, W. (1993). ~Breast Cancer Wisconsin (Diagnostic)~ [Data set]. UCI Machine Learning Repository. https://doi.org/10.24432/C5DW2B',
 'Zaylaa, A. J., & Kourtian, S. (2024). Advancing breast cancer diagnosis through breast mass images, machine learning, and regression models. ~Sensors, 24~(7), Article 2312. https://doi.org/10.3390/s24072312',
 'Zhou, S., Hu, C., Wei, S., & Yan, X. (2024). Breast cancer prediction based on multiple machine learning algorithms. ~Technology in Cancer Research & Treatment, 23~, Article 15330338241234791. https://doi.org/10.1177/15330338241234791',
]
for r in refs:
    p = P(r, size=12, align='l', after=6, ls=1.15); p.paragraph_format.left_indent = Cm(1.27); p.paragraph_format.first_line_indent = Cm(-1.27)

# ---------------------------------------------------------------- APPENDICES
H('Appendix A. Completed TRIPOD+AI Checklist (27 Items, 52 Sub-items)', 1).paragraph_format.page_break_before = True
P('Scope: D = development, E = evaluation, D;E = both, as in the official checklist. "Where reported" gives the section, table or figure of this paper. This is a development study, so items that apply only to evaluation are marked not applicable.', size=11, ls=1.15)
NA = 'Not applicable (development study)'
CL = [
 ('1', 'Title', 'D;E', 'Title page'), ('2', 'Abstract', 'D;E', 'Abstract'),
 ('3a', 'Background and rationale', 'D;E', '1.1'), ('3b', 'Target population and intended use', 'D;E', '1.2'),
 ('3c', 'Health inequalities', 'D;E', '1.3, 4.4 (gap stated)'), ('4', 'Objectives', 'D;E', '1.4'),
 ('5a', 'Data sources', 'D;E', '2.5'), ('5b', 'Study dates', 'D;E', '2.5 (not in source; stated)'),
 ('6a', 'Setting', 'D;E', '2.5'), ('6b', 'Eligibility criteria', 'D;E', '2.5 (not in source; stated)'),
 ('6c', 'Treatments received', 'D;E', '2.5'), ('7', 'Data preparation', 'D;E', '2.7'),
 ('8a', 'Outcome definition and time horizon', 'D;E', '2.3'), ('8b', 'Outcome assessors', 'D;E', '2.3 (not in source; stated)'),
 ('8c', 'Blinding of outcome assessment', 'D;E', '2.3 (not in source; stated)'),
 ('9a', 'Choice of candidate predictors', 'D', '2.4, Table 2'), ('9b', 'Predictor definitions and timing', 'D;E', '2.4, Table 2'),
 ('9c', 'Predictor assessors', 'D;E', '2.4, 2.5 (not documented; stated)'),
 ('10', 'Sample size', 'D;E', '2.6, 3.2, Table 4'), ('11', 'Missing data', 'D;E', '2.7, 3.1 (none missing)'),
 ('12a', 'Data partitioning', 'D', '2.9'), ('12b', 'Predictor handling', 'D', '2.4, 2.8'),
 ('12c', 'Model building, tuning, internal validation', 'D', '2.8, 2.9'), ('12d', 'Clustering and heterogeneity', 'D;E', '2.9 (single source)'),
 ('12e', 'Performance measures and plots', 'D;E', '2.9, 2.11'), ('12f', 'Model updating', 'E', NA),
 ('12g', 'Calculation of predictions', 'E', '2.10, 3.3, 3.9'), ('13', 'Class imbalance', 'D;E', '2.8'),
 ('14', 'Fairness methods', 'D;E', '2.9 (not possible; no demographic data)'), ('15', 'Model output and thresholds', 'D', '2.10, Table 10'),
 ('16', 'Development versus evaluation differences', 'D;E', '2.9 (single data set)'), ('17', 'Ethical approval', 'D;E', '2.13'),
 ('18a', 'Funding and role of funders', 'D;E', '2.13'), ('18b', 'Conflicts of interest', 'D;E', '2.13'),
 ('18c', 'Protocol access', 'D;E', '2.1, 2.13 (no protocol)'), ('18d', 'Study registration', 'D;E', '2.13 (not registered)'),
 ('18e', 'Data availability', 'D;E', '2.13'), ('18f', 'Code availability', 'D;E', '2.13 (public repository link)'),
 ('19', 'Patient and public involvement', 'D;E', '2.13 (none)'), ('20a', 'Participant flow', 'D;E', '3.1, Figure 1'),
 ('20b', 'Participant characteristics', 'D;E', '3.1, Table 3'), ('20c', 'Comparison of development and evaluation data', 'E', NA),
 ('21', 'Sample sizes and events per analysis', 'D;E', '3.1, 3.2'), ('22', 'Full model specification', 'D', '3.3, Table 5'),
 ('23a', 'Model performance with 95% CIs', 'D;E', '3.4 to 3.6, Tables 7 to 9, Figures 4, 6, 7; subgroups not possible'), ('23b', 'Performance across clusters', 'D;E', '2.9 (single source)'),
 ('24', 'Results of model updating', 'E', NA), ('25', 'Interpretation', 'D;E', '4.1, 4.2'), ('26', 'Limitations', 'D;E', '4.3, 4.4'),
 ('27a', 'Handling missing predictors in use', 'D', '4.5'), ('27b', 'User interaction and expertise', 'D', '4.5'), ('27c', 'Future research', 'D;E', '4.6'),
]
assert len(CL) == 52
T('A1', 'TRIPOD+AI Checklist for This Study', ['Item', 'Topic', 'Scope', 'Where reported'], [list(x) for x in CL], [0.5, 2.6, 0.55, 2.65], size=8, left=(0, 1, 3))

H('Appendix B. Map of the 13 Steps of Efthimiou et al. (2024) to This Paper', 1)
steps = [
 ('1', 'Define aims, create a team, review literature, start a protocol', '2.1, Table 1', 'Five aims given; team limited to one analyst; short literature review; no protocol registered (stated).'),
 ('2', 'New model or update an existing model', '2.2', 'No suitable model to update; new model developed.'),
 ('3', 'Define the outcome', '2.3', 'Diagnosis, malignant versus benign; no continuous measure was split.'),
 ('4', 'List candidate predictors', '2.4, Table 2', 'Ten mean features fixed in advance; all at the time of FNA; kept continuous.'),
 ('5', 'Collect and examine data', '2.5, 3.1, Appendix C', 'WDBC data; ranges, distributions and correlations examined; no missing values.'),
 ('6', 'Consider sample size', '2.6, 3.2, Table 4', 'Four criteria; maximum parameters; EPP; 10 EPV rule critiqued.'),
 ('7', 'Deal with missing data', '2.7', 'None missing; multiple imputation plan stated; leakage control.'),
 ('8', 'Fit prediction models', '2.8, 3.3, Tables 5 and 6', 'Penalised models, splines, interactions, machine learning; no univariable screening.'),
 ('9', 'Assess performance, internal validation', '2.9, 3.4, Tables 7 and 8', 'Nested CV and bootstrap; discrimination, calibration, Brier score, log-loss; no external validation.'),
 ('10', 'Decide on the final model', '2.10, 3.5', 'Pre-set rule, Occam\'s razor; ridge kept; judgement disclosed.'),
 ('11', 'Decision curve analysis', '2.11, 3.6, Table 9', 'Net benefit from 1% to 99% against treat all and treat none, with a 95% bootstrap band.'),
 ('12', 'Predictive ability of individual predictors (optional)', '2.12, 3.7', 'Coefficients; SHAP (global, dependence and local) for ridge, SVM, random forest and boosting; permutation importance; no causal claims.'),
 ('13', 'Write up and publish', '2.13, 3.9, Appendix A', 'TRIPOD+AI checklist; full equation; worked example; code and calculator in a public repository.'),
]
T('B1', 'Coverage of the 13 Steps', ['Step', 'Topic', 'Where', 'What was done'], [list(s) for s in steps], [0.45, 2.0, 1.2, 2.7], size=8.5, left=(0, 1, 2, 3))

H('Appendix C. Data Set Documentation Card (Datasheet)', 1)
ds = [
 ['Name', 'Breast Cancer Wisconsin (Diagnostic), WDBC'],
 ['Origin', 'University of Wisconsin, Madison, USA; created by W. H. Wolberg, W. N. Street and O. L. Mangasarian; held in the UCI Machine Learning Repository (Wolberg et al., 1993).'],
 ['Content', '569 patients; ID, diagnosis and 30 numeric variables (mean, standard error and worst value of ten nuclear features).'],
 ['Outcome', 'Diagnosis: 212 malignant and 357 benign. Coded 0 = malignant in the source file; recoded in this study.'],
 ['Collection', 'Digitised images of FNA samples of breast masses; nuclei outlined and measured by computer software (the role of a person is not described in the documentation used).'],
 ['Patient characteristics', 'Not available: no age, sex, ethnicity, family history or other personal data.'],
 ['Dates and setting', 'Not stated in the documentation beyond the institution.'],
 ['Eligibility and sampling', 'Not described; the file contains 569 records.'],
 ['Reference standard', 'Not described (method of confirming the diagnosis and the assessors are unknown).'],
 ['Missing values', 'None.'],
 ['Licence and access', 'Open access; free to download.'],
 ['Known risks', 'Single source; old technology; no information on who is and is not represented, so fairness cannot be checked (Alderman et al., 2025).'],
]
T('C1', 'Datasheet of the WDBC Data', ['Item', 'Description'], ds, [1.6, 4.7], size=9.5, left=(0, 1))
lp = d.paragraphs[-1]
if not lp.text.strip():
    lp.paragraph_format.space_before = Pt(0); lp.paragraph_format.space_after = Pt(0); lp.paragraph_format.line_spacing = Pt(1)
    rp = lp._p.get_or_add_pPr(); rpr = OxmlElement('w:rPr'); sz = OxmlElement('w:sz'); sz.set(qn('w:val'), '2'); rpr.append(sz); rp.append(rpr)
d.save('Clinical_Prediction_Paper_13_Steps_Corrected.docx')
print('saved; tables', len([k for k in TN if isinstance(TN[k], int)]), 'figures', len(FN))
assert {k: TN[k] for k in TT} == TT, (TN, TT)
assert FN == FF, (FN, FF)
