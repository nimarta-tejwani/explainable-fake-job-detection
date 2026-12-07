# Explainable Fake Job Posting Detection

**Team:** Nimarta Devi (26k-8014), Aakifah (26k-8012), Hiba Naz (26k-8005)

We built a model that detects fake job postings and then checked *why* it makes its predictions. We compared two classic explainers (SHAP and LIME) with explanations written by two open-source LLMs.

## 1. Problem

Fake job ads are used for scams, and only about 5% of postings are fake, so the data is very imbalanced. We want a model that catches fake postings and also explains its decisions in a way we can trust.

## 2. Dataset

We used the EMSCAD dataset (`fake_job_postings.csv`): 17,880 postings and 18 columns. The target is `fraudulent` (0 = real, 1 = fake).

- 281 duplicate postings (1.57%) were removed (we ignored `job_id` when checking), leaving 17,599 rows. Of these, 856 are fake (4.9%).
- 25 more rows were dropped because their salary was corrupted by Excel (for example `10-Oct`), leaving 17,574 rows.
- 80/20 stratified split: 14,059 training rows and 3,515 test rows (171 fake in the test set).

## 3. What we did

**Cleaning**
- Empty text columns were filled with an empty string and other missing categories with "Unknown". `location` was reduced to `country`.
- `department` had about 1,337 messy values. We fixed spelling and case, merged synonyms and grouped rare values into "Other", which gave 215 values.

**Feature engineering**
- `salary_range` is about 84% empty, but we kept it. Postings with a salary were fake more often (7.8%) than postings without one (4.3%). We turned it into six groups: missing, zero, unclear_small, low, medium and high.
- `department_derived`: we filled "Unknown" departments using the most common department for the same `function`. It had a higher Cramér's V with the target than the original column (0.2478 vs 0.2392), so we kept it.
- `has_company_profile` is a flag for a missing company profile. The five text columns (title, company_profile, description, requirements, benefits) were cleaned (HTML, urls, emails, phone numbers) and joined into one `full_text` column.

**Encoding and feature selection** (all fitted on the training set only, to avoid data leakage)
- One-hot encoding for the 8 categorical columns, the 4 binary flags kept as they are, and TF-IDF on `full_text` (3,000 words and word pairs).
- A chi-square test showed all 11 tabular features are significant (p < 0.05). `industry`, `has_company_logo` and `department` were the strongest.
- `SelectKBest(chi2, k=800)` kept 800 features: 144 category dummies, 4 binary flags and 652 TF-IDF words.

## 4. Models

We trained Decision Tree, Random Forest, Logistic Regression and XGBoost, and tuned each one with GridSearchCV (3-fold). Accuracy is high for every model because most postings are real, so we focus on the **fake class** and on F1 and PR-AUC.

Tuned models:

| Model | Precision | Recall | F1 | PR-AUC | ROC-AUC |
|---|---|---|---|---|---|
| Decision Tree | 0.60 | 0.73 | 0.66 | 0.465 | 0.851 |
| Random Forest | 0.82 | 0.80 | 0.81 | 0.901 | 0.992 |
| Logistic Regression | 0.63 | 0.82 | 0.71 | 0.798 | 0.978 |
| **XGBoost** | **0.95** | 0.74 | **0.83** | **0.912** | 0.991 |

![Model Comparison](images/model_comp.png)


XGBoost has the best F1 and PR-AUC and almost never raises a false alarm (very high precision). Random Forest finds a few more fake postings (higher recall) but with lower precision. We picked **XGBoost** as our final model to explain.

## 5. Explainability

All explainers explain the same **40 test postings**: 10 true positives, 10 true negatives, 10 false positives and 10 false negatives. This way we can also study where the model makes mistakes.

**Setup.** XGBoost was first trained on a sparse matrix, but SHAP and LIME work better on dense data. So we retrained it on dense data with the tuned parameters (200 trees, depth 6, learning rate 0.1), which was found to be best performer among all. The results stay almost the same (precision 0.93, recall 0.73, F1 0.82, PR-AUC 0.911, ROC-AUC 0.992). We also checked that SHAP values add up to the model's probability (the check passed).


**SHAP (TreeSHAP)**
- Biggest fake signals: no company profile, no company logo, the word `encouraged`, only a high school education required, and `country_US`.
- Real signals: Bachelor's degree required, `country_GB` and normal business words.
- Examples: the true positive had several red flags stacked together. The false positive was a real clerical job with no company profile and words like `data entry` and `excel`. The false negative had scam clues (no profile, `earn`), but normal words and `country_GB` pushed it back to real.

**SHAP beeswarm and the three waterfall plots**
![SHAP beeswarm](images/shap_beeswarm.png)
- SHAP False Positiv
![SHAP False Positive](images/shap_fp.png)
- SHAP True Positive
![SHAP True Positive](images/shap_tp.png)
- SHAP False Negative
![SHAP False Negative](images/shap_fn.png)

**LIME**
- On the true positive it agreed with SHAP (`administrative`, `industry_Accounting`, `assistant`).
- On the false positive it focused on keywords like `referral`, `payroll` and `bonus` and missed the missing company profile.
- On the false negative (P(fake) = 0.03) the weights were tiny and it even flipped the sign of the missing profile and logo. So LIME is less reliable when the probability is very low.
- ![LIME TP, FP and FN bars](images/lime.png)

**Top LLM features**
![Top LLM cited feature](images/llm_top_features.png)



**LLMs.** We gave GPT-OSS-20B and Qwen3.8-27B (through the Groq API, because running them on our own CPUs was too slow) the same feature values as the model and asked them for the top 5 features and the direction (fake or real). Answers are cached in `llm_raw_outputs.jsonl`.

**Top LLM features**
![Top LLM cited feature](images/llm_top_features.png)


**How we compared.**
- *Faithfulness:* we replace an explainer's top 5 features with their training mean and measure how much the predicted fake probability drops. A bigger drop means the explainer picked features the model really uses.
- *Random baseline:* the same test with 5 random features (drop = 0.070).
- *Overlap:* how many of the top 5 features match SHAP's top 5.

| Explainer | Faithfulness drop | Overlap with SHAP | Direction agrees with SHAP |
|---|---|---|---|
| SHAP | **0.307** | 100% | n/a |
| LIME | 0.146 | 24.0% | n/a |
| GPT-OSS-20B | 0.128 | 16.5% | 92.3% |
| Qwen3.8-27B | 0.073 | 31.0% | 96.5% |
| Random baseline | 0.070 | n/a | n/a |

Both LLMs gave 100% valid feature names (no made-up features).
![All Explainer Comparison](images/comparison.png)

## 6. Conclusion

- XGBoost was our best model (F1 0.83, PR-AUC 0.91).
- TreeSHAP was the most faithful explainer by a big margin, more than double LIME and about 4 times Qwen.
- Qwen had the highest overlap with SHAP but almost the same faithfulness as random. It keeps naming the same flags (`has_company_profile`, `has_company_logo`, `has_questions`) for almost every posting. GPT-OSS gave more varied answers, but was still less faithful than SHAP.
- So an explanation that sounds right or overlaps with SHAP is not always faithful. We think SHAP should be used to audit the model, and LLMs only as a readable add-on.

**Limitations:** we only used 40 postings, so the results are indicative and not proven. Mean replacement is only one way to test faithfulness. LIME has randomness (we fixed `random_state=42`). The LLMs only saw the non-zero features of each posting (up to 120).

## 7. How to run

1. Download `fake_job_postings.csv` (EMSCAD) and set its path in the first cells of the notebook. [Drive link: https://drive.google.com/file/d/17LPqHysa7R9HQOYlRTkKSwAo7IaSXt8y/view?usp=sharing]
3. Install: `pandas numpy scikit-learn xgboost shap lime seaborn matplotlib requests jinja wordcloud`.
4. Run the notebook from top to bottom. The LLM cell reuses the saved answers, and only needs a Groq API key (it asks for it with `getpass`) if some answers are missing. Never write the key inside the notebook.

**Outputs:** `xai_comparison_results.csv` (all explainer results), `xai_results/` (figures and the cached LLM answers).

Repo: https://github.com/nimarta-tejwani/explainable-fake-job-detection
