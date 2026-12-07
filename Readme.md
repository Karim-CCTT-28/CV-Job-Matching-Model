# CV–Job Matching System

## About the model

The system uses **KarimLR**, a supervised Linear Regression model, to predict a continuous matching score. Candidates are sorted by predicted score in descending order.

| Model detail | Value |
| --- | --- |
| Task | CV–Job Matching |
| Input | Candidate CV and Job Description |
| Output | Predicted Matching Score |
| Features | 11 engineered features |
| Learning rate | 0.05 |
| L2 regularization | 0.0 |
| Feature scaling | StandardScaler |

## Matching workflow

1. Receive CV PDFs and job details.
2. Extract CV text (with OCR fallback for scanned pages) and relevant candidate information: skills, education, experience, position, and category.
3. Generate matching features for each CV and the job.
4. Scale feature values using the trained StandardScaler.
5. Predict a continuous score with KarimLR.
6. Rank candidates from highest to lowest predicted score.

## Features

| Feature | Description |
| --- | --- |
| `emb_cosine_sim` | Semantic similarity between CV and job embeddings |
| `text_tfidf_sim` | TF-IDF similarity between CV and job text |
| `skill_tfidf_sim` | Similarity between candidate and required skills |
| `title_tfidf_sim` | TF-IDF similarity between job titles |
| `job_skill_cov` | Percentage of required job skills found in the CV |
| `skill_jaccard` | Jaccard similarity between candidate and job skills |
| `title_jaccard` | Jaccard similarity between job titles |
| `edu_jaccard` | Similarity between education information |
| `exp_ratio_capped` | Candidate experience fulfillment ratio |
| `exp_shortfall` | Difference between required and candidate experience |
| `same_category` | Whether candidate and job categories match |

## Evaluation

Reported metrics for **KarimLR(lr=0.05, l2=0.0)**:

| Metric | Result | Meaning |
| --- | ---: | --- |
| MAE | 0.016218 | Average absolute difference between predicted and actual values |
| RMSE | 0.020955 | Prediction error that penalizes larger errors more heavily |
| R² | 0.655674 | Variance in the target variable explained by the model |
| Initial training loss | 0.000662 | Training loss at the start |
| Final training loss | 0.000234 | Training loss at the end |
| Loss reduction | 64.65% | Reduction from the initial to final training loss |

The **Actual vs Predicted Values** chart compares actual target values with model predictions. Its diagonal reference line represents perfect predictions. The existing chart is served at `/assets/actual_vs_predicted.png` and displayed on the `/info` page.

## Fairness and limitations

### Fairness principles

- Focus on job-relevant information.
- Avoid using personal identifiers in matching.
- Do not automatically penalize employment gaps.
- Provide transparent, feature-based matching.

### Limitations

- OCR may introduce extraction errors.
- Missing or incorrectly extracted information may affect matching.
- Predictions depend on the quality of the training data.
- Matching scores are decision-support indicators, not final hiring decisions.

Use the score as one input to a human review process, not as an automatic hiring decision.
