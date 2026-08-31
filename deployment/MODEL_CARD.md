# Model Card

## Model

K-Nearest Neighbours classifier trained on the Step 4 primary sleep-only feature matrix.

## Target

UCLA three-item loneliness-risk target:

- High risk if `COMPANION2 + LEFTOUT2 + ISOLATED2 >= 4`.
- Low risk otherwise.

## Intended Use

MSc dissertation research prototype for demonstrating transparent sleep-based risk scoring and responsible deployment practices.

## Not Intended For

- Clinical diagnosis.
- Autonomous care decisions.
- Direct intervention planning.
- Claims about objective social isolation.

## Training Data

- NSHAP Round 2 DS1 Core Survey.
- NSHAP Round 2 DS14 Sleep Statistics.
- Complete target cases: 604.
- Positive cases: 256.
- Negative cases: 348.

## Cross-Validated Performance

- ROC-AUC: 0.536.
- PR-AUC: 0.475.
- Recall: 0.799.
- Specificity: 0.222.
- Brier score: 0.283.

## Limitations

The model has weak discrimination and poor specificity. It should be presented as evidence that sleep-only features are insufficient for reliable standalone screening.

## Ethical and Validity Risks

- False positives may increase stigma or unnecessary concern.
- False negatives may miss people experiencing loneliness.
- The model is trained on linked NSHAP Round 2 records and may not generalise to other populations or devices.
- Actigraphy sleep quality is associated with loneliness and social isolation in prior NSHAP literature, but this model does not establish causality.

## Governance Recommendation

Use only in dissertation demonstrations. Any real-world extension would require stronger performance, external validation, ethics review, security review, monitoring, and human oversight.
