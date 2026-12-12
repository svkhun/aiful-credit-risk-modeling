# Long Overdue Debtor (LOD) Prediction

**AiHack Thailand 2025 · National finalist, Team OEIA · December 2025**

Which applicants are more likely to become long overdue within 12 months? Our team ranked applicants using financial ratios, missing-data indicators and gradient boosting. We compared CatBoost and LightGBM by blending their predicted scores and by blending their ranks.

[Try the interactive demo in Thai](https://svkhun.github.io/aiful-credit-risk-modeling/) · [Read the training code](src/models/train_pipeline.py) · [View the final-round certificate](https://svkhun.vercel.app/assets/aihack_thailand_2025_certificate.pdf)

## Competition results

The team reported an **out-of-fold ROC-AUC of 0.653** for the V13 blend, up from **0.633** for the baseline. ROC-AUC measures how often the model ranks a positive case above a negative one, giving half credit for ties.

| Development experiment | Team-reported OOF ROC-AUC | What changed |
| --- | ---: | --- |
| Baseline | 0.63300 | Initial feature set |
| Qualifying round | 0.65080 | CatBoost with missing-value flags and frequency encoding |
| V13 | **0.65333** | Financial ratios and a search over CatBoost and LightGBM blends |

The qualifying and final rounds used different experiments. These figures come from team development records. The original fold predictions and private leaderboard results are unavailable here, so the historical scores cannot be independently reproduced from this repository. The certificate confirms final-round participation.

## Run the public example

The Python example brings together techniques from several experiments. It generates **1,500 training rows and 500 scoring rows** with separate random streams and IDs. This lets you reproduce the workflow without access to any competition records. Scores will vary with the data and library versions.

Use Python 3.12 in a virtual environment. From PowerShell, run the following commands.

```powershell
git clone https://github.com/svkhun/aiful-credit-risk-modeling.git
cd aiful-credit-risk-modeling
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe src/models/train_pipeline.py
```

The command prints per-fold ROC-AUC, each model’s overall out-of-fold score, the selected blend and its weights. It writes `submission_pipeline.csv` with two columns, `ID` and `default_12month`, in the original scoring order. Higher scores indicate higher relative risk. A rank blend depends on the other rows in the scoring batch.

To inspect the synthetic data or test the CSV path, use these commands from the same folder.

```powershell
.\.venv\Scripts\python.exe src/data/make_dummy_data.py
.\.venv\Scripts\python.exe src/models/train_pipeline.py --train mock_train.csv --test mock_test.csv --folds 5 --output submission_mock.csv
```

Supply both paths together. Each CSV needs a unique, nonempty `ID` per row and matching predictor columns. Only the training file contains the binary target `default_12month`. The scripts preserve existing files. Use a fresh output path with `--output` for repeat runs.

## How the example works

1. **Build features.** The [feature transformer](src/features/engineering.py) strips thousands separators and flags missing fields before filling them. For example, a missing additional income and a reported zero both become zero, but only the first gets `MISS__r_additional_income = 1`. Other features include total balances divided by monthly income plus one, estimated unused credit, age at application and occupation interactions.
2. **Create out-of-fold predictions.** Five shuffled folds preserve the target class proportions. Each round learns categories from its training rows, maps unfamiliar values to `UNK` and trains both classifiers with early stopping. Each row receives a score from a model fitted on the other folds.
3. **Compare 42 blends.** CatBoost’s weight runs from 0% to 100% in 5-point steps. LightGBM receives the remaining weight. The pipeline tries each weight on both raw probability outputs and ranks scaled to 0–1. Tied values share their average rank.
4. **Score the test rows.** The pipeline averages each model’s predictions across folds, then applies the selected blending rule. The [browser demo](web/README.md) illustrates the same calculation on ten fictional cases. Its ROC curve updates as you change the weights.

The folds support early stopping and blend selection, so the selected ROC-AUC is a development estimate. Evaluating future applicants would require a separate time-based holdout. The scores have no probability calibration or validated lending thresholds.

## Checks and privacy

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

The [tests](tests/test_pipeline.py) cover missing and unseen values, rank ties, input validation, file protection and a short training run with both models. [GitHub Actions](.github/workflows/checks.yml) also checks that the [offline demo](docs/index.html) matches the editable web source.

The [data generator](src/data/make_dummy_data.py) uses fictional distributions. Competition datasets, customer records, trained weights and submissions are excluded from the public project.

**Team OEIA** · Sivakorn Khundilokrattaya · AiHack Thailand 2025, hosted by AIFUL Corporation
