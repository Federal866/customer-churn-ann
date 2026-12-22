# Customer Churn Prediction with an Artificial Neural Network

Predicting whether a bank customer will leave (`Exited = 1`) from demographic
and account features, using a small Keras **Sequential** artificial neural
network: two hidden layers of 6 ReLU units and a sigmoid output, trained with
Adam on binary cross-entropy for 100 epochs.

Only about 20% of customers churn, so accuracy alone is misleading — a model
that predicts "nobody leaves" already scores 79.7%. The notebook therefore
reports precision, recall, F1 and ROC-AUC against that majority baseline and
analyses the decision threshold. Fixes relative to the original notebook are
documented in [`CHANGES.md`](CHANGES.md).

## Notebook

| Notebook | What it does |
|---|---|
| [`notebooks/customer_churn_ann.ipynb`](notebooks/customer_churn_ann.ipynb) | Stratified split, train-only label/one-hot encoding and scaling, 6-6-1 ANN, training curves, single-customer prediction, confusion matrix, full metrics vs majority baseline, ROC curve, threshold analysis |

## Dataset

| File | Shape | Contents |
|---|---|---|
| `data/Churn_Modelling.csv` | 10,000 × 14 | CreditScore, Geography, Gender, Age, Tenure, Balance, NumOfProducts, HasCrCard, IsActiveMember, EstimatedSalary, and the binary target `Exited` (2,037 churned / 7,963 stayed), plus identifier columns that are dropped |

> **Dataset source/licence:** this is the widely circulated bank customer
> churn dataset (commonly distributed via Kaggle). The file was provided with
> the project; confirm the exact source and licence terms before
> redistributing the data publicly. If redistribution is not permitted,
> replace `data/` with a download link and keep the same filename.
>
> **The dataset is not included in this repository** (source/licence
> unconfirmed, so it is not redistributed). To run the notebook(s), obtain
> the dataset from its original source and place it under `data/` with the
> filename(s) shown above.

## Methods

- **Split:** stratified 80/20 train/test split (`random_state=0`): 8,000 train /
  2,000 test, ~20.4% churn in both. The split happens before any fitted
  preprocessing.
- **Encoding:** `Gender` label-encoded (Female = 0, Male = 1) and `Geography`
  one-hot encoded into 3 columns, both fitted on the training set only,
  giving 12 input features. All three dummies are kept; a neural network has
  no dummy-variable trap.
- **Scaling:** `StandardScaler` fitted on the training set only.
- **Model:** `Sequential` ANN — Dense(6, ReLU) → Dense(6, ReLU) →
  Dense(1, sigmoid); Adam optimizer, binary cross-entropy loss, batch size
  32, 100 epochs, 10% of the training data held out for validation curves.
  Python/NumPy/TensorFlow are seeded (42) for reproducibility.
- **Evaluation:** confusion matrix, accuracy/precision/recall/F1/ROC-AUC,
  majority baseline, ROC curve, and a threshold sweep (0.3–0.6).

## Results

Test set (2,000 customers, 407 churned), threshold 0.5:

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Majority baseline (nobody leaves) | 0.7965 | 0.0000 | 0.0000 | 0.0000 | 0.5000 |
| ANN | **0.8575** | **0.7675** | 0.4300 | 0.5512 | **0.8576** |

Confusion matrix: `[[1540, 53], [232, 175]]`. At the default threshold the
model catches 43% of actual leavers. Lowering the threshold to 0.3 raises
recall to 0.5946 and F1 to **0.6050** (accuracy 0.8420, precision 0.6158) —
for churn, where a missed leaver usually costs more than a retention offer,
that trade-off is likely worth it.

The example customer from the original notebook (France, credit score 600,
male, 40, active member) gets a churn probability of about 3%: predicted to
stay, as in the original.

Training takes ~36 seconds on CPU (TensorFlow 2.22, 100 epochs).

## How to run

```bash
pip install -r requirements.txt
jupyter notebook notebooks/customer_churn_ann.ipynb
```

Run all cells top to bottom; the notebook reads `../data/Churn_Modelling.csv`
relative to the `notebooks/` folder.

## Limitations

- Small, untuned network: no dropout, class weights, or hyperparameter search.
- 10% of the training data is held out for validation curves, so the model
  trains on 7,200 rows; results vary slightly between runs despite seeding.
- The 0.5 threshold is a default, not an optimum — see the threshold analysis.
- No comparison against a strong tabular baseline (e.g. gradient boosting) yet.
