# Changes from the original notebook

Original: `artificial_neural_network.ipynb` (44 cells), dataset
`Churn_Modelling.csv` supplied separately on 2026-12-21. The author's
architecture and flow are preserved: Part 1–4 structure, label encoding for
`Gender`, one-hot encoding for `Geography`, `StandardScaler`, Sequential ANN
with Dense(6, ReLU) → Dense(6, ReLU) → Dense(1, sigmoid), Adam, binary
cross-entropy, batch size 32, 100 epochs, the single-customer example, and
the confusion matrix.

## Fixes

- **Data path:** `Churn_Modelling.csv` (assumed next to the notebook) →
  relative `../data/Churn_Modelling.csv`, so the repo runs anywhere.
- **Encoding leakage:** the original label/one-hot encoders were fitted on the
  full dataset before splitting. The split now happens first and both
  encoders are fitted on the training set only (`handle_unknown='ignore'` on
  the one-hot encoder so an unseen country cannot crash prediction).
  The scaler was already fitted on the training set only and stays that way.
- **Stratified split:** added `stratify=y` so train and test both hold the
  ~20.4% churn rate (the original test set happened to hold 20.25%).
- **Reproducibility:** seeded Python, NumPy and TensorFlow
  (`tf.keras.utils.set_random_seed(42)`); the original run was unseeded.
- **Readable training output:** `verbose=0` plus training/validation curves
  replace the 100-epoch log dump; final-epoch metrics and training time are
  printed.
- **Validation curves:** `validation_split=0.1` added so overfitting is
  visible. This means the model trains on 7,200 of the 8,000 training rows —
  one reason recall at threshold 0.5 is lower than the original run.
- **Single-customer prediction** now also prints the churn probability
  (~3%, still predicted to stay, matching the original).

## Additions (marked in the notebook)

- Churn-rate summary and split sizes.
- Training loss/accuracy curves.
- Majority baseline and full metrics (precision, recall, F1, ROC-AUC)
  alongside the original confusion matrix and accuracy.
- ROC curve.
- Threshold sweep (0.3–0.6) with a discussion of the recall/precision
  trade-off under class imbalance.
- Conclusion and limitations.

## Results vs the original

| | Original (stored output) | This version |
|---|---|---|
| Test accuracy | 0.8530 | 0.8575 |
| Confusion matrix | `[[1492, 103], [191, 214]]` | `[[1540, 53], [232, 175]]` |
| Precision / Recall / F1 | 0.675 / 0.528 / 0.593 (derived) | 0.768 / 0.430 / 0.551 |
| ROC-AUC | not reported | 0.8576 |
| Majority baseline | not reported | 0.7965 accuracy |

The runs are not directly comparable cell-for-cell: the split is now
stratified, encoders are train-only, 10% of training data is held out for
validation, and everything is seeded. Accuracy and precision improved;
recall at the default 0.5 threshold dropped. The threshold analysis shows
recall 0.5946 / F1 0.6050 at threshold 0.3, above the original F1 — the
model ranks churners well (AUC 0.858); the default threshold is simply
conservative for an imbalanced target.
