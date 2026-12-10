# FraudFormer

**Transformer-Based Sequential Fraud Detection for Card Transactions**

CSCI 6366 (Neural Networks and Deep Learning) course project, George Washington University

Author: Nikhil Parakh

## Overview

FraudFormer is a Transformer that reads a card's last N transactions and predicts whether the **latest** one is fraud.

The main question: **does transaction history help detect fraud better than looking at one transaction alone?**

**Answer: yes.** With 8 past transactions, test PR-AUC rises from **0.88 to 0.95**. When 9 in 10 alerts must be real fraud, the model catches **94%** of fraud instead of 74%.

## Data

| Dataset | Type | Use |
|---|---|---|
| [IBM TabFormer](https://github.com/IBM/TabFormer) | Synthetic, ~24M transactions, 0.12% fraud | Used in this project |
| [IEEE-CIS Fraud Detection](https://www.kaggle.com/competitions/ieee-fraud-detection) | Real, ~590k transactions | Explored only (future work) |

The datasets are not included in this repo. Download the zip files and put them in `data/raw/`.

**Time-based split:**

| Split | Years | Rows | Fraud |
|---|---|---|---|
| Train | 1991–2017 | 20.6M | 25,179 |
| Validation | 2018 | 1.72M | 2,491 |
| Test | 2019 | 1.72M | 2,087 |

2020 is dropped because it's a partial year with no fraud labels.

## Method

**Preprocessing** ([preprocess.py](src/fraudformer/preprocess.py))
- Amount and minutes since the card's previous transaction are log-scaled and standardized.
- Hour and weekday come from the timestamp.
- Categories (merchant, MCC, city, state, zip, chip/swipe/online) become integer IDs. 0 = padding, 1 = rare or unseen. Merchant names are capped at the 10k most common; cities and zips at 5k each.
- Error codes become 7 yes/no flags.
- Vocabularies and scaling statistics come from **train years only**, so nothing leaks from validation or test.

**Sequences** ([dataset.py](src/fraudformer/dataset.py))
- Rows are sorted by card and time.
- Each window holds a card's last N transactions and is built on demand.
- Short histories are left-padded and masked, so the last position is always the transaction being judged.

**Model** ([model.py](src/fraudformer/model.py)), about 402k parameters
1. 8 learned embedding tables (16 dims each) plus 10 numeric features → `Linear(138, 64)`.
2. A learned position embedding is added.
3. A 2-layer Transformer encoder: `d_model` 64, 4 heads, feed-forward 128, dropout 0.1, with a padding mask.
4. The last position goes to `Linear(64, 1)`, giving a fraud logit.

**Training**
- Every run uses all 25,179 fraud windows plus 1M sampled normal windows (2.5% fraud).
- `BCEWithLogitsLoss`, AdamW, batch size 512, 10 epochs.
- The epoch with the best validation PR-AUC is kept, and the test year is scored once.
- Validation and test use every transaction at the real fraud rate.

## Results

24 runs: history length N ∈ {1, 8, 32, 128} × learning rate {1e-3, 3e-4} × seeds {0, 227, 787}.
N = 1 is the **no-history baseline**: the same model, but it sees only the current transaction.

Test PR-AUC, mean ± std over 3 seeds (a random guess scores 0.0012):

| History N | LR 1e-3 | LR 3e-4 |
|---|---|---|
| 1 | 0.878 ± 0.031 | 0.860 ± 0.042 |
| **8** | **0.951 ± 0.017** | **0.954 ± 0.013** |
| 32 | 0.959 ± 0.007 | 0.940 ± 0.018 |
| 128 | 0.910 ± 0.060 | 0.919 ± 0.006 |

- **History helps.** N = 8 to 32 beats the single-transaction baseline at both learning rates.
- **N = 8 is the recommended setting.** It's about as good as N = 32 at far lower training cost. N = 128 adds cost but no gain.
- **History even helps on a card's first fraud.** At 90% precision, recall goes from 0.77 to 0.87, so the model learns what is normal for each card, not only that fraud happened before.
- **Runs are noisy.** Validation PR-AUC swings between epochs, which is why each setting was run with 3 seeds.

Figures are in [reports/figures/](reports/figures/):

| | |
|---|---|
| ![Test PR-AUC by history](reports/figures/A1_test_pr_auc_by_history.png) | ![Recall at fixed precision](reports/figures/C2_recall_at_precision.png) |

## Repository structure

```
FraudFormer/
├── src/fraudformer/
│   ├── data.py          # DataSource: extract zip → CSV → Parquet, load
│   ├── preprocess.py    # cleaning, features, encoding, scaling, train/val/test split
│   ├── dataset.py       # SequenceDataset: last-N windows per card, padding + mask
│   └── model.py         # FraudFormer Transformer
├── notebooks/
│   ├── data.ipynb       # 1. load and explore TabFormer (and IEEE-CIS)
│   ├── preprocess.ipynb # 2. run preprocessing + checks, save Parquet
│   ├── train.ipynb      # 3. train all 24 runs, summarize results
│   └── plots.ipynb      # 4. result, data and prediction plots
├── reports/figures/     # saved plots
├── data/                # raw and processed data (not in git)
└── outputs/             # results JSON, checkpoints, test predictions (not in git)
```

## How to run

The notebooks were run in **Google Colab** (A100, High-RAM) with the project folder in Google Drive. In each notebook, set `PROJECT` to your folder path.

1. Put the TabFormer zip in `data/raw/`.
2. `notebooks/data.ipynb`: extracts and converts the data to Parquet.
3. `notebooks/preprocess.ipynb`: writes `data/processed/tabformer_clean.parquet` and `tabformer_meta.json`.
4. `notebooks/train.ipynb`: trains the grid. Runs with an existing results file are skipped. All 24 runs take about 6 hours on one A100.
5. `notebooks/plots.ipynb`: makes the figures in `reports/figures/`.

To run locally instead:

```bash
git clone <repo-url>
cd FraudFormer
pip install -r requirements.txt
```

## Limitations and next steps

- TabFormer is synthetic. Next step: check the results on the real IEEE-CIS data.
- No RNN/LSTM or XGBoost baseline was trained, so the only comparison is with the same model without history.
- The results vary noticeably between seeds and epochs. Next steps: more seeds, a learning-rate schedule and early stopping.

## References

1. Padhi et al., *Tabular Transformers for Modeling Multivariate Time Series*, ICASSP 2021. [arXiv:2011.01843](https://arxiv.org/abs/2011.01843)
2. Jurgovsky et al., *Sequence Classification for Credit-Card Fraud Detection*, Expert Systems with Applications, 2018. [doi:10.1016/j.eswa.2018.01.037](https://doi.org/10.1016/j.eswa.2018.01.037)
