# FraudFormer

**Transformer-Based Sequential Fraud Detection for Card Transactions**

CSCI 6366 (Neural Networks and Deep Learning) course project, George Washington University
Author: Nikhil Parakh

## Overview

FraudFormer is a Transformer that reads a card's recent transaction history and predicts whether the next transaction is fraudulent.

The main question: **does transaction history help detect fraud better than looking at one transaction alone?**

Better fraud detection means fewer chargebacks and fewer false declines for merchants.

## Approach

- **Input:** the last N transactions for a card (amount, time, merchant, MCC, chip/swipe/online, location, etc.)
- **Output:** probability that the next transaction is fraud
- **Model:** Transformer encoder with a causal mask (only past transactions are visible)
- **Baselines:** XGBoost and MLP on single transactions
- **Experiment:** vary history length N (e.g. 8, 32, 128)

## Datasets

| Dataset | Type | Use |
|---|---|---|
| [IBM TabFormer](https://github.com/IBM/TabFormer) | Synthetic, ~24M transactions | Primary |
| [IEEE-CIS Fraud Detection](https://www.kaggle.com/competitions/ieee-fraud-detection) | Real, ~590k transactions | Check results on real data |

Datasets are not included in this repo. Download them from the links above and place them in `data/`.

## Evaluation

- **PR-AUC** (main metric)
- **Recall at a fixed false-positive rate**
- Time-based train/test split
- Class weighting or resampling for imbalance (fraud is rare)

## Project Structure

```
FraudFormer/
├── data/            # datasets (not tracked)
├── notebooks/       # exploration and analysis
├── src/
│   ├── preprocess.py
│   ├── dataset.py
│   ├── model.py
│   ├── baselines.py
│   └── train.py
├── results/         # metrics and plots
├── requirements.txt
└── README.md
```

## Setup

```bash
git clone <repo-url>
cd FraudFormer
pip install -r requirements.txt
```

## Usage

```bash
python src/preprocess.py
python src/baselines.py
python src/train.py --seq_len 32
```

## References

1. Padhi et al., *Tabular Transformers for Modeling Multivariate Time Series*, ICASSP 2021. [arXiv:2011.01843](https://arxiv.org/abs/2011.01843)
2. Jurgovsky et al., *Sequence Classification for Credit-Card Fraud Detection*, Expert Systems with Applications, 2018. [doi:10.1016/j.eswa.2018.01.037](https://doi.org/10.1016/j.eswa.2018.01.037)

## Status

🚧 In progress
