"""TabFormer preprocessing: raw table → model-ready features."""

import json
import os

import numpy as np
import pandas as pd

CARD_KEY = ['User', 'Card']

# Time-based split (year of the transaction). 2020 is partial and dropped.
VAL_YEAR = 2018
TEST_YEAR = 2019

# Categorical columns → integer IDs. None = keep every value seen in training;
# a number = keep only that many most frequent values, the rest become "rare".
CAT_VOCAB_LIMITS = {
    'Use Chip': None,
    'MCC': None,
    'Merchant State': None,
    'Merchant City': 5_000,
    'Zip': 5_000,
    'Merchant Name': 10_000,
}
PAD_ID = 0     # reserved for padding short sequences
RARE_ID = 1    # values unseen in training, too rare, or missing

# The 7 basic error types; a row's "Errors?" can list several, comma-separated.
ERROR_TYPES = ['Bad CVV', 'Bad Card Number', 'Bad Expiration', 'Bad PIN',
               'Bad Zipcode', 'Insufficient Balance', 'Technical Glitch']


def sample_cards(df, n_cards, seed=0):
    """Keep every transaction of n_cards random cards (for fast development)."""
    cards = df[CARD_KEY].drop_duplicates().sample(n_cards, random_state=seed)
    return df.merge(cards, on=CARD_KEY)


def clean_basic(df):
    """Add amount (float), label (0/1) and timestamp columns."""
    df = df.copy()

    # "$134.09" → 134.09 (negative values are refunds; keep them)
    df['amount'] = df['Amount'].str.replace('$', '', regex=False).astype(float)

    # "Yes"/"No" → 1/0
    df['label'] = df['Is Fraud?'].eq('Yes').astype('int8')

    # Year/Month/Day + "HH:MM" → one datetime
    date = pd.to_datetime(df[['Year', 'Month', 'Day']])
    hours = df['Time'].str[:2].astype(int)
    minutes = df['Time'].str[3:].astype(int)
    df['timestamp'] = date + pd.to_timedelta(hours * 60 + minutes, unit='min')

    return df


def sort_by_card_time(df):
    """Sort by card, then time, and renumber rows."""
    return (df.sort_values(CARD_KEY + ['timestamp'], kind='stable')
              .reset_index(drop=True))


def add_time_features(df):
    """Add hour, weekday and minutes since the card's previous transaction.

    Requires df sorted by sort_by_card_time.
    """
    df = df.copy()
    df['hour'] = df['timestamp'].dt.hour.astype('int8')
    df['weekday'] = df['timestamp'].dt.dayofweek.astype('int8')   # 0 = Monday

    # Gap to the previous row of the same card; NaT on each card's first row
    gap = df.groupby(CARD_KEY)['timestamp'].diff()
    df['is_first'] = gap.isna().astype('int8')
    df['mins_since_prev'] = (gap.dt.total_seconds() / 60).fillna(0).astype('float32')

    return df


def add_split(df, val_year=VAL_YEAR, test_year=TEST_YEAR):
    """Add split = train / val / test by year; drop rows after test_year.

    Only the label rows are split: a val/test transaction may still use earlier
    (training-period) transactions as history, which is realistic.
    """
    year = df['timestamp'].dt.year
    df = df[year <= test_year].copy()
    year = df['timestamp'].dt.year
    df['split'] = np.select([year < val_year, year == val_year],
                            ['train', 'val'], default='test')
    return df


def id_name(col):
    """'Merchant Name' → 'merchant_name_id'."""
    return col.lower().replace(' ', '_') + '_id'


def encode_categories(df, train_mask, limits=CAT_VOCAB_LIMITS):
    """Map each categorical column to integer IDs ('Use Chip' → use_chip_id).

    Vocabularies are built from training rows only, so val/test cannot leak in.
    IDs: 0 = padding, 1 = rare/unseen/missing, 2.. = kept values.
    Returns (df, vocab_sizes) — vocab_sizes sets the embedding table sizes.
    """
    df = df.copy()
    vocab_sizes = {}
    for col, limit in limits.items():
        values = df[col].astype(str)                    # NaN → 'nan', Zip 91750.0 → '91750.0'
        counts = values[train_mask].value_counts()      # most frequent first
        keep = counts.index[:limit] if limit else counts.index
        codes = pd.Categorical(values, categories=keep).codes   # -1 if not kept
        df[id_name(col)] = np.where(codes >= 0, codes + 2, RARE_ID).astype('int32')
        vocab_sizes[col] = len(keep) + 2
    return df, vocab_sizes


def add_error_flags(df):
    """One 0/1 column per error type (err_bad_cvv, ...)."""
    df = df.copy()
    errors = df['Errors?']
    for err in ERROR_TYPES:
        name = 'err_' + err.lower().replace(' ', '_')
        df[name] = errors.str.contains(err, regex=False, na=False).astype('int8')
    return df


def scale_numeric(df, train_mask):
    """Log-compress amount and gap, then standardize with training statistics.

    Returns (df, stats) — stats are the train mean/std, kept for reference.
    """
    df = df.copy()
    df['amount_log'] = np.sign(df['amount']) * np.log1p(df['amount'].abs())   # refunds stay negative
    df['mins_log'] = np.log1p(df['mins_since_prev'])
    stats = {}
    for col in ['amount_log', 'mins_log']:
        mean, std = df.loc[train_mask, col].mean(), df.loc[train_mask, col].std()
        df[col] = ((df[col] - mean) / std).astype('float32')
        stats[col] = {'mean': float(mean), 'std': float(std)}
    return df, stats


def feature_columns():
    """Model input columns, grouped by type."""
    return {
        'numeric': ['amount_log', 'mins_log'],
        'categorical': [id_name(c) for c in CAT_VOCAB_LIMITS] + ['hour', 'weekday'],
        'binary': ['is_first'] + ['err_' + e.lower().replace(' ', '_') for e in ERROR_TYPES],
    }


def preprocess(df):
    """Run every step on a raw TabFormer table.

    Returns (clean_df, meta): clean_df holds only the columns the model needs;
    meta holds vocab sizes, scaling stats and the feature lists.
    """
    df = clean_basic(df)
    df = sort_by_card_time(df)
    df = add_time_features(df)
    df = add_split(df)
    train_mask = df['split'].eq('train')
    df, vocab_sizes = encode_categories(df, train_mask)
    df = add_error_flags(df)
    df, stats = scale_numeric(df, train_mask)

    features = feature_columns()
    keep = CARD_KEY + ['timestamp', 'split', 'label'] + sum(features.values(), [])
    meta = {'vocab_sizes': vocab_sizes, 'scaling': stats, 'features': features,
            'val_year': VAL_YEAR, 'test_year': TEST_YEAR}
    return df[keep].reset_index(drop=True), meta


def save(df, meta, parquet_path, meta_path):
    """Write the clean table to Parquet and meta to JSON."""
    os.makedirs(os.path.dirname(parquet_path), exist_ok=True)
    df.to_parquet(parquet_path)
    with open(meta_path, 'w') as f:
        json.dump(meta, f, indent=2)