"""Turn the clean TabFormer table into sequences for the Transformer.

For each target transaction i, the model sees the card's last `seq_len`
transactions ending at i (oldest first) and predicts the label of i:

    card's rows:  ...  t-3  t-2  t-1  [t]      → label of t
    seq_len = 4:       t-3  t-2  t-1   t

Windows never cross into another card. Cards with a shorter history are
padded on the left, and `mask` marks which positions are real.

Windows are built on demand from the sorted table, so memory stays at about
the size of the table instead of seq_len times that.
"""

import numpy as np
import torch
from torch.utils.data import Dataset

from .preprocess import CARD_KEY


def load_arrays(clean_df, meta):
    """Convert the clean table to plain numpy arrays, once, shared by all splits.

    Requires clean_df in the order preprocess() produced: sorted by card, then time.
    """
    feats = meta['features']
    cat_cols = feats['categorical']                    # → embeddings in the model
    num_cols = feats['numeric'] + feats['binary']      # → fed in as numbers

    # Position of each row within its card: 0 for the card's first row, then 1, 2, ...
    # sort=False keeps the table's own order (already grouped by card).
    pos_in_card = clean_df.groupby(CARD_KEY, sort=False).cumcount().to_numpy()

    return {
        'cat': clean_df[cat_cols].to_numpy(np.int32),     # int32: half the memory of int64
        'num': clean_df[num_cols].to_numpy(np.float32),
        'y': clean_df['label'].to_numpy(np.float32),
        'split': clean_df['split'].to_numpy(),
        # Row number where each row's card begins: a window must not go before it.
        'card_start': np.arange(len(clean_df)) - pos_in_card,
        'cat_cols': cat_cols,
        'num_cols': num_cols,
    }


class SequenceDataset(Dataset):
    """Windows of the last `seq_len` transactions, one per target row of `split`."""

    def __init__(self, arrays, split, seq_len):
        self.a = arrays
        self.seq_len = seq_len
        # Targets: only this split's rows. History may still come from earlier
        # rows of any split (a 2019 test transaction can look back at 2018).
        self.rows = np.flatnonzero(arrays['split'] == split)
        # Offsets from the target row, oldest first: [-(N-1), ..., -1, 0]
        self.offsets = np.arange(-seq_len + 1, 1)

    def __len__(self):
        return len(self.rows)

    def window(self, i):
        """Row numbers of i's window, oldest first; -1 marks padding."""
        idx = i + self.offsets
        idx[idx < self.a['card_start'][i]] = -1     # before the card began → padding
        return idx

    def __getitem__(self, k):
        i = self.rows[k]                  # k-th target of this split → row in the table
        idx = self.window(i)
        mask = idx >= 0                   # True = real transaction, False = padding

        # Gather the window's rows. Padding positions borrow row i (any valid row
        # works) and are then zeroed, so padding is always all-zero.
        safe = np.where(mask, idx, i)
        cat = self.a['cat'][safe]          # fancy indexing returns a copy: safe to edit
        num = self.a['num'][safe]
        cat[~mask] = 0                     # 0 = padding ID
        num[~mask] = 0.0

        return {
            'cat': torch.from_numpy(cat.astype(np.int64)),   # embeddings need int64
            'num': torch.from_numpy(num),
            'mask': torch.from_numpy(mask),
            'y': torch.tensor(self.a['y'][i]),               # label of the last row
        }


def make_datasets(clean_df, meta, seq_len):
    """Train, val and test datasets sharing one set of arrays."""
    arrays = load_arrays(clean_df, meta)
    return {s: SequenceDataset(arrays, s, seq_len) for s in ['train', 'val', 'test']}
