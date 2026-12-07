import torch
import torch.nn as nn
class FraudFormer(nn.Module):
    def __init__(self, vocab_sizes, n_num, seq_len, d_model=64, n_heads=4, n_layers=2, dropout=0.1, emb_dim=16):
        super().__init__()
        self.input_proj = nn.Linear(len(vocab_sizes) * emb_dim + n_num, d_model)
        self.embeddings = nn.ModuleList([nn.Embedding(size, emb_dim) for size in vocab_sizes])

        # One learned vector per position in the window (0 = oldest, seq_len-1 = current)
        self.pos_emb = nn.Embedding(seq_len, d_model)

        # Transformer encoder: n_layers identical layers of self-attention + feed-forward
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=2 * d_model,
            dropout=dropout,
            batch_first=True,          # inputs are (batch, seq, features)
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=n_layers)

        # Output head: the current transaction's vector → one fraud score (logit)
        self.head = nn.Linear(d_model, 1)

    def forward(self, cat, num, mask):
        parts = []
        for j,emb in enumerate(self.embeddings):
            parts.append(emb(cat[:, :, j]))     # column j → table j: (B, N) → (B, N, emb_dim)
        parts.append(num)
        x = torch.cat(parts, dim=-1)
        x = self.input_proj(x)
        positions = torch.arange(x.shape[1], device=x.device)   # (N,)
        x = x + self.pos_emb(positions)                          # (B, N, d) + (N, d) → (B, N, d)
        x = self.encoder(x, src_key_padding_mask=~mask)          # ~mask: True = padding → ignore; (B, N, d)
        return self.head(x[:, -1, :]).squeeze(-1)                # (B, d) → (B, 1) → (B,) raw logits




