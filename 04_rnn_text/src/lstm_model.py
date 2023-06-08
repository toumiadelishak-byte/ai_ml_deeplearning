import torch
import torch.nn as nn

class TextLSTM(nn.Module):
    """LSTM pour classification / génération de texte."""
    def __init__(self, vocab_size, embed_dim=128, hidden_dim=256, num_layers=2,
                 num_classes=2, dropout=0.3):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.lstm      = nn.LSTM(embed_dim, hidden_dim, num_layers=num_layers,
                                  batch_first=True, dropout=dropout, bidirectional=True)
        self.dropout   = nn.Dropout(dropout)
        self.fc        = nn.Linear(hidden_dim * 2, num_classes)

    def forward(self, x):
        emb   = self.dropout(self.embedding(x))
        out, (h, _) = self.lstm(emb)
        # Concat last hidden states de bidir
        h = torch.cat([h[-2], h[-1]], dim=1)
        return self.fc(self.dropout(h))
