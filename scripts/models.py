"""PyTorch model DEFINITIONS only (no data loading, no training loop)."""
import torch
import torch.nn as nn


class RiskClassifier(nn.Module):
    """Feed-forward network: structured engagement features -> P(drop-out).
    Returns a logit; `embed()` exposes the 16-d penultimate layer used for the latent-space analysis."""

    def __init__(self, n_features: int, hidden=(32, 16), p_drop: float = 0.2):
        super().__init__()
        self.body = nn.Sequential(
            nn.Linear(n_features, hidden[0]), nn.ReLU(), nn.Dropout(p_drop),
            nn.Linear(hidden[0], hidden[1]), nn.ReLU())
        self.head = nn.Linear(hidden[1], 1)

    def embed(self, x):
        return self.body(x)

    def forward(self, x):
        return self.head(self.body(x)).squeeze(-1)


class QuizLSTM(nn.Module):
    """LSTM over the 5-week quiz sequence -> predicted final project score (0-1 scale).

    Input per week: [score/100, was_missing]. Why an LSTM and not an RNN:
      * forget gate f_t = sigmoid(W_f [h_{t-1}, x_t] + b_f) scales the old cell state c_{t-1};
        values near 0 DISCARD stale/noisy early-week information, values near 1 keep it.
      * the cell state is updated additively (c_t = f_t*c_{t-1} + i_t*g_t), so gradients flow
        through time without being repeatedly squashed -> mitigates the vanishing-gradient problem.
      * the final hidden state h_5 is a learned summary of the whole trajectory (what mitigates data loss
        compared with using only the last quiz).
    """

    def __init__(self, n_in: int = 2, hidden: int = 32, num_layers: int = 1):
        super().__init__()
        self.lstm = nn.LSTM(n_in, hidden, num_layers=num_layers, batch_first=True)
        self.head = nn.Linear(hidden, 1)        # final project score
        self.risk_head = nn.Linear(hidden, 1)   # drop-out logit from the SAME trajectory summary (multi-task)
        # common trick: bias the forget gate towards "remember" at the start of training
        for name, p in self.lstm.named_parameters():
            if "bias_ih" in name:
                n = p.size(0); p.data[n // 4: n // 2].fill_(1.0)

    def forward_multi(self, x):
        """(project score, drop-out logit): sequential tracking of subtle disengagement."""
        _, (h, _) = self.lstm(x)
        h_last = h[-1]
        return self.head(h_last).squeeze(-1), self.risk_head(h_last).squeeze(-1)

    def forward(self, x, return_hidden: bool = False):
        out, (h, _) = self.lstm(x)
        h_last = h[-1]
        pred = self.head(h_last).squeeze(-1)
        return (pred, h_last) if return_hidden else pred
