"""Long short-term memory, after Hochreiter and Schmidhuber (1997)."""
from torch import nn

NAME = "LSTM"
READS = ("series",)


class LSTM(nn.Module):
    """Reads a sequence one step at a time, and keeps a memory of what matters from the steps before.

    Gates decide what to store, what to forget and what to use, so it can remember something over many steps.

    hidden_size: How many numbers the memory holds.
    layers: How many LSTMs are stacked. Each one reads what the one below it made of the sequence.
    dropout: Switches off this share of the memory at random while training. Defends against overfitting.
    """

    def __init__(self, inputs: tuple[int, int], outputs: int, hidden_size: int = 128, layers: int = 2, dropout: float = 0.1):
        super().__init__()
        steps, features = inputs
        self.lstm = nn.LSTM(features, hidden_size, num_layers=layers, dropout=dropout if layers > 1 else 0.0, batch_first=True)
        self.answer = nn.Sequential(nn.LayerNorm(hidden_size), nn.Dropout(dropout), nn.Linear(hidden_size, outputs))

    def forward(self, x):
        memory, _ = self.lstm(x)  # (batch, steps, hidden_size)
        return self.answer(memory[:, -1])  # the memory after the last step has seen everything
