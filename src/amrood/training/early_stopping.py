"""Early stopping tracker."""

import logging

logger = logging.getLogger(__name__)


class EarlyStopping:
    """Stop training when a monitored metric stops improving.

    Parameters
    ----------
    patience : int
        Epochs without improvement before stopping.
    mode : str
        ``"max"`` (higher is better) or ``"min"`` (lower is better).
    min_delta : float
        Minimum change to qualify as an improvement.
    """

    def __init__(self, patience: int = 15, mode: str = "max", min_delta: float = 0.0):
        if mode not in ("max", "min"):
            raise ValueError(f"mode must be 'max' or 'min', got '{mode}'")
        self.patience = patience
        self.mode = mode
        self.min_delta = min_delta
        self._best: float = float("-inf") if mode == "max" else float("inf")
        self._counter: int = 0
        self._improved: bool = False

    def step(self, metric: float) -> bool:
        """Return ``True`` if training should stop."""
        if self.mode == "max":
            is_better = metric > self._best + self.min_delta
        else:
            is_better = metric < self._best - self.min_delta

        if is_better:
            self._best = metric
            self._counter = 0
            self._improved = True
        else:
            self._counter += 1
            self._improved = False

        return self._counter >= self.patience

    @property
    def improved(self) -> bool:
        return self._improved

    @property
    def best_score(self) -> float:
        return self._best

    def reset(self) -> None:
        self._best = float("-inf") if self.mode == "max" else float("inf")
        self._counter = 0
        self._improved = False
