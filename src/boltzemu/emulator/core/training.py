"""Shared training tools: early stopping on a validation error, with the best weights kept."""

import math

from boltzemu.emulator.core.config import EarlyStoppingConfig


class EarlyStopping:
    """Tracks a validation error; says when to stop and remembers the best weights.

    Settings from config.EarlyStoppingConfig. Progress is measured against a reference: the error at
    the last improvement. A check improves when its error is at least min_improvement (relative)
    below the reference; the reference then moves to it. A slow but steady decrease therefore counts
    as progress once it adds up to min_improvement, even if no single check gains that much. After
    patience checks without improvement, should_stop() is True; patience = 0 never stops early. The
    best weights (lowest error) are kept whether or not training stops early. Call reset() between
    training stages (e.g. Adam, then L-BFGS): the count restarts from the best error, the best
    weights are kept.
    """

    def __init__(self, config=EarlyStoppingConfig()):
        self.patience, self.min_improvement = config.patience, config.min_improvement
        self.best_error, self.best_weights, self.reference, self.waited = math.inf, None, math.inf, 0

    def update(self, error, weights):
        """Record a validation error; returns True if it is a new best."""
        if error < self.reference * (1 - self.min_improvement):
            self.reference, self.waited = error, 0
        else:
            self.waited += 1
        if error < self.best_error:
            self.best_error, self.best_weights = error, weights
            return True
        return False

    def should_stop(self):
        return self.patience > 0 and self.waited >= self.patience

    def reset(self):
        self.reference, self.waited = self.best_error, 0
