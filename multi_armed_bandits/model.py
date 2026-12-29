"""Multi-armed bandits: explore or exploit?

Imagine slot machines with unknown win rates. Each pull gives a reward but
also information. Always pulling the best machine so far may miss a better
one; exploring forever wastes pulls. Three classic strategies:
  EpsilonGreedy    - usually pull the best so far, sometimes a random one
  UCB              - pull the arm that could plausibly be best (optimism)
  ThompsonSampling - pull each arm as often as it is likely to be the best
"""

import numpy as np


class Bandit:
    """Arms that pay 1 with a fixed, hidden probability and 0 otherwise."""

    def __init__(self, win_rates, seed=0):
        self.win_rates = np.array(win_rates)
        self.rng = np.random.default_rng(seed)

    def pull(self, arm):
        return int(self.rng.random() < self.win_rates[arm])


class _Strategy:
    def __init__(self, seed=0):
        self.rng = np.random.default_rng(seed)

    def play(self, bandit, n_pulls=2000):
        """Play and return the regret: wins lost by not always using the best arm."""
        n_arms = len(bandit.win_rates)
        self.pulls, self.wins = np.zeros(n_arms), np.zeros(n_arms)
        for _ in range(n_pulls):
            arm = self.choose()
            self.wins[arm] += bandit.pull(arm)
            self.pulls[arm] += 1
        return (self.pulls * (bandit.win_rates.max() - bandit.win_rates)).sum()


class RandomChoice(_Strategy):
    """Baseline that never learns."""

    def choose(self):
        return self.rng.integers(len(self.pulls))


class EpsilonGreedy(_Strategy):
    def __init__(self, epsilon=0.1, seed=0):
        super().__init__(seed)
        self.epsilon = epsilon

    def choose(self):
        if self.rng.random() < self.epsilon:
            return self.rng.integers(len(self.pulls))
        # Arms never pulled count as perfect, so each is tried at least once.
        untried = self.pulls == 0
        return np.where(untried, 1.0, self.wins / np.maximum(self.pulls, 1)).argmax()


class UCB(_Strategy):
    def choose(self):
        if np.any(self.pulls == 0):
            return self.pulls.argmin()
        # The bonus is large for arms that have rarely been pulled.
        bonus = np.sqrt(2 * np.log(self.pulls.sum()) / self.pulls)
        return (self.wins / self.pulls + bonus).argmax()


class ThompsonSampling(_Strategy):
    def choose(self):
        # Beta distributions describe what is known about each win rate.
        return self.rng.beta(1 + self.wins, 1 + self.pulls - self.wins).argmax()
