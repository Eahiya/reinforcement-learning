"""Shared base for agents that store one value per state and action.

Q[s, a] estimates the total future reward after taking action a in state s.
"""

import numpy as np


class TabularAgent:
    def __init__(
        self, n_episodes=500, learning_rate=0.5, discount=1.0, epsilon=0.1, seed=0
    ):
        self.n_episodes = n_episodes
        self.learning_rate = learning_rate
        self.discount = discount  # below 1, later rewards count for less
        self.epsilon = epsilon  # chance of trying a random action
        self.rng = np.random.default_rng(seed)

    def explore(self, state):
        """Epsilon-greedy: usually the best action, sometimes a random one."""
        values = self.Q[state]
        if self.rng.random() < self.epsilon:
            return int(self.rng.integers(len(values)))
        # Break ties at random, so that untried actions all get a chance.
        return int(self.rng.choice(np.flatnonzero(values == values.max())))

    def act(self, state):
        """The best known action, without exploring."""
        return int(self.Q[state].argmax())
