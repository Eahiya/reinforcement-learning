"""Value iteration: compute the best policy when the rules are known.

The value of a state is the reward of its best action plus the discounted
value of wherever that leads (the Bellman optimality equation). Applying this
rule to every state again and again converges to the true optimal values.
"""

import numpy as np


class ValueIteration:
    def __init__(self, discount=1.0, tol=1e-10, max_sweeps=100000):
        self.discount = discount
        self.tol = tol
        self.max_sweeps = max_sweeps

    def solve(self, env):
        self.values = np.zeros(env.n_states)
        expected_reward = (env.probabilities * env.rewards).sum(axis=2)
        for self.sweeps in range(1, self.max_sweeps + 1):
            self.Q = expected_reward + self.discount * env.probabilities @ self.values
            new_values = self.Q.max(axis=1)
            change = np.abs(new_values - self.values).max()
            self.values = new_values
            if change < self.tol:
                break
        return self

    def act(self, state):
        return int(self.Q[state].argmax())
