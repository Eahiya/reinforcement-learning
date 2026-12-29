"""Expected SARSA: average over the next action instead of sampling it.

SARSA's target depends on which action happens to be picked next. Expected
SARSA uses the average over all actions, weighted by how likely each is, which
removes that source of noise and makes learning steadier.
"""

import numpy as np

from tabular import TabularAgent


class ExpectedSARSA(TabularAgent):
    def _expected_value(self, state):
        """Average value of a state under the epsilon-greedy policy."""
        values = self.Q[state]
        return self.epsilon * values.mean() + (1 - self.epsilon) * values.max()

    def train(self, env):
        self.Q = np.zeros((env.n_states, env.n_actions))
        self.returns = []
        for _ in range(self.n_episodes):
            state, total, done = env.reset(), 0.0, False
            while not done:
                action = self.explore(state)
                next_state, reward, terminated, truncated = env.step(action)
                future = 0 if terminated else self._expected_value(next_state)
                error = reward + self.discount * future - self.Q[state, action]
                self.Q[state, action] += self.learning_rate * error
                state = next_state
                total += reward
                done = terminated or truncated
            self.returns.append(total)
        return self
