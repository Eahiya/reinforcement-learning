"""N-step SARSA: look several steps ahead before learning.

SARSA uses one real reward and then an estimate; Monte Carlo uses all the real
rewards. This sits in between: n real rewards, then an estimate. News about a
reward travels back n steps at once, so learning is often faster.
"""

import numpy as np

from tabular import TabularAgent


class NStepSARSA(TabularAgent):
    def __init__(self, n=4, learning_rate=0.2, **options):
        super().__init__(learning_rate=learning_rate, **options)
        self.n = n

    def _update(self, steps, future):
        """Update the oldest step from the rewards since, plus the future."""
        target = future
        for _, _, reward in reversed(steps):
            target = reward + self.discount * target
        state, action, _ = steps[0]
        self.Q[state, action] += self.learning_rate * (target - self.Q[state, action])

    def train(self, env):
        self.Q = np.zeros((env.n_states, env.n_actions))
        self.returns = []
        for _ in range(self.n_episodes):
            state, total, done = env.reset(), 0.0, False
            action = self.explore(state)
            recent = []  # the last n steps, oldest first
            while not done:
                next_state, reward, terminated, truncated = env.step(action)
                next_action = self.explore(next_state)
                recent.append((state, action, reward))
                done = terminated or truncated
                future = 0 if terminated else self.Q[next_state, next_action]
                if len(recent) == self.n and not done:
                    self._update(recent, future)
                    recent.pop(0)
                state, action = next_state, next_action
                total += reward
            while recent:  # the episode is over: finish the remaining steps
                self._update(recent, future)
                recent.pop(0)
            self.returns.append(total)
        return self
