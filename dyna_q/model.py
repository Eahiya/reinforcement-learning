"""Dyna-Q: Q-learning plus practice in the imagination.

The agent remembers what each action did. After every real step it replays a
number of remembered ones and learns from them too. Real experience is used
many times over, so far fewer episodes are needed. The memory keeps only the
latest outcome per action, which suits worlds without randomness.
"""

import numpy as np

from tabular import TabularAgent


class DynaQ(TabularAgent):
    def __init__(self, planning_steps=20, **options):
        super().__init__(**options)
        self.planning_steps = planning_steps

    def _learn(self, state, action, reward, next_state, terminated):
        future = 0 if terminated else self.Q[next_state].max()
        error = reward + self.discount * future - self.Q[state, action]
        self.Q[state, action] += self.learning_rate * error

    def train(self, env):
        self.Q = np.zeros((env.n_states, env.n_actions))
        self.returns = []
        memory, seen = {}, []
        for _ in range(self.n_episodes):
            state, total, done = env.reset(), 0.0, False
            while not done:
                action = self.explore(state)
                next_state, reward, terminated, truncated = env.step(action)
                self._learn(state, action, reward, next_state, terminated)

                if (state, action) not in memory:
                    seen.append((state, action))
                memory[state, action] = (reward, next_state, terminated)
                for i in self.rng.integers(len(seen), size=self.planning_steps):
                    self._learn(*seen[i], *memory[seen[i]])

                state = next_state
                total += reward
                done = terminated or truncated
            self.returns.append(total)
        return self
