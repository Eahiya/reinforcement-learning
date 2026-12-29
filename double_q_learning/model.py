"""Double Q-learning: two tables that keep each other honest.

Q-learning takes the maximum of noisy estimates, which tends to pick whichever
is overestimated. Here one table chooses the best next action and the other
says what it is worth. An overestimate in one table is unlikely to be shared
by the other, so the bias largely disappears.
"""

import numpy as np

from tabular import TabularAgent


class DoubleQLearning(TabularAgent):
    def train(self, env):
        tables = np.zeros((2, env.n_states, env.n_actions))
        self.Q = np.zeros((env.n_states, env.n_actions))
        self.returns = []
        for _ in range(self.n_episodes):
            state, total, done = env.reset(), 0.0, False
            while not done:
                action = self.explore(state)
                next_state, reward, terminated, truncated = env.step(action)
                # A coin flip decides which table learns; the other one judges.
                learner, judge = self.rng.permutation(2)
                best = tables[learner, next_state].argmax()
                future = 0 if terminated else tables[judge, next_state, best]
                target = reward + self.discount * future
                error = target - tables[learner, state, action]
                tables[learner, state, action] += self.learning_rate * error
                # Behaviour follows the average of both tables.
                self.Q[state] = tables[:, state].mean(axis=0)
                state = next_state
                total += reward
                done = terminated or truncated
            self.returns.append(total)
        return self
