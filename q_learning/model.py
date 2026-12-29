"""Q-learning: learn the best behaviour while behaving imperfectly.

The target is reward + the value of the best next action, whatever the agent
really does next ("off-policy"). It therefore learns the optimal path even
while exploring. On the cliff this is the risky edge, so it falls off more
often than SARSA during training but ends up with the shorter route.
"""

import numpy as np

from tabular import TabularAgent


class QLearning(TabularAgent):
    def train(self, env):
        self.Q = np.zeros((env.n_states, env.n_actions))
        self.returns = []
        for _ in range(self.n_episodes):
            state, total, done = env.reset(), 0.0, False
            while not done:
                action = self.explore(state)
                next_state, reward, terminated, truncated = env.step(action)
                future = 0 if terminated else self.Q[next_state].max()
                error = reward + self.discount * future - self.Q[state, action]
                self.Q[state, action] += self.learning_rate * error
                state = next_state
                total += reward
                done = terminated or truncated
            self.returns.append(total)
        return self
