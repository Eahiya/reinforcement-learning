"""SARSA: learn after every step from the action actually taken next.

Named after the data it uses: State, Action, Reward, State, Action. The target
is reward + Q[next state, next action]. Because the next action is sometimes
exploratory, SARSA learns the value of its own imperfect behaviour ("on-policy")
and prefers paths that stay safe when it slips up.
"""

import numpy as np

from tabular import TabularAgent


class SARSA(TabularAgent):
    def train(self, env):
        self.Q = np.zeros((env.n_states, env.n_actions))
        self.returns = []
        for _ in range(self.n_episodes):
            state, total, done = env.reset(), 0.0, False
            action = self.explore(state)
            while not done:
                next_state, reward, terminated, truncated = env.step(action)
                next_action = self.explore(next_state)
                future = 0 if terminated else self.Q[next_state, next_action]
                error = reward + self.discount * future - self.Q[state, action]
                self.Q[state, action] += self.learning_rate * error
                state, action = next_state, next_action
                total += reward
                done = terminated or truncated
            self.returns.append(total)
        return self
