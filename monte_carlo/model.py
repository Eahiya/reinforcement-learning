"""Monte Carlo control: play whole episodes, then learn from the results.

After each episode, every action taken is credited with the total reward that
followed it, and Q stores the average. Nothing is learned until the episode
ends, but no estimate is ever based on another estimate.
"""

import numpy as np

from tabular import TabularAgent


class MonteCarlo(TabularAgent):
    def train(self, env):
        self.Q = np.zeros((env.n_states, env.n_actions))
        counts = np.zeros_like(self.Q)
        for _ in range(self.n_episodes):
            episode, state, done = [], env.reset(), False
            while not done:
                action = self.explore(state)
                next_state, reward, terminated, truncated = env.step(action)
                episode.append((state, action, reward))
                state, done = next_state, terminated or truncated

            # Work backwards, adding up the rewards. Later entries overwrite
            # earlier ones, leaving the return from the first visit.
            total, first_visit = 0.0, {}
            for state, action, reward in reversed(episode):
                total = reward + self.discount * total
                first_visit[state, action] = total
            for key, total in first_visit.items():
                counts[key] += 1
                self.Q[key] += (total - self.Q[key]) / counts[key]
        return self
