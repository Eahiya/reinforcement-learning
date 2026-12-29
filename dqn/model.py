"""Deep Q-network (DQN): Q-learning with a neural network instead of a table.

A table is impossible when states are continuous, so a network estimates Q.
Two ideas keep training stable:
  Replay buffer  - learn from random past steps, not a run of similar ones.
  Target network - a slowly updated copy computes the targets, so the network
                   is not chasing its own changes.
"""

import numpy as np

from networks import Network, is_solved


class DQN:
    def __init__(
        self,
        n_steps=100000,
        hidden=64,
        learning_rate=0.001,
        discount=0.99,
        batch_size=64,
        buffer_size=20000,
        warm_up=1000,
        explore_steps=10000,
        target_speed=0.005,
        reward_scale=0.02,
        target_return=475,
        seed=0,
    ):
        self.n_steps = n_steps
        self.hidden = hidden
        self.learning_rate = learning_rate
        self.discount = discount
        self.batch_size = batch_size
        self.buffer_size = buffer_size
        self.warm_up = warm_up  # random steps before learning starts
        self.explore_steps = explore_steps  # epsilon falls from 1 to 0.01
        self.target_speed = target_speed  # how fast the target network follows
        # Smaller rewards keep Q in a range the network can reach quickly.
        self.reward_scale = reward_scale
        self.target_return = target_return  # stop early once this is reached
        self.seed = seed

    def _learn(self, rng, size):
        rows = rng.integers(size, size=self.batch_size)
        states, actions, rewards, next_states, terminated = (
            column[rows] for column in self.buffer
        )
        future = self.target.predict(next_states).max(axis=1)
        targets = self.reward_scale * rewards + self.discount * future * ~terminated

        Q = self.network.predict(states)
        picked = np.arange(self.batch_size), actions
        gradient = np.zeros_like(Q)
        # Clipping the error (the Huber loss) stops outliers from dominating.
        gradient[picked] = np.clip(Q[picked] - targets, -1, 1) / self.batch_size
        self.network.train(states, gradient)

    def train(self, env):
        rng = np.random.default_rng(self.seed)
        sizes = [env.n_features, self.hidden, self.hidden, env.n_actions]
        self.network = Network(sizes, self.learning_rate, self.seed)
        self.target = Network(sizes, seed=self.seed)
        self.buffer = (
            np.zeros((self.buffer_size, env.n_features)),
            np.zeros(self.buffer_size, dtype=int),
            np.zeros(self.buffer_size),
            np.zeros((self.buffer_size, env.n_features)),
            np.zeros(self.buffer_size, dtype=bool),
        )
        self.returns = []
        state, total = env.reset(), 0.0
        for step in range(self.n_steps):
            epsilon = max(0.01, 1 - step / self.explore_steps)
            if rng.random() < epsilon:
                action = int(rng.integers(env.n_actions))
            else:
                action = self.act(state)
            next_state, reward, terminated, truncated = env.step(action)
            experience = state, action, reward, next_state, terminated
            for column, value in zip(self.buffer, experience):
                column[step % self.buffer_size] = value  # overwrite the oldest
            state, total = next_state, total + reward

            if step >= self.warm_up:
                self._learn(rng, min(step + 1, self.buffer_size))
                self.target.move_towards(self.network, self.target_speed)
            if terminated or truncated:
                self.returns.append(total)
                if is_solved(self.returns, self.target_return):
                    break
                state, total = env.reset(), 0.0
        # The slow copy averages out the last updates, so it is the steadier one.
        self.network = self.target
        return self

    def act(self, state):
        return int(self.network.predict(state).argmax())
