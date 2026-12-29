"""Advantage actor-critic (A2C): one network acts, another judges.

The critic learns how good each state is. The actor then makes an action more
likely if things went better than the critic expected, and less likely if they
went worse. Unlike REINFORCE, it learns every few steps instead of waiting for
the episode to end, because the critic can estimate the rest.
"""

import numpy as np

from networks import Network, PolicyAgent, is_solved, softmax


class ActorCritic(PolicyAgent):
    def __init__(
        self,
        n_steps=200000,
        batch_size=64,
        hidden=64,
        actor_rate=0.001,
        critic_rate=0.003,
        discount=0.99,
        target_return=475,
        seed=0,
    ):
        self.n_steps = n_steps
        self.batch_size = batch_size  # steps between updates
        self.hidden = hidden
        self.actor_rate = actor_rate
        self.critic_rate = critic_rate
        self.discount = discount
        self.target_return = target_return  # stop early once this is reached
        self.seed = seed

    def _learn(self, batch, n_actions):
        states, actions, rewards, next_states, terminated, done = (
            np.array(column) for column in zip(*batch)
        )
        values = self.critic.predict(states)[:, 0]
        next_values = self.critic.predict(next_states)[:, 0] * ~terminated

        # Add up real rewards; where they stop, continue with the estimate.
        targets, following = np.zeros(len(batch)), next_values[-1]
        for t in reversed(range(len(batch))):
            if done[t]:
                following = next_values[t]
            following = rewards[t] + self.discount * following
            targets[t] = following
        advantages = targets - values
        advantages /= advantages.std() + 1e-8

        probabilities = softmax(self.policy.predict(states))
        taken = np.eye(n_actions)[actions]
        self.policy.train(
            states, (probabilities - taken) * advantages[:, None] / len(batch)
        )
        self.critic.train(states, 2 * (values - targets)[:, None] / len(batch))

    def train(self, env):
        self.rng = np.random.default_rng(self.seed)
        n_in, n_out = env.n_features, env.n_actions
        self.policy = Network([n_in, self.hidden, n_out], self.actor_rate, self.seed)
        self.critic = Network([n_in, self.hidden, 1], self.critic_rate, self.seed + 1)
        self.returns = []
        batch, state, total = [], env.reset(), 0.0
        for _ in range(self.n_steps):
            action = self.sample(state)
            next_state, reward, terminated, truncated = env.step(action)
            done = terminated or truncated
            batch.append((state, action, reward, next_state, terminated, done))
            state, total = next_state, total + reward
            if len(batch) == self.batch_size:
                self._learn(batch, n_out)
                batch = []
            if done:
                self.returns.append(total)
                if is_solved(self.returns, self.target_return):
                    break
                state, total = env.reset(), 0.0
        return self
