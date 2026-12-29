"""Proximal policy optimisation (PPO): actor-critic with a safety limit.

Data collected by a policy is normally used once, because the policy changes.
PPO reuses each batch for several passes, but stops pushing an action once its
probability has moved by more than about 20% (the clip). This gives fast yet
stable learning, which makes PPO a popular default choice.
"""

import numpy as np

from networks import Network, PolicyAgent, is_solved, softmax


class PPO(PolicyAgent):
    def __init__(
        self,
        n_steps=100000,
        rollout=1024,
        epochs=10,
        batch_size=64,
        hidden=64,
        learning_rate=0.001,
        discount=0.99,
        smoothing=0.95,
        clip=0.2,
        target_return=475,
        seed=0,
    ):
        self.n_steps = n_steps
        self.rollout = rollout  # steps collected before each update
        self.epochs = epochs
        self.batch_size = batch_size
        self.hidden = hidden
        self.learning_rate = learning_rate
        self.discount = discount
        self.smoothing = smoothing  # lambda in the advantage estimate
        self.clip = clip
        self.target_return = target_return  # stop early once this is reached
        self.seed = seed

    def _collect(self, env):
        """Play for one rollout, continuing the current episode."""
        steps = []
        for _ in range(self.rollout):
            action = self.sample(self.state)
            next_state, reward, terminated, truncated = env.step(action)
            done = terminated or truncated
            steps.append((self.state, action, reward, next_state, terminated, done))
            self.state, self.total = next_state, self.total + reward
            if done:
                self.returns.append(self.total)
                self.state, self.total = env.reset(), 0.0
        return (np.array(column) for column in zip(*steps))

    def _advantages(self, rewards, values, next_values, done):
        """Generalised advantage estimation: a smoothed sum of surprises."""
        surprises = rewards + self.discount * next_values - values
        advantages, running = np.zeros(len(rewards)), 0.0
        for t in reversed(range(len(rewards))):
            if done[t]:  # never mix two episodes
                running = 0.0
            running = surprises[t] + self.discount * self.smoothing * running
            advantages[t] = running
        return advantages

    def _policy_gradient(self, states, taken, old, advantages):
        """Gradient of the clipped objective at the policy's output."""
        probabilities = softmax(self.policy.predict(states))
        ratio = (probabilities * taken).sum(axis=1) / old
        # Stop pushing once the ratio has moved far enough the right way.
        allowed = np.where(advantages > 0, ratio < 1 + self.clip, ratio > 1 - self.clip)
        strength = advantages * ratio * allowed
        return (probabilities - taken) * strength[:, None] / len(states)

    def train(self, env):
        self.rng = np.random.default_rng(self.seed)
        n_in, n_out = env.n_features, env.n_actions
        self.policy = Network(
            [n_in, self.hidden, self.hidden, n_out], self.learning_rate, self.seed
        )
        self.critic = Network(
            [n_in, self.hidden, self.hidden, 1], self.learning_rate, self.seed + 1
        )
        self.returns = []
        self.state, self.total = env.reset(), 0.0
        for _ in range(self.n_steps // self.rollout):
            states, actions, rewards, next_states, terminated, done = self._collect(env)
            if is_solved(self.returns, self.target_return):
                break
            values = self.critic.predict(states)[:, 0]
            next_values = self.critic.predict(next_states)[:, 0] * ~terminated
            advantages = self._advantages(rewards, values, next_values, done)
            targets = advantages + values
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

            taken = np.eye(n_out)[actions]
            old = (softmax(self.policy.predict(states)) * taken).sum(axis=1)
            for _ in range(self.epochs):
                order = self.rng.permutation(self.rollout)
                for start in range(0, self.rollout, self.batch_size):
                    b = order[start : start + self.batch_size]
                    gradient = self._policy_gradient(
                        states[b], taken[b], old[b], advantages[b]
                    )
                    self.policy.train(states[b], gradient)
                    error = self.critic.predict(states[b]) - targets[b, None]
                    self.critic.train(states[b], 2 * error / len(b))
        return self
