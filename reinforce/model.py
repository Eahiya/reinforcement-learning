"""REINFORCE: adjust the policy directly, without learning action values.

The network outputs a probability for each action. After an episode, actions
followed by a high return become more likely and the others less likely. The
returns are standardised within each episode, so roughly half the actions are
encouraged and half discouraged; this makes learning much less noisy.
"""

import numpy as np

from networks import Network, PolicyAgent, is_solved, softmax


class REINFORCE(PolicyAgent):
    def __init__(
        self,
        n_episodes=1000,
        hidden=64,
        learning_rate=0.003,
        discount=0.99,
        target_return=475,
        seed=0,
    ):
        self.n_episodes = n_episodes
        self.hidden = hidden
        self.learning_rate = learning_rate
        self.discount = discount
        self.target_return = target_return  # stop early once this is reached
        self.seed = seed

    def train(self, env):
        self.rng = np.random.default_rng(self.seed)
        sizes = [env.n_features, self.hidden, env.n_actions]
        self.policy = Network(sizes, self.learning_rate, self.seed)
        self.returns = []
        for _ in range(self.n_episodes):
            states, actions, rewards = [], [], []
            state, done = env.reset(), False
            while not done:
                action = self.sample(state)
                next_state, reward, terminated, truncated = env.step(action)
                states.append(state)
                actions.append(action)
                rewards.append(reward)
                state, done = next_state, terminated or truncated

            # Total discounted reward from each step to the end.
            returns, total = np.zeros(len(rewards)), 0.0
            for t in reversed(range(len(rewards))):
                total = rewards[t] + self.discount * total
                returns[t] = total
            advantages = (returns - returns.mean()) / (returns.std() + 1e-8)

            # Gradient of -log(probability of the action) * advantage.
            states = np.array(states)
            probabilities = softmax(self.policy.predict(states))
            taken = np.eye(env.n_actions)[actions]
            gradient = (probabilities - taken) * advantages[:, None] / len(states)
            self.policy.train(states, gradient)

            self.returns.append(sum(rewards))
            if is_solved(self.returns, self.target_return):
                break
        return self
