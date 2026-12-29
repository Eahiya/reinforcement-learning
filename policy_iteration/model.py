"""Policy iteration: alternate between judging a policy and improving it.

  1. Evaluation: compute the exact value of every state under the policy.
     This is a set of linear equations, V = R + discount * P V.
  2. Improvement: in every state, switch to the action that looks best.
Stop when nothing changes; the policy is then optimal. It usually needs far
fewer rounds than value iteration, but each round costs more.
"""

import numpy as np


class PolicyIteration:
    def __init__(self, discount=0.99):
        # Below 1, so that even a policy that never finishes has a finite value.
        if not 0 <= discount < 1:
            raise ValueError("discount must be at least 0 and below 1")
        self.discount = discount

    def solve(self, env):
        states = np.arange(env.n_states)
        expected_reward = (env.probabilities * env.rewards).sum(axis=2)
        self.policy = np.zeros(env.n_states, dtype=int)
        self.rounds = 0
        while True:
            self.rounds += 1
            P = env.probabilities[states, self.policy]
            R = expected_reward[states, self.policy]
            self.values = np.linalg.solve(np.eye(env.n_states) - self.discount * P, R)

            Q = expected_reward + self.discount * env.probabilities @ self.values
            # Switch only for a real gain, or equal actions could swap forever.
            improves = Q.max(axis=1) > Q[states, self.policy] + 1e-10
            if not improves.any():
                return self
            self.policy = np.where(improves, Q.argmax(axis=1), self.policy)

    def act(self, state):
        return int(self.policy[state])
