"""Check that every agent learns, against known optimal results."""

import numpy as np
import pytest

from actor_critic.model import ActorCritic
from double_q_learning.model import DoubleQLearning
from dqn.model import DQN
from dyna_q.model import DynaQ
from environments import (
    Blackjack,
    CartPole,
    CliffWalking,
    FrozenLake,
    average_return,
)
from expected_sarsa.model import ExpectedSARSA
from monte_carlo.model import MonteCarlo
from multi_armed_bandits.model import (
    UCB,
    Bandit,
    EpsilonGreedy,
    RandomChoice,
    ThompsonSampling,
)
from n_step_sarsa.model import NStepSARSA
from networks import Network, softmax
from policy_iteration.model import PolicyIteration
from ppo.model import PPO
from q_learning.model import QLearning
from reinforce.model import REINFORCE
from sarsa.model import SARSA
from value_iteration.model import ValueIteration


@pytest.mark.parametrize("strategy", [EpsilonGreedy, UCB, ThompsonSampling])
def test_bandit_strategies_beat_random(strategy):
    def regret(kind):
        runs = [kind(seed=s).play(Bandit([0.2, 0.5, 0.8], s + 50)) for s in range(10)]
        return np.mean(runs)

    assert regret(strategy) < regret(RandomChoice) / 3


def test_value_iteration_finds_shortest_path():
    agent = ValueIteration().solve(CliffWalking())
    assert agent.values[CliffWalking().start] == pytest.approx(-13)
    assert average_return(CliffWalking(), agent.act, 1) == -13


@pytest.mark.parametrize("env", [FrozenLake(), CliffWalking()])
def test_policy_and_value_iteration_agree(env):
    by_value = ValueIteration(discount=0.99).solve(env)
    by_policy = PolicyIteration(discount=0.99).solve(env)
    np.testing.assert_allclose(by_value.values, by_policy.values, atol=1e-6)


def test_monte_carlo_learns_blackjack():
    agent = MonteCarlo(n_episodes=100000).train(Blackjack())
    # The best possible is about -0.045 and random play gives about -0.40.
    assert average_return(Blackjack(seed=1), agent.act, 50000) > -0.08
    assert agent.act(Blackjack.encode(20, 10, False)) == 0  # stick on 20
    assert agent.act(Blackjack.encode(12, 10, False)) == 1  # hit on 12


@pytest.mark.parametrize("seed", [0, 1, 2])
@pytest.mark.parametrize(
    "agent, options, worst",
    [
        # Off-policy methods must find the optimal route of 13 steps.
        (QLearning, {}, -13),
        (DynaQ, {"n_episodes": 100}, -13),
        (DoubleQLearning, {"n_episodes": 3000, "epsilon": 0.5}, -13),
        # On-policy methods prefer a slightly longer but safer route.
        (SARSA, {"n_episodes": 2000, "learning_rate": 0.1}, -17),
        (ExpectedSARSA, {}, -17),
        (NStepSARSA, {"n_episodes": 2000, "learning_rate": 0.1}, -19),
    ],
)
def test_tabular_agents_cross_the_cliff(agent, options, worst, seed):
    trained = agent(seed=seed, **options).train(CliffWalking())
    assert average_return(CliffWalking(), trained.act, 1) >= worst


def test_one_step_version_of_n_step_sarsa_is_sarsa():
    options = {"n_episodes": 50, "learning_rate": 0.1}
    one_step = NStepSARSA(n=1, **options).train(CliffWalking())
    plain = SARSA(**options).train(CliffWalking())
    np.testing.assert_allclose(one_step.Q, plain.Q)


@pytest.mark.parametrize("agent", [REINFORCE, ActorCritic, PPO, DQN])
def test_deep_agents_balance_the_pole(agent):
    trained = agent().train(CartPole())
    assert average_return(CartPole(seed=1), trained.act, 20) > 450


def numeric_gradient(function, x):
    gradient = np.zeros_like(x)
    for index in np.ndindex(x.shape):
        original = x[index]
        x[index] = original + 1e-6
        up = function()
        x[index] = original - 1e-6
        gradient[index] = (up - function()) / 2e-6
        x[index] = original
    return gradient


def test_network_gradients():
    rng = np.random.default_rng(0)
    X, goal = rng.normal(size=(5, 3)), rng.normal(size=(5, 2))
    network = Network([3, 4, 4, 2])
    grads = network.gradients(X, 2 * (network.predict(X) - goal))
    for param, grad in zip(network.params, grads):
        expected = numeric_gradient(
            lambda: ((network.predict(X) - goal) ** 2).sum(), param
        )
        np.testing.assert_allclose(grad, expected, atol=1e-6)


def test_ppo_gradient_matches_clipped_objective():
    rng = np.random.default_rng(1)
    scores, advantages = rng.normal(size=(40, 3)), rng.normal(size=40)
    taken = np.eye(3)[rng.integers(3, size=40)]
    old = (softmax(scores + rng.normal(0, 0.5, scores.shape)) * taken).sum(axis=1)

    class FixedScores:
        def predict(self, states):
            return scores

    agent = PPO()
    agent.policy = FixedScores()

    def loss():
        ratio = (softmax(scores) * taken).sum(axis=1) / old
        clipped = np.clip(ratio, 1 - agent.clip, 1 + agent.clip)
        return -np.minimum(ratio * advantages, clipped * advantages).mean()

    gradient = agent._policy_gradient(np.zeros((40, 1)), taken, old, advantages)
    np.testing.assert_allclose(gradient, numeric_gradient(loss, scores), atol=1e-6)
