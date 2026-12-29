"""Check the environments against Gymnasium, the standard library for them."""

import gymnasium as gym
import numpy as np
import pytest

from environments import Blackjack, CartPole, CliffWalking, FrozenLake, average_return


@pytest.mark.parametrize(
    "ours, name, options, action_map",
    [
        (CliffWalking(), "CliffWalking-v1", {}, [0, 1, 2, 3]),
        # Gymnasium numbers these actions left, down, right, up.
        (FrozenLake(), "FrozenLake-v1", {"is_slippery": True}, [3, 2, 1, 0]),
    ],
)
def test_grid_rules_match_gymnasium(ours, name, options, action_map):
    reference = gym.make(name, **options).unwrapped
    for state in range(ours.n_states):
        if ours.is_terminal(state):
            continue
        for action in range(4):
            probabilities = np.zeros(ours.n_states)
            expected_reward = 0.0
            for p, target, reward, done in reference.P[state][action_map[action]]:
                probabilities[target] += p
                expected_reward += p * reward
                assert bool(done) == ours.is_terminal(target)
            np.testing.assert_allclose(ours.probabilities[state, action], probabilities)
            ours_expected = (
                ours.probabilities[state, action] @ ours.rewards[state, action]
            )
            assert ours_expected == pytest.approx(expected_reward)


def test_cart_pole_physics_match_gymnasium():
    ours, reference = CartPole(), gym.make("CartPole-v1").unwrapped
    rng = np.random.default_rng(0)
    for _ in range(20):
        ours.reset()
        reference.reset()
        reference.state = tuple(ours.state)
        done = False
        while not done:
            action = int(rng.integers(2))
            state, reward, done, _ = ours.step(action)
            ref_state, ref_reward, ref_done, _, _ = reference.step(action)
            np.testing.assert_allclose(state, ref_state, rtol=1e-4, atol=1e-6)
            assert (reward, done) == (ref_reward, ref_done)


def test_blackjack_odds_match_gymnasium():
    reference = gym.make("Blackjack-v1").unwrapped
    n_hands = 20000
    total = 0.0
    (hand, _, _), _ = reference.reset(seed=0)
    for _ in range(n_hands):
        done = False
        while not done:
            (hand, _, _), reward, done, _, _ = reference.step(int(hand < 17))
        total += reward
        (hand, _, _), _ = reference.reset()

    ours = average_return(Blackjack(), lambda s: int(s // 22 < 17), n_hands)
    # The standard error of the difference is about 0.01.
    assert ours == pytest.approx(total / n_hands, abs=0.035)


def test_time_limit_is_not_a_real_ending():
    env = CliffWalking(max_steps=3)
    env.reset()
    endings = [env.step(0)[2:] for _ in range(3)]
    assert endings == [(False, False), (False, False), (False, True)]
