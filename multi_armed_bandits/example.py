"""Run from the project root: python -m multi_armed_bandits.example"""

import numpy as np

from multi_armed_bandits.model import (
    UCB,
    Bandit,
    EpsilonGreedy,
    RandomChoice,
    ThompsonSampling,
)


def main():
    win_rates = [0.2, 0.35, 0.5, 0.45, 0.3]
    print("Average regret after 2000 pulls, lower is better (5 arms, 50 runs)")
    for strategy in (RandomChoice, EpsilonGreedy, UCB, ThompsonSampling):
        regret = [
            strategy(seed=seed).play(Bandit(win_rates, seed=seed + 1000))
            for seed in range(50)
        ]
        print(f"  {strategy.__name__ + ':':18}{np.mean(regret):6.1f}")


if __name__ == "__main__":
    main()
