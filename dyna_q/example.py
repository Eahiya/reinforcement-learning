"""Run from the project root: python -m dyna_q.example"""

import numpy as np

from dyna_q.model import DynaQ
from environments import CliffWalking, average_return
from q_learning.model import QLearning


def main():
    env = CliffWalking()
    print("After only 50 episodes, average of 10 runs (cliff walking, best is -13)")
    for name, make in (
        ("Dyna-Q", lambda seed: DynaQ(n_episodes=50, seed=seed)),
        ("Q-learning", lambda seed: QLearning(n_episodes=50, seed=seed)),
    ):
        scores = [
            average_return(env, make(seed).train(env).act, 1) for seed in range(10)
        ]
        print(f"  {name + ':':12}{np.mean(scores):7.1f}")


if __name__ == "__main__":
    main()
