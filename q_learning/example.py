"""Run from the project root: python -m q_learning.example"""

import numpy as np

from environments import CliffWalking, average_return
from q_learning.model import QLearning


def main():
    env = CliffWalking()
    agent = QLearning(n_episodes=500).train(env)
    print("Learned route (cliff walking, the best possible return is -13)")
    print(env.show_policy(agent.act))
    print(
        f"  return without exploring:         {average_return(env, agent.act, 1):.1f}"
    )
    print(f"  last 100 episodes while learning: {np.mean(agent.returns[-100:]):.1f}")


if __name__ == "__main__":
    main()
