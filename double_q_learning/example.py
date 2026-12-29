"""Run from the project root: python -m double_q_learning.example"""

import numpy as np

from double_q_learning.model import DoubleQLearning
from environments import CliffWalking, average_return


def main():
    env = CliffWalking()
    agent = DoubleQLearning(n_episodes=3000, epsilon=0.5).train(env)
    print("Learned route (cliff walking, the best possible return is -13)")
    print(env.show_policy(agent.act))
    print(
        f"  return without exploring:         {average_return(env, agent.act, 1):.1f}"
    )
    print(f"  last 100 episodes while learning: {np.mean(agent.returns[-100:]):.1f}")


if __name__ == "__main__":
    main()
