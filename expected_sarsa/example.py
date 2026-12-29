"""Run from the project root: python -m expected_sarsa.example"""

import numpy as np

from environments import CliffWalking, average_return
from expected_sarsa.model import ExpectedSARSA


def main():
    env = CliffWalking()
    agent = ExpectedSARSA(n_episodes=500).train(env)
    print("Learned route (cliff walking, the best possible return is -13)")
    print(env.show_policy(agent.act))
    print(
        f"  return without exploring:         {average_return(env, agent.act, 1):.1f}"
    )
    print(f"  last 100 episodes while learning: {np.mean(agent.returns[-100:]):.1f}")


if __name__ == "__main__":
    main()
