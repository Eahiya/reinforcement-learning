"""Run from the project root: python -m policy_iteration.example"""

from environments import FrozenLake, average_return, random_policy
from policy_iteration.model import PolicyIteration


def main():
    env = FrozenLake()
    agent = PolicyIteration(discount=0.99).solve(env)
    print(f"Solved in {agent.rounds} rounds. Best move in each cell (frozen lake):")
    print(env.show_policy(agent.act))
    print("Success rate over 5000 episodes")
    print(f"  solution: {average_return(FrozenLake(seed=1), agent.act, 5000):.3f}")
    random = average_return(FrozenLake(seed=1), random_policy(env), 5000)
    print(f"  random:   {random:.3f}")


if __name__ == "__main__":
    main()
