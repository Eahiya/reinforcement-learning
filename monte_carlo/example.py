"""Run from the project root: python -m monte_carlo.example"""

from environments import Blackjack, average_return, random_policy
from monte_carlo.model import MonteCarlo


def main():
    agent = MonteCarlo(n_episodes=150000).train(Blackjack())
    print("Average win per hand over 100000 hands (blackjack)")
    print(f"  learned: {average_return(Blackjack(seed=1), agent.act, 100000):.3f}")
    random = average_return(Blackjack(seed=1), random_policy(Blackjack()), 100000)
    print(f"  random:  {random:.3f}")

    print("Learned strategy without a usable ace (S = stick, H = hit)")
    print("  dealer   A 2 3 4 5 6 7 8 9 10")
    for total in range(20, 10, -1):
        actions = [
            agent.act(Blackjack.encode(total, card, False)) for card in range(1, 11)
        ]
        print(f"  have {total}  " + " ".join("SH"[action] for action in actions))


if __name__ == "__main__":
    main()
