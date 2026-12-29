"""Run from the project root: python -m actor_critic.example"""

from actor_critic.model import ActorCritic
from environments import CartPole, average_return, random_policy


def main():
    agent = ActorCritic().train(CartPole())
    print("Average steps balanced over 100 episodes (cart-pole, the maximum is 500)")
    print(f"  trained: {average_return(CartPole(seed=1), agent.act):.1f}")
    random = average_return(CartPole(seed=1), random_policy(CartPole()))
    print(f"  random:  {random:.1f}")
    print(f"  steps of practice used: {sum(agent.returns):.0f}")


if __name__ == "__main__":
    main()
