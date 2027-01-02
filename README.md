# Reinforcement Learning from Scratch

Fourteen classic reinforcement learning algorithms implemented in NumPy, from
simple bandits to PPO, including the environments they learn in.

In reinforcement learning nobody tells the agent the right answer. It tries
actions, receives rewards and works out for itself how to behave. The code is
written for learning: every model is short and starts with a plain explanation
of how it works.

This is the third part of a series:
[Supervised Learning](https://github.com/Eahiya/supervised-learning) ·
[Unsupervised Learning](https://github.com/Eahiya/unsupervised-learning) ·
**Reinforcement Learning** ·
[Deep Learning](https://github.com/Eahiya/deep-learning) ·
[Natural Language Processing](https://github.com/Eahiya/naturallanguage-processing) ·
[Computer Vision](https://github.com/Eahiya/computer-vision) ·
[Recommender Systems](https://github.com/Eahiya/recommender-systems) ·
[Time Series Forecasting](https://github.com/Eahiya/time-series-forecasting)

## Contents

- [Getting started](#getting-started)
- [Usage](#usage)
- [Environments](#environments)
- [Algorithms](#algorithms)
- [Results](#results)
- [Project structure](#project-structure)
- [Testing](#testing)
- [Limitations](#limitations)
- [License](#license)

## Getting started

You need Python 3 and pip. The project was developed with Python 3.13 and
NumPy 2.6.

```bash
git clone https://github.com/Eahiya/reinforcement-learning.git
cd reinforcement-learning
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

The agents and environments need only NumPy. Gymnasium and pytest are used by
the tests.

## Usage

Run all commands from the project root.

Run one algorithm's example, replacing the folder name as needed:

```bash
python -m q_learning.example
```

Run every example, which takes about 40 seconds:

```bash
python run_all.py
```

Use an agent in your own code:

```python
from environments import CliffWalking, average_return
from q_learning.model import QLearning

env = CliffWalking()
agent = QLearning(n_episodes=500).train(env)

print(env.show_policy(agent.act))
print("Return:", average_return(env, agent.act, n_episodes=1))
```

Agents that learn from experience have `train(env)`. Value iteration and policy
iteration have `solve(env)`, because they compute the answer from the known
rules. Both kinds then choose actions with `act(state)`. The bandit strategies
use `play(bandit)`.

## Environments

| Environment | Goal | Good result | Random play |
|---|---|---|---:|
| Bandit | Find the best of several slot machines | Low regret | |
| `CliffWalking` | Reach the goal without falling off the cliff | -13 (optimal) | |
| `FrozenLake` | Cross slippery ice without falling in | 0.83 success rate (optimal) | 0.01 |
| `Blackjack` | Beat the dealer without going over 21 | About -0.05 per hand | -0.40 |
| `CartPole` | Keep a pole balanced for up to 500 steps | 500 (maximum) | 23 |

All except the bandit are in [environments.py](environments.py) and follow the
rules of their Gymnasium counterparts.

## Algorithms

They are listed in a sensible order for learning.

### Exploration

| Algorithm | Idea |
|---|---|
| [Multi-armed bandits](multi_armed_bandits/model.py) | Balance trying new options with using the best one: epsilon-greedy, UCB and Thompson sampling |

### Planning with known rules

| Algorithm | Idea |
|---|---|
| [Value iteration](value_iteration/model.py) | Improve the value of every state until nothing changes |
| [Policy iteration](policy_iteration/model.py) | Alternate between judging a policy and improving it |

### Learning a table of action values

| Algorithm | Learns from | On or off policy |
|---|---|---|
| [Monte Carlo](monte_carlo/model.py) | The result of whole episodes | On |
| [SARSA](sarsa/model.py) | The next action actually taken | On |
| [Expected SARSA](expected_sarsa/model.py) | The average over possible next actions | On |
| [N-step SARSA](n_step_sarsa/model.py) | Several real rewards, then an estimate | On |
| [Q-learning](q_learning/model.py) | The best possible next action | Off |
| [Double Q-learning](double_q_learning/model.py) | Two tables that check each other | Off |
| [Dyna-Q](dyna_q/model.py) | Real steps plus replayed ones from memory | Off |

On-policy methods learn the value of how they actually behave, exploration
included. Off-policy methods learn about the best behaviour while acting
differently.

### Learning with neural networks

| Algorithm | Idea |
|---|---|
| [DQN](dqn/model.py) | Q-learning with a network, a replay buffer and a target network |
| [REINFORCE](reinforce/model.py) | Make actions that led to high returns more likely |
| [Actor-critic](actor_critic/model.py) | One network acts while another judges the result |
| [PPO](ppo/model.py) | Actor-critic that reuses data but limits each policy change |

## Results

Unless noted otherwise, these are the results printed by `python run_all.py`.

### Bandits

Regret is the number of wins lost by not always using the best of 5 arms, over
2000 pulls and averaged over 50 runs. Lower is better.

| Strategy | Regret |
|---|---:|
| Thompson sampling | 34.8 |
| Epsilon-greedy | 71.3 |
| UCB | 113.4 |
| Random choice | 280.4 |

### Cliff walking

The return of the learned route, where -13 is optimal. The agents had different
training settings, so this is not a ranking.

| Algorithm | Episodes | Return |
|---|---:|---:|
| Q-learning | 500 | -13 |
| Double Q-learning | 3000 | -13 |
| Dyna-Q | 50 | -13 |
| SARSA | 2000 | -15 |
| Expected SARSA | 500 | -15 |
| N-step SARSA | 2000 | -17 |

The SARSA family scores lower on purpose. These agents know they sometimes make
a random move, so they keep a safe distance from the edge.

Dyna-Q's replayed experience pays off early: after 50 episodes it averages
-13 over 10 runs, while plain Q-learning averages -408.

### Frozen lake and blackjack

| Algorithm | Environment | Learned | Random |
|---|---|---:|---:|
| Value iteration | Frozen lake (success rate) | 0.829 | 0.014 |
| Policy iteration | Frozen lake (success rate) | 0.829 | 0.014 |
| Monte Carlo | Blackjack (average win per hand) | -0.049 | -0.396 |

Blackjack favours the dealer, so even excellent play loses slightly.

### Cart-pole

Each agent was trained with 5 different random seeds. Training stops early once
the last 20 episodes average 475 steps.

| Algorithm | Average score after training (range over seeds) | Practice steps used |
|---|---:|---:|
| PPO | 500 | 16,000 to 25,000 |
| DQN | 500 | 30,000 to 70,000 |
| Actor-critic | 498 to 500 | 59,000 to 69,000 |
| REINFORCE | 497 to 500 | 61,000 to 110,000 |

These numbers come from separate runs with seeds 0 to 4. The example files use
seed 0 only.

## Project structure

```text
reinforcement-learning/
├── q_learning/             One folder per algorithm, all laid out like this
│   ├── model.py            The algorithm, with a short explanation at the top
│   └── example.py          Trains it and prints the results
├── ...
├── environments.py         The worlds the agents learn in
├── tabular.py              Shared base for agents that use a table
├── networks.py             Small neural network shared by the deep agents
├── tests/
│   ├── test_environments.py
│   └── test_agents.py
├── run_all.py              Runs every example
└── requirements.txt
```

## Testing

```bash
python -m pytest
```

The full suite takes about 40 seconds, mostly for training DQN. It checks that:

- the grid worlds' rules and the cart-pole physics match Gymnasium's, and
  blackjack has the same odds
- tabular agents find the optimal or a safe route, over several random seeds
- value iteration and policy iteration agree with each other
- the deep agents learn to balance the pole
- the network and PPO gradients match numerical estimates

## Limitations

- The code favours clarity over speed. Use a library such as Stable-Baselines3
  for serious work.
- Actions must be discrete, and the neural networks run on the CPU.
- Reinforcement learning is sensitive to settings and random seeds. The defaults
  are tuned for these small environments and will need adjusting for others.

## License

Released under the [MIT License](LICENSE).
