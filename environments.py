"""The worlds the agents learn in.

Every environment works the same way:
  state = env.reset()
  state, reward, terminated, truncated = env.step(action)
"terminated" means the episode really ended (goal reached, pole fell).
"truncated" means only that time ran out, so future reward was still possible.
"""

import numpy as np


class GridWorld:
    """A grid whose full rules are known, stored as two arrays.

    probabilities[s, a, t]: chance that action a in state s leads to state t
    rewards[s, a, t]:       reward for that move
    Terminal states have no outgoing moves, so their probabilities are zero.
    """

    ACTIONS = ((-1, 0), (0, 1), (1, 0), (0, -1))  # up, right, down, left
    ARROWS = "^>v<"

    def __init__(self, layout, max_steps=1000, seed=0):
        self.layout = layout
        self.n_rows, self.n_cols = len(layout), len(layout[0])
        self.cells = "".join(layout)
        self.n_states, self.n_actions = len(self.cells), 4
        self.start = self.cells.index("S")
        self.max_steps = max_steps
        self.rng = np.random.default_rng(seed)
        shape = (self.n_states, self.n_actions, self.n_states)
        self.probabilities, self.rewards = np.zeros(shape), np.zeros(shape)

    def _neighbour(self, state, action):
        """The cell one move away; walking into a wall changes nothing."""
        row, col = divmod(state, self.n_cols)
        d_row, d_col = self.ACTIONS[action]
        row = min(max(row + d_row, 0), self.n_rows - 1)
        col = min(max(col + d_col, 0), self.n_cols - 1)
        return row * self.n_cols + col

    def is_terminal(self, state):
        return self.cells[state] in self.terminal_cells

    def reset(self):
        self.state, self.steps = self.start, 0
        return self.state

    def step(self, action):
        chances = self.probabilities[self.state, action].cumsum()
        pick = self.rng.random() * chances[-1]
        target = int(np.searchsorted(chances, pick, side="right"))
        reward = self.rewards[self.state, action, target]
        self.state, self.steps = target, self.steps + 1
        terminated = self.is_terminal(target)
        return target, reward, terminated, self.steps >= self.max_steps

    def show_policy(self, policy):
        """Draw the policy as arrows; special cells keep their letter."""
        symbols = [
            cell if cell in "CHG" else self.ARROWS[policy(state)]
            for state, cell in enumerate(self.cells)
        ]
        rows = np.array(symbols).reshape(self.n_rows, self.n_cols)
        return "\n".join(" ".join(row) for row in rows)


class CliffWalking(GridWorld):
    """Walk from S to G. Each step costs 1; the cliff C costs 100 and resets.

    The shortest path runs along the cliff edge and has a return of -13.
    """

    terminal_cells = "G"

    def __init__(self, max_steps=1000, seed=0):
        layout = ["." * 12, "." * 12, "." * 12, "S" + "C" * 10 + "G"]
        super().__init__(layout, max_steps, seed)
        for state in range(self.n_states):
            if self.is_terminal(state):
                continue
            for action in range(self.n_actions):
                target = self._neighbour(state, action)
                fell = self.cells[target] == "C"
                target = self.start if fell else target
                self.probabilities[state, action, target] = 1
                self.rewards[state, action, target] = -100 if fell else -1


class FrozenLake(GridWorld):
    """Cross slippery ice from S to G without falling into a hole H.

    Only a third of moves go the intended way; the rest slip to either side.
    Reaching G gives a reward of 1, so the average return is the success rate.
    """

    terminal_cells = "HG"

    def __init__(self, max_steps=1000, seed=0):
        super().__init__(["SFFF", "FHFH", "FFFH", "HFFG"], max_steps, seed)
        for state in range(self.n_states):
            if self.is_terminal(state):
                continue
            for action in range(self.n_actions):
                for slip in (-1, 0, 1):
                    target = self._neighbour(state, (action + slip) % 4)
                    self.probabilities[state, action, target] += 1 / 3
                    if self.cells[target] == "G":
                        self.rewards[state, action, target] = 1


class Blackjack:
    """Get closer to 21 than the dealer without going over.

    Action 0 sticks and action 1 takes a card. The dealer draws until reaching
    17. Winning pays 1, a draw 0 and losing -1. Cards come from an endless
    deck, and an ace counts as 11 whenever that is safe.
    """

    n_states, n_actions = 22 * 11 * 2, 2

    def __init__(self, seed=0):
        self.rng = np.random.default_rng(seed)

    def _draw(self):
        return min(int(self.rng.integers(1, 14)), 10)  # face cards count as 10

    @staticmethod
    def _score(hand):
        """The best total, and whether an ace counts as 11."""
        usable_ace = 1 in hand and sum(hand) + 10 <= 21
        return sum(hand) + 10 * usable_ace, usable_ace

    @staticmethod
    def encode(total, dealer_card, usable_ace):
        """Combine what the player can see into one state number."""
        return (total * 11 + dealer_card) * 2 + int(usable_ace)

    def _state(self):
        total, usable_ace = self._score(self.player)
        # The state after going bust is never used, so any valid number will do.
        return self.encode(min(total, 21), self.dealer[0], usable_ace)

    def reset(self):
        self.player = [self._draw(), self._draw()]
        self.dealer = [self._draw(), self._draw()]
        return self._state()

    def step(self, action):
        if action == 1:
            self.player.append(self._draw())
            bust = self._score(self.player)[0] > 21
            return self._state(), -1.0 if bust else 0.0, bust, False
        while self._score(self.dealer)[0] < 17:
            self.dealer.append(self._draw())
        player, dealer = self._score(self.player)[0], self._score(self.dealer)[0]
        reward = 1.0 if dealer > 21 else float(np.sign(player - dealer))
        return self._state(), reward, True, False


class CartPole:
    """Balance a pole on a cart by pushing left (0) or right (1).

    The state is four numbers: cart position and speed, pole angle and speed.
    Every step earns 1, up to a maximum of 500. The physics are the same as
    in Gymnasium's CartPole-v1.
    """

    n_features, n_actions = 4, 2

    def __init__(self, max_steps=500, seed=0):
        self.max_steps = max_steps
        self.rng = np.random.default_rng(seed)

    def reset(self):
        self.state, self.steps = self.rng.uniform(-0.05, 0.05, 4), 0
        return self.state

    def step(self, action):
        gravity, cart_mass, pole_mass, half_length = 9.8, 1.0, 0.1, 0.5
        force, dt = (10.0 if action == 1 else -10.0), 0.02
        total_mass = cart_mass + pole_mass

        x, speed, angle, spin = self.state
        cos, sin = np.cos(angle), np.sin(angle)
        push = (force + pole_mass * half_length * spin**2 * sin) / total_mass
        spin_change = (gravity * sin - cos * push) / (
            half_length * (4 / 3 - pole_mass * cos**2 / total_mass)
        )
        speed_change = push - pole_mass * half_length * spin_change * cos / total_mass

        self.state = np.array(
            [
                x + dt * speed,
                speed + dt * speed_change,
                angle + dt * spin,
                spin + dt * spin_change,
            ]
        )
        self.steps += 1
        fell = abs(self.state[0]) > 2.4 or abs(self.state[2]) > np.radians(12)
        return self.state, 1.0, bool(fell), self.steps >= self.max_steps


def average_return(env, policy, n_episodes=100):
    """Average total reward per episode when following a policy."""
    total = 0.0
    for _ in range(n_episodes):
        state, done = env.reset(), False
        while not done:
            state, reward, terminated, truncated = env.step(policy(state))
            total += reward
            done = terminated or truncated
    return total / n_episodes


def random_policy(env, seed=0):
    """A policy that ignores the state; a useful baseline."""
    rng = np.random.default_rng(seed)
    return lambda state: int(rng.integers(env.n_actions))
