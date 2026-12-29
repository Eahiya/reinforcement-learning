"""A small neural network shared by the deep reinforcement learning agents."""

import numpy as np


class Network:
    """Fully connected layers with tanh in between, trained with Adam."""

    def __init__(self, sizes, learning_rate=0.001, seed=0):
        rng = np.random.default_rng(seed)
        self.learning_rate = learning_rate
        self.weights = [
            rng.normal(0, 1 / np.sqrt(a), (a, b)) for a, b in zip(sizes, sizes[1:])
        ]
        # Small final weights: start without a strong preference.
        self.weights[-1] *= 0.01
        self.biases = [np.zeros(b) for b in sizes[1:]]
        self.params = self.weights + self.biases
        self.means = [np.zeros_like(p) for p in self.params]
        self.squares = [np.zeros_like(p) for p in self.params]
        self.steps = 0

    def _layers(self, X):
        outputs = [X]
        for i, (W, b) in enumerate(zip(self.weights, self.biases)):
            X = X @ W + b
            if i < len(self.weights) - 1:
                X = np.tanh(X)
            outputs.append(X)
        return outputs

    def predict(self, X):
        return self._layers(X)[-1]

    def gradients(self, X, output_gradient):
        """Backpropagate the loss gradient at the output to every parameter."""
        outputs = self._layers(X)
        n_layers = len(self.weights)
        weight_grads, bias_grads = [None] * n_layers, [None] * n_layers
        delta = output_gradient
        for i in reversed(range(n_layers)):
            weight_grads[i] = outputs[i].T @ delta
            bias_grads[i] = delta.sum(axis=0)
            # The slope of tanh is 1 - tanh^2.
            delta = (delta @ self.weights[i].T) * (1 - outputs[i] ** 2)
        return weight_grads + bias_grads

    def train(self, X, output_gradient):
        """One Adam step that lowers the loss."""
        self.steps += 1
        grads = self.gradients(X, output_gradient)
        for p, g, m, s in zip(self.params, grads, self.means, self.squares):
            m += 0.1 * (g - m)
            s += 0.001 * (g**2 - s)
            m_hat = m / (1 - 0.9**self.steps)
            s_hat = s / (1 - 0.999**self.steps)
            p -= self.learning_rate * m_hat / (np.sqrt(s_hat) + 1e-8)

    def move_towards(self, other, fraction):
        """Shift every parameter part of the way to another network's."""
        for mine, theirs in zip(self.params, other.params):
            mine += fraction * (theirs - mine)


def softmax(scores):
    exp = np.exp(scores - scores.max(axis=-1, keepdims=True))
    return exp / exp.sum(axis=-1, keepdims=True)


class PolicyAgent:
    """Base for agents whose network outputs action probabilities directly."""

    def sample(self, state):
        """Pick an action at random, following the policy's probabilities."""
        p = softmax(self.policy.predict(state))
        return min(int(np.searchsorted(p.cumsum(), self.rng.random())), len(p) - 1)

    def act(self, state):
        """The most likely action."""
        return int(self.policy.predict(state).argmax())


def is_solved(returns, target, window=20):
    """True once the average of the latest episodes reaches the target."""
    return len(returns) >= window and np.mean(returns[-window:]) >= target
