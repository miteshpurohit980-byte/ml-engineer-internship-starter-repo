"""A two-layer MLP in NumPy: ReLU hidden layer, softmax output, cross-entropy, hand-written backprop."""

import numpy as np


def init_params(n_in, n_hidden, n_out, seed=0):
    rng = np.random.default_rng(seed)
    return {
        "W1": rng.normal(0, np.sqrt(2 / n_in), (n_in, n_hidden)),  # He scaling suits ReLU
        "b1": np.zeros(n_hidden),
        "W2": rng.normal(0, np.sqrt(2 / n_hidden), (n_hidden, n_out)),
        "b2": np.zeros(n_out),
    }


def forward(p, x):
    z1 = x @ p["W1"] + p["b1"]
    a1 = np.maximum(z1, 0)  # ReLU
    logits = a1 @ p["W2"] + p["b2"]
    e = np.exp(logits - logits.max(axis=1, keepdims=True))  # subtract the max so exp cannot overflow
    return z1, a1, e / e.sum(axis=1, keepdims=True)


def loss_fn(p, x, y):
    probs = forward(p, x)[2]
    return -np.log(probs[np.arange(len(y)), y]).mean()  # mean cross-entropy


def gradients(p, x, y):
    z1, a1, probs = forward(p, x)
    d_logits = probs.copy()
    d_logits[np.arange(len(y)), y] -= 1  # softmax plus cross-entropy: probs minus one-hot
    d_logits /= len(y)
    d_a1 = d_logits @ p["W2"].T
    d_z1 = d_a1 * (z1 > 0)  # ReLU passes the gradient only where its input was positive
    return {"W1": x.T @ d_z1, "b1": d_z1.sum(axis=0), "W2": a1.T @ d_logits, "b2": d_logits.sum(axis=0)}


def numerical_gradients(p, x, y, eps=1e-5):
    """Two-sided finite differences: (loss(w + eps) - loss(w - eps)) / (2 eps), one weight at a time."""
    out = {}
    for name, w in p.items():
        g = np.zeros_like(w)
        for i in np.ndindex(w.shape):
            old = w[i]
            w[i] = old + eps
            up = loss_fn(p, x, y)
            w[i] = old - eps
            down = loss_fn(p, x, y)
            w[i] = old
            g[i] = (up - down) / (2 * eps)
        out[name] = g
    return out


def gradient_check(p, x, y, eps=1e-5):
    """Relative error per tensor: |a - n| / (|a| + |n|) as a norm over the whole tensor."""
    a, n = gradients(p, x, y), numerical_gradients(p, x, y, eps)
    return {k: np.linalg.norm(a[k] - n[k]) / (np.linalg.norm(a[k]) + np.linalg.norm(n[k])) for k in p}


def adamw_step(p, g, state, lr, t, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01):
    """The same update as torch.optim.AdamW with its default settings."""
    for k in p:
        p[k] *= 1 - lr * weight_decay  # decoupled weight decay
        state["m"][k] = betas[0] * state["m"][k] + (1 - betas[0]) * g[k]
        state["v"][k] = betas[1] * state["v"][k] + (1 - betas[1]) * g[k] ** 2
        m_hat = state["m"][k] / (1 - betas[0] ** t)
        v_hat = state["v"][k] / (1 - betas[1] ** t)
        p[k] -= lr * m_hat / (np.sqrt(v_hat) + eps)


def train(p, x, y, lr=0.01, epochs=200):
    """Full-batch AdamW. Returns the loss before each step and one at the end."""
    state = {"m": {k: np.zeros_like(w) for k, w in p.items()}, "v": {k: np.zeros_like(w) for k, w in p.items()}}
    losses = []
    for t in range(1, epochs + 1):
        losses.append(loss_fn(p, x, y))
        adamw_step(p, gradients(p, x, y), state, lr, t)
    losses.append(loss_fn(p, x, y))
    return losses


def predict(p, x):
    return forward(p, x)[2].argmax(axis=1)


if __name__ == "__main__":
    x = np.array([[0.0, 0], [0, 1], [1, 0], [1, 1]])
    y = np.array([0, 1, 1, 0])  # XOR: no straight line separates the classes
    params = init_params(2, 8, 2, seed=0)
    losses = train(params, x, y, lr=0.05, epochs=500)
    print("loss", round(losses[0], 4), "->", round(losses[-1], 4), "| predictions", predict(params, x), "| targets", y)
