"""One example per call. Training supplies the batch axis with vmap."""

import equinox as eqx
import jax
import jax.numpy as jnp


def patches(image):
    return image.reshape(3, 4, 4, 4, 4).mean(axis=(2, 4)).ravel()


class Classifier(eqx.Module):
    features: eqx.nn.Linear
    head: eqx.nn.Linear

    def __init__(self):
        a, b = jax.random.split(jax.random.key(42))
        self.features = eqx.nn.Linear(48, 16, key=a)
        self.head = eqx.nn.Linear(16, 4, key=b)

    def __call__(self, image, *, key=None):
        return self.head(jnp.tanh(self.features(patches(image))))


def unit(x):
    return x * jax.lax.rsqrt(jnp.sum(x * x) + 1e-8)


class Towers(eqx.Module):
    visual: eqx.nn.Linear
    text: eqx.nn.Linear

    def __init__(self):
        a, b = jax.random.split(jax.random.key(42))
        self.visual = eqx.nn.Linear(48, 16, key=a)
        self.text = eqx.nn.Linear(16, 16, key=b)

    def __call__(self, image, tokens, mask):
        words = jax.nn.one_hot(tokens, 16) * mask[:, None]
        return unit(self.visual(patches(image))), unit(self.text(words.sum(0)))
