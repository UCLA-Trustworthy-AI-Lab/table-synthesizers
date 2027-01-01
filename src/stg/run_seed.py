"""The seed of one main.py run.

Without a seed, several models use a fixed one, so each run gives the same rows. Here each run
gets a new seed, and manifest.json records it. Put it in config.json as "seed" to use it again.
"""

import inspect
import secrets

from .tableSynthesizer import DEFAULT_MODELS

# The noise of these models protects the training rows. A person who knows the seed can remove it.
PRIVATE_MODELS = ("AIM", "PATECTGAN", "DPCART")
KEYS = ("random_state", "seed")   # the first one wins, as in the models that read both


def _takes_random_state(model):
    kind = DEFAULT_MODELS.get(model)
    return kind is not None and ("random_state" in getattr(kind, "_SYNTHCITY_PARAMS", ())
                                 or "random_state" in inspect.signature(kind.__init__).parameters)


def settings(model, config):
    """(a copy of config with the seed, the seed to record). The seed is None if nobody knows it."""
    given = {key: config[key] for key in KEYS if config.get(key) is not None}
    for key, value in given.items():
        if type(value) is not int or not 0 <= value < 2**32:   # NumPy takes no larger seed
            raise ValueError(f"{key} in the config file must be a whole number from 0 to {2**32 - 1}, not {value!r}.")
    if model == "AIM":   # a seed has no effect on its training
        return dict(config), None
    takes = _takes_random_state(model)
    if model in PRIVATE_MODELS:
        return dict(config), given.get("random_state", given.get("seed")) if takes else given.get("seed")
    seed = next(iter(given.values()), None)
    if seed is None:
        seed = secrets.randbelow(2**31)   # some libraries take only a signed 32-bit number
    filled = {"seed": seed, **({"random_state": seed} if takes else {})}
    return {**config, **filled, **given}, seed
