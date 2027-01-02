"""Open a model file without running code that is in it (#60).

A model file is a pickle, and a pickle can call any function when it is opened. ``load``
opens a file with ``weights_only=True`` and a short list of known classes. A model that
lists its classes in ``file_classes`` gets this protection. The other models keep objects
of other libraries, so their files cannot be checked: ``load`` gives a warning.
STG_TRUST_MODEL_FILES=1 turns the protection off, for a file that you made.
"""

import logging
import os
import pickle

import numpy as np
import torch

logger = logging.getLogger(__name__)


def _numpy_classes():
    try:
        from numpy._core import multiarray
    except ImportError:   # NumPy 1
        from numpy.core import multiarray
    out = [np.ndarray, np.dtype]
    out += [c for c in vars(np.dtypes).values() if isinstance(c, type) and issubclass(c, np.dtype)]
    # NumPy 1 and NumPy 2 write a different module name for the same function.
    for function in (multiarray._reconstruct, multiarray.scalar):
        out += [(function, f"{module}.multiarray.{function.__name__}") for module in ("numpy.core", "numpy._core")]
    return out


def pandas_classes():
    """The parts of the labels and the type of a column. A type only describes a column."""
    import pandas as pd
    from pandas._libs.arrays import __pyx_unpickle_NDArrayBacked as unpickle_array
    from pandas.core.dtypes.base import _registry
    from pandas.core.indexes.base import _new_Index

    # The type of the labels is a string type, also if the column is a category.
    return [pd.Index, _new_Index, *_registry.dtypes, pd.arrays.StringArray, unpickle_array,
            (pd.NA, "pandas._libs.missing.NA"), (pd.NA, "pandas.NA")]   # pandas 2 and pandas 3


def read_part(path):
    """A file that becomes a part of a model file. torch.save needs 50% more space for bytes than for a tensor."""
    with open(path, "rb") as f:
        return torch.frombuffer(bytearray(f.read()), dtype=torch.uint8)


def write_part(part, path):
    """Write a part as a file again. An earlier version kept a part as bytes."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        f.write(part if isinstance(part, bytes) else part.cpu().numpy().tobytes())


def load(source, classes=None):
    """The content of a model file. ``source`` can also be the content itself.

    ``classes`` is a function that returns the classes that the file can hold. With None,
    the file can run code.
    """
    if isinstance(source, dict):
        return source
    trusted = os.environ.get("STG_TRUST_MODEL_FILES") == "1"
    if classes is None or trusted:
        logger.warning("The file %s can run code when it is opened. Open only files that you made.", source)
        return torch.load(source, map_location="cpu", weights_only=False)
    with torch.serialization.safe_globals([*_numpy_classes(), *classes()]):
        try:
            return torch.load(source, map_location="cpu", weights_only=True)
        except pickle.UnpicklingError as error:
            blocked = torch.serialization.get_unsafe_globals_in_checkpoint(source)
            raise ValueError(
                f"The model file {source} was not opened, because it can run code. It holds {blocked or 'unknown data'}, "
                "which is not in the list of this model. If you made the file, set STG_TRUST_MODEL_FILES=1.") from error
