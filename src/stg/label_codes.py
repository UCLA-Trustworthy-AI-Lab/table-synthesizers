"""The number of each category label in a tensor sample."""

import pandas as pd


def label_codes(series, training):
    """The position of each label in the sorted labels of ``training``. A missing value gets -1.

    The codes must not come from ``series``: if a label is not in the sampled rows, the codes of
    the other labels change. A label that is not in ``training`` gets a code after the known ones.
    """
    if isinstance(series.dtype, pd.CategoricalDtype) and series.dtype == training.dtype:
        return series.cat.codes.to_numpy()   # the column has its own order of the labels
    known = list(pd.Categorical(training.astype(object)).categories)
    # Some models give a label back as text, for example "7" for 7.
    code = {**{str(label): i for i, label in enumerate(known)}, **{label: i for i, label in enumerate(known)}}
    sampled = pd.Categorical(series.astype(object))
    new = [label for label in sampled.categories if label not in code]
    code.update({label: len(known) + i for i, label in enumerate(new)})
    lookup = [code[label] for label in sampled.categories] + [-1]   # the last one is for a missing value
    return pd.Index(lookup).to_numpy()[sampled.codes]
