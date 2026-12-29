"""What a trained model must know about its training table, without the rows."""

import pandas as pd

from .label_codes import label_codes


class TableFacts:
    """The columns, their types and labels, and the number of rows. A saved model can hold it."""

    def __init__(self, table):
        self.columns = list(table.columns)
        self.dtypes = table.dtypes.to_dict()
        self.n_rows = len(table)
        # The sorted labels of each column that is not a number. New objects: a slice can keep all rows in memory.
        self.labels = {}
        for col in self.columns:
            if pd.api.types.is_bool_dtype(table[col]) or not pd.api.types.is_numeric_dtype(table[col]):
                labels = pd.Categorical(table[col].astype(object)).categories
                self.labels[col] = pd.Series(list(labels), dtype=table[col].dtype)

    def codes(self, series, col):
        """The numbers of a sampled column for a tensor. The samples are not numeric, so the numbers are label codes.

        A model can give a number back as text. It becomes a number again, as in the other rows.
        """
        if col in self.labels:
            return label_codes(series, self.labels[col])
        return pd.to_numeric(series, errors="coerce").to_numpy(dtype=float)
