import numpy as np
import pandas as pd
import random
from typing import List, Dict, Optional
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.metrics import mutual_info_score

# The generator samples real values from a leaf. A leaf with one row gives back that row.
MIN_SAMPLES_LEAF = 10


def default_leaf(n_rows: int) -> int:
    """5% of the rows, from 10 to 30.

    If only one column is free in a leaf of k rows, about 1 of k samples is a real row. So a larger
    leaf gives fewer copies. In a small table, a large leaf removes the relations between the columns.
    """
    return min(max(n_rows // 20, MIN_SAMPLES_LEAF), 30)


def id_columns(table: pd.DataFrame) -> List[str]:
    """The columns that can identify a row: text or whole numbers, with 95% or more different values."""
    found = []
    for col in table.columns:
        values = table[col].dropna()
        if len(values) < 20 or values.nunique() < 0.95 * len(values):
            continue
        if not pd.api.types.is_numeric_dtype(values) or (values % 1 == 0).all():
            found.append(col)
    return found


def copy_rate(model: dict, table: pd.DataFrame, random_state: Optional[int] = None) -> float:
    """The share of up to 1,000 samples that are equal to a training row that occurs only once."""
    states = random.getstate(), np.random.get_state()
    try:
        samples = sample_cart(model, min(len(table), 1000), random_state)
    finally:
        random.setstate(states[0])
        np.random.set_state(states[1])
    once = table.astype(float).drop_duplicates(keep=False)
    rows = set(once.itertuples(index=False, name=None))
    return float(np.mean([row in rows for row in samples.astype(float).itertuples(index=False, name=None)]))

# ---------- helpers: ordering & stochastic leaf sampling ----------

def _discretize_for_mi(s: pd.Series, n_bins: int = 10) -> pd.Series:
    """Discretize a numeric series into quantile bins for MI ordering."""
    x = s.values
    # If already integer-like, return as int
    if pd.api.types.is_integer_dtype(s):
        return s.astype(int)
    # If categorical/string data, encode it
    if not pd.api.types.is_numeric_dtype(s) or s.nunique() < n_bins:
        # Encode categorical as integers
        categories = pd.Categorical(s)
        return pd.Series(categories.codes, index=s.index)
    # Quantile binning for continuous data
    qs = np.linspace(0, 1, n_bins + 1)
    edges = np.unique(np.quantile(x, qs))
    if len(edges) <= 2:
        # nearly constant; just zeros
        return pd.Series(np.zeros_like(x, dtype=int), index=s.index)
    return pd.Series(np.digitize(x, edges[1:-1], right=True), index=s.index)

def _greedy_dependency_order(df: pd.DataFrame) -> List[str]:
    """
    Cheap heuristic: build an order by expanding from the column with
    highest total pairwise MI (on discretized copies), then repeatedly
    adding the column with max MI to the already selected set.
    """
    # Discretized copy for MI only
    disc = pd.DataFrame({c: _discretize_for_mi(df[c]) for c in df.columns})
    cols = list(df.columns)
    # Precompute pairwise MI
    mi = {c: {} for c in cols}
    for i, a in enumerate(cols):
        for b in cols[i+1:]:
            m = mutual_info_score(disc[a], disc[b])
            mi[a][b] = mi[b][a] = m
    # seed = column with largest total MI
    seed = max(cols, key=lambda c: sum(mi[c].values()) if mi[c] else 0.0)
    order = [seed]
    remaining = set(cols) - {seed}
    while remaining:
        # pick the column with highest MI to any selected column
        best = max(remaining, key=lambda c: max((mi[c].get(p, 0.0) for p in order), default=0.0))
        order.append(best)
        remaining.remove(best)
    return order

def _leaf_indices(estimator, X: np.ndarray) -> np.ndarray:
    # sklearn exposes apply() to return leaf index per sample
    return estimator.apply(X)

# ---------- main synthesizer (no DP) ----------

def fit_cart(
    df_encoded: pd.DataFrame,
    numeric_cols: List[str],
    random_state: Optional[int] = None,
    max_depth: Optional[int] = None,
    min_samples_leaf: int = MIN_SAMPLES_LEAF,
) -> dict:
    """
    Learn a dependency order of the columns, and one tree for each column that
    predicts it from the previous columns. No DP in this version.

    The result does not contain the rows. The stored values are sorted: in the
    order of the rows, the trees would show which values belong together.
    """
    order = _greedy_dependency_order(df_encoded)
    first = df_encoded[order[0]].sort_values().values
    trees: Dict[str, object] = {}
    leaf_values: Dict[str, Dict[int, np.ndarray]] = {}   # for numeric columns: leaf -> its training values

    for idx, col in enumerate(order[1:], start=1):
        X = df_encoded[order[:idx]].values
        numeric = col in numeric_cols
        y = df_encoded[col].values.astype(float if numeric else int)
        tree = (DecisionTreeRegressor if numeric else DecisionTreeClassifier)(
            random_state=random_state,
            max_depth=max_depth,
            min_samples_split=2,
            min_samples_leaf=min_samples_leaf,
        )
        tree.fit(X, y)
        trees[col] = tree
        if numeric:
            leaves = _leaf_indices(tree, X)
            leaf_values[col] = {int(leaf): np.sort(y[leaves == leaf]) for leaf in np.unique(leaves)}

    return {"columns": list(df_encoded.columns), "order": order, "first": first,
            "trees": trees, "leaf_values": leaf_values}


def sample_cart(model: dict, n_rows: int, random_state: Optional[int] = None) -> pd.DataFrame:
    """Sample the first column from its values, and each other column from the leaves of its tree."""
    if random_state is not None:
        random.seed(random_state)
        np.random.seed(random_state)

    order = model["order"]
    synth = pd.DataFrame(index=range(n_rows), columns=model["columns"])
    synth[order[0]] = np.random.choice(model["first"], size=n_rows, replace=True)

    for idx, col in enumerate(order[1:], start=1):
        X = synth[order[:idx]].values
        tree = model["trees"][col]
        if col in model["leaf_values"]:
            values = model["leaf_values"][col]
            synth[col] = np.array([np.random.choice(values[int(leaf)]) for leaf in _leaf_indices(tree, X)], dtype=float)
        else:
            synth[col] = [int(np.random.choice(tree.classes_, p=p / p.sum())) for p in tree.predict_proba(X)]

    return synth
