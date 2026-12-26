"""Decision trees with differential privacy, for synthetic tables (#122).

Guarantee
---------
fit() is epsilon-differentially private for tables that differ by one added or
removed row, with epsilon = (number of columns) * epsilon_per_tree. The model
stores only the output of the noisy steps below, so sampling is post-processing
and costs nothing.

Why it holds. The columns are modelled in table order, and column j uses only the
columns before it. Column j reads the data in at most three steps, and the budgets
of the steps add up to epsilon_per_tree:

1. Range of a numeric column, if the caller does not give it. Two histograms,
   which share the budget of this step. One row changes one count by 1, and each
   count gets geometric noise.
2. Splits. Each tree level selects one split for each node with the exponential
   mechanism. The nodes of a level have no common rows, so a level costs its budget
   once. The score of a split has sensitivity 2 (see _split_scores).
3. Leaves. One row changes one count in one leaf by 1. Each count gets geometric noise.

The depth of a tree depends only on settings and on noisy counts.

Assumptions. These facts are public, and the guarantee does not cover them: the
names, order and types of the columns, which columns can have missing values, and
the categories of each categorical column. Errors and their text are not covered.
No privacy expert has reviewed this mechanism. The random numbers must stay secret, so
a known seed removes the protection. The random generator of NumPy is not a
cryptographic one, and the split selection uses floating-point numbers.
"""
import math
from dataclasses import dataclass
from typing import Any, List, Optional, Union

import numpy as np

N_BINS = 16
MAX_DEPTH = 8           # for max_depth=None
MAX_SPLIT_CELLS = 256   # a column with more cells is never a split
SCORE_SENSITIVITY = 2.0
ROWS_PER_CELL = 3.0     # expected rows in each leaf cell, in units of the noise scale

RANGE_BINS = 16         # bins of equal width for the second step of private_range()

# Fixed edges for the magnitude of a numeric column: 0, ..., 1/2, 1, 2, 4, ...
_POWERS = np.concatenate([[0.0], np.power(2.0, np.arange(-20, 64))])


def geometric_noise(epsilon: float, size, rng: np.random.Generator) -> np.ndarray:
    """Two-sided geometric noise: it makes a count with sensitivity 1 epsilon-DP."""
    p = -math.expm1(-epsilon)
    if p >= 1.0:  # epsilon so large that the noise is 0
        return np.zeros(size, dtype=np.int64)
    return rng.geometric(p, size) - rng.geometric(p, size)


def private_range(values: np.ndarray, epsilon: float, rng: np.random.Generator):
    """An epsilon-DP range that holds almost all the values.

    Each step reads one histogram. Its bins do not depend on the data, except through
    the noisy result of the first step.

    :return: (low, high, found). If found is False, the noise hides the values, and the range is a guess.
    """
    eps_size, eps_trim = 0.75 * epsilon, 0.25 * epsilon

    # Step 1: how large the values are, for each sign. One row is in one cell of `noisy`.
    size = len(_POWERS) - 1
    power = np.clip(np.searchsorted(_POWERS, np.abs(values), side="right") - 1, 0, size - 1)
    noisy = np.bincount(power + size * (values < 0), minlength=2 * size) + geometric_noise(eps_size, 2 * size, rng)
    noisy = noisy.reshape(2, size)
    # Noise alone passes the strict limit in fewer than 1 of a million columns. A wrong
    # cell can be far away and give absurd values. An error next to a clear cell is small.
    strict, weak = math.log(1e6 * noisy.size) / eps_size, math.log(100) / eps_size
    clear = np.flatnonzero((noisy > strict).any(axis=0))
    found = len(clear) > 0
    if found:
        top = int(clear[-1])
    elif noisy.max() > math.log(20 * noisy.size) / eps_size:
        top = int(np.argmax(noisy.max(axis=0)))  # probably correct
    else:
        top = int(np.searchsorted(_POWERS, 2.0))  # no information: [-4, 4], which fits z-scores
    while top < size - 1 and noisy[:, top + 1].max() > weak:
        top += 1
    limits = []
    for row in noisy:
        filled = np.flatnonzero(row[:top + 1] > weak)
        limits.append(float(_POWERS[filled[-1] + 1]) if len(filled) else 0.0)
    high, low = limits[0], -limits[1]
    if low == high:  # both are 0
        low, high = -float(_POWERS[top + 1]), float(_POWERS[top + 1])

    # Step 2: remove the empty ends, for example 0 to 1900 in a column of years.
    width = (high - low) / RANGE_BINS
    cells = np.clip((values - low) / width, 0, RANGE_BINS - 1).astype(np.int64)
    noisy = np.bincount(cells, minlength=RANGE_BINS) + geometric_noise(eps_trim, RANGE_BINS, rng)
    enough = (1 + 1.5 * np.sqrt(np.arange(1, RANGE_BINS + 1))) / eps_trim  # the noise of a sum grows with its length
    first = int(np.argmax(np.cumsum(noisy) > enough))
    last = RANGE_BINS - 1 - int(np.argmax(np.cumsum(noisy[::-1]) > enough))
    if noisy.sum() <= enough[-1] or first > last:
        return low, high, found
    # Keep one more bin on each side, for the few values that the noise hides.
    return low + max(first - 1, 0) * width, high - max(RANGE_BINS - 2 - last, 0) * width, found


@dataclass
class Categories:
    """The cells of a categorical column. The codes are positions in `values`."""
    values: Any              # a pandas Index
    missing: bool = False    # the last cell is "missing"
    ordered = False

    @property
    def size(self) -> int:
        return len(self.values) + self.missing


@dataclass
class Bins:
    """The cells of a numeric column: bins of equal width in [low, high]."""
    low: float
    high: float
    integer: bool = False
    missing: bool = False
    ordered = True

    @property
    def bins(self) -> int:
        if self.high <= self.low:
            return 1
        if self.integer:
            return int(min(N_BINS, self.high - self.low + 1))
        return N_BINS

    @property
    def size(self) -> int:
        return self.bins + self.missing

    @property
    def _span(self) -> float:
        return self.high - self.low + (1 if self.integer else 0)

    def encode(self, values: np.ndarray) -> np.ndarray:
        is_missing = np.isnan(values)
        x = np.clip(np.where(is_missing, self.low, values), self.low, self.high)
        codes = np.zeros(len(x), dtype=np.int64)
        if self.bins > 1:
            codes = np.minimum(((x - self.low) * self.bins / self._span).astype(np.int64), self.bins - 1)
        return np.where(is_missing, self.bins, codes)

    def decode(self, codes: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """A random value in each bin. It never uses a value of the data."""
        x = np.full(len(codes), float(self.low))
        if self.bins > 1:
            x = self.low + (codes + rng.random(len(codes))) * self._span / self.bins
            x = np.clip(np.floor(x) if self.integer else x, self.low, self.high)
        return np.where(codes == self.bins, np.nan, x) if self.missing else x


@dataclass
class Leaf:
    probabilities: np.ndarray


@dataclass
class Split:
    feature: int
    left_cells: np.ndarray   # True for each cell of the feature that goes to the left
    left: Union["Split", Leaf]
    right: Union["Split", Leaf]


def to_probabilities(noisy: np.ndarray) -> np.ndarray:
    """Noisy counts to probabilities. Post-processing: it reads only noisy numbers.

    It subtracts one number from all counts and cuts at 0, so that the sum stays the
    same. Without this step, the noise gives too much weight to the empty cells.
    """
    total = float(noisy.sum())
    if total <= 0:
        return np.full(len(noisy), 1.0 / len(noisy))
    ordered = np.sort(noisy)[::-1].astype(float)
    excess = (np.cumsum(ordered) - total) / np.arange(1, len(noisy) + 1)
    k = np.flatnonzero(ordered > excess)[-1]
    kept = np.maximum(noisy - excess[k], 0.0)
    return kept / kept.sum()


def _split_scores(table: np.ndarray) -> np.ndarray:
    """Score of each split. table[s, b] is the count of target cell b on the left side of split s,
    and the last row is the count of target cell b in the whole node.

    The score is the distance between the counts and the counts that independence gives:
    sum over b of |left_b - left * node_b / n|.

    Its sensitivity is at most 2. The score is half of the sum over both sides c and all
    cells b of |n_cb - n_c * n_b / n|. One more row changes sum |n_cb| by 1. It changes
    the product term by at most n/(n+1) + (2n+1)/(n+1) < 3. So the sum changes by less than 4.
    """
    node = table[-1]
    n = node.sum()
    if n == 0:
        return np.zeros(len(table) - 1)
    left = table[:-1]
    return np.abs(left - np.outer(left.sum(axis=1), node) / n).sum(axis=1)


def _choose_split(codes, target, n_target, rows, allowed, domains, epsilon, rng):
    """Select a split with the exponential mechanism. The list of splits does not depend on the data."""
    features, sides, scores = [], [], []
    node = np.bincount(target[rows], minlength=n_target)
    for f, domain in enumerate(domains):
        cells = np.flatnonzero(allowed[f])
        if len(cells) < 2 or domain.size > MAX_SPLIT_CELLS:
            continue
        table = np.bincount(codes[f][rows] * n_target + target[rows],
                            minlength=domain.size * n_target).reshape(domain.size, n_target)[cells]
        if domain.ordered:
            table, left = np.cumsum(table, axis=0)[:-1], np.tril(np.ones((len(cells), len(cells)), bool))[:-1]
        else:
            left = np.eye(len(cells), dtype=bool)
            if len(cells) == 2:  # the second split is the first one with the sides exchanged
                table, left = table[:1], left[:1]
        for row in left:
            mask = np.zeros(domain.size, dtype=bool)
            mask[cells[row]] = True
            features.append(f)
            sides.append(mask)
        scores.append(_split_scores(np.vstack([table, node])))
    if not features:
        return None
    # Adding Gumbel noise and taking the maximum is the exponential mechanism.
    utility = np.concatenate(scores) * epsilon / (2 * SCORE_SENSITIVITY)
    best = int(np.argmax(utility + rng.gumbel(size=len(utility))))
    return features[best], sides[best]


def fit_tree(codes: List[np.ndarray], target: np.ndarray, domains: list, n_target: int,
             depth: int, epsilon: float, rng: np.random.Generator):
    """An epsilon-DP tree for `target` (codes in [0, n_target)) on the columns in `codes`.

    :return: the tree, and the noisy number of rows (the sum of the noisy counts)
    """
    if depth <= 0 or not codes:
        depth, leaf_epsilon, level_epsilon = 0, epsilon, 0.0
    else:
        leaf_epsilon, level_epsilon = epsilon / 2, epsilon / 2 / depth

    def grow(rows, allowed, levels):
        split = _choose_split(codes, target, n_target, rows, allowed, domains, level_epsilon, rng) if levels else None
        if split is None:
            counts = np.bincount(target[rows], minlength=n_target)
            noisy = counts + geometric_noise(leaf_epsilon, n_target, rng)
            totals.append(int(noisy.sum()))
            return Leaf(to_probabilities(noisy))
        f, left_cells = split
        go_left = left_cells[codes[f][rows]]
        inside, outside = list(allowed), list(allowed)
        inside[f], outside[f] = allowed[f] & left_cells, allowed[f] & ~left_cells
        return Split(f, left_cells, grow(rows[go_left], inside, levels - 1), grow(rows[~go_left], outside, levels - 1))

    totals: List[int] = []
    tree = grow(np.arange(len(target)), [np.ones(d.size, dtype=bool) for d in domains], depth)
    return tree, sum(totals)


def sample_tree(tree, codes: List[np.ndarray], n: int, rng: np.random.Generator) -> np.ndarray:
    """Draw one target code for each row of `codes`."""
    out = np.empty(n, dtype=np.int64)
    stack = [(tree, np.arange(n))]
    while stack:
        node, rows = stack.pop()
        if isinstance(node, Leaf):
            out[rows] = rng.choice(len(node.probabilities), size=len(rows), p=node.probabilities)
        else:
            go_left = node.left_cells[codes[node.feature][rows]]
            stack += [(node.left, rows[go_left]), (node.right, rows[~go_left])]
    return out


def tree_depth(noisy_rows: float, n_target: int, epsilon: float, max_depth: Optional[int]) -> int:
    """A depth that leaves enough rows in each leaf cell, compared with the noise."""
    limit = MAX_DEPTH if max_depth is None else max_depth
    leaves = noisy_rows * (epsilon / 2) / (ROWS_PER_CELL * n_target)
    return int(min(limit, math.floor(math.log2(leaves)))) if leaves >= 2 else 0
