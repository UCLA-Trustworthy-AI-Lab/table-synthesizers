"""A GAN for tables with differential privacy, with the PATE method (#114)."""
import math
import warnings
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional

from .. import model_file
from ..base import BaseSynthesizer
from ..DPCART.dpcart import Bins, Categories, fit_tree
from ..private_table import SHARED_SETTINGS, PrivateColumnsMixin, public_dtype
from ..training import TrainingProgress
from .pate import LEAKY, Teachers, r1_penalty, vote_sigma, zcdp_epsilon

STATISTICS_SHARE = 1 / 2   # of epsilon, for the ranges and the marginals
FREE_BATCH = 256           # rows in a step that costs no budget
TEACHER_BATCH = 16
KEPT_LABEL_BATCHES = 20
MAX_TEACHERS = 1000
MAX_TRUST = 0.75  # the part of the student loss that the votes can have
# Settings of the earlier version. They have no meaning now, so a value other than the default is an error.
REMOVED_SETTINGS = {
    "noise_multiplier": "the noise now follows from epsilon, delta and the number of labels",
    "moments_order": "the budget is calculated before the training",
    "discriminator_steps": "use student_iters",
    "regularization": "each discriminator has the R1 penalty",
    "loss": "each network uses the cross entropy",
    "pac": "each row gets its own label",
    "binary": "it had no effect",
}
_OLD_DEFAULTS = {"discriminator_steps": 1, "regularization": "r1", "loss": "cross_entropy", "pac": 1, "binary": False}


def _network(width, hidden, out):
    layers = []
    for size in hidden:
        layers += [nn.Linear(width, size), nn.LeakyReLU(LEAKY)]
        width = size
    return nn.Sequential(*layers, nn.Linear(width, out))


class PATECTGAN(PrivateColumnsMixin, BaseSynthesizer):
    """A GAN with differential privacy: (epsilon, delta)-DP for one added or removed row.

    Many teachers each see their own part of the rows. The student sees only generated rows and
    the noisy votes of the teachers. The generator learns from the student. See pate.py for the proof.

    One ``fit()`` costs ``epsilon`` in total. A second ``fit()`` on the same data costs the same again:

    - 1/2 for noisy statistics: the range and a histogram of each column, and the number of rows.
    - 1/2 for the labels of the student: ``epochs`` * ``batch_size`` labels.

    The generator first learns the noisy histograms, which costs nothing more. The votes then teach the
    relations between the columns. The noise hides most of the votes, so the output is near to independent
    columns. Use DPCART or AIM if the relations are important. Give ``domain`` for the numeric columns:
    with a small ``epsilon`` or a small table, the noise can hide their ranges.

    :param epochs: training steps. Each step buys ``batch_size`` labels.
    :param sample_per_teacher: rows for each teacher. ``num_teachers`` sets the number directly.
    :param delta: the default is the smaller of 1e-5 and (noisy number of rows) ** -1.5.
    :param domain: public facts: ``{"age": (0, 120), "sex": ["f", "m"]}``. Without them, a range costs
        budget, and the categories come from the data, which the guarantee does not cover.
    :param missing_columns: the columns that can have missing values. Only for categorical columns.

    The guarantee starts at the table that ``fit()`` gets, and does not cover errors and their text.
    Use ``seed`` only for tests. A person who knows the seed can remove the noise.
    No privacy expert has reviewed this mechanism.
    """

    def __init__(self, data_info=None, embedding_dim=128, generator_dim=(256, 256), discriminator_dim=(256, 256),
                 teacher_dim=(64,), generator_lr=2e-4, generator_decay=1e-6, discriminator_lr=2e-4,
                 discriminator_decay=1e-6, teacher_lr=1e-3, batch_size=64, verbose=True, epochs=300, cuda=True,
                 epsilon=3, delta=None, teacher_iters=2, student_iters=3, warm_start_steps=600,
                 sample_per_teacher=25, num_teachers=None, domain=None, missing_columns=None,
                 checkpoint_interval_seconds=30, **kwargs):
        for name, reason in REMOVED_SETTINGS.items():
            if name in kwargs and (name not in _OLD_DEFAULTS or kwargs[name] != _OLD_DEFAULTS[name]):
                raise ValueError(f"PATECTGAN has no setting {name!r} now: {reason} (#114).")
            kwargs.pop(name, None)
        unknown = sorted(set(kwargs) - SHARED_SETTINGS - {"model"})
        if unknown:
            raise TypeError(f"Unknown PATECTGAN settings: {unknown}. The settings of the budget are epsilon and delta.")
        super().__init__(data_info=data_info, checkpoint_interval_seconds=checkpoint_interval_seconds,
                         epochs=epochs, **kwargs)
        self._keep_public_data_info()
        self.epsilon = self._check_epsilon("epsilon", epsilon)
        if delta is not None and not 0 < delta < 1:
            raise ValueError(f"delta must be between 0 and 1, got {delta}")
        if epochs is None:
            raise ValueError("epochs must be a number, because the noise depends on it")
        if num_teachers is not None and num_teachers < 2:
            raise ValueError(f"num_teachers must be 2 or more, got {num_teachers}")
        self.delta, self.num_teachers, self.sample_per_teacher = delta, num_teachers, sample_per_teacher
        self.domain = dict(domain or {})
        self.missing_columns = None if missing_columns is None else list(missing_columns)
        self._embedding_dim, self._generator_dim = embedding_dim, tuple(generator_dim)
        self._discriminator_dim, self._teacher_dim = tuple(discriminator_dim), tuple(teacher_dim)
        self._generator_lr, self._generator_decay = generator_lr, generator_decay
        self._discriminator_lr, self._discriminator_decay = discriminator_lr, discriminator_decay
        self._teacher_lr, self._batch_size = teacher_lr, batch_size
        self.teacher_iters, self.student_iters, self.warm_start_steps = teacher_iters, student_iters, warm_start_steps
        self.verbose = verbose
        self.privacy = None       # the budget of the last fit()
        self._columns = None      # (name, dtype, domain) for each column
        self._layout = None       # for an input tensor: (name, first position, width)
        self._generator = self.student_disc = None
        self.set_device(torch.device(cuda) if isinstance(cuda, (str, torch.device)) else
                        torch.device("cuda" if cuda and torch.cuda.is_available() else "cpu"))

    # --- The table -------------------------------------------------------------------------

    def _prepare_dataloader_from_dataframe(self, df, batch_size=32):
        """The encoder of the base class keeps the rows, the exact limits and the class shares, so do not use it."""
        self._layout = None
        return df

    def _table_from_loader(self, loader):
        """The rows of a DataLoader as a table. data_info gives the columns."""
        rows = torch.cat([batch if torch.is_tensor(batch) else batch[0] for batch in
                          torch.utils.data.DataLoader(loader.dataset, batch_size=1024, collate_fn=loader.collate_fn,
                                                      generator=torch.Generator())]).cpu().numpy()
        table, self._layout, start = {}, [], 0
        for name, info in self.data_info["transform_info"].items():
            width = info["end_idx"] - info["start_idx"]
            block = rows[:, start:start + width]
            names = list(info["transformed_dtypes"])
            if info["original_dtype"] not in ("categorical", "binary"):
                for i in range(width):
                    column = names[i] if len(names) == width else f"{name}_{i}"
                    table[column] = block[:, i]
                    self._layout.append((column, start + i, 1))
            elif width == 1:
                column = names[0] if names else name
                table[column] = pd.Categorical(block[:, 0])
                self._layout.append((column, start, 1))
            else:  # one-hot. The number of classes is a public fact of data_info.
                table[name] = pd.Categorical(block.argmax(axis=1), categories=range(width))
                self._layout.append((name, start, width))
            start += width
        if start != rows.shape[1]:
            raise ValueError(f"The data has {rows.shape[1]} columns, but data_info describes {start}.")
        return pd.DataFrame(table)

    def _private_statistics(self, df, rng):
        """Spend STATISTICS_SHARE of the budget. Return the network rows, the noisy marginals and the noisy row count."""
        epsilon = self.epsilon * STATISTICS_SHARE / df.shape[1]
        categorical = self._private_categorical_columns(df)
        columns, blocks, marginals, noisy_rows = [], [], [], None
        for name in df:
            series = df[name]
            if name in categorical:
                domain, codes = self._encode_categories(series)
                blocks.append(np.eye(domain.size)[codes])
                left = epsilon
            else:
                if series.isna().any() or name in (self.missing_columns or []):
                    raise ValueError(f"The numeric column {name!r} has missing values. "
                                     "This model cannot train on them. Fill or remove them first.")
                domain, codes, left = self._encode_numbers(series, epsilon, rng)
                blocks.append(self._scale(series.to_numpy(np.float64), domain)[:, None])
            leaf, count = fit_tree([], codes, [], domain.size, 0, left, rng)
            noisy_rows = max(count, 1) if noisy_rows is None else noisy_rows
            columns.append((name, public_dtype(series.dtype, domain), domain))
            marginals.append(leaf.probabilities)
        return columns, np.concatenate(blocks, axis=1), marginals, noisy_rows

    @staticmethod
    def _scale(values, domain):
        """Numbers to [-1, 1], as the tanh of the generator gives them."""
        if domain.high <= domain.low:
            return np.zeros(len(values))
        middle, half = domain.low / 2 + domain.high / 2, domain.high / 2 - domain.low / 2
        return np.clip((values - middle) / half, -1, 1)

    @staticmethod
    def _marginal_rows(n, columns, marginals, rng):
        """Rows with independent columns from the noisy histograms."""
        blocks = []
        for (_, _, domain), probabilities in zip(columns, marginals):
            codes = rng.choice(len(probabilities), n, p=probabilities)
            blocks.append(np.eye(domain.size)[codes] if isinstance(domain, Categories)
                          else PATECTGAN._scale(domain.decode(codes, rng).astype(np.float64), domain)[:, None])
        return np.concatenate(blocks, axis=1)

    # --- Training --------------------------------------------------------------------------

    def train(self, train_data, batch_size=32):
        if isinstance(train_data, pd.DataFrame):
            self._check_settings(train_data)
        super().train(train_data, batch_size)

    def _train(self, train_data):
        df = train_data if isinstance(train_data, pd.DataFrame) else self._table_from_loader(train_data)
        self._check_settings(df)
        # Fresh entropy without a seed: a known state would make the noise removable.
        rng = np.random.default_rng(self._seed)
        columns, rows, marginals, noisy_rows = self._private_statistics(df, rng)
        self._columns = columns

        delta = self.delta if self.delta is not None else min(1e-5, noisy_rows ** -1.5)
        count = self.num_teachers or min(max(noisy_rows // self.sample_per_teacher, 2), MAX_TEACHERS)
        steps, spent = max(int(self._epochs), 0), self.epsilon * STATISTICS_SHARE
        labels = steps * self._batch_size
        sigma = vote_sigma(labels, self.epsilon - spent, delta) if labels else math.inf
        self.privacy = {"epsilon": self.epsilon, "delta": delta, "teachers": count, "labels": labels, "sigma": sigma}
        if count < 10:
            self._warn(f"there are only {count} teachers, so the noise hides their votes. "
                       "Use more rows or a smaller sample_per_teacher.")

        secret = torch.Generator(device=self._device).manual_seed(int(rng.integers(2 ** 63)))
        # The teachers are a local variable: their weights are not private, so the model must not keep them.
        teachers = Teachers(torch.tensor(rows, dtype=torch.float32, device=self._device),
                            torch.from_numpy(rng.integers(count, size=len(rows))).to(self._device),
                            count, self._teacher_dim, self._teacher_lr, secret)
        self._build_networks()
        optimizer_g = torch.optim.Adam(self._generator.parameters(), lr=self._generator_lr, betas=(0.5, 0.9),
                                       weight_decay=self._generator_decay)
        optimizer_s = torch.optim.Adam(self.student_disc.parameters(), lr=self._discriminator_lr, betas=(0.5, 0.9),
                                       weight_decay=self._discriminator_decay)
        pool = torch.tensor(self._marginal_rows(20 * FREE_BATCH, columns, marginals, rng),
                            dtype=torch.float32, device=self._device)

        def marginal_loss():
            """Generated rows against rows with the noisy marginals. It keeps each column correct."""
            real = pool[torch.randint(len(pool), (FREE_BATCH,), device=self._device)]
            return (functional.softplus(-self._score(real)) + functional.softplus(self._score(self._fake(FREE_BATCH).detach()))
                    + r1_penalty(self._score, real)).mean()

        def step(optimizer, loss):
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            return loss

        def generator_step():
            return step(optimizer_g, functional.softplus(-self._score(self._fake(FREE_BATCH))).mean())

        for _ in range(self.warm_start_steps):
            step(optimizer_s, marginal_loss())
            generator_step()

        # How much the student follows the votes. It depends only on the noise and the number of teachers.
        # With votes only, each numeric column became too narrow. The noisy marginals cost nothing more.
        trust = min(1 / (1 + (sigma / count) ** 2), MAX_TRUST)
        progress = TrainingProgress(self, optimizers={"lr_g": optimizer_g, "lr_s": optimizer_s})
        kept = []
        for i in range(1, steps + 1):
            for _ in range(self.teacher_iters):
                teachers.step(self._fake(TEACHER_BATCH * count).detach().view(count, TEACHER_BATCH, -1))
            question = self._fake(self._batch_size).detach()
            kept = kept[1 - KEPT_LABEL_BATCHES:] + [(question, teachers.noisy_votes(question, sigma) / count)]
            loss_s = None
            for _ in range(self.student_iters):
                fake, vote = (torch.cat(part) for part in
                              zip(*(kept[j] for j in torch.randint(len(kept), (4,)).tolist())))
                score = self._score(fake)
                # The cross entropy, but linear in the vote. So the noise has a mean effect of 0.
                votes_loss = (functional.softplus(score) - vote * score + r1_penalty(self._score, fake)).mean()
                loss_s = step(optimizer_s, trust * votes_loss + (1 - trust) * marginal_loss())
            loss_g = generator_step()
            self.training_loss = loss_g
            eps = spent + zcdp_epsilon(i * self._batch_size / (2 * sigma ** 2), delta)
            progress.step(samples=self._batch_size, loss_g=loss_g, loss_s=loss_s, eps=torch.tensor(eps))
            if self.verbose:
                self._logger.info("eps: %f \t G: %f", eps, float(loss_g.detach()))

        self._report_budget(f"epsilon = {self.epsilon:g}, delta = {delta:.2g} "
                            f"({count} teachers, {labels} labels, noise {sigma:.3g})")

    # --- The networks ----------------------------------------------------------------------

    def _build_networks(self):
        width = sum(domain.size if isinstance(domain, Categories) else 1 for _, _, domain in self._columns)
        self._generator = _network(self._embedding_dim, self._generator_dim, width).to(self._device)
        self.student_disc = _network(width, self._discriminator_dim, 1).to(self._device)

    def _score(self, rows):
        return self.student_disc(rows).squeeze(-1)

    def _fake(self, n):
        out = self._generator(torch.randn(n, self._embedding_dim, device=self._device))
        blocks, start = [], 0
        for _, _, domain in self._columns:
            if isinstance(domain, Categories):
                blocks.append(functional.gumbel_softmax(out[:, start:start + domain.size], tau=0.2))
                start += domain.size
            else:
                blocks.append(torch.tanh(out[:, start:start + 1]))
                start += 1
        return torch.cat(blocks, dim=1)

    # --- Samples ---------------------------------------------------------------------------

    @torch.no_grad()
    def generate(self, n, condition=None):
        """n rows as a tensor: in the input layout for a DataLoader, or one number for each column of a DataFrame.

        A text column gives the position of the category. A missing category gives NaN.
        """
        if self._generator is None:
            raise RuntimeError("Model must be trained before generating samples")
        rows = torch.cat([self._fake(min(4096, n - i)).cpu() for i in range(0, n, 4096)] or [self._fake(1)[:0].cpu()])
        rows, start = rows.double().numpy(), 0
        columns = {}
        for name, dtype, domain in self._columns:
            if isinstance(domain, Categories):
                codes = rows[:, start:start + domain.size].argmax(axis=1)
                start += domain.size
                values = np.arange(len(domain.values), dtype=np.float64)
                if self._labels_are_numbers(domain):
                    values = domain.values.to_numpy(np.float64)
                columns[name] = np.append(values, np.nan)[codes]
            else:
                x = rows[:, start]
                start += 1
                x = domain.low * (1 - x) / 2 + domain.high * (1 + x) / 2
                columns[name] = np.clip(np.round(x) if domain.integer else x, domain.low, domain.high)
        if self._layout is None:
            return torch.tensor(np.column_stack(list(columns.values())), dtype=torch.float32)
        out = [np.eye(width)[columns[name].astype(int)] if width > 1 else columns[name][:, None]
               for name, _, width in self._layout]
        return torch.tensor(np.concatenate(out, axis=1), dtype=torch.float32)

    @staticmethod
    def _labels_are_numbers(domain):
        return pd.api.types.is_numeric_dtype(domain.values)

    def decode_samples(self, samples):
        """The output of generate() as a DataFrame with the types of the input."""
        samples = samples.detach().cpu().double().numpy()
        if self._layout is not None:
            names = [f"{name}_{i}" if width > 1 else name for name, _, width in self._layout for i in range(width)]
            return pd.DataFrame(samples, columns=names)
        out = {}
        for (name, dtype, domain), x in zip(self._columns, samples.T):
            if isinstance(domain, Categories):
                codes = np.full(len(x), -1)
                known = ~np.isnan(x)
                if self._labels_are_numbers(domain):  # the nearest label, because the tensor is float32
                    labels = domain.values.to_numpy(np.float64)
                    codes[known] = np.abs(x[known, None] - labels).argmin(axis=1)
                else:
                    codes[known] = x[known].astype(int)
                out[name] = pd.Series(pd.Categorical.from_codes(codes, domain.values)).astype(dtype)
            else:
                out[name] = pd.Series(x).astype(dtype)
        return pd.DataFrame(out)

    # --- Checkpoints -----------------------------------------------------------------------

    @staticmethod
    def file_classes():
        """The classes that get_state() can hold (see model_file)."""
        return [Bins, Categories, *model_file.pandas_classes()]

    def get_state(self):
        """Only private results: no rows, no teachers and no exact statistics."""
        return {"columns": self._columns, "layout": self._layout, "privacy": self.privacy,
                "generator": self._generator.state_dict(), "student_disc": self.student_disc.state_dict()}

    def load_state(self, checkpoint):
        state = model_file.load(checkpoint, self.file_classes)
        if "privacy" not in state:
            raise ValueError("This PATECTGAN checkpoint is from an earlier version. It has no privacy guarantee, "
                             "and it contains the training rows (#114). Delete it and train again.")
        self._columns, self._layout, self.privacy = state["columns"], state["layout"], state["privacy"]
        self._build_networks()
        self._generator.load_state_dict(state["generator"])
        self.student_disc.load_state_dict(state["student_disc"])
        self.model_loaded = True
