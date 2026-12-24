"""The data format that the networks of CTGAN, PATECTGAN and TVAE need (#85).

A softmax makes each category block, so a category must be one-hot: over 1 column,
a softmax is always 1.0. A tanh makes each number, so a number must be in [-1, 1].
The input can be in another format: main.py gives whole-number labels in 1 column,
and z-scores. ModelFormat converts the input, and converts the samples back.
"""
import copy

import numpy as np
import torch
from torch.utils.data import DataLoader, RandomSampler

from ..base import SimpleTensorDataset


class ModelFormat:
    """Learn the conversion from the training rows.

    transform_info describes the converted rows. Use it to build the network.
    """

    def __init__(self, rows, transform_info):
        self.transform_info = {}
        self.columns = []  # (name, kind, input width, model width, values)
        start = 0
        width = 0
        for name, info in transform_info.items():
            size = info['end_idx'] - info['start_idx']
            block = rows[:, start:start + size]
            is_category = info['original_dtype'] in ('categorical', 'binary')
            if is_category and size == 1:
                # np.unique puts all NaN in one last value, so a missing label is a category.
                values = np.unique(block)
                kind, model_size = 'labels', len(values)
            elif info['original_dtype'] == 'categorical':
                kind, model_size, values = 'one-hot', size, None
            else:
                if np.isnan(block).any():
                    raise ValueError(f"The numeric column {name!r} has missing values. "
                                     "This model cannot train on them. Fill or remove them first.")
                kind, model_size, values = 'number', size, (block.min(axis=0), block.max(axis=0))
            self.columns.append((name, kind, size, model_size, values))
            self.transform_info[name] = {**copy.deepcopy(info), 'start_idx': width, 'end_idx': width + model_size}
            if kind == 'labels':
                self.transform_info[name]['original_dtype'] = 'categorical'
            start += size
            width += model_size
        self.input_width, self.model_width = start, width
        self._check_width(rows, self.input_width)

    @staticmethod
    def _check_width(rows, width):
        if rows.shape[1] != width:
            raise ValueError(f"The data has {rows.shape[1]} columns, but the model expects {width}.")

    def encode(self, rows):
        """Input rows to model rows (numpy arrays)."""
        self._check_width(rows, self.input_width)
        out, start = [], 0
        for name, kind, size, model_size, values in self.columns:
            block = rows[:, start:start + size]
            start += size
            if kind == 'labels':
                index = np.minimum(np.searchsorted(values, block[:, 0]), model_size - 1)
                if not np.array_equal(values[index], block[:, 0], equal_nan=True):
                    raise ValueError(f"The column {name!r} has labels that were not in the first training data.")
                block = np.eye(model_size, dtype=np.float32)[index]
            elif kind == 'number':
                low, high = values
                span = np.where(high > low, high - low, 1)
                block = np.where(high > low, 2 * (block - low) / span - 1, 0)
            out.append(block.astype(np.float32))
        return np.concatenate(out, axis=1)

    def decode(self, samples):
        """Model samples to samples in the input format (tensors)."""
        out, start = [], 0
        for _, kind, _, model_size, values in self.columns:
            block = samples[:, start:start + model_size]
            start += model_size
            if kind == 'labels':
                block = torch.from_numpy(values)[block.argmax(dim=1)].unsqueeze(1)
            elif kind == 'number':
                low, high = (torch.from_numpy(v) for v in values)
                block = low + (block + 1) / 2 * (high - low)
            out.append(block)
        return torch.cat(out, dim=1)


class ModelFormatMixin:
    """Gives a model the methods to convert its training data and its samples."""

    _format = None  # None: a model from an old checkpoint, or a model that is not trained.

    def _to_model_format(self, dataloader, keep_format=False):
        """Return a DataLoader of rows in the model format.

        keep_format: the network exists already, so its format must not change.
        """
        # A generator of its own, so that this pass does not change the global random state.
        batches = DataLoader(dataloader.dataset, batch_size=1024, collate_fn=dataloader.collate_fn,
                             generator=torch.Generator())
        rows = torch.cat(list(batches)).cpu().numpy().astype(np.float32)
        if not keep_format:
            self._format = ModelFormat(rows, self.data_info['transform_info'])
        elif self._format is None:
            return dataloader
        return DataLoader(SimpleTensorDataset(torch.from_numpy(self._format.encode(rows))),
                          batch_size=dataloader.batch_size or 32,
                          shuffle=isinstance(dataloader.sampler, RandomSampler),
                          drop_last=dataloader.drop_last)

    def _to_input_format(self, samples):
        return samples if self._format is None else self._format.decode(samples)
