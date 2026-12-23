"""Sliding-window datasets over the benchmark CSV files (a `date` column followed by the variables)."""
import os
from functools import lru_cache

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from utils.timefeatures import time_features


@lru_cache(maxsize=1)
def _read_csv(path):
    """The train, val and test splits come from the same file, so parse it only once."""
    return pd.read_csv(path)


class WindowDataset(Dataset):
    """One split of a multivariate series, cut into (input, target) windows.

    Subclasses decide which rows belong to the split through `_bounds`.
    """

    mark_minutes = False  # whether the integer time marks (timeenc=0) include the quarter of the hour
    horizon_known = True  # whether the true values of the forecast horizon exist

    def __init__(self, root_path, flag='train', size=None, features='S', data_path='ETTh1.csv',
                 target='OT', scale=True, timeenc=0, freq='h'):
        self.flag = flag
        self.seq_len, self.label_len, self.pred_len = size or (24 * 4 * 4, 24 * 4, 24 * 4)
        self.timeenc = timeenc
        self.freq = freq

        table = _read_csv(os.path.join(root_path, data_path))
        fit_end, start, end = self._bounds(len(table))

        columns = [target]
        if features in ('M', 'MS'):  # the target goes last, which is where 'MS' looks for it
            columns = [name for name in table.columns if name not in ('date', target)] + columns
        values = table[columns].values

        self.mean, self.std = 0.0, 1.0
        if scale:
            self.mean, self.std = values[:fit_end].mean(axis=0), values[:fit_end].std(axis=0)
            self.std[self.std == 0] = 1.0  # leave constant columns at zero instead of dividing by zero
            values = (values - self.mean) / self.std

        # The VAR and DeepAR scripts read `data_x` directly and rely on its double precision.
        self.data_x = self.data_y = values[start:end]
        self.data_stamp = self._encode_dates(self._dates(table['date'].iloc[start:end]))
        self._values = torch.tensor(self.data_x, dtype=torch.float32)
        self._marks = torch.tensor(self.data_stamp, dtype=torch.float32)

    def _bounds(self, n_rows):
        """Return (end of the rows that define mean and std, first row, end row)."""
        raise NotImplementedError

    def _split_bounds(self, train_end, val_end, test_end):
        """Bounds of a train/val/test split; val and test reach back so their first input is complete."""
        start, end = {
            'train': (0, train_end),
            'val': (train_end - self.seq_len, val_end),
            'test': (val_end - self.seq_len, test_end),
        }[self.flag]
        return train_end, start, end

    def _dates(self, column):
        return pd.DatetimeIndex(pd.to_datetime(column))

    def _encode_dates(self, dates):
        if self.timeenc == 1:
            return time_features(dates, freq=self.freq).T
        marks = [dates.month, dates.day, dates.weekday, dates.hour]
        if self.mark_minutes:
            marks.append(dates.minute // 15)
        return np.stack(marks, axis=1)

    def __getitem__(self, index):
        """Return (x, y, x_mark, y_mark). A list of indices returns the windows stacked as one batch."""
        first = torch.as_tensor(index).unsqueeze(-1)
        x_rows = first + torch.arange(self.seq_len)
        y_mark_rows = first + torch.arange(self.seq_len - self.label_len, self.seq_len + self.pred_len)
        y_rows = y_mark_rows if self.horizon_known else y_mark_rows[..., :self.label_len]
        return self._values[x_rows], self._values[y_rows], self._marks[x_rows], self._marks[y_mark_rows]

    def __len__(self):
        return len(self.data_x) - self.seq_len - self.pred_len + 1

    def inverse_transform(self, data):
        return data * self.std + self.mean


class Dataset_ETT_hour(WindowDataset):
    """ETTh1 / ETTh2: 12 months of training data, then 4 months each for validation and test."""

    rows_per_hour = 1

    def _bounds(self, n_rows):
        month = 30 * 24 * self.rows_per_hour
        return self._split_bounds(12 * month, 16 * month, 20 * month)


class Dataset_ETT_minute(Dataset_ETT_hour):
    """ETTm1 / ETTm2: the same periods sampled every 15 minutes."""

    rows_per_hour = 4
    mark_minutes = True


class Dataset_Custom(WindowDataset):
    """Any other CSV file, split 70% / 10% / 20%."""

    def _bounds(self, n_rows):
        return self._split_bounds(int(n_rows * 0.7), n_rows - int(n_rows * 0.2), n_rows)


class Dataset_Pred(WindowDataset):
    """The last `seq_len` rows, used to forecast beyond the end of the file."""

    mark_minutes = True
    horizon_known = False

    def _bounds(self, n_rows):
        return n_rows, n_rows - self.seq_len, n_rows

    def _dates(self, column):
        known = super()._dates(column)
        future = pd.date_range(known[-1], periods=self.pred_len + 1, freq=self.freq)[1:]
        return known.append(future)

    def __len__(self):
        return 1
