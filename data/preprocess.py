import csv
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


def read_csv_to_dataframe(path, config) -> pd.DataFrame:
    """Read a raw symbol CSV into a DataFrame containing ['Date'] + config.all_cols."""
    all_cols = list(config.all_cols)
    if path is None:
        return pd.DataFrame(columns=['Date'] + all_cols)

    with open(path, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        rows = [
            [row['Date']] + [float(row[col]) for col in all_cols]
            for row in reader
            if all(row[col] != '' for col in all_cols)
        ]

    if not rows:
        return pd.DataFrame(columns=['Date'] + all_cols)
    return pd.DataFrame(rows, columns=['Date'] + all_cols)


def dataframe_to_numpy(df: pd.DataFrame, config) -> np.ndarray:
    """Convert a symbol DataFrame to float32 numpy array sorted chronologically by Date."""
    all_cols = list(config.all_cols)
    if df.empty:
        return np.empty((0, 1 + len(all_cols)), dtype=np.float32)

    work = df[['Date'] + all_cols].copy()
    parsed = pd.to_datetime(work['Date'])
    if parsed.dt.tz is not None:
        parsed = parsed.dt.tz_convert('UTC').dt.tz_localize(None)
    work['_ts_ns'] = parsed.astype('int64')
    work = work.sort_values(by='_ts_ns', kind='mergesort')
    work['Date'] = work['_ts_ns'] / 1e9
    work = work.drop(columns=['_ts_ns'])
    return work.to_numpy(dtype=np.float32)


def preprocessData(paths, config, preprocessed_dir='data/preprocessed'):
    """Preprocess 3 pre-split/cross-symbol CSV paths into train/valid/test .npy files."""
    os.makedirs(preprocessed_dir, exist_ok=True)
    splits = ['train', 'valid', 'test']
    out_paths = []

    for i, h_path in enumerate(paths):
        split = splits[i]
        npy_path = os.path.join(preprocessed_dir, f'{split}.npy')
        print(f"Preprocessing {split} data...")

        df = read_csv_to_dataframe(h_path, config)
        numpy_data = dataframe_to_numpy(df, config)
        np.save(npy_path, numpy_data)
        out_paths.append(npy_path)

    return out_paths


def preprocess_chronological(paths, config, preprocessed_dir='data/preprocessed'):
    """Split each symbol CSV chronologically with purge/embargo gap and save per-symbol .npy files.

    Returns a list of ``(train_npy, valid_npy, test_npy)`` tuples (one per input symbol path)
    so downstream datasets never form windows that straddle different symbols or different splits.
    """
    from model.evaluate import split_dataframe_chronological

    os.makedirs(preprocessed_dir, exist_ok=True)
    symbol_split_paths = []

    for idx, path in enumerate(paths):
        print(f"Preprocessing symbol[{idx}] chronologically: {path}")
        df = read_csv_to_dataframe(path, config)
        train_df, val_df, test_df = split_dataframe_chronological(df, config)

        split_paths = []
        for split_name, split_df in (('train', train_df), ('valid', val_df), ('test', test_df)):
            npy_path = os.path.join(preprocessed_dir, f'{split_name}_sym{idx}.npy')
            np.save(npy_path, dataframe_to_numpy(split_df, config))
            split_paths.append(npy_path)

        symbol_split_paths.append(tuple(split_paths))

    return symbol_split_paths


if __name__ == "__main__":
    import model.config.config as config_module

    config = config_module.ModelConfig()
    data_paths = [
        'data/raw/AAPL_1h_20231110_20251108.csv',
    ]
    preprocess_chronological(data_paths, config)
    print("Data preprocessing completed.")
