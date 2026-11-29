import csv
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from data.features import build_feature_frame, frame_to_numpy


def read_csv_to_dataframe(path, config) -> pd.DataFrame:
    """Read a raw symbol CSV into a DataFrame containing ['Date'] + config.raw_cols.

    Only raw OHLCV columns are read; indicator columns stored in the CSV (which older fetchers
    back-filled) are ignored and recomputed by ``data.features.build_feature_frame``.
    """
    raw_cols = list(config.raw_cols)
    if path is None:
        return pd.DataFrame(columns=['Date'] + raw_cols)

    with open(path, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        rows = [
            [row['Date']] + [float(row[col]) for col in raw_cols]
            for row in reader
            if all(row.get(col, '') not in ('', None) for col in raw_cols)
        ]

    if not rows:
        return pd.DataFrame(columns=['Date'] + raw_cols)
    return pd.DataFrame(rows, columns=['Date'] + raw_cols)


def csv_to_feature_array(path, config) -> np.ndarray:
    """CSV -> shared feature frame (warm-up dropped) -> ``[Date, *feature_cols, close]`` array."""
    df = read_csv_to_dataframe(path, config)
    if df.empty:
        return frame_to_numpy(pd.DataFrame(), config)
    return frame_to_numpy(build_feature_frame(df, config), config)


def preprocessData(paths, config, preprocessed_dir='data/preprocessed'):
    """Preprocess 3 pre-split/cross-symbol CSV paths into unscaled train/valid/test feature .npy files.

    Each file gets its own warm-up drop (indicators are recomputed per file).
    """
    os.makedirs(preprocessed_dir, exist_ok=True)
    splits = ['train', 'valid', 'test']
    out_paths = []

    for i, h_path in enumerate(paths):
        split = splits[i]
        npy_path = os.path.join(preprocessed_dir, f'{split}.npy')
        print(f"Preprocessing {split} data...")
        np.save(npy_path, csv_to_feature_array(h_path, config))
        out_paths.append(npy_path)

    return out_paths


def preprocess_chronological(paths, config, preprocessed_dir='data/preprocessed'):
    """Build features per symbol, drop warm-up rows, THEN split chronologically with purge gap.

    Warm-up rows are dropped before splitting, so the split indices refer to post-warm-up rows and
    the train split never contains back-filled or half-warmed indicator rows. Indicators are causal,
    so computing them on the full series before splitting does not leak future data.

    Returns a list of ``(train_npy, valid_npy, test_npy)`` tuples (one per input symbol path) of
    UNSCALED ``[Date, *feature_cols, close]`` arrays; the scaler is fitted later on train only.
    """
    from model.evaluate import split_dataframe_chronological

    os.makedirs(preprocessed_dir, exist_ok=True)
    symbol_split_paths = []

    for idx, path in enumerate(paths):
        print(f"Preprocessing symbol[{idx}] chronologically: {path}")
        frame = build_feature_frame(read_csv_to_dataframe(path, config), config)
        train_df, val_df, test_df = split_dataframe_chronological(frame, config)

        split_paths = []
        for split_name, split_df in (('train', train_df), ('valid', val_df), ('test', test_df)):
            npy_path = os.path.join(preprocessed_dir, f'{split_name}_sym{idx}.npy')
            np.save(npy_path, frame_to_numpy(split_df, config))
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
