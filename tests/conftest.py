import os
import sys

import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from model.config.config import ModelConfig  # noqa: E402


@pytest.fixture
def tiny_config():
    """Tiny CPU config so tests run in seconds. Never touches real data."""
    return ModelConfig(
        window_size=8,
        dim_model=16,
        dim_ff=32,
        num_layers=2,
        num_heads=2,
        dropout=0.0,
        batch_size=4,
        device='cpu',
    )
