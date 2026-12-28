"""Regression coverage for invalid width inputs in both finder paths."""

import numpy as np
from astropy.table import QTable

from tolteca_kids.peaks1d import _valid_heights


def test_invalid_prominence_keeps_valid_candidate_and_shared_label():
    labels = np.array([1, 1, 2, 2, 3, 3, 4, 4])
    table = QTable(
        {
            "idx": [0, 1, 2, 4, 6],
            "height": [-1.0, 2.0, 0.0, np.nan, np.inf],
            "label": [1, 1, 2, 3, 4],
        }
    )
    kept = _valid_heights(table, labels)
    assert kept["idx"].tolist() == [1]
    assert labels.tolist() == [1, 1, 0, 0, 0, 0, 0, 0]
    assert _valid_heights(kept, labels) is kept
