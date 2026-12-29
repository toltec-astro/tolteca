"""Optional raw commissioning checks. All files are supplied locally."""

import os
from pathlib import Path

import numpy as np
import pytest
from astropy.table import Table
from tollan.accessor.xarray import ensure_datatree

from tolteca_datamodels.toltec import open_toltec_kids
from tolteca_kids import KidsFind, ModelFit, SweepCheck, SweepReduce
from tolteca_kids.model_fit import ModelFitConfig
from tolteca_kids.model_fit_artifacts import ModelFitTable, ToneResponseTable
from tolteca_kids.tone_response import response_table


@pytest.mark.parametrize(
    ("obsnum", "network", "expected"),
    [
        (143138, 6, (59, 60)),
        (143458, 6, (24, 23)),
        (137758, 6, (536, 531)),
        (137758, 0, (633, 596)),
        (137389, 2, (519, 497)),
    ],
)
def test_recorded_tune(obsnum, network, expected):
    root = os.environ.get("TOLTECA_TUNE_REPLAY_DIR")
    if not root:
        pytest.skip("Set TOLTECA_TUNE_REPLAY_DIR to the raw Tune fixture directory")
    [path] = Path(root).glob(f"toltec{network}_{obsnum}_000_0001_*_tune.nc")
    with open_toltec_kids(str(path)) as raw:
        tree = ensure_datatree(raw)
        SweepReduce()(tree)
        for block in tree.toltec_kids.blocks:
            t = block.tree
            k = block.meta.block
            assert (block.meta.obsnum, block.meta.roach) == (obsnum, network)
            if network != 6 and k == 0:
                continue
            SweepCheck()(t)
            KidsFind()(t)
            if network == 6 and (obsnum == 137758 or k == 0):
                assert len(KidsFind.view(t).detected) == expected[k]
                continue
            ModelFit(ModelFitConfig.beam_commissioning())(t)
            result = t[ModelFit.result_path()]
            artifacts = ModelFit.get_context(t).artifacts
            assert ToneResponseTable in artifacts
            saved = Table.read(
                artifacts[ToneResponseTable].data.decode().splitlines(),
                format="ascii.ecsv",
            )
            np.testing.assert_array_equal(saved["chan"], block.chan_axis_table["chan"])
            assert saved.meta["frequency_source"] == "acquired_tone"
            assert set(saved["repeat_status"]) == {"measured"}
            if network == 6:
                assert ModelFitTable not in artifacts
                assert "tlaloc_kids_model" not in t.children
                assert len(saved) == expected[1]
                assert set(saved["status"]) == {"no_positive_sweep_baseline_rms"}
                assert np.isnan(saved["slope_ratio"]).all()
                continue
            assert ModelFitTable in artifacts
            assert (len(saved), sum(saved["status"] == "scored")) == expected
            if network == 2:
                row = saved[saved["chan"] == 4][0]
                assert row["slope_angle_deg"] == pytest.approx(43.8781711, abs=1.0e-4)
                assert row["model_flag"] == 0
                assert row["severe"]
            else:
                assert sum(saved["model_flag"] == 0) == 253
                assert sum(saved["severe"]) == 65
            with pytest.raises(ValueError, match="unknown channels"):
                response_table(block, result, science_hz={-1: 600e6})
            unbound = response_table(block, result, science_hz={})
            assert set(unbound["status"]) == {"missing_rf"}
