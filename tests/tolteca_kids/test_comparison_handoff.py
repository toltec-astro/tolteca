"""Portable handoff must use recorded identities and explicit recipient files."""

import importlib.util
import json
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml
from astropy.table import Table

from tolteca_datamodels.toltec.metadata import ToltecRawObsMetadata

SOURCE = (
    Path(__file__).parents[2]
    / "examples/tune_model_comparison/handoff/run_observation.py"
)
SPEC = importlib.util.spec_from_file_location("run_observation", SOURCE)
assert SPEC is not None and SPEC.loader is not None
RECIPE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(RECIPE)


def test_filepaths_are_relative_to_config_not_cwd(tmp_path):
    source = tmp_path / "source.nc"
    source.touch()
    config = [{"filepath": "source.nc", "stubs": [{"filepath": "source.nc"}]}]
    RECIPE.resolve_filepaths(config, tmp_path)
    assert config[0]["filepath"] == str(source)
    assert config[0]["stubs"][0]["filepath"] == str(source)
    with pytest.raises(FileNotFoundError):
        RECIPE.resolve_filepaths({"filepath": "absent.nc"}, tmp_path)


def header(interface, uid, obs_type):
    """Metadata can reuse a calibration from a different observation."""
    obsnum, subobsnum, scannum = map(int, uid.split("-"))
    return ToltecRawObsMetadata.model_construct(
        interface=interface,
        master=None,
        obsnum=obsnum,
        subobsnum=subobsnum,
        scannum=scannum,
        obs_type=obs_type,
    )


def test_calibration_identity_comes_from_header_not_same_obsnum(tmp_path, monkeypatch):
    headers = {
        "tune.nc": header("toltec0", "10-0-1", "tune"),
        "target.nc": header("toltec0", "20-0-2", "timestream"),
    }
    monkeypatch.setattr(
        RECIPE,
        "open_toltec_kids",
        lambda path: nullcontext(
            SimpleNamespace(toltec_kids=SimpleNamespace(meta=headers[Path(path).name]))
        ),
    )
    config = {
        "inputs": [
            {
                "data_items": [
                    {"meta": {"interface": "toltec0"}, "filepath": "target.nc"}
                ]
            }
        ]
    }
    rows, cal_uid, target_uid = RECIPE.acquisition_manifest(
        config, [tmp_path / "tune.nc"], obsnum=20
    )
    assert (cal_uid, target_uid) == ("10-0-1", "20-0-2")
    assert rows[0]["interface"] == "toltec0"
    with pytest.raises(ValueError, match="header"):
        RECIPE.acquisition_manifest(config, [tmp_path / "tune.nc"], obsnum=21)
    with pytest.raises(ValueError, match="More than one"):
        RECIPE.acquisition_manifest(config, [tmp_path / "tune.nc"] * 2)
    config["inputs"][0]["data_items"][0]["meta"]["interface"] = "toltec1"
    with pytest.raises(ValueError, match="header"):
        RECIPE.acquisition_manifest(config, [tmp_path / "tune.nc"])


def test_legacy_label_cannot_be_applied_to_selected_kids_stubs():
    telescope = {
        "meta": {"interface": "lmt"},
        "stubs": [{"filepath": "coords_stub.nc"}],
    }
    kids = {"meta": {"interface": "toltec0"}}
    config = {
        "inputs": [{"data_items": [telescope, kids]}],
        "timestream": {"type": "xs"},
    }
    RECIPE.validate_reference(config, also_legacy=True)
    kids["stubs"] = [{"filepath": "model_stub.nc"}]
    with pytest.raises(ValueError, match="original legacy-model"):
        RECIPE.validate_reference(config, also_legacy=True)
    RECIPE.validate_reference(config, also_legacy=False)


@pytest.mark.parametrize("quantity", ["is", "qs"])
def test_component_rows_require_solved_map_quantity(quantity):
    with pytest.raises(ValueError, match="solved timestream"):
        RECIPE.validate_reference({"timestream": {"type": quantity}})


@pytest.fixture
def handoff_files(tmp_path):
    raw = tmp_path / "toltec.nc"
    raw.touch()
    apt_file = tmp_path / "matched.ecsv"
    Table({"flag": [0], "uid": [17]}).write(apt_file)
    config_file = tmp_path / "input.yaml"
    config = {
        "runtime": {},
        "inputs": [
            {
                "data_items": [
                    {"meta": {"interface": "toltec2"}, "filepath": str(raw)}
                ],
                "cal_items": [{"type": "array_prop_table", "filepath": str(apt_file)}],
            }
        ],
    }
    config_file.write_text(yaml.safe_dump(config))
    return config_file, raw


@pytest.mark.parametrize("mode", ["map", "prepare-only", "qa-error"])
def test_qa_precedes_config_publication_and_native_launch(
    tmp_path, monkeypatch, handoff_files, mode
):
    """Exercise the normal command including model reuse and the no-map path."""
    config_file, raw = handoff_files
    output = tmp_path / "handoff"
    stages = []
    model = object()
    cal_stub = SimpleNamespace(
        interface="toltec2",
        mode="override",
        artifact=SimpleNamespace(resolve_path=lambda _: raw),
    )
    context = SimpleNamespace(stubs=[cal_stub], model_dump=lambda **_: {})
    monkeypatch.setattr(RECIPE, "DataProdStore", lambda *_args, **_kw: None)
    monkeypatch.setattr(RECIPE, "DataProdIndex", SimpleNamespace(read=lambda _: model))
    monkeypatch.setattr(
        RECIPE, "acquisition_manifest", lambda *_: ([], "10-0-1", "20-0-2")
    )
    monkeypatch.setattr(
        RECIPE,
        "prepare_context",
        lambda *_: (context, SimpleNamespace(base_path=tmp_path), []),
    )
    ledger = Table({"eligible": [True], "status": ["eligible"]})

    def bind(apt, bound_context, fitted):
        assert fitted is model and bound_context is context
        stages.append("bind")
        apt.meta.update(kids_readout="test", joint_binding_evidence="test")
        return apt, [], ledger

    def qa(  # noqa: PLR0913 -- matches the preparation hook
        fitted, bound_context, channels, components, directory, *, manifest, model_index
    ):
        assert fitted is model and bound_context is context
        assert channels is ledger and components == []
        assert manifest == []
        assert model_index == tmp_path / (
            "index.yaml" if mode == "prepare-only" else "custom-index.yaml"
        )
        assert directory == output / "tune-qa"
        assert not (output / "citlali.yaml").exists()
        stages.append("qa")
        if mode == "qa-error":
            msg = "cannot write QA report"
            raise OSError(msg)
        return {"advisory": True}

    def launch(*_args, **_kw):
        assert json.loads((output / "handoff-run.json").read_text())["tune_qa"] == {
            "advisory": True
        }
        assert Table.read(output / "apt.ecsv")["flag"][0] == 0
        stages.append("map")

    monkeypatch.setattr(RECIPE, "bound_apt", bind)
    monkeypatch.setattr(RECIPE, "write_tune_qa", qa)
    monkeypatch.setattr(RECIPE, "run_native", launch)
    index_arg = tmp_path if mode == "prepare-only" else tmp_path / "custom-index.yaml"
    args = [
        "run_observation.py",
        "--config",
        str(config_file),
        "--model-index",
        str(index_arg),
        "--tune",
        str(raw),
        "--output",
        str(output),
        "--citlali",
        str(raw),
    ]
    if mode == "prepare-only":
        args.append("--prepare-only")
    monkeypatch.setattr(RECIPE.sys, "argv", args)
    if mode == "qa-error":
        with pytest.raises(OSError, match="QA report"):
            RECIPE.main()
        assert not (output / "citlali.yaml").exists()
    else:
        RECIPE.main()
    assert stages == (["bind", "qa", "map"] if mode == "map" else ["bind", "qa"])
