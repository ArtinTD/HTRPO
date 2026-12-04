from unittest.mock import Mock

from datasets import Dataset
from omegaconf import OmegaConf

from htrpo import train


def test_load_only_missing_inputs(tmp_path, monkeypatch):
    cfg = OmegaConf.create({
        "data": {"train_files": str(tmp_path / "train.parquet"), "val_files": str(tmp_path / "eval.parquet")},
        "model_revision": "pinned", "actor_rollout_ref": {"model": {"path": "org/model"}},
    })
    train_file = tmp_path / "train.parquet"
    Dataset.from_dict({"value": [1]}).to_parquet(str(train_file))
    split = Mock(return_value=Dataset.from_dict({"value": [2]}))
    hub = Mock(return_value=str(tmp_path))
    monkeypatch.setattr(train, "math_split", split)
    monkeypatch.setattr(train, "snapshot_download", hub)
    train.load_inputs(cfg)
    train.load_inputs(cfg)
    split.assert_called_once_with(False)
    hub.assert_called_once_with("org/model", revision="pinned")
