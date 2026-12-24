"""Exercise pinned corpus preparation and sampled token order with tiny, offline inputs."""
import hashlib
import json
import struct
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from experiments.prefix_lm import prepare_data as prep
from experiments.prefix_lm import grid as plan, train


def test_pinned_corpus_resume_and_document_boundaries(tmp_path, monkeypatch):
    pins = tmp_path / "pins"
    pins.mkdir()
    output = tmp_path / "output"
    output.mkdir()
    monkeypatch.setattr(prep, "PINS", pins)
    monkeypatch.setattr(prep, "TARGET", 16)
    monkeypatch.setattr(prep, "TOKENS_PER_SHARD", 8)
    eot = prep.EOT
    rows = [[4, eot, 5, 6, 7, 8, 9, 10], list(range(11, 19)), list(range(19, 27))]
    val = [eot, 31, 32, eot, 33, eot, 34, 35]
    train_bytes = np.array(range(5, 21), dtype="<u2").tobytes()
    val_bytes = np.array(val[1:6], dtype="<u2").tobytes()
    source = json.loads((plan.E0_MANIFEST.parent / "sources.json").read_text())
    expected = json.loads(plan.E0_MANIFEST.read_text())
    assert len(source["train"]) == 501 and source["revision"] == expected["revision"]
    source.update(train=source["train"][:3], train_target=16)
    for record, ids in zip([source["validation"], *source["train"]], [val, *rows], strict=True):
        raw = struct.pack("<3i", 20240520, 1, 8).ljust(1024, b"\0") + np.array(ids, dtype="<u2").tobytes()
        record.update(size=len(raw), sha256=hashlib.sha256(raw).hexdigest())
        (tmp_path / record["name"]).write_bytes(raw)
    expected.update(training_source_skip=2, train_tokens=16, val_tokens=5,
                    train_sha256=hashlib.sha256(train_bytes).hexdigest(), val_sha256=hashlib.sha256(val_bytes).hexdigest())
    prep.write_json(pins / "sources.json", source)
    prep.write_json(pins / "dataset_manifest.json", expected)
    args = SimpleNamespace(output=output, first_shard=None, val_shard=None, workers=1)
    seen = []
    fetch = prep.fetch

    def offline(source, record, local=None):
        name = record["name"]
        seen.append(name)
        if name == source["train"][2]["name"] and seen.count(name) == 1:
            raise OSError("interrupted")
        return fetch(source, record, tmp_path / name)

    monkeypatch.setattr(prep, "fetch", offline)
    with pytest.raises(OSError, match="interrupted"):
        prep.build(args)
    assert not (output / "dataset_manifest.json").exists()
    prep.build(args)
    assert seen.count(source["train"][1]["name"]) == 1
    assert (output / "train.bin").read_bytes() == train_bytes
    assert (output / "val.bin").read_bytes() == val_bytes
    assert (output / "dataset_manifest.json").read_bytes() == (pins / "dataset_manifest.json").read_bytes()
    calls = len(seen)
    prep.build(args)
    assert len(seen) == calls


def test_verify_existing_binaries_without_modifying_source(tmp_path, monkeypatch):
    pins, source, view = (tmp_path / name for name in ("pins", "raw", "view"))
    for folder in (pins, source, view):
        folder.mkdir()
    monkeypatch.setattr(prep, "PINS", pins)
    manifest = {}
    for split, payload in (("train", b"1234"), ("val", b"56")):
        name = f"{split}.bin"
        (source / name).write_bytes(payload)
        manifest[f"{split}_file"] = name
        manifest[f"{split}_tokens"] = len(payload) // 2
        manifest[f"{split}_sha256"] = hashlib.sha256(payload).hexdigest()
    (pins / "dataset_manifest.json").write_text(json.dumps(manifest))
    (source / "train.bin").write_bytes(b"4321")
    with pytest.raises(ValueError, match="SHA-256"):
        prep.link_existing(source, view)
    assert not list(view.iterdir())
    (source / "train.bin").write_bytes(b"1234")
    prep.link_existing(source, view)
    prep.link_existing(source, view)
    assert (view / "train.bin").samefile(source / "train.bin")
    assert (view / "val.bin").samefile(source / "val.bin")
    assert (view / "dataset_manifest.json").read_bytes() == (pins / "dataset_manifest.json").read_bytes()
    assert sorted(p.name for p in source.iterdir()) == ["train.bin", "val.bin"]


def test_data_replay_detects_changed_tokens_and_order(tmp_path, monkeypatch):
    manifest = tmp_path / "dataset_manifest.json"
    manifest.write_bytes(plan.E0_MANIFEST.read_bytes())
    tokens = torch.arange(24, dtype=torch.int32).view(3, 2, 4)
    monkeypatch.setattr(train, "validation_batches", lambda path: tokens[:1])
    monkeypatch.setattr(train, "train_chunks", lambda path, seed, steps: (tokens[:1], tokens[1:]))
    monkeypatch.setattr(plan, "E0_VALIDATION", hashlib.sha256(tokens[:1].numpy()).hexdigest())
    digest = b""
    for step in tokens:
        digest = hashlib.sha256(digest + step.numpy().tobytes()).digest()
    monkeypatch.setitem(plan.TRAIN_HASH, 9537, digest.hex())
    train.check_data(tmp_path)
    tokens[1:] = tokens[1:].flip(0)
    with pytest.raises(ValueError, match="sampling order"):
        train.check_data(tmp_path)
    tokens[0, 0, 0] += 1
    with pytest.raises(ValueError, match="Validation windows"):
        train.check_data(tmp_path)
    manifest.write_text("{}")
    with pytest.raises(ValueError, match="manifest"):
        train.check_data(tmp_path)
