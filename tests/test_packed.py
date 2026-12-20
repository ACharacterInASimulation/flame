"""Packed readers must preserve token order, worker ownership and resume positions."""
from __future__ import annotations

import json

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch
from datasets import Dataset, DatasetDict

from flame.data import build_dataloader, build_dataset


class NoTokenization:
    bos_token_id = eos_token_id = 3

    def __call__(self, *args, **kwargs):
        raise AssertionError("Packed rows must bypass tokenization")


def write_corpus(directory, kind, rows=1200, width=8):
    values = np.arange(rows * width, dtype='<u2')
    manifest = {"eos_token_id": 3}
    if kind == 'packed_parquet':
        manifest.update(max_seq_length=width, shards=[])
        for i, block in enumerate(np.array_split(values.reshape(-1, width), 3)):
            filename = f"{i}.parquet"
            column = pa.FixedSizeListArray.from_arrays(pa.array(block.ravel()), width)
            pq.write_table(pa.table({"input_ids": column}), directory / filename, row_group_size=300)
            manifest["shards"].append({"filename": filename, "num_sequences": len(block)})
    else:
        # The incomplete trailing window must never enter a batch.
        np.append(values, np.uint16(123)).tofile(directory / "train.bin")
        values[::-1].tofile(directory / "val.bin")
        manifest.update(format="headerless little-endian uint16, contiguous GPT-2 tokens",
                        train_file="train.bin", train_tokens=len(values) + 1, val_file="val.bin", val_tokens=len(values))
    (directory / "dataset_manifest.json").write_text(json.dumps(manifest))


def loader(directory, kind, *, rank=0, world=1, workers=0, seed=None, split="train", seq_len=8, batch=4, varlen=False):
    source = build_dataset(kind, data_dir=directory, dataset_split=split, seed=seed, dp_degree=world, num_workers=workers)
    return build_dataloader(source, NoTokenization(), rank=rank, world_size=world, batch_size=batch,
                            seq_len=seq_len, varlen=varlen, num_workers=workers, persistent_workers=workers > 0,
                            snapshot_every_n_steps=3)


@pytest.mark.parametrize("kind", ["packed_parquet", "packed_bin"])
@pytest.mark.parametrize("workers", [0, 2])
def test_disjoint_coverage_and_resume_across_epochs(tmp_path, kind, workers):
    write_corpus(tmp_path, kind)
    epoch = []
    for rank in [0, 1]:
        kwargs = dict(rank=rank, world=2, workers=workers, seed=17)
        dl = loader(tmp_path, kind, **kwargs)
        it = iter(dl)
        # Checkpoint before the 256-row record batch boundary, between snapshots.
        head = [next(it)["input_ids"] for _ in range(62)]
        checkpoint = dl.state_dict()
        tail = [next(it)["input_ids"] for _ in range(101)]
        del it, dl
        epoch.append(torch.cat(head + tail)[:600])
        restored = loader(tmp_path, kind, **kwargs)
        restored.load_state_dict(checkpoint)
        it = iter(restored)
        for expected in tail:
            actual = next(it)
            assert actual['input_ids'].dtype == torch.long
            assert torch.equal(actual['input_ids'], expected)
            assert torch.equal(actual['labels'], expected)
        del it, restored
    inputs = torch.cat(epoch)
    assert torch.equal(inputs[inputs[:, 0].argsort()], torch.arange(9600).reshape(1200, 8))


@pytest.mark.parametrize("kind", ["packed_parquet", "packed_bin"])
def test_manifest_eos_and_unshifted_labels(tmp_path, kind):
    write_corpus(tmp_path, kind, rows=6)
    batch = next(iter(loader(tmp_path, kind, batch=1, varlen=True)))
    assert batch["cu_seqlens"].dtype == torch.int32
    assert batch["cu_seqlens"].tolist() == [0, 4, 8]
    assert batch["labels"].tolist() == batch["input_ids"].tolist() == [list(range(8))]


def test_binary_split_and_window_size(tmp_path):
    write_corpus(tmp_path, "packed_bin", rows=6)
    dl = loader(tmp_path, "packed_bin", split="validation", seq_len=4, batch=1)
    assert next(iter(dl))["input_ids"].tolist() == [[47, 46, 45, 44]]
    with pytest.raises(ValueError, match="split"):
        loader(tmp_path, "packed_bin", split="test")
    (tmp_path / "train.bin").write_bytes(b"1234")
    with pytest.raises(ValueError, match="File size"):
        loader(tmp_path, "packed_bin")


def test_incompatible_manifest_and_resume(tmp_path):
    write_corpus(tmp_path, "packed_parquet")
    with pytest.raises(ValueError, match="training.seq_len"):
        loader(tmp_path, "packed_parquet", seq_len=4)
    dl = loader(tmp_path, "packed_parquet", seed=1)
    next(iter(dl))
    restored = loader(tmp_path, "packed_parquet", seed=2)
    restored.load_state_dict(dl.state_dict())
    with pytest.raises(ValueError, match="changed since the checkpoint"):
        next(iter(restored))


@pytest.mark.parametrize("streaming", [False, True])
def test_hf_prepacked_parquet_with_explicit_boundaries(tmp_path, streaming):
    path = tmp_path / "packed.parquet"
    pq.write_table(pa.table({"input_ids": [list(range(8))] * 4, "cu_seqlens": [[0, 2, 8]] * 4}), path)
    ds = build_dataset("parquet", data_files=str(path), streaming=streaming, dp_degree=1, num_workers=0, seed=0)
    dl = build_dataloader(ds, NoTokenization(), rank=0, world_size=1, seq_len=8, context_len=4,
                          batch_size=1, varlen=True, packed=True)
    batch = next(iter(dl))
    assert batch["cu_seqlens"].tolist() == [0, 2, 6, 8]
    assert batch["labels"].tolist() == [[0, 1, 2, 3, 4, 5, 6, 7]]


@pytest.mark.parametrize("multiple_splits", [False, True])
def test_hf_saved_dataset(tmp_path, multiple_splits):
    train = Dataset.from_dict({"input_ids": [[1, 2, 3]]})
    val = Dataset.from_dict({"input_ids": [[4, 5, 6]]})
    saved = DatasetDict(train=train, validation=val) if multiple_splits else train
    saved.save_to_disk(str(tmp_path))
    split = "validation" if multiple_splits else "train"
    ds = build_dataset(str(tmp_path), dataset_split=split, dp_degree=1, num_workers=0)
    dl = build_dataloader(ds, NoTokenization(), rank=0, world_size=1, seq_len=3, batch_size=1, packed=True)
    assert next(iter(dl))["input_ids"].tolist() == ([[4, 5, 6]] if multiple_splits else [[1, 2, 3]])


@pytest.mark.parametrize("ids,cu,message", [
    ([1, 2], [0, 2], "length"),
    ([1.5, 2.0, 3.0], [0, 3], "integer"),
    ([1, 2, 3], [0, 2, 2, 3], "cu_seqlens"),
    ([1, 2, 3], [0, 2], "cu_seqlens"),
    ([1, 2, 3], [0, 1.5, 3], "cu_seqlens"),
])
def test_invalid_prepacked_rows(tmp_path, ids, cu, message):
    path = tmp_path / "packed.parquet"
    pq.write_table(pa.table({"input_ids": [ids], "cu_seqlens": [cu]}), path)
    ds = build_dataset("parquet", data_files=str(path), dp_degree=1, num_workers=0)
    dl = build_dataloader(ds, NoTokenization(), rank=0, world_size=1, seq_len=3, batch_size=1, varlen=True, packed=True)
    with pytest.raises(ValueError, match=message):
        next(iter(dl))
