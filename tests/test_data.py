# -*- coding: utf-8 -*-
"""
Tests for flame.data — specifically, mid-iteration resume of
`OnlineTokenizedIterableDataset` and `ParallelAwareDataLoader`.

The shared invariant under test:
    collect(uninterrupted, N)
      ==
    collect(first half, K) + collect(resume-from-state, N - K)

Tokens yielded on either side of a checkpoint must be identical.
"""
from __future__ import annotations

import json
import pickle
from typing import List

import pytest
import torch
from datasets import Dataset, IterableDataset, load_from_disk
from torchdata.stateful_dataloader import StatefulDataLoader

from flame.config_manager import JobConfig
from flame.data import (
    DataCollatorForLanguageModeling,
    OnlineTokenizedIterableDataset,
    ParallelAwareDataLoader,
    ResumableShuffle,
    build_dataloader,
    build_dataset,
    shuffle,
)
from flame.utils.preprocess import preprocess

# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #

class DummyTokenizer:
    """Deterministic stand-in for a HF tokenizer.

    Encodes each character to `ord(c) % vocab_size`. No padding, no BOS/EOS.
    Matches the `tokenizer(list_of_texts, return_attention_mask=False)['input_ids']`
    contract that `OnlineTokenizedIterableDataset.tokenize` relies on.
    """
    vocab_size = 128
    pad_token_id = 0
    bos_token_id = None
    eos_token_id = None

    def __call__(self, texts, return_attention_mask=False, **kwargs):
        return {"input_ids": [[ord(c) % self.vocab_size for c in t] for t in texts]}


def make_dataset(num_samples: int = 2000, num_shards: int = 8, field: str = "text") -> Dataset:
    texts = [
        f"s{i:06d}_" + "abcdefg"[i % 7] * ((i % 17) + 3)
        for i in range(num_samples)
    ]
    ds = Dataset.from_dict({field: texts}).shuffle(seed=123)
    return ds.to_iterable_dataset(num_shards=num_shards)


def collect(dataloader, n: int) -> List[torch.Tensor]:
    it = iter(dataloader)
    return [next(it)["input_ids"].clone() for _ in range(n)]


def _build_dl(ds, rank: int, world_size: int, num_workers: int, seq_len: int = 32):
    dataset = OnlineTokenizedIterableDataset(
        dataset=ds,
        tokenizer=DummyTokenizer(),
        seq_len=seq_len,
        rank=rank,
        world_size=world_size,
    )
    return StatefulDataLoader(
        dataset=dataset,
        batch_size=1,
        num_workers=num_workers,
        snapshot_every_n_steps=1,
    )


def _assert_equal_sequences(a: List[torch.Tensor], b: List[torch.Tensor]) -> None:
    assert len(a) == len(b), f"length mismatch: {len(a)} vs {len(b)}"
    mismatches = [i for i, (x, y) in enumerate(zip(a, b)) if not torch.equal(x, y)]
    assert not mismatches, f"{len(mismatches)} mismatches; first at step {mismatches[0]}"


# --------------------------------------------------------------------------- #
# 1. Round-trip resume for OnlineTokenizedIterableDataset via StatefulDataLoader
# --------------------------------------------------------------------------- #

RESUME_AT = 12
TOTAL_STEPS = 28


@pytest.mark.parametrize("num_workers", [0, 2, 4])
@pytest.mark.parametrize(
    "world_size,rank",
    [(1, 0), (2, 0), (2, 1), (4, 3), (8, 5)],
    ids=["w1r0", "w2r0", "w2r1", "w4r3", "w8r5"],
)
def test_resume_matches_uninterrupted(num_workers, world_size, rank):
    """Save state at step K, load into a fresh dataloader, stream K..N.
    Every yielded `input_ids` must byte-equal what an uninterrupted run yields.
    """
    ds = make_dataset(num_shards=max(8, world_size * max(num_workers, 1)))

    dl_ref = _build_dl(ds, rank=rank, world_size=world_size, num_workers=num_workers)
    ref = collect(dl_ref, TOTAL_STEPS)
    del dl_ref

    dl_head = _build_dl(ds, rank=rank, world_size=world_size, num_workers=num_workers)
    it = iter(dl_head)
    head = [next(it)["input_ids"].clone() for _ in range(RESUME_AT)]
    state = dl_head.state_dict()
    del it, dl_head

    dl_tail = _build_dl(ds, rank=rank, world_size=world_size, num_workers=num_workers)
    dl_tail.load_state_dict(state)
    tail = collect(dl_tail, TOTAL_STEPS - RESUME_AT)

    _assert_equal_sequences(ref, head + tail)


# --------------------------------------------------------------------------- #
# 2. State is picklable (DCP serializes non-tensor state as bytes)
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("num_workers", [0, 2])
def test_state_dict_is_picklable(num_workers):
    ds = make_dataset(num_shards=max(8, 2 * max(num_workers, 1)))
    dl = _build_dl(ds, rank=0, world_size=2, num_workers=num_workers)
    it = iter(dl)
    for _ in range(5):
        next(it)
    state = dl.state_dict()
    blob = pickle.dumps(state)
    reloaded = pickle.loads(blob)
    assert isinstance(reloaded, dict)


# --------------------------------------------------------------------------- #
# 3. Content-field fallback ('content' instead of 'text')
# --------------------------------------------------------------------------- #

def test_content_field_is_accepted():
    ds = make_dataset(num_shards=4, field="content")
    dl = _build_dl(ds, rank=0, world_size=1, num_workers=0)
    batches = collect(dl, 3)
    assert all(b.dtype == torch.long for b in batches)
    assert all(b.shape == (1, 32) for b in batches)


def test_missing_text_and_content_raises():
    ds = (
        Dataset.from_dict({"payload": ["abcdef" * 10 for _ in range(50)]})
        .to_iterable_dataset(num_shards=2)
    )
    dl = _build_dl(ds, rank=0, world_size=1, num_workers=0)
    with pytest.raises(ValueError, match="No 'text' or 'content' field"):
        next(iter(dl))


# --------------------------------------------------------------------------- #
# 4. ParallelAwareDataLoader: per-rank key isolation
# --------------------------------------------------------------------------- #

def _build_parallel_dl(ds, rank, world_size, num_workers, seq_len=32):
    dataset = OnlineTokenizedIterableDataset(
        dataset=ds,
        tokenizer=DummyTokenizer(),
        seq_len=seq_len,
        rank=rank,
        world_size=world_size,
    )

    def _collate(batch):
        return {"input_ids": torch.stack([b["input_ids"] for b in batch], dim=0)}

    kwargs = dict(
        rank=rank,
        dataset=dataset,
        batch_size=1,
        collate_fn=_collate,
        num_workers=num_workers,
        snapshot_every_n_steps=1,
    )
    return ParallelAwareDataLoader(**kwargs)


def test_parallel_aware_state_dict_keys_by_rank():
    ds = make_dataset(num_shards=8)
    dl = _build_parallel_dl(ds, rank=3, world_size=4, num_workers=0)
    it = iter(dl)
    for _ in range(3):
        next(it)
    state = dl.state_dict()
    assert list(state.keys()) == ["rank_3"], state.keys()


def test_parallel_aware_missing_key_is_noop():
    """If a rank's key is absent, load_state_dict returns silently — this is the
    code's current behavior and the very thing that can mask a desync bug in
    production. Lock it down with a test so future changes that raise instead
    (recommended) fail loudly here and get reviewed."""
    ds = make_dataset(num_shards=8)
    dl = _build_parallel_dl(ds, rank=1, world_size=4, num_workers=0)
    before = collect(dl, 3)
    del dl

    dl2 = _build_parallel_dl(ds, rank=1, world_size=4, num_workers=0)
    # state dict contains someone else's rank — should NOT crash
    dl2.load_state_dict({"rank_0": pickle.dumps({})})
    after = collect(dl2, 3)
    # With no valid state loaded, dl2 starts fresh → matches `before`
    _assert_equal_sequences(before, after)


def test_parallel_aware_resume_per_rank(num_workers=0):
    """Simulate DCP's merge: all ranks save, their state_dicts are union-merged,
    then each rank loads from the merged dict. Every rank must resume its own
    stream correctly — and not cross-contaminate."""
    world_size = 4
    ds = make_dataset(num_shards=16)

    ref_per_rank, merged_state = [], {}
    # Step 1: each rank runs head and snapshots
    head_per_rank = []
    for r in range(world_size):
        dl_ref = _build_parallel_dl(ds, rank=r, world_size=world_size, num_workers=num_workers)
        ref_per_rank.append(collect(dl_ref, 20))
        del dl_ref

        dl = _build_parallel_dl(ds, rank=r, world_size=world_size, num_workers=num_workers)
        it = iter(dl)
        head = [next(it)["input_ids"].clone() for _ in range(10)]
        head_per_rank.append(head)
        merged_state.update(dl.state_dict())
        del it, dl

    assert set(merged_state.keys()) == {f"rank_{i}" for i in range(world_size)}

    # Step 2: each rank loads from merged state and reads the tail
    for r in range(world_size):
        dl = _build_parallel_dl(ds, rank=r, world_size=world_size, num_workers=num_workers)
        dl.load_state_dict(merged_state)
        tail = collect(dl, 10)
        _assert_equal_sequences(ref_per_rank[r], head_per_rank[r] + tail)


# --------------------------------------------------------------------------- #
# 5. Seq lengths are preserved on resume
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("seq_len", [16, 32, 128])
def test_resume_preserves_seq_len(seq_len):
    ds = make_dataset(num_shards=4)
    dl = _build_dl(ds, rank=0, world_size=1, num_workers=0, seq_len=seq_len)
    it = iter(dl)
    for _ in range(5):
        batch = next(it)
        assert batch["input_ids"].shape == (1, seq_len)
    state = dl.state_dict()
    del it, dl

    dl2 = _build_dl(ds, rank=0, world_size=1, num_workers=0, seq_len=seq_len)
    dl2.load_state_dict(state)
    for _ in range(5):
        batch = next(iter(dl2))
        assert batch["input_ids"].shape == (1, seq_len)


# --------------------------------------------------------------------------- #
# 6. Public builders with real local Hugging Face datasets
# --------------------------------------------------------------------------- #


def _json_text(path, rows, field="text"):
    with path.open("w") as f:
        for i in range(rows):
            f.write(json.dumps({field: f"{i:08d}"}) + "\n")
    return str(path)


@pytest.mark.parametrize("streaming", [False, True])
def test_local_dataset_default_split_resume_and_repeat(tmp_path, streaming):
    path = _json_text(tmp_path / "sample.jsonl", 1072)

    def make():
        ds = build_dataset("json", data_files=path, dataset_split=None, dp_degree=1, num_workers=0,
                           streaming=streaming, seed=27)
        return build_dataloader(ds, DummyTokenizer(), rank=0, world_size=1, batch_size=4, seq_len=8, num_workers=0)

    dl = make()
    it = iter(dl)
    head = [next(it)["input_ids"] for _ in range(5)]
    checkpoint = dl.state_dict()
    # Cross the end of the shuffle buffer and then the epoch boundary.
    expected = [next(it)["input_ids"] for _ in range(270)]
    epoch = torch.cat(head + expected)[:1072]
    assert len(torch.unique(epoch, dim=0)) == 1072
    assert not torch.equal(epoch[0], torch.tensor(list(b"00000000")))
    resumed = make()
    resumed.load_state_dict(checkpoint)
    _assert_equal_sequences(collect(resumed, len(expected)), expected)


@pytest.mark.parametrize("streaming", [False, True])
def test_multiple_sources_text_and_content(tmp_path, streaming):
    size = 620 if streaming else 11
    paths = [_json_text(tmp_path / "a.jsonl", size), _json_text(tmp_path / "b.jsonl", size + 2, "content")]

    def make():
        ds = build_dataset("json,json", data_files=",".join(paths), data_probs="0.5,0.5",
                           dp_degree=1, num_workers=0, streaming=streaming, seed=42)
        return build_dataloader(ds, DummyTokenizer(), rank=0, world_size=1, batch_size=1, seq_len=8)

    dl = make()
    it = iter(dl)
    for _ in range(5):
        next(it)
    state = dl.state_dict()
    expected = [next(it)["input_ids"] for _ in range(52)]
    resumed = make()
    resumed.load_state_dict(state)
    _assert_equal_sequences(collect(resumed, len(expected)), expected)


def test_streaming_multiworker_resume_and_sharding(tmp_path):
    for i in range(4):
        (tmp_path / f"{i}.jsonl").write_text(
            ''.join(json.dumps({"text": f"{i}{row:07d}"}) + "\n" for row in range(1050))
        )

    def make(rank):
        ds = build_dataset("json", data_files=str(tmp_path / "*.jsonl"), streaming=True,
                           dp_degree=2, num_workers=2, seed=42)
        return build_dataloader(ds, DummyTokenizer(), rank=rank, world_size=2, batch_size=1,
                                seq_len=8, num_workers=2, snapshot_every_n_steps=3)

    rows = set()
    for rank in range(2):
        dl = make(rank)
        it = iter(dl)
        for _ in range(5):
            rows.add(next(it)["input_ids"][0, 0].item())
        state = dl.state_dict()
        expected = [next(it)["input_ids"] for _ in range(18)]
        del it, dl
        resumed = make(rank)
        resumed.load_state_dict(state)
        _assert_equal_sequences(collect(resumed, len(expected)), expected)
    assert rows == set(b"0123")


def test_nonstreaming_split_and_single_long_document(tmp_path):
    path = _json_text(tmp_path / "sample.jsonl", 5)

    def make():
        ds = build_dataset("json", dataset_split="train[3:4]", data_files=path, dp_degree=1, num_workers=0)
        return build_dataloader(ds, DummyTokenizer(), rank=0, world_size=1, batch_size=1, seq_len=2)

    dl = make()
    it = iter(dl)
    next(it)
    state = dl.state_dict()
    resumed = make()
    resumed.load_state_dict(state)
    assert torch.cat(collect(resumed, 7), dim=1).tolist() == [list(b"00000300000003")]


@pytest.mark.parametrize("streaming", [False, True])
def test_hf_public_methods_and_preprocessing(tmp_path, streaming):
    path = _json_text(tmp_path / "sample.jsonl", 17)
    ds = build_dataset("json", data_files=path, streaming=streaming, num_workers=0, seed=42)
    assert isinstance(ds, IterableDataset if streaming else Dataset)
    if streaming:
        preview = ds.map(lambda row: {"text": "new!"}).select_columns("text").take(3)
        assert list(preview) == [{"text": "new!"}] * 3
        # DataLoader must respect transformations applied by the caller.
        transformed = build_dataloader(preview, DummyTokenizer(), 0, 1, 1, 4)
        assert next(iter(transformed))["input_ids"].tolist() == [list(b"new!")]
        loader = build_dataloader(ds, DummyTokenizer(), 0, 1, 1, 8)
        assert isinstance(loader.dataset.data, ResumableShuffle)
    out = str(tmp_path / "saved")
    preprocess(ds, DummyTokenizer(), out, batch_size=4, num_workers=0)
    saved = load_from_disk(out)
    assert sorted(saved["input_ids"]) == [list(f"{i:08d}".encode()) for i in range(17)]
    assert list(saved["bits_per_token"]) == [8.0] * 17


@pytest.mark.parametrize("field", ["text", "content"])
@pytest.mark.parametrize("streaming", [False, True])
def test_text_precedes_token_ids_unless_packed(tmp_path, field, streaming):
    paths = []
    for i in range(2):
        path = tmp_path / f"{i}.jsonl"
        path.write_text(json.dumps({field: "abcd", "input_ids": [9, 8, 7, 6]}) + "\n")
        paths.append(str(path))
    for n in (1, 2):
        ds = build_dataset(",".join(["json"] * n), data_files=",".join(paths[:n]), data_probs="0.5,0.5" if n == 2 else None,
                           dp_degree=1, num_workers=0, streaming=streaming, seed=17)
        raw = build_dataloader(ds, DummyTokenizer(), 0, 1, 1, 4)
        assert next(iter(raw))["input_ids"].tolist() == [list(b"abcd")]
        packed = build_dataloader(ds, DummyTokenizer(), 0, 1, 1, 4, packed=True)
        assert next(iter(packed))["input_ids"].tolist() == [[9, 8, 7, 6]]


def test_packed_mode_must_match_columns():
    with pytest.raises(ValueError, match="training.packed = true"):
        next(iter(build_dataloader(Dataset.from_dict({"input_ids": [[1, 2]]}), DummyTokenizer(), 0, 1, 1, 2)))
    with pytest.raises(ValueError, match="requires an input_ids column"):
        next(iter(build_dataloader(Dataset.from_dict({"text": ["ab"]}), DummyTokenizer(), 0, 1, 1, 2, packed=True)))


def test_legacy_collator_precomputed_shape():
    collator = DataCollatorForLanguageModeling(DummyTokenizer(), context_len=1, varlen=True)
    batch = collator([{"input_ids": [1, 2, 3, 4], "cu_seqlens": [0, 2, 4]}])
    assert batch["cu_seqlens"].tolist() == [[0, 2, 4]]
    assert batch["cu_seqlens"].dtype == torch.int32


def test_original_config_and_packed_opt_in(tmp_path):
    cfg = JobConfig()
    base = ["--job.config_file", "flame/models/fla.toml"]
    cfg.parse_args(base)
    assert cfg.training.dataset_split is None
    assert cfg.training.packed is False
    cfg.parse_args(base + ["--training.packed"])
    assert cfg.training.packed is True
    path = tmp_path / "packed.toml"
    path.write_text('[model]\nconfig = "test"\ntokenizer_path = "test"\n[training]\npacked = true\n')
    cfg.parse_args(["--job.config_file", str(path)])
    assert cfg.training.packed is True


def test_old_streaming_checkpoint_error_is_actionable(tmp_path):
    path = _json_text(tmp_path / "sample.jsonl", 3)
    ds = build_dataset("json", data_files=path, streaming=True, seed=42)
    dl = build_dataloader(ds, DummyTokenizer(), 0, 1, 1, 8)
    dl.dataset.load_state_dict({"states": {"examples_iterable": {}, "epoch": 0}, "tokens": []})
    with pytest.raises(ValueError, match="original Flame and Datasets"):
        next(iter(dl))


def test_resume_from_original_text_loader_state():
    source = Dataset.from_dict({"text": ["abcdef", "ghij", "klmno"]}).to_iterable_dataset()
    # main stores the HF cursor after the first document and the unused
    # tokens from that document. The first window was "abcd".
    cursor = source.shard(1, 0)
    next(iter(cursor))
    legacy = {"states": cursor.state_dict(), "tokens": list(b"ef")}
    loader = build_dataloader(source, DummyTokenizer(), 0, 1, 1, 4)
    loader.dataset.load_state_dict(legacy)
    assert torch.cat(collect(loader, 3), dim=1).tolist() == [list(b"efghijklmnoa")]


def test_transform_before_training_shuffle(tmp_path):
    path = _json_text(tmp_path / "sample.jsonl", 25)

    def make():
        ds = build_dataset("json", data_files=path, streaming=True, seed=None)
        mapped = ds.map(lambda row: {"text": "X" + row["text"]})
        return build_dataloader(shuffle(mapped, seed=42, buffer_size=8), DummyTokenizer(), 0, 1, 1, 9)

    loader = make()
    it = iter(loader)
    for _ in range(4):
        assert next(it)["input_ids"][0, 0].item() == ord("X")
    checkpoint = loader.state_dict()
    expected = [next(it)["input_ids"] for _ in range(24)]
    resumed = make()
    resumed.load_state_dict(checkpoint)
    _assert_equal_sequences(collect(resumed, len(expected)), expected)
