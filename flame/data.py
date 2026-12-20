# -*- coding: utf-8 -*-

from __future__ import annotations

import pickle
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Union

import numpy as np
import torch
from datasets import Dataset, DatasetDict, IterableDataset, interleave_datasets, load_dataset, load_from_disk
from torch.distributed.checkpoint.stateful import Stateful
from torch.utils.data import IterableDataset as TorchIterableDataset
from torchdata.stateful_dataloader import StatefulDataLoader
from torchtitan.tools.logging import logger
from transformers import PreTrainedTokenizer

from flame.packed import PackedRows, PackedSource, packed_example


class BufferShuffledIterableDataset(IterableDataset):
    def __init__(
        self,
        dataset: Dataset,
        tokenizer: PreTrainedTokenizer,
        seq_len: int = 2048,
        rank: int = 0,
        world_size: int = 1,
        buffer_size: int = 1024,
    ) -> BufferShuffledIterableDataset:
        self.dataset = dataset
        self.tokenizer = tokenizer

        self.data = dataset.shard(world_size, rank)
        self.seq_len = seq_len

        self.rank = rank
        self.world_size = world_size
        self.buffer_size = buffer_size

        if tokenizer.vocab_size < torch.iinfo(torch.uint16).max:
            self.dtype = torch.uint16
        elif tokenizer.vocab_size < torch.iinfo(torch.uint32).max:
            self.dtype = torch.uint32
        else:
            self.dtype = torch.uint64
        self.states = None
        self.buffer = torch.tensor([], dtype=self.dtype)
        self.tokens = []
        self.rand_id = 0
        self.token_id = 0
        self.rng_state = None
        self._epoch = 0

    def __iter__(self):
        g = torch.Generator()
        g.manual_seed(self._epoch + self.rank)
        if self.rng_state is not None:
            g.set_state(self.rng_state)

        rand_it = self.randint(0, self.buffer_size, g=g)
        if self.states is not None:
            self.data.load_state_dict(self.states)

        # max number of tokens allowed in the chunk buffer
        n_tokens = self.buffer_size * self.seq_len

        while True:
            for sample in self.tokenize(self.data):
                # keep appending the samples to the token buffer
                self.tokens += sample
                # if the token buffer is full, start sampling
                # NOTE: we first convert the token ids to a tensor of shape [n_chunks, seq_len] for efficiency
                if len(self.buffer) == 0 and len(self.tokens) >= n_tokens:
                    self.buffer = torch.tensor(self.tokens[:n_tokens], dtype=self.dtype).view(self.buffer_size, -1)
                    self.tokens = self.tokens[n_tokens:]
                if len(self.buffer) == self.buffer_size:
                    yield from self.sample(rand_it)

            n_chunks = len(self.tokens) // self.seq_len
            # handle the left tokens in the buffer
            if n_chunks > 0:
                n_tokens = n_chunks * self.seq_len
                indices = torch.randperm(n_chunks, generator=g).tolist()
                self.buffer = torch.tensor(self.tokens[:n_tokens], dtype=torch.long).view(n_chunks, -1)
                self.tokens = self.tokens[n_tokens:]
                for i in indices:
                    yield {'input_ids': self.buffer[i]}

    def tokenize(self, data, batch_size: int = 64):
        texts, states = [], []
        for sample in data:
            texts.append(sample['text'])
            states.append(self.data.state_dict())
            if len(texts) == batch_size:
                for s, tokenized in zip(states, self.tokenizer(texts, return_attention_mask=False)['input_ids']):
                    self.states = s
                    yield tokenized
                texts, states = [], []
        if len(texts) > 0:
            for s, tokenized in zip(states, self.tokenizer(texts, return_attention_mask=False)['input_ids']):
                self.states = s
                yield tokenized

    def sample(self, indices):
        n_tokens = (len(self.tokens) // self.seq_len) * self.seq_len
        while self.token_id < n_tokens:
            i = next(indices)
            start, end = self.token_id, self.token_id + self.seq_len
            self.token_id += self.seq_len
            yield {'input_ids': self.buffer[i].to(torch.long)}
            self.buffer[i] = torch.tensor(self.tokens[start:end], dtype=self.dtype)
        self.token_id = 0
        self.tokens = self.tokens[n_tokens:]

    def randint(self, low: int, high: int, buffer_size: int = 1024, g: torch.Generator = torch.Generator()) -> Iterable[int]:
        indices = torch.empty(buffer_size, dtype=torch.long)
        while True:
            # record the generator states before sampling
            self.rng_state = g.get_state()
            indices = torch.randint(low, high, (buffer_size,), out=indices, generator=g)
            for i in indices[self.rand_id:].tolist():
                self.rand_id += 1
                yield i
            self.rand_id = 0

    def set_epoch(self, epoch):
        self._epoch = epoch
        if hasattr(self.dataset, 'set_epoch'):
            self.dataset.set_epoch(epoch)

    def state_dict(self):
        return {
            'states': self.states,
            'buffer': self.buffer.clone(),
            'tokens': deepcopy(self.tokens),
            'rand_id': self.rand_id,
            'token_id': self.token_id,
            'rng_state': self.rng_state,
            'epoch': self._epoch,
        }

    def load_state_dict(self, state_dict):
        self.states = state_dict['states']
        self.buffer = state_dict['buffer'].clone()
        self.tokens = deepcopy(state_dict['tokens'])
        self.rand_id = state_dict['rand_id']
        self.token_id = state_dict['token_id']
        self.rng_state = state_dict['rng_state'].clone() if state_dict['rng_state'] is not None else None
        self._epoch = state_dict['epoch']


class OnlineTokenizedIterableDataset(TorchIterableDataset):
    """Pack tokenized text into windows or forward a prepacked HF row unchanged."""

    def __init__(
        self, dataset, tokenizer: PreTrainedTokenizer, seq_len: int = 2048, rank: int = 0,
        world_size: int = 1, packed: bool = False,
    ) -> None:
        self.dataset = dataset
        self.tokenizer = tokenizer
        self.packed = packed

        self.data = dataset.shard(world_size, rank)
        self.seq_len = seq_len
        self.rank = rank
        self.world_size = world_size

        self.states = None
        self.tokens = []

    def __iter__(self):
        if self.states is not None:
            self.data.load_state_dict(self.states)

        # A checkpoint may have been taken partway through a long document.
        yield from self._chunks()
        while True:
            resumed = self.states is not None
            seen = False
            if self.packed:
                for row in self.data:
                    if row.get('input_ids') is None:
                        raise ValueError("training.packed requires an input_ids column in every row")
                    self.states = self.data.state_dict()
                    seen = True
                    yield packed_example(row, self.seq_len)
            else:
                for sample in self.tokenize(self.data):
                    if len(sample) == 0:
                        continue
                    seen = True
                    self.tokens.extend(sample)
                    yield from self._chunks()
            if not seen and not resumed:
                raise ValueError("Empty training shard. Check the dataset split and number of workers.")
            # HF keeps the starting checkpoint on the iterable. A new pass must
            # start at the beginning, even when we resumed at the very last row.
            self.data = self.dataset.shard(self.world_size, self.rank)
            self.states = None

    def _chunks(self):
        while len(self.tokens) >= self.seq_len:
            input_ids = torch.tensor(self.tokens[:self.seq_len], dtype=torch.long)
            self.tokens = self.tokens[self.seq_len:]
            yield {'input_ids': input_ids}

    def tokenize(self, data, buffer_size: int = 64):
        texts, states = [], []

        def encode():
            for state, ids in zip(states, self.tokenizer(texts, return_attention_mask=False)['input_ids']):
                self.states = state
                yield ids
            texts.clear()
            states.clear()

        for sample in data:
            text = sample.get('text')
            if text is None:
                text = sample.get('content')
            if text is None:
                raise ValueError(
                    "No 'text' or 'content' field found. For fixed-length input_ids set training.packed = true."
                )
            texts.append(text)
            states.append(data.state_dict())
            if len(texts) == buffer_size:
                yield from encode()
        if texts:
            yield from encode()

    def state_dict(self):
        return {'states': self.states, 'tokens': self.tokens.copy()}

    def load_state_dict(self, state_dict):
        self.states = state_dict['states']
        self.tokens = state_dict['tokens'].copy()


class ResumableShuffle(TorchIterableDataset):
    """Shuffle a stream using only public HF iteration, sharding and checkpoint APIs.

    HF's streaming shuffle discards the buffer on resume. Keep the source cursor,
    immutable examples and RNG together, including while draining the final buffer.
    """

    def __init__(self, dataset, generator, buffer_size):
        self.dataset = dataset
        self.generator = generator
        self.buffer_size = buffer_size
        self.rng = deepcopy(generator)
        self.buffer = []
        self.draining = False
        self.resume = None

    def shard(self, num_shards, index):
        return ResumableShuffle(self.dataset.shard(num_shards, index), self.generator, self.buffer_size)

    def __iter__(self):
        self.rng = deepcopy(self.generator)
        self.buffer = []
        self.draining = False
        if self.resume is not None:
            self.rng.bit_generator.state = self.resume['rng']
            self.buffer = self.resume['buffer'].copy()
            self.draining = self.resume['draining']
            if not self.draining:
                self.dataset.load_state_dict(self.resume['source'])
            self.resume = None

        if not self.draining:
            for row in self.dataset:
                if len(self.buffer) < self.buffer_size:
                    self.buffer.append(row)
                else:
                    i = self.rng.integers(self.buffer_size)
                    self.buffer[i], row = row, self.buffer[i]
                    yield row
            self.draining = True
            self.rng.shuffle(self.buffer)
        while self.buffer:
            yield self.buffer.pop()

    def state_dict(self):
        return {
            'source': self.dataset.state_dict(),
            'rng': self.rng.bit_generator.state,
            'buffer': self.buffer.copy(),
            'draining': self.draining,
        }

    def load_state_dict(self, state_dict):
        if not {'source', 'rng', 'buffer', 'draining'} <= state_dict.keys():
            raise ValueError(
                "Incompatible streaming dataloader checkpoint. Resume with the original Flame and Datasets "
                "versions or start a new data stream."
            )
        self.resume = state_dict


def shuffle(dataset: IterableDataset, seed: int = 42, generator=None, buffer_size: int = 1024):
    """Return a native HF stream and defer Flame's checkpointable shuffle to training."""
    if generator is None:
        result = dataset.shuffle(seed=seed, buffer_size=buffer_size)
        generator = np.random.default_rng(seed)
    else:
        result = dataset.shuffle(generator=generator, buffer_size=buffer_size)
    # Keep the public HF view usable for map/take/preprocessing. When passed
    # straight to build_dataloader, shuffle the original source exactly once.
    result._flame_shuffle = (dataset, deepcopy(generator), buffer_size)
    return result


@dataclass
class DataCollatorForLanguageModeling:
    """
    Data collator used for language modeling. Inputs are dynamically padded if `varlen=False`.
    If `varlen=True`, sequences are expected to be concatenated, and labels match inputs.

    Args:
        tokenizer ([`PreTrainedTokenizer`] or [`PreTrainedTokenizerFast`]):
            The tokenizer used for encoding the data.
        context_len (`int`, optional):
            When `varlen=True`, sequences longer than this length within a document
            (as determined by `cu_seqlens`) will be further chunked.
        varlen (`bool`):
            Whether to handle variable length concatenated sequences (`True`) or padded batches (`False`).
        packed_eos_id (`int`, optional):
            Token marking the end of each document in a local packed corpus.
        packed (`bool`):
            Validate and split precomputed boundaries for packed training rows.

    Returns:
        A dictionary with the following keys:
        - `input_ids`: Tensor of input IDs. Shape `[batch_size, seq_len]` if `varlen=False`, `[1, total_len]` if `varlen=True`.
        - `labels`: Tensor of labels. Shape matches `input_ids`. Padding positions are masked with -100 if `varlen=False`.
        - `attention_mask`: Tensor indicating non-padding tokens (only if `varlen=False`). Shape matches `input_ids`.
        - `cu_seqlens`: Flat cumulative lengths for packed training or inferred boundaries.
          The original direct collator interface preserves `[1, N]` for supplied boundaries.

    NOTE: When `varlen=True`, the `batch_size` must be 1.
    """

    tokenizer: PreTrainedTokenizer
    context_len: Optional[int] = None
    varlen: bool = False
    packed_eos_id: Optional[int] = None
    packed: bool = False

    def __call__(self, examples: List[Union[List[int], Dict[str, Any]]]) -> Dict[str, Any]:
        if not isinstance(examples[0], Dict):
            examples = [{'input_ids': example} for example in examples]

        def tensorize(example: Dict[str, Any]) -> Dict[str, Any]:
            tensorized = {}
            for key in ['input_ids', 'cu_seqlens']:
                if key not in example:
                    continue
                if isinstance(example[key], List):
                    tensorized[key] = torch.tensor(example[key], dtype=torch.long)
                elif isinstance(example[key], np.ndarray):
                    tensorized[key] = torch.from_numpy(example[key])
                else:
                    tensorized[key] = example[key]
            return tensorized

        examples = list(map(tensorize, examples))

        if not self.varlen:
            # --- Handling for varlen=False (Batch Padding) ---
            length_of_first = examples[0]['input_ids'].size(0)
            needs_padding = not all(example['input_ids'].size(0) == length_of_first for example in examples)

            if needs_padding:
                # Check for pad token if padding is actually required
                if self.tokenizer.pad_token_id is None:
                    raise ValueError(
                        f'You are attempting to pad samples but the tokenizer you are using '
                        f'({self.tokenizer.__class__.__name__}) does not have a pad token.'
                    )
                # Pad using the tokenizer, ensuring attention_mask is returned
                batch = self.tokenizer.pad(examples, return_tensors='pt', return_attention_mask=True)
            else:
                # No padding needed, stack directly and create a full attention mask
                input_ids = torch.stack([example['input_ids'] for example in examples], dim=0)
                batch = {
                    'input_ids': input_ids,
                    # Create attention mask of all ones
                    'attention_mask': torch.ones_like(input_ids),
                }

            # Create labels by cloning input_ids
            labels = batch['input_ids'].clone()
            # Mask labels only where attention_mask is 0 (padding positions)
            if 'attention_mask' in batch:
                labels[batch['attention_mask'] == 0] = -100
            batch['labels'] = labels

        else:
            # --- Handling for varlen=True (Concatenated Sequences) ---
            if len(examples) > 1:
                raise ValueError('The batch size must be 1 for inputs with variable lengths (varlen=True).')

            ids = examples[0]['input_ids']
            # A single packed row may otherwise reference an entire Parquet
            # record batch when transferred from a DataLoader worker.
            batch = {'input_ids': torch.stack([ids])}
            if 'cu_seqlens' in examples[0]:
                boundaries = examples[0]['cu_seqlens']
                if not self.packed:
                    batch['cu_seqlens'] = boundaries.unsqueeze(0).to(dtype=torch.int32)
                    batch['labels'] = batch['input_ids'].clone()
                    return batch
                if (boundaries.ndim != 1 or boundaries.numel() < 2 or boundaries[0] != 0
                        or boundaries[-1] != ids.numel() or not torch.all(boundaries[1:] > boundaries[:-1])):
                    raise ValueError("cu_seqlens must increase strictly from 0 to the packed row length")
            else:
                # A manifest EOS identifies the end of a document even for a
                # tokenizer that uses the same ID for BOS and EOS.
                if self.packed_eos_id is not None:
                    cuts = torch.where(ids == self.packed_eos_id)[0] + 1
                elif self.tokenizer.bos_token_id is not None:
                    cuts = torch.where(ids == self.tokenizer.bos_token_id)[0]
                elif self.tokenizer.eos_token_id is not None:
                    cuts = torch.where(ids == self.tokenizer.eos_token_id)[0] + 1
                else:
                    raise ValueError("varlen=True requires cu_seqlens, a BOS token or an EOS token")
                cuts = cuts[(cuts > 0) & (cuts < ids.numel())]
                boundaries = torch.cat([ids.new_zeros(1), cuts, ids.new_tensor([ids.numel()])])

            if self.context_len is not None and torch.any(boundaries.diff() > self.context_len):
                points = boundaries.tolist()
                starts = [i for a, b in zip(points, points[1:]) for i in range(a, b, self.context_len)]
                boundaries = ids.new_tensor(starts + [ids.numel()])
            batch['cu_seqlens'] = boundaries.to(dtype=torch.int32)
            batch['labels'] = batch['input_ids'].clone()

        return batch


class ParallelAwareDataLoader(StatefulDataLoader, Stateful):
    """
    A wrapper around the StatefulDataLoader that ensures that the state is stored only once per DP rank.
    """

    def __init__(
        self,
        rank: int,
        dataset: TorchIterableDataset,
        batch_size: int,
        collate_fn: Callable,
        num_workers: int = 0,
        pin_memory: bool = False,
        prefetch_factor: Optional[int] = 2,
        persistent_workers: bool = False,
        snapshot_every_n_steps: Optional[int] = 1,
    ):
        super().__init__(
            dataset=dataset,
            batch_size=batch_size,
            collate_fn=collate_fn,
            num_workers=num_workers,
            pin_memory=pin_memory,
            prefetch_factor=prefetch_factor if num_workers else None,
            persistent_workers=persistent_workers and num_workers > 0,
            snapshot_every_n_steps=snapshot_every_n_steps,
        )
        self.rank = rank

    def state_dict(self) -> Dict[str, Any]:
        # Store state only for dp rank to avoid replicating the same state across other dimensions
        return {f'rank_{self.rank}': pickle.dumps(super().state_dict())}

    def load_state_dict(self, state_dict: Dict[str, Any]) -> None:
        # State being empty is valid
        if not state_dict:
            return

        if f'rank_{self.rank}' not in state_dict:
            logger.warning(f'DataLoader state is empty for dp rank {self.rank}, expected key rank_{self.rank}')
            return
        super().load_state_dict(pickle.loads(state_dict[f'rank_{self.rank}']))


def _load_source(path, name, split, directory, filenames, streaming, num_workers, min_shards):
    # save_to_disk creates a memory-mapped Dataset or DatasetDict, which
    # load_dataset cannot open. Keep the same sharding path as other local data.
    if (Path(path) / 'state.json').is_file() or (Path(path) / 'dataset_dict.json').is_file():
        if directory or filenames:
            raise ValueError("Point dataset directly at the save_to_disk directory without data_dir or data_files")
        saved = load_from_disk(path)
        if isinstance(saved, DatasetDict):
            return saved[split]
        if split not in ('train', str(saved.split)):
            raise ValueError(f"Single saved dataset has no split {split!r}")
        return saved

    args = dict(path=path, name=name, split=split, data_dir=directory, data_files=filenames)
    if streaming:
        stream = load_dataset(**args, streaming=True)
        if not min_shards or stream.num_shards >= min_shards:
            return stream
        logger.warning(
            f"{path} has {stream.num_shards} shards. Disabling streaming to create {min_shards} shards."
        )
    return load_dataset(**args, streaming=False, num_proc=num_workers or None)


def build_dataset(
    dataset: str,
    dataset_name: str = None,
    dataset_split: str = 'train',
    data_dir: str = None,
    data_files: str = None,
    data_probs: Union[str, List[float]] = None,
    streaming: bool = False,
    dp_degree: Optional[int] = None,
    num_workers: int = 32,
    seed: Optional[int] = None,
):
    if dataset in ('packed_parquet', 'packed_bin'):
        if not data_dir or data_files or data_probs:
            raise ValueError(f"{dataset} expects a single data_dir containing dataset_manifest.json")
        return PackedSource(dataset, data_dir, dataset_split or 'train', seed)

    paths = str(dataset).split(',')
    count = len(paths)

    def options(value, field, default=None):
        if value is None or value == default:
            return [default] * count
        values = value.split(',') if isinstance(value, str) and count > 1 else [value]
        if len(values) != count:
            raise ValueError(f"Expected one {field} per dataset, got {len(values)} for {count} datasets")
        return [v or default for v in values]

    names = options(dataset_name, 'dataset_name')
    splits = options(dataset_split, 'dataset_split', 'train')
    dirs = options(data_dir, 'data_dir')
    files = options(data_files, 'data_files')
    if count > 1:
        if data_probs is None:
            raise ValueError("Data sampling probabilities are required if using multiple datasets")
        probs = data_probs.split(',') if isinstance(data_probs, str) else data_probs
        if len(probs) != count:
            raise ValueError("Expected one sampling probability per dataset")
        probs = [float(p) for p in probs]

    min_shards = dp_degree * max(1, num_workers) if dp_degree else None
    subsets = []
    has_stream = False
    for path, name, split, directory, filenames in zip(paths, names, splits, dirs, files):
        subset = _load_source(path, name, split, directory, filenames, streaming, num_workers, min_shards)
        if count > 1:
            # Normalize map-style columns before converting to streams. An
            # iterable rename can lose the interleave cursor on Datasets 3/4.
            columns = subset.column_names or list(next(iter(subset)))
            if not any(c in columns for c in ('text', 'content', 'input_ids')):
                raise ValueError(f"Subset {path} has no 'text', 'content' or 'input_ids' column")
            subset = subset.select_columns([c for c in ('text', 'content', 'input_ids', 'cu_seqlens') if c in columns])
            if 'content' in columns and 'text' not in columns and isinstance(subset, Dataset):
                subset = subset.rename_column('content', 'text')
        if isinstance(subset, Dataset):
            if seed is not None:
                subset = subset.shuffle(seed=seed)
            if min_shards:
                subset = subset.to_iterable_dataset(num_shards=min_shards)
        else:
            has_stream = True
        subsets.append(subset)

    result = subsets[0]
    if count > 1:
        logger.info(f"Interleaving {paths} with probabilities {probs}")
        result = interleave_datasets(subsets, probabilities=probs, stopping_strategy="all_exhausted", seed=seed)
    logger.info(f"{result}")
    if has_stream and seed is not None:
        # A single shuffle after interleaving keeps all source cursors together.
        return shuffle(result, seed=seed)
    return result


def build_dataloader(
    dataset,
    tokenizer: PreTrainedTokenizer,
    rank: int,
    world_size: int,
    batch_size: int,
    seq_len: int,
    context_len: Optional[int] = None,
    varlen: bool = False,
    num_workers: int = 0,
    pin_memory: bool = False,
    persistent_workers: bool = False,
    snapshot_every_n_steps: Optional[int] = 1,
    prefetch_factor: int = 2,
    packed: bool = False,
):
    if seq_len <= 0:
        raise ValueError("seq_len must be positive")
    collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, context_len=context_len, varlen=varlen, packed=packed)
    if isinstance(dataset, PackedSource):
        dataset = PackedRows(dataset, seq_len, rank, world_size, num_workers)
        collator.packed_eos_id = dataset.eos_token_id
    else:
        if isinstance(dataset, Dataset):
            dataset = dataset.to_iterable_dataset(num_shards=world_size * max(1, num_workers))
        if hasattr(dataset, '_flame_shuffle'):
            dataset = ResumableShuffle(*dataset._flame_shuffle)
        dataset = OnlineTokenizedIterableDataset(
            dataset=dataset, tokenizer=tokenizer, seq_len=seq_len, rank=rank, world_size=world_size, packed=packed
        )
    return ParallelAwareDataLoader(
        rank=rank,
        dataset=dataset,
        batch_size=batch_size,
        collate_fn=collator,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=persistent_workers,
        snapshot_every_n_steps=snapshot_every_n_steps,
        prefetch_factor=prefetch_factor,
    )
