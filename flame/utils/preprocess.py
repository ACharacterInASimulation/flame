# -*- coding: utf-8 -*-
# Copyright (c) 2023-2025, Songlin Yang, Yu Zhang

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Dict, List

import pyarrow as pa
from datasets import Dataset, IterableDataset
from torchtitan.tools.logging import logger
from transformers import AutoTokenizer, PreTrainedTokenizer

from flame.data import build_dataset


def tokenize(
    examples: Dict[str, List[Any]],
    tokenizer: PreTrainedTokenizer,
) -> Dict:
    if 'text' in examples and 'content' in examples:
        samples = [text if text is not None else content for text, content in zip(examples['text'], examples['content'])]
    elif 'text' in examples:
        samples = examples['text']
    elif 'content' in examples:
        samples = examples['content']
    else:
        raise ValueError(f'No "text" or "content" field found in examples:\n{examples}')
    input_ids = tokenizer(samples)['input_ids']
    bits_per_token = [len(text.encode()) * 8 / len(ids) if ids else 0.0 for text, ids in zip(samples, input_ids)]
    return {'input_ids': input_ids, 'bits_per_token': bits_per_token}


def preprocess(dataset, tokenizer, path, batch_size, num_workers):
    """Tokenize a map-style dataset or a stream and write a HF save_to_disk directory."""
    if isinstance(dataset, IterableDataset):
        # Stream batches to a memory-mapped Arrow file. This avoids pickling
        # the live stream, and only the current batch has to fit in memory.
        schema = pa.schema([('input_ids', pa.list_(pa.int32())), ('bits_per_token', pa.float64())])
        with TemporaryDirectory() as cache:
            arrow = str(Path(cache) / 'tokens.arrow')
            with pa.OSFile(arrow, 'wb') as sink, pa.ipc.new_stream(sink, schema) as writer:
                for batch in dataset.iter(batch_size=batch_size):
                    writer.write_batch(pa.RecordBatch.from_pydict(tokenize(batch, tokenizer), schema=schema))
            Dataset.from_file(arrow).save_to_disk(path)
        return

    tokenized = dataset.map(
        tokenize,
        fn_kwargs={'tokenizer': tokenizer},
        batched=True,
        batch_size=batch_size,
        remove_columns=dataset.column_names or list(next(iter(dataset))),
        num_proc=num_workers or None,
        desc="Running tokenizer on dataset",
    )
    tokenized.save_to_disk(path)


if __name__ == '__main__':
    from torchtitan.tools.logging import init_logger

    init_logger()
    parser = argparse.ArgumentParser(description='Preprocess the dataset.')
    parser.add_argument(
        '--dataset',
        default='HuggingFaceFW/fineweb-edu',
        help='Dataset to use, with comma separated values',
    )
    parser.add_argument(
        '--dataset_name',
        default='sample-100BT',
        help='The name of the dataset config, with comma separated values if provided',
    )
    parser.add_argument(
        '--dataset_split',
        default='train',
        help='Dataset split to use, with comma separated values if provided',
    )
    parser.add_argument(
        '--data_dir',
        default=None,
        help='Data dirs to use, with comma separated values if provided',
    )
    parser.add_argument(
        '--data_files',
        default=None,
        help='Data files to use, with comma separated values if provided',
    )
    parser.add_argument(
        '--data_probs',
        default=None,
        help='Data sampling probabilities, with comma separated values if provided',
    )
    parser.add_argument(
        '--streaming',
        action='store_true',
        help='Whether to use streaming mode',
    )
    parser.add_argument(
        '--num_workers',
        type=int,
        default=64,
        help='Number of workers to use for preprocessing',
    )
    parser.add_argument(
        '--seed',
        type=int,
        default=42,
        help='Random seed for preprocessing',
    )
    parser.add_argument(
        '--path',
        default='data',
        help='Path to save the preprocessed dataset',
    )
    parser.add_argument(
        '--tokenizer',
        default='fla-hub/transformer-1.3B-100B',
        help='Tokenizer to use',
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=2048,
        help="Batch size for processing"
    )
    args = parser.parse_args()

    logger.info(f'Loading tokenizer {args.tokenizer}')
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)
    logger.info(f'{tokenizer}')
    logger.info(f'Loading dataset {args.dataset} {args.dataset_name} {args.dataset_split}')
    dataset = build_dataset(
        dataset=args.dataset,
        dataset_name=args.dataset_name,
        dataset_split=args.dataset_split,
        data_dir=args.data_dir,
        data_files=args.data_files,
        data_probs=args.data_probs,
        streaming=args.streaming,
        num_workers=args.num_workers,
        seed=args.seed,
    )
    logger.info(f'Tokenizing and processing the dataset with batch size {args.batch_size}')
    logger.info(f'Saving tokenized dataset to {args.path}')
    preprocess(dataset, tokenizer, args.path, args.batch_size, args.num_workers)
