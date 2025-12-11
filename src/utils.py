#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Utilities for corpus processing and embeddings extraction workflow.
"""

import csv
import os
import re
import sys
import logging
from datetime import datetime
from pathlib import Path
from typing import List, Tuple, Optional, Dict, Any
from dataclasses import dataclass

from transformers import AutoTokenizer, AutoModel
from tqdm import tqdm
import pandas as pd
import numpy as np


def setup_logger(log_file: Optional[str] = None, level: int = logging.INFO) -> logging.Logger:
    """Create or return a shared logger for processing."""
    logger = logging.getLogger("geode")
    if logger.handlers:
        return logger
    logger.setLevel(level)
    formatter = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s")
    
    if log_file:
        file_handler = logging.FileHandler(log_file, encoding="utf-8")
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
    
    return logger


# ============================================================================
# Text processing helpers
# ============================================================================

def simple_sentence_split(text: str) -> List[str]:
    """Split text into sentences using basic punctuation."""
    sentences = re.split(r'(?<=[.!?])\s+', text.strip())
    return [s for s in sentences if s]


def split_sentence_by_words(sentence: str, max_words: int) -> List[str]:
    """
    Split a sentence into chunks with at most max_words words.
    Useful for handling very long sentences that exceed model limits.
    """
    if max_words <= 0:
        return [sentence]

    words = sentence.split()
    if not words or len(words) <= max_words:
        return [sentence]

    chunks: List[str] = []
    current: List[str] = []

    for word in words:
        if len(current) + 1 > max_words:
            chunks.append(' '.join(current))
            current = [word]
        else:
            current.append(word)

    if current:
        chunks.append(' '.join(current))

    return chunks if chunks else [sentence]


def serialize_embedding(embedding: np.ndarray) -> str:
    """
    Serialize an embedding vector to a space-separated string.
    
    Args:
        embedding: NumPy array of embedding values
    
    Returns:
        Space-separated string of float values
    """
    return ' '.join(map(str, embedding.tolist()))


def read_left_context(path: str) -> str:
    """Read left context from file, strip whitespace."""
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Left context file not found: '{path}'\n"
            f"Please check that the file path is correct and the file exists."
        )
    try:
        with open(path, 'r', encoding='utf-8') as f:
            content = f.read().strip()
        if not content:
            raise ValueError(
                f"Left context file is empty: '{path}'\n"
                f"The context file must contain text to use as left context.\n"
            )
        return content
    except PermissionError:
        raise PermissionError(
            f"Permission denied when trying to read: '{path}'\n"
            f"Please check file permissions."
        )
    except UnicodeDecodeError as e:
        raise ValueError(
            f"Failed to decode file '{path}' as UTF-8.\n"
            f"Please ensure the file is UTF-8 encoded.\n"
            f"Error: {str(e)}"
        )


# ============================================================================
# Input/Output functions
# ============================================================================

def load_input_data(input_file: str, format_type: str) -> List[Tuple[str, str, str]]:
    """
    Load input TSV and return list of (doc_id, sentence_id, sentence).
    
    Args:
        input_file: Path to input TSV file
        format_type: Either "documents" (doc_id, text) or "sentences" (doc_id, sentence_id, sentence)
    
    Returns:
        List of (doc_id, sentence_id, sentence) tuples
    """
    if not os.path.exists(input_file):
        raise FileNotFoundError(
            f"Input file not found: '{input_file}'\n"
            f"Please check that the file path is correct and the file exists."
        )
    
    required_cols = ['doc_id', 'text'] if format_type == 'documents' else ['doc_id', 'sentence_id', 'sentence']
    min_cols = len(required_cols)
    data = []
    
    try:
        with open(input_file, 'r', encoding='utf-8') as f:
            reader = csv.reader(f, delimiter='\t')
            
            try:
                header = next(reader)
            except StopIteration:
                raise ValueError(
                    f"Input file is empty: '{input_file}'\n"
                    f"Expected format: {chr(9).join(required_cols)}"
                )
            
            if len(header) < min_cols:
                raise ValueError(
                    f"Invalid header in '{input_file}'\n"
                    f"Expected {min_cols} columns: {', '.join(required_cols)}\n"
                    f"Got {len(header)}: {', '.join(header) if header else '(empty)'}"
                )
            
            header_lower = [col.lower().strip() for col in header[:min_cols]]
            if header_lower != required_cols:
                print(f"Warning: Expected columns {required_cols}, got {header[:min_cols]}")
            
            row_count = 0
            for row_num, row in enumerate(reader, start=2):
                if not row or all(cell.strip() == '' for cell in row):
                    continue
                row_count += 1
                
                if len(row) < min_cols:
                    print(f"Warning: Skipping row {row_num}: expected {min_cols} columns, got {len(row)}")
                    continue
                
                if format_type == 'documents':
                    doc_id, text = row[0].strip(), row[1].strip()
                    if not doc_id or not text:
                        print(f"Warning: Skipping row {row_num}: empty field(s)")
                        continue
                    sentences = simple_sentence_split(text)
                    data.extend((doc_id, str(i), s) for i, s in enumerate(sentences, 1))
                else:
                    doc_id, sent_id, sentence = row[0].strip(), row[1].strip(), row[2].strip()
                    if not (doc_id and sent_id and sentence):
                        print(f"Warning: Skipping row {row_num}: empty field(s)")
                        continue
                    data.append((doc_id, sent_id, sentence))
            
            if row_count == 0:
                raise ValueError(f"No data rows in '{input_file}'")
            if not data:
                raise ValueError(
                    f"No valid data in '{input_file}' ({row_count} rows were malformed)\n"
                    f"Expected format: {chr(9).join(required_cols)}"
                )
    
    except PermissionError:
        raise PermissionError(f"Permission denied: '{input_file}'")
    except UnicodeDecodeError as e:
        raise ValueError(f"File '{input_file}' is not UTF-8 encoded: {e}")
    
    return data


def split_long_inputs(
    rows: List[Tuple[str, str, str]],
    max_sentence_words: int = 0,
    logger: Optional[logging.Logger] = None
) -> Tuple[List[Tuple[str, str, str]], dict]:
    """
    Split sentences longer than the configured limits into multiple chunks.

    Returns:
        (expanded_rows, stats)
        stats = {"split_sentences": int, "total_chunks": int}
    """
    if max_sentence_words <= 0:
        return rows, {"split_sentences": 0, "total_chunks": len(rows)}

    expanded: List[Tuple[str, str, str]] = []
    split_count = 0
    
    for doc_id, sent_id, sentence in rows:
        chunks = split_sentence_by_words(sentence, max_sentence_words)

        if len(chunks) > 1:
            split_count += 1
        
        for idx, chunk in enumerate(chunks, 1):
            new_sent_id = sent_id if len(chunks) == 1 else f"{sent_id}.{idx}"
            expanded.append((doc_id, new_sent_id, chunk))

    stats = {"split_sentences": split_count, "total_chunks": len(expanded)}
    if logger and split_count:
        logger.info(
            "Split %s long sentence(s) into %s chunk(s) (max_words=%s)",
            split_count,
            stats["total_chunks"],
            max_sentence_words
        )
    
    return expanded, stats


def load_completed_docs(output_file: str, output_format: str) -> Tuple[set, int]:
    """
    Load completed doc_ids from an existing output file for resume.
    Returns (doc_id_set, row_count).
    """
    if not os.path.exists(output_file):
        return set(), 0
    
    if output_format == 'tsv':
        doc_ids = set()
        count = 0
        with open(output_file, encoding='utf-8') as f:
            reader = csv.DictReader(f, delimiter='\t')
            for row in reader:
                doc_id = row.get('doc_id')
                if doc_id:
                    doc_ids.add(doc_id)
                count += 1
        return doc_ids, count
    
    elif output_format == 'parquet':
        try:
            df = pd.read_parquet(output_file, columns=['doc_id'])
        except Exception:
            return set(), 0
        return set(df['doc_id'].dropna().astype(str).tolist()), len(df)
    
    elif output_format == 'npz':
        try:
            data = np.load(output_file, allow_pickle=True)
            if 'metadata' in data:
                import json
                metadata = [json.loads(m) for m in data['metadata']]
                doc_ids = set(m.get('doc_id') for m in metadata if m.get('doc_id'))
                return doc_ids, len(metadata)
        except Exception:
            return set(), 0
    
    return set(), 0


# ============================================================================
# Output writers
# ============================================================================

class IncrementalWriter:
    """
    Incrementally write embedding results to disk to limit memory usage.
    Supports TSV, Parquet, and NPZ outputs.
    """

    def __init__(
        self,
        output_file: str,
        output_format: str = 'tsv',
        embedding_level: str = 'token',  # 'token', 'sentence', or 'both'
        layers: Optional[List[int]] = None,
        resume: bool = False,
        existing_rows: int = 0
    ):
        self.output_file = output_file
        self.output_format = output_format
        self.embedding_level = embedding_level
        self.layers = layers
        self.total_rows = existing_rows
        self.resume = resume

        self._csv_handle = None
        self._csv_writer = None
        self._parquet_writer = None
        self._parquet = None
        self._parquet_schema = None
        self._parquet_base_table = None
        self._parquet_resume = False
        self._npz_buffer = []  # For NPZ accumulation
        self._metadata_buffer = []  # For NPZ metadata

        if output_format == 'tsv':
            self._init_tsv_writer()
        elif output_format == 'parquet':
            self._init_parquet_writer()
        elif output_format == 'npz':
            # NPZ requires accumulating all data before writing
            if resume and os.path.exists(output_file):
                # Load existing data
                data = np.load(output_file, allow_pickle=True)
                i = 0
                while f"embedding_{i}" in data:
                    self._npz_buffer.append(data[f"embedding_{i}"])
                    i += 1
                if 'metadata' in data:
                    import json
                    self._metadata_buffer = [json.loads(m) for m in data['metadata']]
        else:
            raise ValueError(f"Unsupported output format: {output_format}")

    def _init_tsv_writer(self):
        """Initialize TSV writer."""
        mode_flag = 'a' if self.resume else 'w'
        self._csv_handle = open(self.output_file, mode_flag, encoding='utf-8', newline='')
        
        # Define columns based on embedding level
        if self.embedding_level == 'token':
            columns = ['doc_id', 'sentence_id', 'token_index', 'token', 'token_decoded', 
                      'is_special', 'embedding']
        elif self.embedding_level == 'sentence':
            columns = ['doc_id', 'sentence_id', 'context_sentence_id', 'embedding']
        else:  # both
            columns = ['doc_id', 'sentence_id', 'token_index', 'token', 'token_decoded', 
                      'is_special', 'token_embedding', 'sentence_embedding']
        
        if self.layers is not None:
            # Add layer-specific columns
            self.columns = []
            for col in columns:
                if col == 'embedding':
                    for layer_idx in self.layers:
                        self.columns.append(f'layer{layer_idx}_embedding')
                elif col in ['token_embedding', 'sentence_embedding']:
                    for layer_idx in self.layers:
                        self.columns.append(f'layer{layer_idx}_{col}')
                else:
                    self.columns.append(col)
        else:
            self.columns = columns
        
        self._csv_writer = csv.DictWriter(
            self._csv_handle, 
            fieldnames=self.columns, 
            delimiter='\t', 
            extrasaction='ignore'
        )
        
        # Write header unless we are resuming and the file is non-empty
        if not self.resume or os.path.getsize(self.output_file) == 0:
            self._csv_writer.writeheader()

    def _init_parquet_writer(self):
        """Initialize Parquet writer."""
        try:
            import pyarrow as pa
            import pyarrow.parquet as pq
            self._parquet = (pa, pq)
            
            if self.resume and os.path.exists(self.output_file):
                # Load existing table once
                self._parquet_base_table = pq.read_table(self.output_file)
                self._parquet_schema = self._parquet_base_table.schema
                self._parquet_resume = True
        except Exception as e:
            raise ImportError("pyarrow is required for parquet writing") from e

    def write_rows(self, rows: List[dict]):
        """Write a batch of rows."""
        if not rows:
            return
        
        if self.output_format == 'tsv':
            for row in rows:
                self._csv_writer.writerow(row)
        
        elif self.output_format == 'parquet':
            pa, pq = self._parquet
            df = pd.DataFrame(rows)
            table = pa.Table.from_pandas(df, preserve_index=False)
            
            if self._parquet_writer is None:
                schema = self._parquet_schema or table.schema
                self._parquet_writer = pq.ParquetWriter(self.output_file, schema)
                if self._parquet_resume and self._parquet_base_table is not None:
                    self._parquet_writer.write_table(self._parquet_base_table)
            
            self._parquet_writer.write_table(table)
        
        self.total_rows += len(rows)

    def write_embeddings(self, embeddings: List[np.ndarray], metadata: List[Dict[str, Any]]):
        """Write embeddings directly (for NPZ format)."""
        if self.output_format != 'npz':
            raise ValueError("write_embeddings only works with NPZ format")
        
        self._npz_buffer.extend(embeddings)
        self._metadata_buffer.extend(metadata)
        self.total_rows += len(embeddings)

    def close(self):
        """Close the writer and finalize output."""
        if self._csv_handle:
            self._csv_handle.close()
            self._csv_handle = None
        
        if self._parquet_writer:
            self._parquet_writer.close()
            self._parquet_writer = None
        
        if self.output_format == 'npz' and self._npz_buffer:
            # Save accumulated embeddings
            import json
            arrays_dict = {f"embedding_{i}": emb for i, emb in enumerate(self._npz_buffer)}
            if self._metadata_buffer:
                arrays_dict["metadata"] = np.array([json.dumps(m) for m in self._metadata_buffer])
            np.savez(self.output_file, **arrays_dict)


# ============================================================================
# Core processing function
# ============================================================================

def process_sentences_for_embeddings(
    sentences: List[str],
    model_name: str,
    left_context: str = '',
    doc_ids: List[str] = None,
    sentence_ids: List[str] = None,
    context_sentence_ids: List[str] = None,
    progress: bool = True,
    layers: Optional[List[int]] = None,
    pooling_strategy: str = "mean",
    embedding_level: str = "both",  # 'token', 'sentence', or 'both'
    logger: Optional[logging.Logger] = None,
    writer: Optional[IncrementalWriter] = None,
    flush_by_doc: bool = False,
    skip_doc_ids: Optional[set] = None,
    output_format: str = 'tsv',
    left_contexts: Optional[List[str]] = None
) -> List[dict]:
    """
    Extract embeddings from sentences using a transformer model.
    Supports per-sentence left context via left_contexts.
    
    By default, uses sentence-transformers for sentence-level embeddings
    if the model is recognized as a sentence-transformers model.
    
    Args:
        sentences: List of input sentences
        model_name: HuggingFace model name or path
        left_context: Optional left context to prepend (if left_contexts is None)
        left_contexts: Optional list of left contexts (one per sentence)
        doc_ids: Document IDs for each sentence
        sentence_ids: Sentence IDs for each sentence
        progress: Show progress bar
        layers: Layer indices to extract from (None = last layer only)
        pooling_strategy: How to pool token embeddings into sentence embedding
        embedding_level: What to extract: 'token', 'sentence', or 'both'
        logger: Logger instance
        writer: Incremental writer for output
        flush_by_doc: Flush buffer after each document
        skip_doc_ids: Set of doc_ids to skip (for resume)
        output_format: Output format ('tsv', 'parquet', 'npz')
    Returns:
        List of result dictionaries (if writer is None)
    """
    from extract_embeddings import (
        extract_embeddings_from_model, 
        extract_embeddings_by_layers,
        is_sentence_transformer_model,
        load_sentence_transformer,
        extract_sentence_embedding_sbert_single,
        SENTENCE_TRANSFORMERS_AVAILABLE
    )
    
    logger = logger or logging.getLogger("geode")
    
    if doc_ids is None:
        doc_ids = ['doc1'] * len(sentences)
    if sentence_ids is None:
        sentence_ids = [str(i) for i in range(1, len(sentences) + 1)]
    
    if len(doc_ids) != len(sentences) or len(sentence_ids) != len(sentences):
        raise ValueError("doc_ids and sentence_ids must match length of sentences")
    
    # Determine if we should use sentence-transformers
    use_sbert = (
        SENTENCE_TRANSFORMERS_AVAILABLE and 
        is_sentence_transformer_model(model_name) and
        embedding_level == 'sentence' and
        layers is None  # sentence-transformers doesn't support layer extraction
    )
    
    print(f"Loading model: {model_name}")
    if use_sbert:
        print("Using sentence-transformers for optimized sentence embeddings")
        try:
            sbert_model = load_sentence_transformer(model_name)
        except Exception as e:
            raise ValueError(
                f"Failed to load sentence-transformers model '{model_name}'. "
                f"Error: {type(e).__name__}: {str(e)}"
            )
        tokenizer = None
        model = None
    else:
        # Use regular transformers
        if use_sbert == False and is_sentence_transformer_model(model_name):
            print("Note: sentence-transformers not available or not applicable, using regular transformers")
        try:
            tokenizer = AutoTokenizer.from_pretrained(model_name)
            model = AutoModel.from_pretrained(model_name)
            model.eval()
        except Exception as e:
            raise ValueError(
                f"Failed to load model '{model_name}'. "
                f"Please check that the model exists on HuggingFace Hub or provide a valid local path. "
                f"Error: {type(e).__name__}: {str(e)}"
            )
        sbert_model = None
    
    context_ids = tokenizer(left_context, add_special_tokens=False)["input_ids"] if (left_context and tokenizer) else []
    
    results: List[dict] = [] if writer is None else None
    current_doc = None
    doc_buffer: List[dict] = []
    
    embeddings_buffer = []  # For NPZ output
    metadata_buffer = []

    def flush_buffer():
        nonlocal doc_buffer, embeddings_buffer, metadata_buffer
        if writer:
            if output_format == 'npz':
                if embeddings_buffer:
                    writer.write_embeddings(embeddings_buffer, metadata_buffer)
                    embeddings_buffer = []
                    metadata_buffer = []
            elif doc_buffer:
                writer.write_rows(doc_buffer)
                doc_buffer = []

    iterator = zip(doc_ids, sentence_ids, sentences)
    if context_sentence_ids:
        iterator = zip(doc_ids, sentence_ids, context_sentence_ids, sentences)
    if progress:
        iterator = tqdm(iterator, total=len(sentences), desc="Extracting embeddings")
    
    for item in iterator:
        if context_sentence_ids:
            doc_id, sent_id, context_sent_id, sentence = item
        else:
            doc_id, sent_id, sentence = item
            context_sent_id = None
        if skip_doc_ids and doc_id in skip_doc_ids:
            continue
        
        if writer and flush_by_doc:
            if current_doc is None:
                current_doc = doc_id
            elif doc_id != current_doc:
                flush_buffer()
                current_doc = doc_id
        
        if logger:
            logger.info(f"Processing doc_id={doc_id} sentence_id={sent_id}")
        
        try:
            if use_sbert:
                # Use sentence-transformers for efficient sentence embeddings
                # Optionally prepend context
                text_to_encode = sentence
                if left_contexts and left_contexts[sentences.index(sentence)] if sentence in sentences else left_context:
                    # Get per-sentence context if available
                    idx = sentences.index(sentence)
                    ctx = left_contexts[idx] if left_contexts and idx < len(left_contexts) else left_context
                    if ctx:
                        text_to_encode = ctx + " " + sentence
                elif left_context:
                    text_to_encode = left_context + " " + sentence
                
                embedding = extract_sentence_embedding_sbert_single(
                    text_to_encode,
                    sbert_model,
                    normalize_embeddings=False
                )
                
                # Store results
                if output_format == 'npz':
                    meta = {
                        'doc_id': doc_id,
                        'sentence_id': sent_id,
                        'level': 'sentence',
                        'type': 'sentence',
                        'model_type': 'sentence-transformers'
                    }
                    embeddings_buffer.append(embedding)
                    metadata_buffer.append(meta)
                else:
                    # TSV/Parquet format - include actual embedding values
                    row = {
                        'doc_id': doc_id,
                        'sentence_id': sent_id,
                        'context_sentence_id': context_sent_id if context_sent_id is not None else '',
                        'embedding': serialize_embedding(embedding)
                    }
                    if writer:
                        doc_buffer.append(row)
                    else:
                        results.append(row)
            
            elif layers is not None:
                # Extract from multiple layers
                layer_results = extract_embeddings_by_layers(
                    sentence=sentence,
                    left_context=left_context,
                    tokenizer=tokenizer,
                    model=model,
                    layers=layers,
                    pooling_strategy=pooling_strategy,
                    context_ids=context_ids
                )
                
                # Process results based on embedding_level
                if output_format == 'npz':
                    # Store embeddings directly
                    for layer_idx, result in layer_results.items():
                        meta = {
                            'doc_id': doc_id,
                            'sentence_id': sent_id,
                            'layer_idx': layer_idx,
                            'level': embedding_level
                        }
                        if embedding_level in ['token', 'both']:
                            embeddings_buffer.append(result.token_embeddings)
                            metadata_buffer.append({**meta, 'type': 'token'})
                        if embedding_level in ['sentence', 'both']:
                            embeddings_buffer.append(result.sentence_embedding)
                            metadata_buffer.append({**meta, 'type': 'sentence'})
                else:
                    # Format for TSV/Parquet output
                    row = {
                        'doc_id': doc_id,
                        'sentence_id': sent_id,
                        'num_tokens': len(layer_results[layers[0]].raw_tokens)
                    }
                    for layer_idx in layers:
                        row[f'layer{layer_idx}_embedding_dim'] = layer_results[layer_idx].token_embeddings.shape[1]
                    
                    if writer:
                        doc_buffer.append(row)
                    else:
                        results.append(row)
            
            else:
                # Single layer extraction
                result = extract_embeddings_from_model(
                    sentence=sentence,
                    left_context=left_context,
                    tokenizer=tokenizer,
                    model=model,
                    layer_idx=None,
                    pooling_strategy=pooling_strategy,
                    context_ids=context_ids
                )
                
                if output_format == 'npz':
                    meta = {
                        'doc_id': doc_id,
                        'sentence_id': sent_id,
                        'level': embedding_level
                    }
                    if embedding_level in ['token', 'both']:
                        embeddings_buffer.append(result.token_embeddings)
                        metadata_buffer.append({**meta, 'type': 'token'})
                    if embedding_level in ['sentence', 'both']:
                        embeddings_buffer.append(result.sentence_embedding)
                        metadata_buffer.append({**meta, 'type': 'sentence'})
                else:
                    # Format for TSV/Parquet with actual embeddings
                    if embedding_level == 'sentence':
                        row = {
                            'doc_id': doc_id,
                            'sentence_id': sent_id,
                            'context_sentence_id': context_sent_id if context_sent_id is not None else '',
                            'embedding': serialize_embedding(result.sentence_embedding)
                        }
                        if writer:
                            doc_buffer.append(row)
                        else:
                            results.append(row)
                    elif embedding_level == 'token':
                        for idx, (raw_tok, dec_tok, is_sp, tok_emb) in enumerate(
                            zip(result.raw_tokens, result.decoded_tokens, result.is_special_flags, result.token_embeddings), 1
                        ):
                            row = {
                                'doc_id': doc_id,
                                'sentence_id': sent_id,
                                'token_index': idx,
                                'token': raw_tok,
                                'token_decoded': dec_tok,
                                'is_special': is_sp,
                                'embedding': serialize_embedding(tok_emb)
                            }
                            if writer:
                                doc_buffer.append(row)
                            else:
                                results.append(row)
                    else:  # both
                        for idx, (raw_tok, dec_tok, is_sp, tok_emb) in enumerate(
                            zip(result.raw_tokens, result.decoded_tokens, result.is_special_flags, result.token_embeddings), 1
                        ):
                            row = {
                                'doc_id': doc_id,
                                'sentence_id': sent_id,
                                'token_index': idx,
                                'token': raw_tok,
                                'token_decoded': dec_tok,
                                'is_special': is_sp,
                                'token_embedding': serialize_embedding(tok_emb),
                                'sentence_embedding': serialize_embedding(result.sentence_embedding)
                            }
                            if writer:
                                doc_buffer.append(row)
                            else:
                                results.append(row)
        
        except Exception as e:
            if logger:
                logger.error(
                    f"Failed while processing doc_id={doc_id} sentence_id={sent_id}: "
                    f"{type(e).__name__}: {e}",
                    exc_info=True
                )
            raise
    
    flush_buffer()
    return results if results is not None else []


def process_from_file(
    input_file: str,
    output_file: str,
    model_name: str,
    format_type: str,
    left_context_file: str = '',
    use_preceding_context: bool = False,
    max_left_context_words: int = 0,
    layers: Optional[List[int]] = None,
    pooling_strategy: str = "mean",
    embedding_level: str = "both",
    output_format: str = 'tsv',
    log_file: str = '',
    max_sentence_words: int = 0,
    resume: bool = False
    ):
    """
    Process input TSV file and extract embeddings to output file.
    Supports using preceding sentence as left context, with truncation.
    This function handles I/O for CLI usage.
    """
    try:
        left_context = ''
        if left_context_file:
            print(f"Loading left context from: {left_context_file}")
            left_context = read_left_context(left_context_file)
        
        print(f"Loading input from: {input_file}")
        data = load_input_data(input_file, format_type)
        
        # Setup logging
        if log_file:
            log_path = log_file
        else:
            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            base_path = Path(output_file)
            log_name = f"{base_path.stem}_{ts}.log"
            log_path = str(base_path.with_name(log_name))
        
        if os.path.dirname(log_path):
            os.makedirs(os.path.dirname(log_path), exist_ok=True)
        
        print(f"Logging to: {log_path}")
        logger = setup_logger(log_path)
        
        # Split long sentences if needed
        data, _split_stats = split_long_inputs(data, max_sentence_words, logger)
        
        logger.info(
            f"Starting embeddings extraction | model={model_name} "
            f"input={input_file} output={output_file} layers={layers} "
            f"pooling={pooling_strategy} level={embedding_level} "
            f"max_sentence_words={max_sentence_words} sentences={len(data)}"
        )
        
        if not data:
            print(f"Warning: No valid data found in {input_file}")
            return
        
        doc_ids = [item[0] for item in data]
        sentence_ids = [item[1] for item in data]
        sentences = [item[2] for item in data]

        left_contexts = None
        context_sentence_ids = None
        if use_preceding_context:
            left_contexts = []
            context_sentence_ids = []
            prev_sentence = ""
            prev_sent_id = None
            prev_doc_id = None
            for i, (doc_id, sent_id, sentence) in enumerate(data):
                if i == 0 or doc_id != prev_doc_id:
                    left_contexts.append("")
                    context_sentence_ids.append(None)
                else:
                    context = prev_sentence.strip()
                    if max_left_context_words > 0:
                        words = context.split()
                        context = " ".join(words[-max_left_context_words:])
                    left_contexts.append(context)
                    context_sentence_ids.append(prev_sent_id)
                prev_sentence = sentence
                prev_sent_id = sent_id
                prev_doc_id = doc_id

        # Handle resume
        completed_docs = set()
        existing_rows = 0
        if resume and os.path.exists(output_file):
            completed_docs, existing_rows = load_completed_docs(output_file, output_format)
            logger.info(
                f"Resuming: found {len(completed_docs)} completed doc_id(s), "
                f"{existing_rows} rows in {output_file}"
            )
        
        # Create writer
        writer = None
        try:
            writer = IncrementalWriter(
                output_file=output_file,
                output_format=output_format,
                embedding_level=embedding_level,
                layers=layers,
                resume=resume and os.path.exists(output_file),
                existing_rows=existing_rows
            )
        except Exception as e:
            if resume:
                raise
            if logger:
                logger.warning(f"Falling back to batch write: {e}")
            writer = None
        
        # Process sentences
        if use_preceding_context:
            results = process_sentences_for_embeddings(
                sentences=sentences,
                model_name=model_name,
                left_context=None,
                doc_ids=doc_ids,
                sentence_ids=sentence_ids,
                context_sentence_ids=context_sentence_ids,
                progress=True,
                layers=layers,
                pooling_strategy=pooling_strategy,
                embedding_level=embedding_level,
                logger=logger,
                writer=writer,
                flush_by_doc=True,
                skip_doc_ids=completed_docs if completed_docs else None,
                output_format=output_format,
                left_contexts=left_contexts
            )
        else:
            results = process_sentences_for_embeddings(
                sentences=sentences,
                model_name=model_name,
                left_context=left_context,
                doc_ids=doc_ids,
                sentence_ids=sentence_ids,
                progress=True,
                layers=layers,
                pooling_strategy=pooling_strategy,
                embedding_level=embedding_level,
                logger=logger,
                writer=writer,
                flush_by_doc=True,
                skip_doc_ids=completed_docs if completed_docs else None,
                output_format=output_format
            )
        
        if writer:
            writer.close()
            rows_written = writer.total_rows
        else:
            # Fallback: write all at once
            rows_written = len(results)
        
        logger.info(f"Completed run; wrote {rows_written} rows to {output_file}")
        print(f"Results written to: {output_file}")
    
    except FileNotFoundError as e:
        print(f"\n❌ Error: {e}", file=sys.stderr)
        sys.exit(1)
    except PermissionError as e:
        print(f"\n❌ Error: {e}", file=sys.stderr)
        sys.exit(1)
    except ValueError as e:
        print(f"\n❌ Error: {e}", file=sys.stderr)
        sys.exit(1)
    except Exception as e:
        print(f"\n❌ Unexpected error: {type(e).__name__}: {e}", file=sys.stderr)
        import traceback
        traceback.print_exc()
        sys.exit(1)
