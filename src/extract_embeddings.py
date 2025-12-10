#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Extract token-level and sentence-level embeddings from transformer models.

Supports both encoder-only (BERT-like) and decoder-only (GPT-like) models.
Extracts embeddings from specified layers or the last layer by default.

For sentence-level embeddings, sentence-transformers is the preferred method
as it provides models specifically optimized for semantic similarity.
"""

import math
from typing import List, Tuple, Optional, Dict, Any, Union
from dataclasses import dataclass
import torch
import numpy as np
from transformers import AutoTokenizer, AutoModel

try:
    from sentence_transformers import SentenceTransformer
    SENTENCE_TRANSFORMERS_AVAILABLE = True
except ImportError:
    SENTENCE_TRANSFORMERS_AVAILABLE = False
    SentenceTransformer = None


@dataclass
class EmbeddingResult:
    """Container for embedding extraction results."""
    raw_tokens: List[str]              # Raw token strings from tokenizer
    decoded_tokens: List[str]          # Decoded token strings
    is_special_flags: List[bool]       # Whether each token is special
    token_embeddings: np.ndarray       # Shape: (num_tokens, hidden_dim)
    sentence_embedding: np.ndarray     # Shape: (hidden_dim,)
    layer_idx: Optional[int] = None    # Layer index if extracting from specific layer
    model_type: str = "transformers"   # "transformers" or "sentence-transformers"


def extract_embeddings_from_model(
    sentence: str,
    left_context: str,
    tokenizer: AutoTokenizer,
    model: AutoModel,
    layer_idx: Optional[int] = None,
    pooling_strategy: str = "mean",
    context_ids: List[int] = None
) -> EmbeddingResult:
    """
    Extract embeddings from a transformer model for a given sentence.
    
    Args:
        sentence: Input sentence to extract embeddings from
        left_context: Optional left context to prepend
        tokenizer: HuggingFace tokenizer
        model: HuggingFace model
        layer_idx: Layer to extract embeddings from (None = last layer)
        pooling_strategy: How to pool token embeddings into sentence embedding
                         Options: "mean", "cls", "max", "first", "last"
        context_ids: Pre-tokenized context IDs (optional)
    
    Returns:
        EmbeddingResult containing token and sentence embeddings
    """
    # Tokenize input
    full_text = left_context + sentence if left_context else sentence
    encoding = tokenizer(full_text, return_tensors="pt", add_special_tokens=True)
    input_ids = encoding["input_ids"][0]
    
    # Identify context boundary
    if context_ids is None and left_context:
        context_ids = tokenizer(left_context, add_special_tokens=False)["input_ids"]
    context_len = len(context_ids) if context_ids else 0
    
    # Get model outputs with hidden states
    with torch.no_grad():
        outputs = model(**encoding, output_hidden_states=True)
    
    # Extract hidden states from specified layer
    hidden_states = outputs.hidden_states  # Tuple of (batch_size, seq_len, hidden_dim)
    
    if layer_idx is None:
        # Use last layer
        layer_embeddings = hidden_states[-1][0]  # (seq_len, hidden_dim)
    else:
        # Use specified layer (0-indexed, where 0 is embedding layer)
        if layer_idx < 0 or layer_idx >= len(hidden_states):
            raise ValueError(
                f"Layer index {layer_idx} out of range. "
                f"Model has {len(hidden_states)} layers (including embedding layer)."
            )
        layer_embeddings = hidden_states[layer_idx][0]  # (seq_len, hidden_dim)
    
    # Convert to numpy
    layer_embeddings = layer_embeddings.cpu().numpy()
    
    # Extract sentence portion (excluding left context)
    sentence_start_idx = context_len
    sentence_embeddings = layer_embeddings[sentence_start_idx:]
    
    # Get token information
    all_tokens = [tokenizer.decode([tid]) for tid in input_ids]
    sentence_tokens = all_tokens[sentence_start_idx:]
    
    # Identify special tokens
    special_ids = set(tokenizer.all_special_ids)
    is_special = [tid.item() in special_ids for tid in input_ids[sentence_start_idx:]]
    
    # Get raw tokens (before decoding)
    raw_tokens = [tokenizer.convert_ids_to_tokens(tid.item()) for tid in input_ids[sentence_start_idx:]]
    
    # Compute sentence-level embedding using pooling strategy
    sentence_embedding = pool_embeddings(
        sentence_embeddings, 
        pooling_strategy, 
        is_special
    )
    
    return EmbeddingResult(
        raw_tokens=raw_tokens,
        decoded_tokens=sentence_tokens,
        is_special_flags=is_special,
        token_embeddings=sentence_embeddings,
        sentence_embedding=sentence_embedding,
        layer_idx=layer_idx
    )


def pool_embeddings(
    embeddings: np.ndarray,
    strategy: str = "mean",
    is_special: List[bool] = None
) -> np.ndarray:
    """
    Pool token embeddings into a single sentence embedding.
    
    Args:
        embeddings: Token embeddings array (num_tokens, hidden_dim)
        strategy: Pooling strategy ("mean", "cls", "max", "first", "last")
        is_special: Optional list of special token flags for filtering
    
    Returns:
        Sentence embedding vector (hidden_dim,)
    """
    if len(embeddings) == 0:
        raise ValueError("Cannot pool empty embeddings")
    
    if strategy == "mean":
        # Mean pooling (optionally excluding special tokens)
        if is_special is not None:
            mask = np.array([not sp for sp in is_special])
            if mask.sum() > 0:
                return embeddings[mask].mean(axis=0)
        return embeddings.mean(axis=0)
    
    elif strategy == "cls":
        # Use [CLS] token (first token)
        return embeddings[0]
    
    elif strategy == "first":
        # Use first non-special token if available
        if is_special is not None:
            for idx, sp in enumerate(is_special):
                if not sp:
                    return embeddings[idx]
        return embeddings[0]
    
    elif strategy == "last":
        # Use last non-special token if available
        if is_special is not None:
            for idx in range(len(is_special) - 1, -1, -1):
                if not is_special[idx]:
                    return embeddings[idx]
        return embeddings[-1]
    
    elif strategy == "max":
        # Max pooling
        return embeddings.max(axis=0)
    
    else:
        raise ValueError(
            f"Unknown pooling strategy: {strategy}. "
            f"Valid options: mean, cls, max, first, last"
        )


def extract_embeddings_by_layers(
    sentence: str,
    left_context: str,
    tokenizer: AutoTokenizer,
    model: AutoModel,
    layers: List[int],
    pooling_strategy: str = "mean",
    context_ids: List[int] = None
) -> Dict[int, EmbeddingResult]:
    """
    Extract embeddings from multiple layers of a transformer model.
    
    Args:
        sentence: Input sentence
        left_context: Optional left context
        tokenizer: HuggingFace tokenizer
        model: HuggingFace model
        layers: List of layer indices to extract from
        pooling_strategy: How to pool token embeddings
        context_ids: Pre-tokenized context IDs
    
    Returns:
        Dictionary mapping layer_idx to EmbeddingResult
    """
    results = {}
    
    for layer_idx in layers:
        result = extract_embeddings_from_model(
            sentence=sentence,
            left_context=left_context,
            tokenizer=tokenizer,
            model=model,
            layer_idx=layer_idx,
            pooling_strategy=pooling_strategy,
            context_ids=context_ids
        )
        results[layer_idx] = result
    
    return results


def save_embeddings_numpy(
    output_file: str,
    embeddings: List[np.ndarray],
    metadata: Optional[List[Dict[str, Any]]] = None
):
    """
    Save embeddings to a numpy file.
    
    Args:
        output_file: Output .npz file path
        embeddings: List of embedding arrays
        metadata: Optional list of metadata dictionaries
    """
    if metadata is not None and len(metadata) != len(embeddings):
        raise ValueError("Metadata length must match embeddings length")
    
    arrays_dict = {f"embedding_{i}": emb for i, emb in enumerate(embeddings)}
    
    if metadata is not None:
        # Store metadata as strings (numpy doesn't handle nested dicts well)
        import json
        arrays_dict["metadata"] = np.array([json.dumps(m) for m in metadata])
    
    np.savez(output_file, **arrays_dict)


def load_embeddings_numpy(input_file: str) -> Tuple[List[np.ndarray], Optional[List[Dict[str, Any]]]]:
    """
    Load embeddings from a numpy file.
    
    Args:
        input_file: Input .npz file path
    
    Returns:
        Tuple of (embeddings list, metadata list or None)
    """
    import json
    
    data = np.load(input_file, allow_pickle=True)
    
    # Load embeddings
    embeddings = []
    i = 0
    while f"embedding_{i}" in data:
        embeddings.append(data[f"embedding_{i}"])
        i += 1
    
    # Load metadata if present
    metadata = None
    if "metadata" in data:
        metadata = [json.loads(m) for m in data["metadata"]]
    
    return embeddings, metadata


def extract_sentence_embeddings_sbert(
    sentences: List[str],
    model: Any,  # SentenceTransformer
    batch_size: int = 32,
    show_progress_bar: bool = True,
    normalize_embeddings: bool = False
) -> np.ndarray:
    """
    Extract sentence embeddings using sentence-transformers.
    
    This is the preferred method for sentence-level embeddings as it uses
    models specifically trained for semantic similarity tasks.
    
    Args:
        sentences: List of sentences to encode
        model: SentenceTransformer model
        batch_size: Batch size for encoding
        show_progress_bar: Whether to show progress bar
        normalize_embeddings: Whether to normalize embeddings to unit length
    
    Returns:
        Array of sentence embeddings (num_sentences, embedding_dim)
    """
    embeddings = model.encode(
        sentences,
        batch_size=batch_size,
        show_progress_bar=show_progress_bar,
        normalize_embeddings=normalize_embeddings,
        convert_to_numpy=True
    )
    return embeddings


def extract_sentence_embedding_sbert_single(
    sentence: str,
    model: Any,  # SentenceTransformer
    normalize_embeddings: bool = False
) -> np.ndarray:
    """
    Extract a single sentence embedding using sentence-transformers.
    
    Args:
        sentence: Input sentence
        model: SentenceTransformer model
        normalize_embeddings: Whether to normalize embedding to unit length
    
    Returns:
        Sentence embedding vector (embedding_dim,)
    """
    embedding = model.encode(
        sentence,
        show_progress_bar=False,
        normalize_embeddings=normalize_embeddings,
        convert_to_numpy=True
    )
    return embedding


def load_sentence_transformer(model_name: str) -> Any:  # Returns SentenceTransformer
    """
    Load a sentence-transformers model.
    
    Args:
        model_name: Model name or path (e.g., 'sentence-transformers/all-MiniLM-L6-v2')
    
    Returns:
        Loaded SentenceTransformer model
    """
    if not SENTENCE_TRANSFORMERS_AVAILABLE:
        raise ImportError(
            "sentence-transformers is not installed. "
            "Install it with: pip install sentence-transformers"
        )
    
    return SentenceTransformer(model_name)


def is_sentence_transformer_model(model_name: str) -> bool:
    """
    Check if a model name refers to a sentence-transformers model.
    
    Args:
        model_name: Model name or path
    
    Returns:
        True if it's a sentence-transformers model
    """
    # Common sentence-transformers prefixes and model names
    st_indicators = [
        'sentence-transformers/',
        'all-MiniLM',
        'all-mpnet',
        'multi-qa',
        'paraphrase-',
        'msmarco',
        'LaBSE'
    ]
    return any(indicator in model_name for indicator in st_indicators)
