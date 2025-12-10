# GEODE: Geometric Exploration Of Distributed Embeddings

A Python toolkit for extracting and analyzing contextual embeddings from transformer models.

## Overview

GEODE extracts token-level and sentence-level embeddings from text corpora using HuggingFace transformer models. It supports:

- **Multiple embedding levels**: Extract token embeddings, sentence embeddings, or both
- **Layer-specific extraction**: Extract embeddings from specific layers or all layers
- **Flexible pooling strategies**: Mean, CLS, max, first, last token pooling for sentence embeddings
- **Multiple output formats**: TSV, Parquet, or NumPy archives (NPZ)
- **Resume capability**: Continue interrupted extraction jobs
- **Batch processing**: Efficient processing with progress tracking
- **Context support**: Optionally prepend left context for better contextual embeddings

## Installation

```bash
# Clone the repository
git clone https://github.com/gloignon/geode.git
cd geode

# Install dependencies
pip install -r requirements.txt
```

## Requirements

- Python 3.8+
- PyTorch 2.0+
- Transformers 4.30+
- See `requirements.txt` for full list

## Quick Start

### Basic Usage

Extract sentence embeddings from a corpus:

```bash
python src/cli.py --input_file data.tsv --model bert-base-uncased --level sentence
```

Extract token embeddings:

```bash
python src/cli.py --input_file data.tsv --model bert-base-uncased --level token
```

Extract both token and sentence embeddings:

```bash
python src/cli.py --input_file data.tsv --model bert-base-uncased --level both
```

### Advanced Usage

Extract embeddings from multiple layers:

```bash
python src/cli.py --input_file data.tsv --model roberta-base --layers 0 6 12 --level both
```

Extract embeddings from all layers:

```bash
python src/cli.py --input_file data.tsv --model bert-base-uncased --layers all
```

Use different pooling strategies:

```bash
python src/cli.py --input_file data.tsv --model bert-base-uncased --pooling cls --level sentence
```

Output to NumPy archive for downstream analysis:

```bash
python src/cli.py --input_file data.tsv --model bert-base-uncased --output_format npz --level both
```

With left context for better contextual embeddings:

```bash
python src/cli.py --input_file data.tsv --model gpt2 --left_context_file context.txt
```

## Input Format

GEODE accepts TSV files in two formats:

### Sentences format (default)
```tsv
doc_id	sentence_id	sentence
doc1	1	This is the first sentence.
doc1	2	This is the second sentence.
doc2	1	Another document's sentence.
```

### Documents format
```tsv
doc_id	text
doc1	This is the first sentence. This is the second sentence.
doc2	Another document's sentence.
```

When using documents format, GEODE will automatically segment into sentences.

## Output Formats

### TSV (default)
Tabular format with columns for doc_id, sentence_id, token info, and embedding dimensions.

### Parquet
Apache Parquet format for efficient storage and querying.

### NPZ
NumPy archive containing embedding arrays and metadata, ideal for downstream analysis in Python.

## Sentence Segmentation

GEODE includes a robust sentence segmentation tool using `syntok`:

```bash
python src/segment_sentences.py --in corpus.tsv --out sentences.tsv
```

With optional colon/semicolon merging:

```bash
python src/segment_sentences.py --in corpus.tsv --out sentences.tsv --merge-colon-semicolon
```

## CLI Options

### Required Arguments
- `--input_file`: Input TSV file path
- `--model`: HuggingFace model name (e.g., "bert-base-uncased", "roberta-base", "gpt2")

### Input/Output Options
- `--format`: Input format, "documents" or "sentences" (default: sentences)
- `--output_file`: Output file path (default: auto-generated)
- `--output_format`: Output format, "tsv", "parquet", or "npz" (default: tsv)

### Embedding Configuration
- `--level`: What to extract: "token", "sentence", or "both" (default: both)
- `--pooling`: Pooling strategy for sentence embeddings: "mean", "cls", "max", "first", "last" (default: mean)
- `--layers`: Layer indices to extract from (e.g., `0 6 12`) or "all" (default: last layer only)

### Processing Options
- `--left_context_file`: File with left context to prepend (optional)
- `--max_sentence_words`: Split sentences longer than N words (default: 0, disabled)
- `--log_file`: Custom log file path (default: auto-generated)
- `--resume`: Resume from existing output file

## Examples

### Example 1: BERT Sentence Embeddings

Extract sentence embeddings using BERT's CLS token:

```bash
python src/cli.py \
    --input_file my_corpus.tsv \
    --model bert-base-uncased \
    --level sentence \
    --pooling cls \
    --output_format npz
```

### Example 2: Multi-layer GPT-2 Token Embeddings

Extract token embeddings from multiple layers of GPT-2:

```bash
python src/cli.py \
    --input_file my_corpus.tsv \
    --model gpt2 \
    --level token \
    --layers 0 6 12 \
    --output_format parquet
```

### Example 3: Complete Pipeline

1. Segment documents into sentences:
```bash
python src/segment_sentences.py --in docs.tsv --out sentences.tsv
```

2. Extract embeddings:
```bash
python src/cli.py \
    --input_file sentences.tsv \
    --model roberta-base \
    --level both \
    --pooling mean \
    --output_format npz
```

## Supported Models

GEODE works with any HuggingFace transformer model that has an AutoModel implementation:

- **BERT family**: bert-base-uncased, bert-large-uncased, etc.
- **RoBERTa family**: roberta-base, roberta-large, etc.
- **GPT family**: gpt2, gpt2-medium, gpt2-large, etc.
- **ALBERT, DistilBERT, ELECTRA**, and more

## Project Structure

```
geode/
├── src/
│   ├── cli.py                    # Command-line interface
│   ├── extract_embeddings.py     # Core embedding extraction logic
│   ├── utils.py                  # Corpus processing utilities
│   └── segment_sentences.py      # Sentence segmentation tool
├── requirements.txt              # Python dependencies
└── README.md                     # This file
```

## Contributing

Contributions are welcome! Please feel free to submit issues or pull requests.

## License

[Add your license information here]

## Citation

If you use GEODE in your research, please cite:

```
[Add citation information here]
```

## Contact

[Add contact information here]
