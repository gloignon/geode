# GEODE: Geometric Exploration Of Distributed Embeddings

A Python toolkit for extracting and analyzing contextual embeddings from transformer models.

## Overview

GEODE extracts token-level and sentence-level embeddings from text corpora using HuggingFace transformer models. **For sentence-level embeddings, it automatically uses sentence-transformers when available**, providing models optimized for semantic similarity and downstream tasks.

Key features:

- **Sentence-transformers integration**: Automatic use of optimized sentence embedding models for better semantic representations
- **Multiple embedding levels**: Extract token embeddings, sentence embeddings, or both
- **Layer-specific extraction**: Extract embeddings from specific layers or all layers
- **Flexible pooling strategies**: Mean, CLS, max, first, last token pooling for sentence embeddings
- **Multiple output formats**: TSV, Parquet, or NumPy archives (NPZ)
- **Resume capability**: Continue interrupted extraction jobs
- **Batch processing**: Efficient processing with progress tracking
- **Context support**: Use preceding sentences or custom left context for better contextual embeddings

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
- sentence-transformers 2.2.2+ (automatically installed)
- See `requirements.txt` for full list

## Quick Start

### Basic Usage

Extract sentence embeddings using sentence-transformers (recommended):

```bash
python src/cli.py --input-file data.tsv --model sentence-transformers/all-MiniLM-L6-v2 --level sentence
```

Extract multilingual sentence embeddings:

```bash
python src/cli.py --input-file data.tsv --model sentence-transformers/LaBSE --level sentence
```

Extract token embeddings (uses regular transformers):

```bash
python src/cli.py --input-file data.tsv --model bert-base-uncased --level token
```

Extract both token and sentence embeddings:

```bash
python src/cli.py --input-file data.tsv --model bert-base-uncased --level both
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
- `--input-file`: Input TSV file path
- `--model`: Model name (e.g., "sentence-transformers/all-MiniLM-L6-v2", "bert-base-uncased", "roberta-base")
  - Sentence-transformers models are automatically used for sentence-level embeddings when available

### Input/Output Options
- `--format`: Input format, "documents" or "sentences" (default: sentences)
- `--output-file`: Output file path (default: auto-generated)
- `--output-format`: Output format, "tsv", "parquet", or "npz" (default: tsv)

### Embedding Configuration
- `--level`: What to extract: "token", "sentence", or "both" (default: both)
- `--pooling`: Pooling strategy for sentence embeddings: "mean", "cls", "max", "first", "last" (default: mean)
- `--layers`: Layer indices to extract from (e.g., `0 6 12`) or "all" (default: last layer only)

### Context Options
- `--left-context-file`: File with left context to prepend (optional)
- `--use-preceding-context`: Use preceding sentence as left context for each sentence
- `--max-left-context-words`: If using preceding context, limit to last N words (default: 0, no limit)
- `--max-sentence-words`: Split sentences longer than N words (default: 0, disabled)

### Other Options
- `--log-file`: Custom log file path (default: auto-generated)
- `--resume`: Resume from existing output file

## Recommended Models

### For Sentence Embeddings

**English:**
- `sentence-transformers/all-MiniLM-L6-v2` - Fast, lightweight (80M params)
- `sentence-transformers/all-mpnet-base-v2` - High quality (110M params)

**Multilingual:**
- `sentence-transformers/LaBSE` - Language-agnostic BERT sentence embeddings
- `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` - 50+ languages

**Domain-Specific:**
- `sentence-transformers/msmarco-distilbert-base-v4` - Optimized for search/retrieval

### For Token Embeddings
- `bert-base-uncased` - English, general purpose
- `roberta-base` - English, improved BERT
- `camembert-base` - French
- `xlm-roberta-base` - Multilingual

## Examples

### Example 1: Sentence Embeddings with Sentence-Transformers

Extract high-quality sentence embeddings (recommended):

```bash
python src/cli.py \
    --input-file my_corpus.tsv \
    --model sentence-transformers/all-MiniLM-L6-v2 \
    --level sentence \
    --output-format npz
```

### Example 2: Multilingual Sentence Embeddings

Extract embeddings for French or multilingual text:

```bash
python src/cli.py \
    --input-file french_corpus.tsv \
    --model sentence-transformers/LaBSE \
    --level sentence
```

### Example 3: Sentence Embeddings with Preceding Context

Extract sentence embeddings with preceding sentence as context:

```bash
python src/cli.py \
    --input-file corpus.tsv \
    --model sentence-transformers/all-MiniLM-L6-v2 \
    --level sentence \
    --use-preceding-context \
    --max-left-context-words 50
```

### Example 4: Multi-layer Token Embeddings

Extract token embeddings from multiple layers of BERT:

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
