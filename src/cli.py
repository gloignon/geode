#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
CLI for extracting embeddings from transformer models.

This tool extracts token-level and/or sentence-level embeddings from text corpora
using HuggingFace transformer models.
"""

import sys
import argparse
from pathlib import Path
from datetime import datetime
from utils import process_from_file


def main():
    """CLI entry point."""
    parser = argparse.ArgumentParser(
        description="Extract token and sentence embeddings from text using transformer models.",
        epilog="""
Examples:
  # Extract sentence embeddings using BERT
  python cli.py --input-file data.tsv --model bert-base-uncased --level sentence
  
  # Extract token embeddings from documents
  python cli.py --input-file docs.tsv --model bert-base-uncased --format documents --level token
  
  # Extract from multiple layers with specific pooling
  python cli.py --input-file data.tsv --model roberta-base --layers 0 6 12 --pooling mean
  
  # Extract both token and sentence embeddings to NPZ
  python cli.py --input-file data.tsv --model bert-base-uncased --level both --output_format npz
  
  # With left context for better embeddings
  python cli.py --input-file data.tsv --model gpt2 --left_context_file context.txt
        """,
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    
    # Required arguments
    parser.add_argument('--input-file', required=True, 
                       help='Input TSV file (doc_id, text) or (doc_id, sentence_id, sentence)')
    parser.add_argument('--model', required=True,
                       help='HuggingFace model name (e.g., "bert-base-uncased", "roberta-base", "gpt2")')
    
    # Input/output format
    parser.add_argument('--format', choices=['documents', 'sentences'], default="sentences",
                       help='Input format: "documents" (doc_id, text) or "sentences" (doc_id, sent_id, sentence)')
    parser.add_argument('--output-file', default='embeddings_output.tsv', 
                       help='Output file path (default: auto-generated filename in current directory)')
    parser.add_argument('--output-format', choices=['tsv', 'parquet', 'npz'], default='tsv',
                       help='Output format: tsv (default), parquet, or npz (numpy archive)')
    
    # Embedding configuration
    parser.add_argument('--level', choices=['token', 'sentence', 'both'], default='both',
                       help='Extract token-level, sentence-level, or both embeddings (default: both)')
    parser.add_argument('--pooling', choices=['mean', 'cls', 'max', 'first', 'last'], default='mean',
                       help='Pooling strategy for sentence embeddings (default: mean)')
    parser.add_argument('--layers', nargs='*', default=None,
                       help='Layer indices to extract from (e.g., 0 6 12) or "all" for all layers. Default: last layer only')
    
    # Context and processing
    parser.add_argument('--left-context-file', default='', 
                       help='File with left context to prepend (optional)')
    parser.add_argument('--use-preceding-context', action='store_true',
                       help='Use preceding sentence as left context for each sentence')
    parser.add_argument('--max-left-context-words', type=int, default=0,
                       help='Maximum words in left context (0 = no limit, default: 0)')
    parser.add_argument('--max-sentence-words', type=int, default=0,
                       help='Split sentences longer than this many words (0 disables, default)')
    
    # Logging and resume
    parser.add_argument('--log-file', default='',
                       help='Optional log file path. Defaults to <output_file>.log')
    parser.add_argument('--resume', action='store_true',
                       help='Resume from existing output file: skip already-processed doc_ids')

    if len(sys.argv) == 1:
        parser.print_help(sys.stderr)
        print("\n❌ Error: No arguments provided. At minimum, you need:", file=sys.stderr)
        print("  --input-file <file> --model <model_name>\n", file=sys.stderr)
        sys.exit(1)

    args = parser.parse_args()

    # Process layers argument
    layers = args.layers
    if layers is not None:
        if len(layers) == 1 and layers[0].lower() == "all":
            # Load model to get number of layers
            from transformers import AutoModel, AutoConfig
            try:
                config = AutoConfig.from_pretrained(args.model)
                num_layers = config.num_hidden_layers
                # Include embedding layer (index 0) and all transformer layers
                layers = list(range(num_layers + 1))
            except Exception as e:
                print(f"Warning: Could not determine layer count for {args.model}: {e}")
                print("Defaulting to last layer only")
                layers = None
        else:
            # Convert to int
            try:
                layers = [int(l) for l in layers]
            except ValueError as e:
                print(f"❌ Error: Invalid layer specification: {e}", file=sys.stderr)
                sys.exit(1)

    # Generate output filename if needed
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    model_short = args.model.replace('/', '_').split('-')[0]
    
    parts = [Path(args.input_file).stem, model_short, args.level]
    
    if args.pooling != 'mean' and args.level in ['sentence', 'both']:
        parts.append(args.pooling)
    
    if layers is not None and len(layers) > 1:
        parts.append(f'{len(layers)}layers')
    
    if args.left_context_file or args.use_preceding_context:
        parts.append('ctx')
    
    # Determine file extension
    ext_map = {'tsv': '.tsv', 'parquet': '.parquet', 'npz': '.npz'}
    desired_ext = ext_map.get(args.output_format, '.tsv')
    
    generated_filename = '_'.join(parts + [timestamp]) + desired_ext
    
    output_path = Path(args.output_file)
    
    if output_path.is_dir() or (not output_path.exists() and output_path.suffix == ''):
        # Output is a directory
        output_path.mkdir(parents=True, exist_ok=True)
        final_output = output_path / generated_filename
        print(f"→ Output: {final_output}")
    elif args.output_file == 'embeddings_output.tsv':
        # Using default filename
        final_output = Path(generated_filename)
        print(f"→ Output: {final_output}")
    else:
        # User specified full path
        final_output = output_path
        final_output.parent.mkdir(parents=True, exist_ok=True)
        print(f"→ Output: {final_output}")
    
    # Run embeddings extraction
    process_from_file(
        input_file=args.input_file,
        output_file=str(final_output),
        model_name=args.model,
        format_type=args.format,
        left_context_file=args.left_context_file,
        use_preceding_context=args.use_preceding_context,
        max_left_context_words=args.max_left_context_words,
        layers=layers,
        pooling_strategy=args.pooling,
        embedding_level=args.level,
        output_format=args.output_format,
        log_file=args.log_file,
        max_sentence_words=args.max_sentence_words,
        resume=args.resume
    )


if __name__ == "__main__":
    main()
