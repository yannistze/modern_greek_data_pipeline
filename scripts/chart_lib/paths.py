"""Filesystem locations used by the chart scripts."""

import os

# Charts are written next to the scripts unless a script takes an output-dir argument.
SCRIPTS_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATA_ROOT = "/Volumes/mdrnGrDpData/storage/data"
CORPUS_SIZES_CSV = f"{DATA_ROOT}/bert_vocabulary_corpus/corpus_size/bert_vocab_corpus_sizes.csv"
DOMAIN_COUNTS_CSV = (
    f"{DATA_ROOT}/bert_vocabulary_corpus/domain_distribution/corpus_source_domain_counts.csv"
)
TARGET_DOC_COUNTS_CSV = (
    f"{DATA_ROOT}/bert_vocabulary_corpus/stratified_sampling/corpus_target_doc_counts.csv"
)

# Output of models/run_tokenizer_matrix.sh: one subfolder per trained vocabulary plus evaluation.json.
# It sits beside the data folder, under the same storage root.
MODELS_RUNTIME_DIR = os.path.join(os.path.dirname(DATA_ROOT), "models", "runtime")

# Every result file of the vocabulary-selection analysis (scripts/vocab_selection_analysis.py), with the data and the
# tokenizers kept as its record, is written to this one folder beside the runtime folder; the vocabulary charts read
# their data from it.
VOCAB_SELECTION_DIR = os.path.join(os.path.dirname(DATA_ROOT), "models", "vocab_selection")
