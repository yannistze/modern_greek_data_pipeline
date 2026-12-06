# Sources reserved as eval data for the trained model — must never appear in
# training input (SentencePiece vocab or BERT pretrain), or the eval would
# just be measuring memorization.
HELD_OUT_SOURCES = {
    "hellenic_parliament_laws",
    "hellenic_parliament_plenary_sessions",
}


def is_held_out(filename_or_path: str) -> bool:
    """
    Whether a corpus file belongs to a held-out source.

    Matches by substring against `HELD_OUT_SOURCES`, so it works regardless of
    naming convention — the stratified vocab corpus's
    `<source>_stratified_partNNNN.txt.zst` and the raw bert_pretrain shards'
    `data/<source>/<date>/bert_pretrain/<uuid>_bert_pretrain_partNNNN.txt.zst`
    both encode the source name directly in the path/filename.
    """
    return any(source in filename_or_path for source in HELD_OUT_SOURCES)
