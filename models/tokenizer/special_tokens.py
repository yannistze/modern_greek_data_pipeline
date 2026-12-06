# Standard BERT special tokens, reserved as the first 5 vocab ids in every run
# (unlike the original GreekBERT script, which left these for a manual patch
# step afterward) so each run's vocab_size is the actual usable BERT vocab
# size and every output is pretraining-ready as-is.
PAD = "[PAD]"
UNK = "[UNK]"
CLS = "[CLS]"
SEP = "[SEP]"
MASK = "[MASK]"

# Order matches BertTokenizer's conventional ids (pad=0, unk=1, cls=2, sep=3, mask=4).
BERT_SPECIAL_TOKENS = [PAD, UNK, CLS, SEP, MASK]
