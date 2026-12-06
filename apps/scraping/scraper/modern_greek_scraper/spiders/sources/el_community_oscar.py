"""Spider for Modern Greek text from the Community-OSCAR HuggingFace dataset."""

from datasets import Features, Json, Value

from modern_greek_scraper.spiders.huggingface import HuggingFaceSpider

# Week distribution per year (from HuggingFace dataset inspection):
# 2014: Q4 w42 (2 files, 4GB)
# 2015: Q2 w14, Q4 w48 (2 files, 2GB)
# 2016: Q2 w22, Q4 w40 (2 files, 5GB)
# 2017: Q1 w13, Q4 w43 (12 files, 76GB)
# 2018: Q3 w30, Q4 w47 (14 files, 61GB)
# 2019: Q2 w22 (1 file, 21GB)
# 2020: Q1 w05+w10 (40f,51GB), Q2 w16+w24 (21f,51GB), Q3 w29+w34 (41f,53GB), Q4 w40+w45+w50 (69f,70GB)
# 2021: Q1 w04+w10 (95f,49GB), Q2 w17+w21+w25 (53f,66GB), Q3 w31+w39 (58f,51GB), Q4 w43+w49 (230f,69GB)
# 2022: Q1 w05 (20f,25GB), Q2 w21 (54f,27GB), Q3 w27+w33 (20f,48GB), Q4 w40+w49 (12f,59GB)
# 2023: Q1 w06 (10f,27GB), Q2 w14+w23 (4f,51GB), Q4 w40+w50 (113f,53GB)
# 2024: Q1 w10 (49f,10GB), Q2 w18+w22 (62f,41GB), Q3 w30+w33+w38 (51f,58GB)
_FEATURES = Features(
    {
        "content": Value("large_string"),
        # Json() stores each item as opaque JSON, bypassing Arrow struct
        # validation entirely. The upstream .jsonl.zst files contain off-by-one
        # offsets in the Arrow binary data that cause ArrowInvalid errors when
        # decoded as a typed list<struct>. Using Json() sidesteps this at read time.
        # See: https://github.com/huggingface/datasets/issues/7590
        # Docs: https://huggingface.co/docs/datasets/en/about_dataset_features#json-feature
        "warc_headers": Json(),
        "metadata": Json(),
    }
)

_DATASET_NAME = "oscar-corpus/community-oscar"


def _quarter_glob(year: int, quarter: int) -> list[str]:
    """
    Build glob patterns covering one calendar quarter of a given year.

    Weeks are zero-padded to 2 digits. Quarter boundaries:
      Q1: weeks 01-13  → data/{year}-0[1-9] + data/{year}-1[0-3]
      Q2: weeks 14-26  → data/{year}-1[4-9] + data/{year}-2[0-6]
      Q3: weeks 27-39  → data/{year}-2[7-9] + data/{year}-3[0-9]
      Q4: weeks 40-53  → data/{year}-4[0-9] + data/{year}-5[0-3]
    """
    patterns = {
        1: [f"data/{year}-0[1-9]", f"data/{year}-1[0-3]"],
        2: [f"data/{year}-1[4-9]", f"data/{year}-2[0-6]"],
        3: [f"data/{year}-2[7-9]", f"data/{year}-3[0-9]"],
        4: [f"data/{year}-4[0-9]", f"data/{year}-5[0-3]"],
    }
    return [
        g for p in patterns[quarter] for g in (f"{p}/el_meta/*.jsonl.zst", f"{p}/el/*.jsonl.zst")
    ]


# Years with data in a single quarter — one spider per year
class ElCommunityOscar2014Spider(HuggingFaceSpider):
    """Community-OSCAR Greek subset: 2014 (2 files, 4 GB)."""

    name = "el_community_oscar_2014"
    dataset_name = _DATASET_NAME
    dataset_files_glob = ["data/2014-*/el_meta/*.jsonl.zst", "data/2014-*/el/*.jsonl.zst"]
    dataset_features = _FEATURES


class ElCommunityOscar2015Spider(HuggingFaceSpider):
    """Community-OSCAR Greek subset: 2015 (2 files, 2 GB)."""

    name = "el_community_oscar_2015"
    dataset_name = _DATASET_NAME
    dataset_files_glob = ["data/2015-*/el_meta/*.jsonl.zst", "data/2015-*/el/*.jsonl.zst"]
    dataset_features = _FEATURES


class ElCommunityOscar2016Spider(HuggingFaceSpider):
    """Community-OSCAR Greek subset: 2016 (2 files, 5 GB)."""

    name = "el_community_oscar_2016"
    dataset_name = _DATASET_NAME
    dataset_files_glob = ["data/2016-*/el_meta/*.jsonl.zst", "data/2016-*/el/*.jsonl.zst"]
    dataset_features = _FEATURES


class ElCommunityOscar2017Spider(HuggingFaceSpider):
    """Community-OSCAR Greek subset: 2017 (12 files, 76 GB)."""

    name = "el_community_oscar_2017"
    dataset_name = _DATASET_NAME
    dataset_files_glob = ["data/2017-*/el_meta/*.jsonl.zst", "data/2017-*/el/*.jsonl.zst"]
    dataset_features = _FEATURES


class ElCommunityOscar2018Spider(HuggingFaceSpider):
    """Community-OSCAR Greek subset: 2018 (14 files, 61 GB)."""

    name = "el_community_oscar_2018"
    dataset_name = _DATASET_NAME
    dataset_files_glob = ["data/2018-*/el_meta/*.jsonl.zst", "data/2018-*/el/*.jsonl.zst"]
    dataset_features = _FEATURES


class ElCommunityOscar2019Spider(HuggingFaceSpider):
    """Community-OSCAR Greek subset: 2019 (1 file, 21 GB)."""

    name = "el_community_oscar_2019"
    dataset_name = _DATASET_NAME
    dataset_files_glob = ["data/2019-*/el_meta/*.jsonl.zst", "data/2019-*/el/*.jsonl.zst"]
    dataset_features = _FEATURES


# 2020 — one spider per quarter (Q1-Q4, empty quarters stream 0 records)
class ElCommunityOscar2020Q1Spider(HuggingFaceSpider):
    """Community-OSCAR Greek subset: 2020 Q1 (40 files, 51 GB)."""

    name = "el_community_oscar_2020_q1"
    dataset_name = _DATASET_NAME
    dataset_files_glob = _quarter_glob(2020, 1)
    dataset_features = _FEATURES


class ElCommunityOscar2020Q2Spider(HuggingFaceSpider):
    """Community-OSCAR Greek subset: 2020 Q2 (21 files, 51 GB)."""

    name = "el_community_oscar_2020_q2"
    dataset_name = _DATASET_NAME
    dataset_files_glob = _quarter_glob(2020, 2)
    dataset_features = _FEATURES


class ElCommunityOscar2020Q3Spider(HuggingFaceSpider):
    """Community-OSCAR Greek subset: 2020 Q3 (41 files, 53 GB)."""

    name = "el_community_oscar_2020_q3"
    dataset_name = _DATASET_NAME
    dataset_files_glob = _quarter_glob(2020, 3)
    dataset_features = _FEATURES


class ElCommunityOscar2020Q4Spider(HuggingFaceSpider):
    """Community-OSCAR Greek subset: 2020 Q4 (69 files, 70 GB)."""

    name = "el_community_oscar_2020_q4"
    dataset_name = _DATASET_NAME
    dataset_files_glob = _quarter_glob(2020, 4)
    dataset_features = _FEATURES


# 2021 — one spider per quarter (Q1-Q4, empty quarters stream 0 records)
class ElCommunityOscar2021Q1Spider(HuggingFaceSpider):
    """Community-OSCAR Greek subset: 2021 Q1 (95 files, 49 GB)."""

    name = "el_community_oscar_2021_q1"
    dataset_name = _DATASET_NAME
    dataset_files_glob = _quarter_glob(2021, 1)
    dataset_features = _FEATURES


class ElCommunityOscar2021Q2Spider(HuggingFaceSpider):
    """Community-OSCAR Greek subset: 2021 Q2 (53 files, 66 GB)."""

    name = "el_community_oscar_2021_q2"
    dataset_name = _DATASET_NAME
    dataset_files_glob = _quarter_glob(2021, 2)
    dataset_features = _FEATURES


class ElCommunityOscar2021Q3Spider(HuggingFaceSpider):
    """Community-OSCAR Greek subset: 2021 Q3 (58 files, 51 GB)."""

    name = "el_community_oscar_2021_q3"
    dataset_name = _DATASET_NAME
    dataset_files_glob = _quarter_glob(2021, 3)
    dataset_features = _FEATURES


class ElCommunityOscar2021Q4Spider(HuggingFaceSpider):
    """Community-OSCAR Greek subset: 2021 Q4 (230 files, 69 GB)."""

    name = "el_community_oscar_2021_q4"
    dataset_name = _DATASET_NAME
    dataset_files_glob = _quarter_glob(2021, 4)
    dataset_features = _FEATURES


# 2022 — one spider per quarter (Q1-Q4, empty quarters stream 0 records)
class ElCommunityOscar2022Q1Spider(HuggingFaceSpider):
    """Community-OSCAR Greek subset: 2022 Q1 (20 files, 25 GB)."""

    name = "el_community_oscar_2022_q1"
    dataset_name = _DATASET_NAME
    dataset_files_glob = _quarter_glob(2022, 1)
    dataset_features = _FEATURES


class ElCommunityOscar2022Q2Spider(HuggingFaceSpider):
    """Community-OSCAR Greek subset: 2022 Q2 (54 files, 27 GB)."""

    name = "el_community_oscar_2022_q2"
    dataset_name = _DATASET_NAME
    dataset_files_glob = _quarter_glob(2022, 2)
    dataset_features = _FEATURES


class ElCommunityOscar2022Q3Spider(HuggingFaceSpider):
    """Community-OSCAR Greek subset: 2022 Q3 (20 files, 48 GB)."""

    name = "el_community_oscar_2022_q3"
    dataset_name = _DATASET_NAME
    dataset_files_glob = _quarter_glob(2022, 3)
    dataset_features = _FEATURES


class ElCommunityOscar2022Q4Spider(HuggingFaceSpider):
    """Community-OSCAR Greek subset: 2022 Q4 (12 files, 59 GB)."""

    name = "el_community_oscar_2022_q4"
    dataset_name = _DATASET_NAME
    dataset_files_glob = _quarter_glob(2022, 4)
    dataset_features = _FEATURES


# 2023 — one spider per quarter (Q1-Q4, empty quarters stream 0 records)
class ElCommunityOscar2023Q1Spider(HuggingFaceSpider):
    """Community-OSCAR Greek subset: 2023 Q1 (10 files, 29 GB)."""

    name = "el_community_oscar_2023_q1"
    dataset_name = _DATASET_NAME
    dataset_files_glob = _quarter_glob(2023, 1)
    dataset_features = _FEATURES


class ElCommunityOscar2023Q2Spider(HuggingFaceSpider):
    """Community-OSCAR Greek subset: 2023 Q2 (4 files, 55 GB)."""

    name = "el_community_oscar_2023_q2"
    dataset_name = _DATASET_NAME
    dataset_files_glob = _quarter_glob(2023, 2)
    dataset_features = _FEATURES


class ElCommunityOscar2023Q3Spider(HuggingFaceSpider):
    """Community-OSCAR Greek subset: 2023 Q3 (0 files)."""

    name = "el_community_oscar_2023_q3"
    dataset_name = _DATASET_NAME
    dataset_files_glob = _quarter_glob(2023, 3)
    dataset_features = _FEATURES


class ElCommunityOscar2023Q4Spider(HuggingFaceSpider):
    """Community-OSCAR Greek subset: 2023 Q4 (55 files, 28 GB)."""

    name = "el_community_oscar_2023_q4"
    dataset_name = _DATASET_NAME
    dataset_files_glob = _quarter_glob(2023, 4)
    dataset_features = _FEATURES


# 2024 — one spider per quarter (Q1-Q4, empty quarters stream 0 records)
class ElCommunityOscar2024Q1Spider(HuggingFaceSpider):
    """Community-OSCAR Greek subset: 2024 Q1 (0 files)."""

    name = "el_community_oscar_2024_q1"
    dataset_name = _DATASET_NAME
    dataset_files_glob = _quarter_glob(2024, 1)
    dataset_features = _FEATURES


class ElCommunityOscar2024Q2Spider(HuggingFaceSpider):
    """Community-OSCAR Greek subset: 2024 Q2 (61 files, 44 GB)."""

    name = "el_community_oscar_2024_q2"
    dataset_name = _DATASET_NAME
    dataset_files_glob = _quarter_glob(2024, 2)
    dataset_features = _FEATURES


class ElCommunityOscar2024Q3Spider(HuggingFaceSpider):
    """Community-OSCAR Greek subset: 2024 Q3 (51 files, 62 GB)."""

    name = "el_community_oscar_2024_q3"
    dataset_name = _DATASET_NAME
    dataset_files_glob = _quarter_glob(2024, 3)
    dataset_features = _FEATURES


class ElCommunityOscar2024Q4Spider(HuggingFaceSpider):
    """Community-OSCAR Greek subset: 2024 Q4 (0 files)."""

    name = "el_community_oscar_2024_q4"
    dataset_name = _DATASET_NAME
    dataset_files_glob = _quarter_glob(2024, 4)
    dataset_features = _FEATURES
