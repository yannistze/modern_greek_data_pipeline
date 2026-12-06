# Modern Greek Data Pipeline

A scalable ETL pipeline for extracting, transforming, and storing data from Modern Greek sources.

## Overview

This project provides a production-ready data pipeline built with Scrapy, Playwright, Apache Airflow, PostgreSQL, and Jupyter. It scrapes Modern Greek documents (laws, decrees, parliamentary records, Wikimedia content, EU Parliament texts, and more) from APIs and websites, processes the content, and stores structured data for analysis.

## Features

- **Scrapy-based web scraping** with Playwright for JavaScript-heavy sites
- **Pagination checkpoint system** for resumable crawls
- **Document download & content extraction** (PDF, DOCX)
- **Proxy infrastructure** (Tor + HAProxy + Privoxy) for anonymity
- **Airflow orchestration** with weekly scheduled and manual long-running DAGs
- **Concurrent spider throttling** via Airflow pools (max 4 scheduled + 4 manual spiders in parallel)
- **PostgreSQL storage** with async connection pooling (PgBouncer)
- **Common Crawl integration** via CDX API + WARC byte-range fetching
- **Hugging Face dataset ingestion** (Community OSCAR — 21 quarterly editions) with upload tracking and `hf_transfer` acceleration
- **Delta Lake storage** for processed NLP output
- **Polars + spaCy NLP pipeline** for document processing and analysis
- **Jupyter Notebook** for interactive data exploration
- **Excalidraw** self-hosted diagramming tool for architecture documentation
- **Containerized deployment** with Docker Compose

## Architecture

### Application Stack

```
modern_greek_data_pipeline/
├── apps/
│   ├── scraping/          # Web scraping infrastructure
│   │   ├── airflow/       # Task orchestration (Docker-based)
│   │   ├── postgresql/    # Data storage
│   │   ├── proxy/         # Anonymization layer
│   │   └── scraper/       # Scrapy spiders & image builder
│   ├── processing/        # Data processing infrastructure
│   │   └── jupyter/       # Interactive notebook environment
│   └── tooling/           # Developer tooling
│       └── excalidraw/    # Self-hosted diagramming
└── local_scraper/         # Local development setup
    └── airflow/           # Airflow DAGs using local bash execution
```

### Services & Ports

| Service | Port | Description |
|---------|------|-------------|
| **Airflow API** | 60800 | Workflow management UI |
| **pgAdmin** | 60830 | PostgreSQL admin interface |
| **Jupyter Notebook** | 60845 | Interactive notebook environment |
| **HAProxy Stats** | 60850 | Proxy load balancer dashboard |
| **HAProxy LB** | 60851 | Proxy load balancer endpoint |
| **Privoxy** | 60860 | Privacy filtering proxy |
| **Excalidraw** | 60870 | Self-hosted diagramming tool |

### Network Architecture

The proxy infrastructure provides a 3-layer anonymization system:

```
┌─────────────────────────────────────────────────────────────┐
│                    SCRAPY + PLAYWRIGHT                      │
│                   (modern_greek_scraper)                    │
│                                                             │
│  ┌────────────────────────────────────────────────────┐     │
│  │      Scrapy Spiders with Playwright Support        │     │
│  │      Proxy: http://privoxy:8118                    │     │
│  └────────────────────┬───────────────────────────────┘     │
└───────────────────────┼─────────────────────────────────────┘
                        │ HTTP/HTTPS Request
                        ↓
┌─────────────────────────────────────────────────────────────┐
│                    LAYER 1: PRIVOXY                         │
│  Privacy filtering, ad blocking, HTTP → SOCKS5 (port 8118)  │
└───────────────────────┬─────────────────────────────────────┘
                        │ SOCKS5 Request
                        ↓
┌─────────────────────────────────────────────────────────────┐
│                    LAYER 2: HAPROXY                         │
│  Round-robin load balancer, health checks (port 8888)       │
│                     ┌───┴───┐                               │
└─────────────────────┼───────┼───────────────────────────────┘
                      ↓       ↓
┌─────────────────────────────────────────────────────────────┐
│                    LAYER 3: TOR NETWORK                     │
│   ┌──────┐      ┌──────┐      ┌──────┐      ┌──────┐        │
│   │ Tor1 │      │ Tor2 │      │ Tor3 │      │ Tor4 │        │
│   └──┬───┘      └──┬───┘      └──┬───┘      └──┬───┘        │
└──────┴─────────────┴─────────────┴─────────────┴────────────┘
                                ↓
                       INTERNET / PUBLIC WEB
```

## Data Sources

### Scheduled Weekly Spiders

| Spider | Source | Type |
|--------|--------|------|
| `gov_et_laws` | data.gov.gr Laws API | JSON API |
| `gov_et_decrees` | data.gov.gr Decrees API | JSON API |
| `hellenic_parliament_plenary_sessions` | Hellenic Parliament | Playwright |
| `el_wikipedia` | Greek Wikipedia | Wikimedia dump |
| `el_wikibooks` | Greek Wikibooks | Wikimedia dump |
| `el_wikinews` | Greek Wikinews | Wikimedia dump |
| `el_wikiquote` | Greek Wikiquote | Wikimedia dump |
| `el_wikisource` | Greek Wikisource | Wikimedia dump |
| `el_wikiversity` | Greek Wikiversity | Wikimedia dump |
| `el_wikivoyage` | Greek Wikivoyage | Wikimedia dump |
| `el_europarl_adopted_texts` | EU Parliament | Playwright |
| `el_europarl_committee_documents` | EU Parliament | Playwright |
| `el_europarl_documents` | EU Parliament | Playwright |
| `el_europarl_plenary_documents` | EU Parliament | Playwright |
| `el_opus` | OPUS Parallel Corpus | File download |
| `el_ert_archive` | archive.ert.gr via Common Crawl | CDX + WARC byte-range |

### Manual Long-Running Spiders

| Spider                                                    | Source                                 | Max Runtime |
|-----------------------------------------------------------|----------------------------------------|-------------|
| `hellenic_parliament_laws`                                | Hellenic Parliament API                | 10 days     |
| `el_community_oscar_2014` to `el_community_oscar_2024_q4` | Hugging Face Community OSCAR (21 eds.) | 10 days    |

### Scraper Features

- **Pagination checkpointing**: Resumes from last successful page on restart
- **Document handling**: Downloads and extracts text from PDF and DOCX files
- **URL deduplication**: Skips already-downloaded files via URL cache
- **Content hashing**: blake3 deduplication of document content
- **Error handling**: Exponential backoff with up to 10 automatic retries
- **AutoThrottle**: Adaptive rate limiting (5s–120s, target 2.0 concurrency)
- **User-Agent rotation**: 16 randomized PC browser headers (Chrome, Firefox across Windows, macOS, Linux)
- **Proxy bypass**: Government/parliament sites skip proxy (Tor-blocked domains)

## Storage Architecture

### Scraper Storage

Scraped data is persisted at the path set by `SCRAPER_DATA_DIR` in `.env` (default: external volume at `/Volumes/mdrnGrDpData/storage`):

```
storage/
├── data/              # Persistent data (BACKUP THIS)
│   ├── postgres/      # Main PostgreSQL database data
│   ├── airflow-db/    # Airflow metadata database
│   └── scraper/       # Scraped content and outputs
├── logs/              # Ephemeral logs (safe to delete)
│   ├── proxy/         # Tor, HAProxy, Privoxy logs
│   ├── postgresql/    # Database and pgAdmin logs
│   ├── airflow/       # Airflow task execution logs
│   └── scraper/       # Scraper execution logs
├── cache/             # Temporary cache files (safe to delete)
└── tmp/               # Temporary processing files (safe to delete)
```

### Database Schema

PostgreSQL stores scraped data in:
- **Schema**: `mdrn_gr_docs_sc`
- **Tables**:
  - `documents`: Main document storage (auto-generated schema from scraped fields)
  - `pagination_checkpoint`: Tracks spider progress for resumable crawls
  - `downloaded_file_urls`: URL cache for deduplicating file downloads

### NLP Processing Output (Delta Lake)

Processed NLP output is stored as Delta Lake tables. The pipeline runs modular sections inside `nlp_pipeline.ipynb`:

1. Raw document loading from PostgreSQL
2. Language filtering
3. Document sanitization & normalization
4. Text unit segmentation
5. Character-level statistics
6. Incremental writes to Delta Lake tables

### Data Persistence Levels

- **data/** — Keep between runs, backup regularly
- **logs/** — Delete freely, can be regenerated
- **cache/** — Intermediate processing, safe to delete
- **tmp/** — Temporary files, safe to delete

### Cleanup

```bash
# Remove logs only (keeps data)
rm -rf storage/logs/*

# Remove cache and tmp files
rm -rf storage/cache/* storage/tmp/*

# Nuclear reset - remove everything and Docker volumes
docker-compose down -v && rm -rf storage/* && docker-compose up -d
```

### Backup and Restore

```bash
# Backup
tar -czf backup-$(date +%Y%m%d).tar.gz storage/data/

# Restore
tar -xzf backup-YYYYMMDD.tar.gz
```

## Getting Started

### Prerequisites

- Docker & Docker Compose
- At least 8GB RAM available for containers
- Ports 60800–60870 available on localhost

### Configuration

Copy the template and fill it in (`.env` is git-ignored; `apps/*/.env` are symlinks to it):

```bash
cp .env.example .env
```

Then edit `.env` and configure:
- `SCRAPER_DIR` and `SCRAPER_DATA_DIR`: absolute paths to the scraper directory and the storage directory (can be an external volume)
- `SCRAPER_DATA_DIR`: Path to storage directory (can be an external volume)
- Database credentials
- User credentials
- `MDRN_GR_APP_HF_TOKEN` / `MDRN_GR_APP_HF_BERT_PRETRAIN_REPO_ID`: Hugging Face token and dataset repo ID, used by `upload_files_to_huggingface.ipynb`

`models/run_tokenizer_matrix.sh` runs standalone (outside Docker) and reads `HF_REPO_ID` / `HF_TOKEN` directly from the shell environment to download the stratified and held-out corpora into `models/data/`.

### Quick Start

```bash
docker-compose up -d
```

**Access the UIs:**

- Airflow: http://localhost:60800
- pgAdmin: http://localhost:60830
- Jupyter Notebook: http://localhost:60845
- HAProxy Stats: http://localhost:60850
- Excalidraw: http://localhost:60870

**Test the scraper image:**

```bash
# List all available spiders
docker-compose -f apps/scraping/scraper/docker-compose.yaml run --rm mdrngrscraper scrapy list

# Run a specific spider
docker-compose -f apps/scraping/scraper/docker-compose.yaml run --rm mdrngrscraper scrapy crawl gov_et_laws
```

**Stop all services:**

```bash
docker-compose down
```

**Full cleanup (removes all data and volumes):**

```bash
docker-compose down --volumes --rmi all --remove-orphans
```

## Development

### Local Installation

The scraper package uses optional dependency groups to keep the Docker image lean. `uv sync` creates the project's `.venv` (Python >= 3.13.11, < 3.14) and installs into it:

```bash
cd apps/scraping/scraper

# Core deps only (what the Docker image installs)
uv sync

# Local development (core + Airflow)
uv sync --extra local

# Local development with linting/type-checking tools
uv sync --extra local --extra dev
```

### Project Structure

```
apps/scraping/scraper/modern_greek_scraper/
├── config/                      # Configuration system
│   ├── config.yaml              # Main scraper configuration
│   ├── settings.py              # Scrapy settings loader
│   ├── models/                  # Pydantic config models
│   ├── manager.py               # ConfigManager singleton
│   ├── loader.py                # YAML + env var loader
│   └── path_manager.py          # Path resolution & directory creation
├── db/                          # Database layer
│   ├── connection.py            # Async connection pooling (asyncpg)
│   ├── document_store.py        # Document persistence
│   ├── pagination.py            # Pagination checkpoints
│   └── url_cache.py             # URL download deduplication
├── spiders/
│   ├── base.py                  # Base spider class
│   ├── common_crawl.py          # Common Crawl base (CDX + WARC)
│   ├── europarl.py              # EU Parliament base
│   ├── huggingface.py           # Hugging Face base
│   ├── wikimedia.py             # Wikimedia base
│   └── sources/                 # Concrete spider implementations
├── middlewares/
│   ├── proxy.py                 # Proxy rotation
│   ├── retry_backoff.py         # Exponential backoff retries
│   └── user_agent.py            # User agent rotation
└── pipelines/
    ├── document_download.py     # File download
    ├── document_extraction.py   # PDF/DOCX content extraction
    ├── hashing.py               # blake3 content hashing
    ├── storage.py               # PostgreSQL storage
    └── url_deduplication.py     # URL cache checking
```

```
apps/processing/jupyter/notebooks/
├── nlp_pipeline.ipynb               # Main NLP processing pipeline (14 sections)
├── modern_greek_wiktionary.ipynb    # Modern Greek Wiktionary processing
├── bert_vocabulary_corpus.ipynb     # Stratified sampling for SentencePiece vocabulary training
├── upload_files_to_huggingface.ipynb# Upload queued Delta/JSONL outputs to Hugging Face
└── lib/
    ├── polars_spacy_greek_nlp.py    # Core NLP pipeline (Polars + spaCy)
    ├── pipeline_document_*.py       # Modular filter / sanitize / normalize / text-unit / char pipelines
    ├── modern_greek_wiktionary.py
    ├── hf_utils.py                  # Hugging Face uploads (hf_transfer acceleration)
    ├── io_utils.py                  # I/O: zstd compression, partitioned Delta sink, compaction
    ├── memory.py                    # Memory utilities
    ├── config_manager.py
    ├── models.py
    ├── loaders.py
    ├── display.py
    └── plots.py
```

```
models/
├── run_tokenizer_matrix.sh          # Sets up uv + runs the matrix on a fresh VM, logs memory/output to log/
├── pyproject.toml                   # sentencepiece, tokenizers, datasets, zstandard, huggingface_hub
├── corpus_lib/                      # Shared corpus loading for tokenizer/pretrain scripts
│   ├── download.py                  # Pulls stratified_corpus/*.txt.zst from the HF dataset repo
│   ├── decompress.py                # Parallel zstd decompression of corpus parts
│   ├── sample.py                    # Streamed, memory-bounded document sampling
│   └── held_out.py                  # Sources excluded from training (reserved for eval)
└── tokenizer/
    ├── run_tokenizer_matrix.py      # Orchestrator: unigram (100k-250k docs) then bpe (100k-2M docs) then hf_tokenizers bpe on the full corpus, x {35k, 50k, 75k} vocab = 57 runs
    ├── run.py                       # Trains one run, writes its native model + run_config.json
    ├── evaluation.py                # Fragmentation eval of every run against held-out text -> evaluation.json
    ├── fragmentation.py             # tokens/word, tokens/char, unk_rate scoring
    ├── engine_sentencepiece.py      # SentencePiece training + vocab readback
    ├── engine_hf_tokenizers.py      # HF tokenizers BPE/Unigram training + vocab readback
    ├── special_tokens.py            # BERT special tokens (reserved as vocab ids 0-4)
    └── vocab_export.py              # GreekBERT-style flat WordPiece vocab.txt export
```

#### Running the Tokenizer Matrix on a VM

```bash
# 1. Check available disk space before downloading/decompressing the corpus
#    (the stratified corpus is ~25GB compressed / ~100GB decompressed)
df -h

# 2. Clone the repo onto the VM
git clone git@github.com:yannistze/modern_greek_data_pipeline.git
cd modern_greek_data_pipeline/models/

# 3. Set Hugging Face credentials (used to download the stratified corpus)
export HF_REPO_ID="<org>/<dataset-name>"
export HF_TOKEN="hf_..."
echo $HF_REPO_ID
echo $HF_TOKEN

# 4. Run inside tmux so the matrix survives an SSH disconnect
tmux new -s tokenizer_matrix
./run_tokenizer_matrix.sh
# detach with Ctrl+b then d

# 5. Reattach later to check progress
tmux ls
tmux attach -t tokenizer_matrix

# 6. Inspect downloaded/sampled corpus data, per-run output, and logs
ls -lha runtime
ls -lha data
ls -lha log
```

Logs are written under `models/log/`: `memory_usage.log` (`free -h` polled every 5s) and a timestamped `run_matrix_<timestamp>.log` (full stdout/stderr, tqdm bars included). After training, every run is scored for fragmentation against held-out text, written to `evaluation.json` in `--output-dir` (default `runtime/`).

### Chart & Analysis Scripts (`scripts/`)

Standalone scripts that produce the corpus, vocabulary and tokenizer figures and analyses of the dissertation. `scripts/` is its own uv project (`pyproject.toml`, Python >= 3.13), independent of `models/`. Charts are written as PNGs next to the script unless noted; shared helpers (paths, Plotly style and image export, Hugging Face access, run loading) are in `scripts/chart_lib/`.

```bash
cd scripts
uv sync                          # once; add --extra dev for ruff + mypy
uv run python wikimedia_domain_chart.py [optional input path]
```

Most scripts read from `/Volumes/mdrnGrDpData/storage/data` (set in `chart_lib/paths.py`); `oscar_size_per_year_chart.py` and `oscar_vs_processed_size_chart.py` also need `HF_TOKEN`. PNG export uses kaleido, which needs Google Chrome installed.

Figure numbers follow `Ioannis_Tzemos_Dissertation_Revised_1.pdf`. Chapter 2 holds Figures 1-13 and the vocabulary-selection tables; Appendix C (corpus exploratory analysis) and Appendix D (vocabulary training and evaluation) belong to Chapter 2.

| Dissertation Figure | Script | Description |
| --- | --- | --- |
| | **Corpus composition** | |
| Chapter 2 — Figure 1 | `oscar_size_per_year_chart.py` | Compressed GB of Modern Greek Community-OSCAR per year, read from the Hugging Face repo (`HF_TOKEN`) |
| Chapter 2 — Figure 4 | `wikimedia_domain_chart.py` | Wikimedia document counts per project (Wikipedia, Wikisource, Wikiquote, ...): dedicated spiders vs. Community-OSCAR by year |
| Chapter 2 — Figure 5 | `oscar_vs_processed_size_chart.py` | Community-OSCAR online size vs. our deduplicated corpus, by year (`HF_TOKEN`) |
| Chapter 2 — Figure 6 | `hellenic_parliament_domain_chart.py` | hellenicparliament.gr documents: dedicated parliament spiders vs. Community-OSCAR by year |
| Chapter 2 — Figure 7 | `corpus_size_chart.py` | Corpus size per source: non-OSCAR sources (log-scale bars) next to Community-OSCAR by year |
| Appendix C — Figure C6 | `oscar_domain_diversity_chart.py` | Community-OSCAR domain diversity: distinct domains per year and share of the largest domain |
| | **Processing outcomes** | |
| Appendix C — Figures C17 and C21 | `removal_reasons_charts.py` | Share of removed text units per quality rule across all 41 sources; writes two PNGs next to the script: `removal_reasons_other_sources.png` (Figure C17, with the pooled Community-OSCAR row) and `removal_reasons_oscar_snapshots.png` (Figure C21) |
| Appendix C — Figure C24 | `oscar_stopword_ratio_chart.py` | Mean and median stop-word ratio of each Community-OSCAR snapshot before vs. after text-unit filtering |
| Not in the dissertation | `sentinel_charts.py` | Inserted vs. dropped documents per run for the file-based spiders (parliament laws and plenary sessions, Europarl, OPUS), from `sentinel.jsonl` |
| | **Vocabulary training** | |
| Chapter 2 — Figure 8 | `vocab_domain_share_chart.py` | Each domain's share of the normalized corpus vs. its share of the targeted vocabulary-training sample |
| Chapter 2 — Figure 9 | `vocab_training_matrix_chart.py` | Coverage grid of the tokenizer training matrix: which (size, algorithm, engine, vocabulary size) runs were trained |
| Chapter 2 — Figure 10 | `vocab_fragmentation_chart.py` | Held-out tokens per word vs. training documents, per engine and algorithm (from `evaluation.json`) |
| Chapter 2 — Figure 11 | `vocab_training_cost_chart.py` | Training time vs. training documents, per vocabulary size |
| Chapter 2 — Figures 12 and 13 | `vocab_wordpiece_charts.py` | WordPiece vocabularies under the BERT tokenizer: tokens per unit, whole-unit share, `[UNK]` share. Writes `vocab_wordpiece_250k_chart.png` (Figure 12, all four implementation / algorithm combinations at 250k documents) and `vocab_wordpiece_bpe_2m_chart.png` (Figure 13, BPE at 2M documents) |
| Appendix D — Figure D1 | `vocab_cost_fragmentation_chart.py` | Held-out fragmentation vs. training time for every trained vocabulary |
| | **Analysis** | |
| Chapter 2 — Tables 9 and 10; Appendix D — Table D3 | `vocab_selection_analysis.py` | The full vocabulary-selection analysis (dissertation 3.5.3): fragmentation, UD Greek-GDT and XNLI benchmarks with bootstrap intervals, piece profile, micro-sign statistics, and the report. Takes no arguments; its `micro_sign` step decompresses about 107 GB of corpus |
| Appendix D.4 (no figure) | `micro_sign_tokenizer.py` | Builds the tokenizer to publish from a trained `vocab.txt`, with the micro sign (U+00B5) normalized to the Greek mu (U+03BC); `--check` verifies it against `BertTokenizer` |

Dissertation figures with no script here: Figures 2 and 3 (pipeline diagrams), Figure A1, Figures B1-B4, and the Appendix C exploratory plots other than C6, C17, C21 and C24 (C1-C5, C7-C16, C18-C20, C22-C23, C25-C30). The Appendix C plots are produced per source by `apps/processing/jupyter/notebooks/lib/plots.py` and published in the Hugging Face dataset repository under `data/<source>/<run-date>/plots/`.

### Adding a New Spider

1. Create a spider file in `spiders/sources/`:

```python
from modern_greek_scraper.spiders.base import BaseSpider

class MyNewSpider(BaseSpider):
    name = "my_new_spider"

    async def parse(self, response):
        pass
```

2. Add configuration to `config.yaml` under `spider_custom_settings`.

3. Register in the appropriate Airflow DAG:
   - Weekly incremental: one of the `modern_greek_scheduled_*.py` DAGs
   - Manual long-running: `apps/scraping/airflow/dags/modern_greek_manual_scrapes.py`

## Airflow Setup

### Docker-based (apps/scraping/airflow/)

Two pools are created automatically by the `airflow-pools` init service on first startup:

| Pool | Slots | Used by |
|------|-------|---------|
| `scheduled_spider_pool` | 4 | Scheduled DAGs (wikimedia, gov, europarl, etc.) |
| `manual_spider_pool` | 4 | Manual long-running DAGs (community OSCAR, parliament laws) |

### Local (local_scraper/airflow/)

When running Airflow locally, create the pools manually once after initialising the Airflow DB:

```bash
airflow pools set scheduled_spider_pool 4 "Limit concurrent scheduled spiders to avoid host OOM"
airflow pools set manual_spider_pool 4 "Limit concurrent manual long-running spiders"
```

Both pools limit concurrent spider tasks to 4 to prevent host memory exhaustion.

## Technology Stack

| Component | Technology | Version |
|-----------|-----------|---------|
| **Scraper Framework** | Scrapy | 2.14.1 |
| **Browser Automation** | Playwright (Firefox) | 1.58.0 |
| **Task Orchestration** | Apache Airflow | 3.1.8 |
| **Database** | PostgreSQL | 18.3 |
| **Connection Pooling** | PgBouncer | 1.25.1 |
| **DB Admin UI** | pgAdmin | 9.14 |
| **Data Processing** | Polars + Delta Lake (`deltalake`) | 1.5.x |
| **NLP** | spaCy + lingua-language-detector | latest |
| **Notebook** | Jupyter (scipy-notebook) | latest |
| **Proxy (Anonymization)** | Tor | 0.4.9.5 |
| **Proxy (Load Balancer)** | HAProxy | 3.3.5 |
| **Proxy (Privacy Filter)** | Privoxy | 4.1 |
| **Diagramming** | Excalidraw | latest |
| **Python** | 3.13.11 | |

## License, Data Access and Responsible Use

### Code license

The source code in this repository is licensed under the [Apache License 2.0](LICENSE) (see also [NOTICE](NOTICE)).
Third-party material included in the repository (for example the Excalidraw libraries under
`apps/tooling/excalidraw/libraries/`) keeps its original license.

### Data and models are not covered by the code license

The Apache-2.0 license applies to **code only**. The corpus and the tokenizers produced with this pipeline are
published separately on the Hugging Face Hub, where access is **gated and limited to non-commercial research and
education**:

- [`yannis-tzemos-92/modern-greek-corpus`](https://huggingface.co/datasets/yannis-tzemos-92/modern-greek-corpus): the text is
  third-party content (about 99.6% Community OSCAR / Common Crawl web text, plus Wikimedia, EU, Greek public-sector and
  OPUS sources). The repository includes a per-source table of the terms found for each source (`SOURCES.csv`).
- [`yannis-tzemos-92/modern-greek-tokenizers`](https://huggingface.co/yannis-tzemos-92/modern-greek-tokenizers)

Running this pipeline yourself does not give you rights to the content it downloads. Each source keeps its own terms.

### Responsible use

This pipeline collects content from third-party websites and APIs. If you run or adapt it, you are responsible for
complying with each site's terms of use and `robots.txt`, applicable copyright and database-right law, and data
protection law (including the GDPR for personal data). Use conservative crawl rates, and do not use the proxy
infrastructure to evade access restrictions or bans.
