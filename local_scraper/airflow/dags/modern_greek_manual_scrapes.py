"""
Modern Greek Scraper DAG - Manual Long-Running Scrapes (Local Execution)
Runs large spiders manually that may take days to complete

Data Persistence:
- All data persisted to storage/ directory
- Scraper automatically creates logs/ and data/ subdirectories
- PostgreSQL stores metadata

Note: This DAG has no schedule and must be triggered manually
"""

from datetime import datetime, timedelta
from airflow import DAG
from airflow.operators.bash import BashOperator
from common.bash_config import SCRAPER_DIR, get_env_vars, MANUAL_DEFAULT_ARGS

# Create DAG for manual long-running scrapes
with DAG(
    "modern_greek_manual_scrapes",
    default_args=MANUAL_DEFAULT_ARGS,
    description="Manual trigger for long-running Modern Greek data scrapes (may take days) (Local execution)",
    schedule=None,  # No schedule - manual trigger only
    start_date=datetime(2026, 1, 1),
    catchup=False,
    max_active_runs=1,  # Only one instance at a time
    tags=["scraper", "scrapy", "modern-greek", "local", "manual", "long-running"],
) as dag:

    # --- Community OSCAR ---
    # Pre-2020: one task per year. 2020+: one task per quarter.
    # All tasks run sequentially (chronological order).

    _OSCAR_SPIDERS = (
        [f"el_community_oscar_{year}" for year in [2014, 2015, 2016, 2017, 2018, 2019]]
        + [f"el_community_oscar_{year}_q{q}" for year in range(2020, 2025) for q in range(1, 5)]
    )

    prev = None
    for spider in _OSCAR_SPIDERS:
        task = BashOperator(
            task_id=f"scrape_{spider}",
            bash_command=f"cd {SCRAPER_DIR} && {get_env_vars()} uv run scrapy crawl {spider}",
            execution_timeout=timedelta(days=10),
        )
        if prev:
            prev.set_downstream(task)
        prev = task
