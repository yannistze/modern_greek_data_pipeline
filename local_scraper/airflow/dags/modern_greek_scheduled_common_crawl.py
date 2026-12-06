"""
Modern Greek Scraper DAG - Common Crawl Sources (Scheduled, Local Execution)
Monthly scrape of Greek sources via the Common Crawl index.
"""

from datetime import datetime
from airflow import DAG
from airflow.operators.bash import BashOperator
from common.bash_config import SCRAPER_DIR, get_env_vars, SCHEDULED_DEFAULT_ARGS

with DAG(
    "modern_greek_scheduled_common_crawl",
    default_args=SCHEDULED_DEFAULT_ARGS,
    description="Monthly scrape of Greek sources via the Common Crawl index (Local execution)",
    schedule="0 6 1 * *",  # Monthly on the 1st at 6 AM
    start_date=datetime(2026, 1, 1),
    catchup=False,
    max_active_runs=1,
    tags=["scraper", "scrapy", "modern-greek", "local", "scheduled", "common-crawl"],
) as dag:

    scrape_el_ert_archive = BashOperator(
        task_id="scrape_el_ert_archive",
        bash_command=f"""
            cd {SCRAPER_DIR} && \
            {get_env_vars()} uv run scrapy crawl el_ert_archive
        """,
    )
