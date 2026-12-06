"""
Modern Greek Scraper DAG - Europarl Sources (Scheduled, Local Execution)
Weekly scrapes of Greek European Parliament documents.
"""

from datetime import datetime
from airflow import DAG
from airflow.operators.bash import BashOperator
from common.bash_config import SCRAPER_DIR, get_env_vars, SCHEDULED_DEFAULT_ARGS

with DAG(
    "modern_greek_scheduled_europarl",
    default_args=SCHEDULED_DEFAULT_ARGS,
    description="Weekly scrapes of Greek European Parliament documents (Local execution)",
    schedule="0 6 * * 1",  # Weekly on Monday at 6 AM
    start_date=datetime(2026, 1, 1),
    catchup=False,
    max_active_runs=1,
    tags=["scraper", "scrapy", "modern-greek", "local", "scheduled", "europarl"],
) as dag:

    prev = None
    for spider in [
        "el_europarl_adopted_texts",
        "el_europarl_committee_documents",
        "el_europarl_plenary_documents",
        "el_europarl_documents",
    ]:
        task = BashOperator(
            task_id=f"scrape_{spider}",
            bash_command=f"cd {SCRAPER_DIR} && {get_env_vars()} uv run scrapy crawl {spider}",
        )
        if prev:
            prev.set_downstream(task)
        prev = task
