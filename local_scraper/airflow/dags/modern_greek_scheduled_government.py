"""
Modern Greek Scraper DAG - Government Sources (Scheduled, Local Execution)
Weekly scrapes of Greek Government Gazette and Hellenic Parliament sources.
"""

from datetime import datetime
from airflow import DAG
from airflow.operators.bash import BashOperator
from common.bash_config import SCRAPER_DIR, get_env_vars, SCHEDULED_DEFAULT_ARGS

with DAG(
    "modern_greek_scheduled_government",
    default_args=SCHEDULED_DEFAULT_ARGS,
    description="Weekly scrapes of Greek Government Gazette and Hellenic Parliament sources (Local execution)",
    schedule="0 6 * * 1",  # Weekly on Monday at 6 AM
    start_date=datetime(2026, 1, 1),
    catchup=False,
    max_active_runs=1,
    tags=["scraper", "scrapy", "modern-greek", "local", "scheduled", "government"],
) as dag:

    # --- Government Gazette ---

    scrape_gov_et_laws = BashOperator(
        task_id="scrape_gov_et_laws",
        bash_command=f"""
            cd {SCRAPER_DIR} && \
            {get_env_vars()} uv run scrapy crawl gov_et_laws
        """,
    )

    scrape_gov_et_decrees = BashOperator(
        task_id="scrape_gov_et_decrees",
        bash_command=f"""
            cd {SCRAPER_DIR} && \
            {get_env_vars()} uv run scrapy crawl gov_et_decrees
        """,
    )
