"""
Modern Greek Scraper DAG - Wikimedia Sources (Scheduled, Local Execution)
Weekly scrapes of Greek Wikimedia projects.
"""

from datetime import datetime
from airflow import DAG
from airflow.operators.bash import BashOperator
from common.bash_config import SCRAPER_DIR, get_env_vars, SCHEDULED_DEFAULT_ARGS

with DAG(
    "modern_greek_scheduled_wikimedia",
    default_args=SCHEDULED_DEFAULT_ARGS,
    description="Weekly scrapes of Greek Wikimedia projects (Local execution)",
    schedule="0 6 * * 1",  # Weekly on Monday at 6 AM
    start_date=datetime(2026, 1, 1),
    catchup=False,
    max_active_runs=1,
    tags=["scraper", "scrapy", "modern-greek", "local", "scheduled", "wikimedia"],
) as dag:

    scrape_el_wikipedia = BashOperator(
        task_id="scrape_el_wikipedia",
        bash_command=f"""
            cd {SCRAPER_DIR} && \
            {get_env_vars()} uv run scrapy crawl el_wikipedia
        """,
    )

    scrape_el_wikibooks = BashOperator(
        task_id="scrape_el_wikibooks",
        bash_command=f"""
            cd {SCRAPER_DIR} && \
            {get_env_vars()} uv run scrapy crawl el_wikibooks
        """,
    )

    scrape_el_wikinews = BashOperator(
        task_id="scrape_el_wikinews",
        bash_command=f"""
            cd {SCRAPER_DIR} && \
            {get_env_vars()} uv run scrapy crawl el_wikinews
        """,
    )

    scrape_el_wikiquote = BashOperator(
        task_id="scrape_el_wikiquote",
        bash_command=f"""
            cd {SCRAPER_DIR} && \
            {get_env_vars()} uv run scrapy crawl el_wikiquote
        """,
    )

    scrape_el_wikisource = BashOperator(
        task_id="scrape_el_wikisource",
        bash_command=f"""
            cd {SCRAPER_DIR} && \
            {get_env_vars()} uv run scrapy crawl el_wikisource
        """,
    )

    scrape_el_wikiversity = BashOperator(
        task_id="scrape_el_wikiversity",
        bash_command=f"""
            cd {SCRAPER_DIR} && \
            {get_env_vars()} uv run scrapy crawl el_wikiversity
        """,
    )

    scrape_el_wikivoyage = BashOperator(
        task_id="scrape_el_wikivoyage",
        bash_command=f"""
            cd {SCRAPER_DIR} && \
            {get_env_vars()} uv run scrapy crawl el_wikivoyage
        """,
    )
