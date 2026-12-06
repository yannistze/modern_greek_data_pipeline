"""
Modern Greek Scraper DAG - Common Crawl Sources (Scheduled)
Monthly scrape of Greek sources via the Common Crawl index.
"""

from datetime import datetime
from airflow import DAG
from airflow.providers.docker.operators.docker import DockerOperator
from common.docker_config import get_docker_config, SCHEDULED_DEFAULT_ARGS

with DAG(
    "modern_greek_scheduled_common_crawl",
    default_args=SCHEDULED_DEFAULT_ARGS,
    description="Monthly scrape of Greek sources via the Common Crawl index",
    schedule="0 6 1 * *",  # Monthly on the 1st at 6 AM
    start_date=datetime(2026, 1, 1),
    catchup=False,
    max_active_runs=1,
    tags=["scraper", "scrapy", "modern-greek", "scheduled", "common-crawl"],
) as dag:
    scrape_el_ert_archive = DockerOperator(
        task_id="scrape_el_ert_archive",
        command="scrapy crawl el_ert_archive",
        **get_docker_config(),
    )
