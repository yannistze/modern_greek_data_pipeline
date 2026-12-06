"""
Modern Greek Scraper DAG - OPUS (Scheduled)
Monthly scrape of the OPUS parallel corpus.
"""

from datetime import datetime
from airflow import DAG
from airflow.providers.docker.operators.docker import DockerOperator
from common.docker_config import get_docker_config, SCHEDULED_DEFAULT_ARGS

with DAG(
    "modern_greek_scheduled_opus",
    default_args=SCHEDULED_DEFAULT_ARGS,
    description="Monthly scrape of the OPUS parallel corpus",
    schedule="0 6 1 * *",  # Monthly on the 1st at 6 AM
    start_date=datetime(2026, 1, 1),
    catchup=False,
    max_active_runs=1,
    tags=["scraper", "scrapy", "modern-greek", "scheduled", "opus"],
) as dag:
    scrape_el_opus = DockerOperator(
        task_id="scrape_el_opus",
        command="scrapy crawl el_opus",
        **get_docker_config(),
    )
