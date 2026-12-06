"""
Modern Greek Scraper DAG - Government Sources (Scheduled)
Weekly scrapes of Greek Government Gazette and Hellenic Parliament sources.
"""

from datetime import datetime
from airflow import DAG
from airflow.providers.docker.operators.docker import DockerOperator
from common.docker_config import get_docker_config, SCHEDULED_DEFAULT_ARGS

with DAG(
    "modern_greek_scheduled_government",
    default_args=SCHEDULED_DEFAULT_ARGS,
    description="Weekly scrapes of Greek Government Gazette and Hellenic Parliament sources",
    schedule="0 6 * * 1",  # Weekly on Monday at 6 AM
    start_date=datetime(2026, 1, 1),
    catchup=False,
    max_active_runs=1,
    tags=["scraper", "scrapy", "modern-greek", "scheduled", "government"],
) as dag:
    # --- Government Gazette ---

    scrape_gov_et_laws = DockerOperator(
        task_id="scrape_gov_et_laws",
        command="scrapy crawl gov_et_laws",
        **get_docker_config(),
    )

    scrape_gov_et_decrees = DockerOperator(
        task_id="scrape_gov_et_decrees",
        command="scrapy crawl gov_et_decrees",
        **get_docker_config(),
    )
