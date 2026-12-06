"""
Modern Greek Scraper DAG - Wikimedia Sources (Scheduled)
Weekly scrapes of Greek Wikimedia projects.
"""

from datetime import datetime
from airflow import DAG
from airflow.providers.docker.operators.docker import DockerOperator
from common.docker_config import get_docker_config, SCHEDULED_DEFAULT_ARGS

with DAG(
    "modern_greek_scheduled_wikimedia",
    default_args=SCHEDULED_DEFAULT_ARGS,
    description="Weekly scrapes of Greek Wikimedia projects",
    schedule="0 6 * * 1",  # Weekly on Monday at 6 AM
    start_date=datetime(2026, 1, 1),
    catchup=False,
    max_active_runs=1,
    tags=["scraper", "scrapy", "modern-greek", "scheduled", "wikimedia"],
) as dag:
    scrape_el_wikipedia = DockerOperator(
        task_id="scrape_el_wikipedia",
        command="scrapy crawl el_wikipedia",
        **get_docker_config(),
    )

    scrape_el_wikibooks = DockerOperator(
        task_id="scrape_el_wikibooks",
        command="scrapy crawl el_wikibooks",
        **get_docker_config(),
    )

    scrape_el_wikinews = DockerOperator(
        task_id="scrape_el_wikinews",
        command="scrapy crawl el_wikinews",
        **get_docker_config(),
    )

    scrape_el_wikiquote = DockerOperator(
        task_id="scrape_el_wikiquote",
        command="scrapy crawl el_wikiquote",
        **get_docker_config(),
    )

    scrape_el_wikisource = DockerOperator(
        task_id="scrape_el_wikisource",
        command="scrapy crawl el_wikisource",
        **get_docker_config(),
    )

    scrape_el_wikiversity = DockerOperator(
        task_id="scrape_el_wikiversity",
        command="scrapy crawl el_wikiversity",
        **get_docker_config(),
    )

    scrape_el_wikivoyage = DockerOperator(
        task_id="scrape_el_wikivoyage",
        command="scrapy crawl el_wikivoyage",
        **get_docker_config(),
    )
