"""
Modern Greek Scraper DAG - Europarl Sources (Scheduled)
Weekly scrapes of Greek European Parliament documents.
"""

from datetime import datetime
from airflow import DAG
from airflow.providers.docker.operators.docker import DockerOperator
from common.docker_config import get_docker_config, SCHEDULED_DEFAULT_ARGS

with DAG(
    "modern_greek_scheduled_europarl",
    default_args=SCHEDULED_DEFAULT_ARGS,
    description="Weekly scrapes of Greek European Parliament documents",
    schedule="0 6 * * 1",  # Weekly on Monday at 6 AM
    start_date=datetime(2026, 1, 1),
    catchup=False,
    max_active_runs=1,
    tags=["scraper", "scrapy", "modern-greek", "scheduled", "europarl"],
) as dag:
    prev = None
    for spider in [
        "el_europarl_adopted_texts",
        "el_europarl_committee_documents",
        "el_europarl_plenary_documents",
        "el_europarl_documents",
    ]:
        task = DockerOperator(
            task_id=f"scrape_{spider}",
            command=f"scrapy crawl {spider}",
            **get_docker_config(),
        )
        if prev:
            prev.set_downstream(task)
        prev = task
