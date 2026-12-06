"""
Modern Greek Scraper DAG - Hellenic Parliament Laws (Scheduled)
Weekly scrape of Hellenic Parliament laws.
"""

from datetime import datetime
from airflow import DAG
from airflow.providers.docker.operators.docker import DockerOperator
from common.docker_config import get_docker_config, SCHEDULED_DEFAULT_ARGS

with DAG(
    "modern_greek_scheduled_hellenic_parliament_laws",
    default_args=SCHEDULED_DEFAULT_ARGS,
    description="Weekly scrape of Hellenic Parliament laws",
    schedule="0 6 * * 1",  # Weekly on Monday at 6 AM
    start_date=datetime(2026, 1, 1),
    catchup=False,
    max_active_runs=1,
    tags=[
        "scraper",
        "scrapy",
        "modern-greek",
        "scheduled",
        "government",
    ],
) as dag:
    prev = None
    for spider in [
        "hellenic_parliament_plenary_sessions",
        "hellenic_parliament_laws",
    ]:
        task = DockerOperator(
            task_id=f"scrape_{spider}",
            command=f"scrapy crawl {spider}",
            **get_docker_config(),
        )
        if prev:
            prev.set_downstream(task)
        prev = task
