"""
Modern Greek Scraper DAG - Hellenic Parliament Laws (Scheduled, Local Execution)
Weekly scrape of Hellenic Parliament laws.
"""

from datetime import datetime
from airflow import DAG
from airflow.operators.bash import BashOperator
from common.bash_config import SCRAPER_DIR, get_env_vars, SCHEDULED_DEFAULT_ARGS

with DAG(
    "modern_greek_scheduled_hellenic_parliament_laws",
    default_args=SCHEDULED_DEFAULT_ARGS,
    description="Weekly scrape of Hellenic Parliament laws (Local execution)",
    schedule="0 6 * * 1",  # Weekly on Monday at 6 AM
    start_date=datetime(2026, 1, 1),
    catchup=False,
    max_active_runs=1,
    tags=["scraper", "scrapy", "modern-greek", "local", "scheduled", "government"],
) as dag:

    spider_commands = {
        "hellenic_parliament_plenary_sessions": f"cd {SCRAPER_DIR} && {get_env_vars()} uv run scrapy crawl hellenic_parliament_plenary_sessions",
        "hellenic_parliament_laws": f"cd {SCRAPER_DIR} && uv run playwright install firefox --with-deps && {get_env_vars()} uv run scrapy crawl hellenic_parliament_laws",
    }

    prev = None
    for spider, command in spider_commands.items():
        task = BashOperator(
            task_id=f"scrape_{spider}",
            bash_command=command,
        )
        if prev:
            prev.set_downstream(task)
        prev = task
