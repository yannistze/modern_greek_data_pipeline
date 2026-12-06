"""
Shared configuration for Modern Greek Scraper DAGs (Local Execution)
Provides common Bash command configuration and environment setup
"""

import os
from datetime import timedelta

# Path configuration - Use environment variables from .env
SCRAPER_DIR = os.environ["SCRAPER_DIR"]

# Database configuration
POSTGRES_HOST = "localhost"
POSTGRES_PORT = os.environ["MDRN_GR_DOCS_DB_BOUNCER_PORT"]
POSTGRES_USER = os.environ["MDRN_GR_APP_USER"]
POSTGRES_PASSWORD = os.environ["MDRN_GR_APP_USER_PASSWORD"]
POSTGRES_DB = os.environ["MDRN_GR_POSTGRES_DB"]

# Proxy configuration
PROXY_PORT = os.environ["PRIVOXY_PORT"]
PROXY_URL = f"http://localhost:{PROXY_PORT}"

# Build environment variables string for bash command
# These will be passed to the scrapy process
def get_env_vars() -> str:
    """
    Return the env var prefix string for the bash command. Read at DAG
    parse time — re-parse (touch a DAG file) to pick up rotated secrets.
    """
    return (
        f"MDRN_GR_POSTGRES_HOST={POSTGRES_HOST} "
        f"MDRN_GR_POSTGRES_PORT={POSTGRES_PORT} "
        f"MDRN_GR_POSTGRES_USER={POSTGRES_USER} "
        f"MDRN_GR_POSTGRES_PASSWORD={POSTGRES_PASSWORD} "
        f"MDRN_GR_POSTGRES_DB={POSTGRES_DB} "
        f"PROXY_URL={PROXY_URL} "
        f"HF_TOKEN={os.environ['MDRN_GR_APP_HF_TOKEN']}"
    )

# Default arguments for scheduled tasks
SCHEDULED_DEFAULT_ARGS = {
    "owner": "airflow",
    "depends_on_past": False,
    "email_on_failure": False,
    "email_on_retry": False,
    "retries": 2,
    "retry_delay": timedelta(minutes=5),
    "pool": "scheduled_spider_pool",  # Limit concurrent spiders to avoid host OOM
}

# Default arguments for manual long-running tasks
MANUAL_DEFAULT_ARGS = {
    "owner": "airflow",
    "depends_on_past": False,
    "email_on_failure": False,
    "email_on_retry": False,
    "retries": 1,
    "retry_delay": timedelta(hours=1),
    "pool": "manual_spider_pool",  # Limit concurrent manual long-running spiders
}
