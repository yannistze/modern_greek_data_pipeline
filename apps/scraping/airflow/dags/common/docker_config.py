"""
Shared configuration for Modern Greek Scraper DAGs
Provides common Docker configuration and environment setup
"""

import os
from datetime import timedelta
from docker.types import Mount

# Environment configuration
IMAGE_PREFIX = os.environ["MDRN_GR_IMAGE_PREFIX"]
NETWORK_NAME = os.environ["MDRN_GR_NETWORK_NAME_SCRAPING_APP"]
CONTAINER_PREFIX = os.environ["MDRN_GR_CONTAINER_NAME_PREFIX"]
SCRAPER_DATA_DIR = os.environ["SCRAPER_DATA_DIR"]
POSTGRES_HOST = os.environ["MDRN_GR_CONTAINER_DOCS_DB_BOUNCER"]
PRIVOXY_HOST = os.environ["MDRN_GR_CONTAINER_PRIVOXY"]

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

# Common Docker configuration for all spiders
DOCKER_CONFIG = {
    "image": f"{IMAGE_PREFIX}/scraper:latest",
    "api_version": "auto",
    "auto_remove": "success",
    "container_name": f"{CONTAINER_PREFIX}-{{{{ task_instance.task_id }}}}-{{{{ ts_nodash }}}}",
    "docker_url": "unix:///var/run/docker.sock",
    "network_mode": NETWORK_NAME,
    "mount_tmp_dir": False,
    "labels": {
        "airflow.dag_id": "{{ dag.dag_id }}",
        "airflow.task_id": "{{ task.task_id }}",
        "airflow.execution_date": "{{ ts }}",
        "airflow.run_id": "{{ run_id }}",
        "project": "modern-greek-pipeline",
    },
    "mounts": [
        Mount(
            source=SCRAPER_DATA_DIR,
            target="/storage",
            type="bind",
        ),
    ],
    "environment": {},
}


def get_docker_config() -> dict:
    """
    Return a fresh copy of DOCKER_CONFIG with environment vars resolved at
    call time so that secrets updated on the host propagate to new task runs
    without requiring a scheduler restart.
    """
    return {
        **DOCKER_CONFIG,
        "environment": {
            # All configuration loaded from scraper's config.yaml via environment variables
            # Database connection
            "MDRN_GR_POSTGRES_HOST": POSTGRES_HOST,
            "MDRN_GR_POSTGRES_PORT": "5432",
            "MDRN_GR_POSTGRES_USER": os.environ["MDRN_GR_APP_USER"],
            "MDRN_GR_POSTGRES_PASSWORD": os.environ["MDRN_GR_APP_USER_PASSWORD"],
            "MDRN_GR_POSTGRES_DB": os.environ["MDRN_GR_POSTGRES_DB"],
            # Proxy configuration
            "PROXY_URL": f"http://{PRIVOXY_HOST}:8118",
            # Storage base directory
            "SCRAPER_BASE_DIR": "/storage",
            # Hugging Face token
            "HF_TOKEN": os.environ["MDRN_GR_APP_HF_TOKEN"],
        },
    }
