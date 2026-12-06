# =============================================================================
# Scrapy Settings for modern_greek_scraper
# =============================================================================
# For more information, see:
# https://docs.scrapy.org/en/latest/topics/settings.html
#
# This file is located in the config/ directory alongside config.yaml
# Scrapy finds it via scrapy.cfg which points to modern_greek_scraper.config.settings

# =============================================================================
# Imports
# =============================================================================
from functools import lru_cache

from modern_greek_scraper.constants import (
    PRIORITY_CONTENT_HASH,
    PRIORITY_DOCUMENT_EXTRACTION,
    PRIORITY_DOCUMENT_FIELDS_INJECTION,
    PRIORITY_DOCUMENT_STORAGE,
    PRIORITY_DOMAIN_EXTRACTION,
    PRIORITY_LOGGING,
    PRIORITY_RAW_DATA_NESTING,
    PRIORITY_SCHEMA_EXTRACTION,
    PRIORITY_VALIDATION,
)


@lru_cache(maxsize=1)
def _get_config_manager():
    """
    Lazy-load and cache the configuration manager.
    """
    from modern_greek_scraper.config import ConfigManager

    manager = ConfigManager.get_instance()
    manager.load()
    return manager


def _get_config():
    """
    Get configuration object (cached).
    """
    return _get_config_manager().get_config()


def _get_paths():
    """
    Get path manager object (cached).
    """
    return _get_config_manager().paths


# Cache config and paths for module-level access
_config = _get_config()
_paths = _get_paths()

# =============================================================================
# Spider Settings
# =============================================================================
SPIDER_MODULES = ["modern_greek_scraper.spiders"]
NEWSPIDER_MODULE = "modern_greek_scraper.spiders"

# Override the default request headers:
DEFAULT_REQUEST_HEADERS = {
    "Accept": "application/json",
    "Accept-Language": "el,en;q=0.9",
}

# =============================================================================
# Middleware Configuration
# =============================================================================
# Enable or disable spider middlewares
# See https://docs.scrapy.org/en/latest/topics/spider-middleware.html
# SPIDER_MIDDLEWARES = {
#    "modern_greek_scraper.middlewares.ModernGreekScraperSpiderMiddleware": 543,
# }

# Enable or disable downloader middlewares
# See https://docs.scrapy.org/en/latest/topics/downloader-middleware.html
DOWNLOADER_MIDDLEWARES = {
    "scrapy.downloadermiddlewares.httpauth.HttpAuthMiddleware": None,
    "scrapy.downloadermiddlewares.useragent.UserAgentMiddleware": None,
    "scrapy.downloadermiddlewares.retry.RetryMiddleware": None,
    "modern_greek_scraper.middlewares.ProxyMiddleware": 100,
    "modern_greek_scraper.middlewares.UserAgentMiddleware": 500,
    "modern_greek_scraper.middlewares.ExponentialRetryBackoffMiddleware": 550,
}

# Enable or disable extensions
# See https://docs.scrapy.org/en/latest/topics/extensions.html
EXTENSIONS = {
    "modern_greek_scraper.extensions.playwright_browser_recycle.PlaywrightBrowserRecycleExtension": 500,
}

# Configure item pipelines
# See https://docs.scrapy.org/en/latest/topics/item-pipeline.html
ITEM_PIPELINES = {
    "modern_greek_scraper.pipelines.data_processing.ValidationPipeline": PRIORITY_VALIDATION,
    "modern_greek_scraper.pipelines.data_processing.RawDataNestingPipeline": PRIORITY_RAW_DATA_NESTING,
    "modern_greek_scraper.pipelines.data_processing.SchemaExtractionPipeline": PRIORITY_SCHEMA_EXTRACTION,
    "modern_greek_scraper.pipelines.document_fields_injection.DocumentFieldsInjectionPipeline": PRIORITY_DOCUMENT_FIELDS_INJECTION,
    "modern_greek_scraper.pipelines.document_extraction.DocumentExtractionPipeline": PRIORITY_DOCUMENT_EXTRACTION,
    "modern_greek_scraper.pipelines.hashing.ContentHashPipeline": PRIORITY_CONTENT_HASH,
    "modern_greek_scraper.pipelines.domain_extraction.DomainExtractionPipeline": PRIORITY_DOMAIN_EXTRACTION,
    "modern_greek_scraper.pipelines.storage.DocumentStoragePipeline": PRIORITY_DOCUMENT_STORAGE,
    "modern_greek_scraper.pipelines.data_processing.LoggingPipeline": PRIORITY_LOGGING,
}

# Enable asyncio reactor for full async/await support
# This allows spiders, middlewares, and pipelines to use async def
TWISTED_REACTOR = "twisted.internet.asyncioreactor.AsyncioSelectorReactor"
REACTOR_THREADPOOL_MAXSIZE = _config.scrapy.reactor_threadpool_maxsize

FEED_EXPORT_ENCODING = "utf-8"

# =============================================================================
# URL Cache Configuration
# =============================================================================
# TTL for URL cache (download deduplication) - None means URLs never expire
URL_CACHE_TTL_DAYS = _config.url_cache_ttl_days

# =============================================================================
# Bot Configuration
# =============================================================================
BOT_NAME = _config.scrapy.bot_name
TELNETCONSOLE_ENABLED = _config.scrapy.telnet_console_enabled

# =============================================================================
# Downloader Configuration
# =============================================================================
ROBOTSTXT_OBEY = _config.scrapy.downloader.robotstxt_obey
CONCURRENT_REQUESTS = _config.scrapy.downloader.concurrent_requests
CONCURRENT_ITEMS = _config.scrapy.concurrent_items
DOWNLOAD_DELAY = _config.scrapy.downloader.download_delay_secs
DOWNLOAD_TIMEOUT = _config.scrapy.downloader.download_timeout_secs
CONCURRENT_REQUESTS_PER_DOMAIN = _config.scrapy.downloader.concurrent_requests_per_domain
CONCURRENT_REQUESTS_PER_IP = _config.scrapy.downloader.concurrent_requests_per_ip
COOKIES_ENABLED = _config.scrapy.downloader.cookies_enabled
DOWNLOAD_WARNSIZE = _config.scrapy.downloader.download_warnsize
DOWNLOAD_MAXSIZE = _config.scrapy.downloader.download_maxsize
DOWNLOAD_FAIL_ON_DATALOSS = _config.scrapy.downloader.download_fail_on_dataloss

# =============================================================================
# Logging Configuration
# =============================================================================
LOG_LEVEL = _config.scrapy.logging.log_level
LOG_FORMAT = (
    "%(asctime)s - %(levelname)s - [%(module)s.%(funcName)s:%(lineno)d] "
    "[PID:%(process)d/%(processName)s | TID:%(thread)d/%(threadName)s]\n"
    "%(message)s\n"
)
LOG_FILE = _paths.get_log_file()
LOG_STDOUT = _config.scrapy.logging.should_log_to_stdout()

# =============================================================================
# HTTP Cache Configuration
# =============================================================================
HTTPCACHE_ENABLED = _config.scrapy.http_cache.enabled
HTTPCACHE_EXPIRATION_SECS = _config.scrapy.http_cache.expiration_secs
HTTPCACHE_DIR = _paths.get_cache_dir()
HTTPCACHE_IGNORE_HTTP_CODES = []
HTTPCACHE_POLICY = "scrapy.extensions.httpcache.RFC2616Policy"

# =============================================================================
# Retry Configuration
# =============================================================================
RETRY_ENABLED = _config.scrapy.retry.enabled
RETRY_TIMES = _config.scrapy.retry.retry_times
RETRY_HTTP_CODES = [
    408,  # Request Timeout
    429,  # Too Many Requests
    500,
    502,
    503,
    504,  # Server errors
    520,
    521,
    522,
    523,  # Cloudflare: unknown, web server down, connection timed out, origin unreachable
    524,
    525,
    526,  # Cloudflare: timeout, SSL handshake failed, invalid SSL cert
]
RETRY_PRIORITY_ADJUST = _config.scrapy.retry.retry_priority_adjust

# =============================================================================
# Playwright Configuration
# =============================================================================
PLAYWRIGHT_BROWSER_TYPE = _config.playwright.browser_type
PLAYWRIGHT_LAUNCH_OPTIONS = {
    "headless": _config.playwright.headless,
    "args": [
        "--disable-gpu--disable-blink-features=AutomationControlled",
        "--disable-dev-shm-usage",
        "--no-sandbox",
        "--disable-setuid-sandbox",
        "--disable-web-security",
        "--disable-features=IsolateOrigins,site-per-process",
        "--window-size=1920,1080",
    ],
}
PLAYWRIGHT_MAX_CONTEXTS = _config.playwright.max_contexts
PLAYWRIGHT_MAX_PAGES_PER_CONTEXT = _config.playwright.max_pages_per_context
PLAYWRIGHT_DEFAULT_NAVIGATION_TIMEOUT = _config.playwright.default_navigation_timeout_ms
PLAYWRIGHT_RESTART_DISCONNECTED_BROWSER = _config.playwright.restart_disconnected_browser
PLAYWRIGHT_BROWSER_RECYCLE_REQUESTS = _config.playwright.browser_recycle_requests

# =============================================================================
# Output Configuration
# =============================================================================
# OUTPUT_DIR is set per-spider in BaseSpider.update_settings()

# =============================================================================
# Storage Configuration
# =============================================================================
STORAGE_ROTATE_THRESHOLD_BYTES = _config.storage.rotate_threshold_bytes
STORAGE_ZSTD_COMPRESSION_LEVEL = _config.storage.zstd_compression_level
