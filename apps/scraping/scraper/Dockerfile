# =============================================================================
# Single-Stage Build with UV
# =============================================================================
ARG SCRAPER_PYTHON_VERSION
FROM python:${SCRAPER_PYTHON_VERSION}

# Install system dependencies (build tools + runtime dependencies)
RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc \
    g++ \
    make \
    libpq-dev \
    curl \
    tini \
    && rm -rf /var/lib/apt/lists/*

# Install uv
COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

# Set environment variables
ENV PYTHONUNBUFFERED=1 \
    PYTHONDWRITEBYTECODE=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    PATH="/app/.venv/bin:$PATH" \
    SCRAPER_BASE_DIR="/storage" \
    PLAYWRIGHT_BROWSERS_PATH=/ms-playwright

# Set working directory
WORKDIR /app

# Copy dependency files
COPY pyproject.toml ./
COPY modern_greek_scraper/__version__.py ./modern_greek_scraper/

# Install Python dependencies with uv
RUN uv venv && \
    uv pip install -e "."

# Install Playwright system dependencies as root (Firefox only)
RUN playwright install --with-deps firefox

# Create app user and directories
RUN useradd -m -u 1000 scraper && \
    mkdir -p /storage /storage/logs /storage/data /ms-playwright && \
    chown -R scraper:scraper /app /storage /ms-playwright

# Copy application code
COPY --chown=scraper:scraper modern_greek_scraper ./modern_greek_scraper
COPY --chown=scraper:scraper scrapy.cfg ./

# Switch to app user
USER scraper

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD scrapy list || exit 1

# Default command - list available spiders
# Override with: docker run <image> scrapy crawl <spider_name>
ENTRYPOINT ["/usr/bin/tini", "--"]
CMD ["scrapy", "list"]