"""Main entry point for the modern_greek_scraper CLI."""

import sys


def main() -> None:
    """
    Main CLI entry point.
    """
    print("Modern Greek Scraper - Use 'scrapy crawl' commands to run spiders")
    print("Example: scrapy crawl gov_et_laws")
    sys.exit(0)


if __name__ == "__main__":
    main()
