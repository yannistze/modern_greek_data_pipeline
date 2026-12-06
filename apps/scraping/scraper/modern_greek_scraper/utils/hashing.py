"""Hashing utilities for the Modern Greek scraper.

This module provides consistent hashing functions used throughout the pipeline
for deduplication and content tracking.
"""

import blake3


def compute_blake3_hash(content: str) -> str:
    """
    Compute Blake3 hash from string content.

    Blake3 is a cryptographic hash function that is:
    - Fast (optimized for modern processors)
    - Secure (collision-resistant)
    - Parallelizable (for large content)
    """
    hasher = blake3.blake3()
    hasher.update(memoryview(content.encode("utf-8")))
    return hasher.hexdigest()
