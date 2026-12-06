"""Storage configuration model."""

from pydantic import BaseModel, Field


class StorageConfig(BaseModel):
    """
    Configuration for pipeline file storage.

    Attributes:
        rotate_threshold_bytes: Rotate to a new part file after this many
            uncompressed bytes have been written.
        zstd_compression_level: zstandard compression level (1-22).
    """

    rotate_threshold_bytes: int = Field(
        description="Rotate to a new part file after this many uncompressed bytes",
        gt=0,
    )
    zstd_compression_level: int = Field(
        description="zstandard compression level (1-22)",
        ge=1,
        le=22,
    )
