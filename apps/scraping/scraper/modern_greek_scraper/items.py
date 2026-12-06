"""Dynamic Scrapy item generation from JSON schemas and data."""

from typing import Any

import scrapy
from genson import SchemaBuilder

__all__ = ["SchemaInferredItem", "generate_item_from_samples"]


class SchemaInferredItem(scrapy.Item):
    """Scrapy item with automatic field inference from JSON data or schemas."""

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> scrapy.Item:
        """
        Create item from dictionary, automatically adding missing fields.
        """
        item = cls()
        for key, value in data.items():
            if key not in item.fields:
                item.fields[key] = scrapy.Field()
            item[key] = value
        return item

    @classmethod
    def from_schema(cls, schema: dict[str, Any]) -> type[scrapy.Item]:
        """
        Create new item class from JSON schema properties.
        """
        fields = {}
        if "properties" in schema:
            for field_name in schema["properties"]:
                fields[field_name] = scrapy.Field()

        return type(f"{cls.__name__}Generated", (cls,), fields)


def generate_item_from_samples(samples: list[dict[str, Any]]) -> type[scrapy.Item]:
    """
    Generate item class by inferring schema from sample data.
    """
    builder = SchemaBuilder()
    for sample in samples:
        builder.add_object(sample)

    schema = builder.to_schema()
    return SchemaInferredItem.from_schema(schema)
