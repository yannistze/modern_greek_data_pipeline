"""Spiders for Greek-language Wikimedia projects via the MediaWiki Action API."""

from modern_greek_scraper.spiders.wikimedia import WikiMediaSpider


class ElWikibooksSpider(WikiMediaSpider):
    """
    Scrapes Greek Wikibooks article content via the MediaWiki Action API.

    Source: https://el.wikibooks.org/w/api.php
    """

    name = "el_wikibooks"


class ElWikinewsSpider(WikiMediaSpider):
    """
    Scrapes Greek Wikinews article content via the MediaWiki Action API.

    Source: https://el.wikinews.org/w/api.php
    """

    name = "el_wikinews"


class ElWikipediaSpider(WikiMediaSpider):
    """
    Scrapes Greek Wikipedia article content via the MediaWiki Action API.

    Source: https://el.wikipedia.org/w/api.php
    """

    name = "el_wikipedia"


class ElWikiquoteSpider(WikiMediaSpider):
    """
    Scrapes Greek Wikiquote article content via the MediaWiki Action API.

    Source: https://el.wikiquote.org/w/api.php
    """

    name = "el_wikiquote"


class ElWikisourceSpider(WikiMediaSpider):
    """
    Scrapes Greek Wikisource article content via the MediaWiki Action API.

    Source: https://el.wikisource.org/w/api.php
    """

    name = "el_wikisource"


class ElWikiversitySpider(WikiMediaSpider):
    """
    Scrapes Greek Wikiversity article content via the MediaWiki Action API.

    Source: https://el.wikiversity.org/w/api.php
    """

    name = "el_wikiversity"


class ElWikivoyageSpider(WikiMediaSpider):
    """
    Scrapes Greek Wikivoyage article content via the MediaWiki Action API.

    Source: https://el.wikivoyage.org/w/api.php
    """

    name = "el_wikivoyage"
