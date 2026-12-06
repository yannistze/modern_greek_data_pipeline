from lingua import Language, LanguageDetector, LanguageDetectorBuilder

from lib.display import section

# Modern Greek + English gives Lingua the right statistical contrast for our corpus
# which is overwhelmingly one of the two. Documents that are neither return
# None from detect_languages_in_parallel_of() and are mapped to "other".
_LINGUA_LANGUAGES = [Language.GREEK, Language.ENGLISH]


def load_models() -> LanguageDetector:
    """
    Load the Lingua language detector for Modern Greek/English detection.

    Returns:
        detector — Lingua LanguageDetector, Modern Greek vs English contrast.
                   detected_language: "el" | "en" | "other" (when None)
                   language_prob_el: Modern Greek confidence score 0–1
    """
    detector = (
        LanguageDetectorBuilder.from_languages(*_LINGUA_LANGUAGES)
        .with_preloaded_language_models()
        .build()
    )

    section(
        "Models Loaded",
        {"lingua": [lang.name for lang in _LINGUA_LANGUAGES]},
    )
    return detector
