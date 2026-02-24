"""
preprocessing.py
----------------
NLP text preprocessing pipeline for resume text.

Steps applied:
  1. Lowercase
  2. Remove URLs
  3. Remove special characters & digits
  4. Tokenize
  5. Remove stopwords
  6. Lemmatize

Uses NLTK if installed; falls back to a built-in regex + suffix-stripping
implementation so the module works offline / in restricted environments.
"""

import re

# ── Try NLTK; fall back to built-in alternatives ──────────────────────────────
try:
    import nltk
    from nltk.corpus import stopwords
    from nltk.stem import WordNetLemmatizer

    for pkg in ["punkt", "stopwords", "wordnet", "omw-1.4", "punkt_tab"]:
        nltk.download(pkg, quiet=True)

    _lemmatizer = WordNetLemmatizer()
    _stop_words = set(stopwords.words("english"))
    _USE_NLTK = True

except ImportError:
    _USE_NLTK = False
    # Comprehensive built-in English stopword list
    _stop_words = {
        "i", "me", "my", "myself", "we", "our", "ours", "ourselves", "you",
        "your", "yours", "he", "him", "his", "she", "her", "hers", "it", "its",
        "they", "them", "their", "what", "which", "who", "whom", "this", "that",
        "these", "those", "am", "is", "are", "was", "were", "be", "been", "being",
        "have", "has", "had", "do", "does", "did", "a", "an", "the", "and", "but",
        "if", "or", "because", "as", "until", "while", "of", "at", "by", "for",
        "with", "about", "between", "into", "through", "during", "to", "from",
        "in", "on", "so", "than", "too", "very", "can", "will", "just", "should",
        "now", "then", "here", "there", "both", "each", "few", "more", "most",
        "other", "some", "such", "no", "not", "only", "same", "also", "after",
        "before", "over", "under", "again", "further", "once", "any", "all",
        "having", "been", "itself", "having", "during", "above", "below",
    }

    def _simple_lemmatize(word: str) -> str:
        """Rule-based suffix stripping (adequate for TF-IDF features)."""
        for suffix in ["ing", "tion", "ment", "ness", "ies", "ed", "er", "ly"]:
            if word.endswith(suffix) and len(word) - len(suffix) > 3:
                return word[: -len(suffix)]
        return word


def clean_text(text: str) -> str:
    """
    Run the full NLP preprocessing pipeline on a single text string.

    Pipeline:
        1. Lowercase
        2. Strip URLs (http/www)
        3. Remove special characters and digits — keep letters and spaces only
        4. Split into tokens
        5. Drop stopwords and tokens shorter than 3 characters
        6. Lemmatize each token

    Args:
        text: Raw string (resume objective, skills list, responsibilities, etc.)

    Returns:
        Single cleaned string ready for TF-IDF vectorization.
    """
    if not isinstance(text, str) or not text.strip():
        return ""

    # Step 1: Lowercase
    text = text.lower()

    # Step 2: Remove URLs
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)

    # Step 3: Remove everything that is not a letter or whitespace
    text = re.sub(r"[^a-z\s]", " ", text)

    # Step 4: Tokenize on whitespace (avoids NLTK punkt dependency)
    tokens = text.split()

    # Step 5: Remove stopwords and very short tokens
    tokens = [t for t in tokens if t not in _stop_words and len(t) > 2]

    # Step 6: Lemmatize
    if _USE_NLTK:
        tokens = [_lemmatizer.lemmatize(t) for t in tokens]
    else:
        tokens = [_simple_lemmatize(t) for t in tokens]

    return " ".join(tokens)


def preprocess_series(series):
    """
    Apply clean_text() to every element of a pandas Series.

    Args:
        series: pandas.Series of raw text strings.

    Returns:
        pandas.Series of cleaned strings.
    """
    return series.fillna("").apply(clean_text)
