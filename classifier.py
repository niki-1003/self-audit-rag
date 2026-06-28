import re

# Patterns that strongly indicate citation/bibliography noise
CITATION_PATTERNS = [
    r'\(\d{4}\)\.',                          # (2022).
    r'arXiv:\d+\.\d+',                       # arXiv:2210.14891
    r'doi:\S+',                              # doi:10.1234/...
    r'et al\.',                              # et al.
    r'pp\.\s*\d+',                           # pp. 123
    r'Vol\.\s*\d+',                          # Vol. 33
    r'Retrieved\s+\d+\s+\w+\s+\d{4}',       # Retrieved 7 March 2025
    r'ISBN\s*[\d\-X]+',                      # ISBN 978-...
    r'https?://\S+',                         # URLs (cleaner should catch these but safety net)
]

def is_citation_noise(chunk_text):
    """Returns True if the chunk looks like bibliography/citation content."""
    matches = 0
    for pattern in CITATION_PATTERNS:
        if re.search(pattern, chunk_text):
            matches += 1

    # If 2+ citation patterns match, it's almost certainly a citation chunk
    if matches >= 2:
        return True

    # Also catch chunks that are mostly semicolons and author names
    # e.g. "Smith, J.; Jones, A.; Brown, K. (2021)..."
    author_pattern = r'[A-Z][a-z]+,\s+[A-Z][\w\.]+;'
    author_matches = len(re.findall(author_pattern, chunk_text))
    if author_matches >= 2:
        return True

    return False

def is_too_large(chunk_text, threshold=600):
    """Returns True if chunk is large enough that splitting might help."""
    return len(chunk_text) > threshold

def classify_chunk(chunk_text):
    """
    Returns one of three strings:
    - 'citation'  → blacklist it
    - 'too_large' → re-chunk it
    - 'ok'        → not actually bad, skip
    """
    if is_citation_noise(chunk_text):
        return 'citation'
    elif is_too_large(chunk_text):
        return 'too_large'
    else:
        return 'ok'