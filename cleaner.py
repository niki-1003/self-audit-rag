import re

def clean_text(text, source_hint="unknown"):
    # 0. Normalize line endings FIRST
    text = re.sub(r'\r\n', '\n', text)
    text = re.sub(r'\r', '\n', text)

    # 1. Cut at known section headings (only in second half)
    cutoff_markers = [
        "\nReferences\n", "\nBibliography\n", "\nExternal links\n",
        "\nSee also\n", "\nFurther reading\n", "\nNotes\n",
        "\nFootnotes\n", "\nvte\n", "Categories:",
        "This page was last edited",
        "Text is available under the Creative Commons",
        "Privacy policy",
    ]
    halfway = len(text) // 2
    for marker in cutoff_markers:
        idx = text.find(marker)
        if idx != -1 and idx > halfway:
            text = text[:idx]
            break

    # 2. Fallback: detect citation wall (for docs with no References heading)
    citation_signal = re.compile(
        r'(arXiv:|doi:|ISBN|et al\.|Retrieved \d|PMID |\(\d{4}\)\.)'
    )
    lines_scan = text.split('\n')
    for i in range(len(lines_scan) - 20):
        char_pos = len('\n'.join(lines_scan[:i]))
        if char_pos < len(text) // 2:
            continue
        window_text = '\n'.join(lines_scan[i:i + 20])
        if len(citation_signal.findall(window_text)) >= 5:
            text = '\n'.join(lines_scan[:i])
            break

    # 3. Clean whitespace
    text = re.sub(r'\n{3,}', '\n\n', text)
    text = re.sub(r'[ \t]{2,}', ' ', text)

    # 4. Remove noise patterns
    text = re.sub(r'\[\d+\]', '', text)
    text = re.sub(r'http\S+', '', text)
    text = re.sub(r'[^\x00-\x7F]+', ' ', text)

    # 5. Drop short/noisy lines
    lines = text.split('\n')
    cleaned = []
    for line in lines:
        line = line.strip()
        if len(line) < 20:
            continue
        if line.count('|') > 3:
            continue
        if re.match(r'^[\d\s\.\,]+$', line):
            continue
        cleaned.append(line)

    return '\n'.join(cleaned)