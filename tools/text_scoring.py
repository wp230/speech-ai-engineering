"""Text normalization and character edit distance used in the ASR experiments."""
import unicodedata


def normalized(text):
    return "".join(c.lower() for c in unicodedata.normalize("NFC", text) if c.isalnum())


def error_count(reference, hypothesis):
    prev = list(range(len(hypothesis)+1))
    for i, a in enumerate(reference, 1):
        row = [i]
        for j, b in enumerate(hypothesis, 1):
            row.append(min(row[-1]+1, prev[j]+1, prev[j-1]+(a != b)))
        prev = row
    return prev[-1]
