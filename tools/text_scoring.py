"""Text normalization and character edit distance used in the ASR experiments."""
import re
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


WORDS = "zero one two three four five six seven eight nine".split()


def score_text(text):
    words = re.findall(r"[a-z]+|[0-9]", text.lower())
    return "".join(WORDS[int(word)] if word.isdigit() else word for word in words)
