"""Raw-text normalisation for noisy property addresses."""
import re
import unicodedata
from collections import Counter

# Cyrillic / Greek lookalikes -> Latin (NFKC does NOT fold these).
# Auto-derive the unambiguous ones from Unicode names, then apply manual
# overrides for letters whose name does not match their Latin lookalike
# (e.g. Cyrillic VE -> B, Greek CHI -> X).
_MANUAL_CONFUSABLES = {
    'а': 'a', 'е': 'e', 'о': 'o', 'р': 'p', 'с': 'c', 'у': 'y', 'х': 'x', 'і': 'i',
    'ѕ': 's', 'ј': 'j', 'к': 'k', 'м': 'm', 'т': 't', 'н': 'h', 'в': 'b',
    'А': 'A', 'В': 'B', 'Е': 'E', 'К': 'K', 'М': 'M', 'Н': 'H', 'О': 'O', 'Р': 'P',
    'С': 'C', 'Т': 'T', 'У': 'Y', 'Х': 'X', 'Ѕ': 'S', 'Ј': 'J', 'І': 'I',
    'Ν': 'N', 'Ι': 'I', 'Ζ': 'Z', 'Α': 'A', 'Β': 'B', 'Ε': 'E', 'Η': 'H', 'Κ': 'K',
    'Μ': 'M', 'Ο': 'O', 'Ρ': 'P', 'Τ': 'T', 'Χ': 'X', 'Υ': 'Y',
    'ο': 'o', 'ν': 'v', 'ι': 'i', 'α': 'a', 'ρ': 'p',
    'κ': 'k', 'τ': 't', 'υ': 'u', 'χ': 'x',
}


def _auto_confusables():
    out = {}
    for cp in range(0x0370, 0x0530):  # Greek and Cyrillic blocks
        ch = chr(cp)
        name = unicodedata.name(ch, '')
        m = re.match(r'(?:GREEK|CYRILLIC) (?:SMALL|CAPITAL) LETTER ([A-Z])$', name)
        if m:
            out[ch] = m.group(1).lower() if ch.islower() else m.group(1)
    return out


CONFUSABLES = {**_auto_confusables(), **_MANUAL_CONFUSABLES}
_CONF = str.maketrans(CONFUSABLES)
_PUNCT = str.maketrans({'–': '-', '—': '-', '“': '"', '”': '"', '‘': "'", '’': "'"})


def clean_address(s: str) -> str:
    s = unicodedata.normalize('NFKC', str(s))          # fullwidth digits/letters -> ASCII
    s = s.translate(_PUNCT).translate(_CONF)            # homoglyphs -> Latin
    # turn control chars (newlines, tabs) into spaces, drop Cf and U+FFFD
    s = ''.join(' ' if unicodedata.category(c) == 'Cc' else c
                for c in s if unicodedata.category(c) != 'Cf' and c != '\ufffd')
    s = s.lower()
    s = re.sub(r'[^a-z0-9/\-&.,()#+ ]', ' ', s)
    s = re.sub(r'(?<=\d)(?=[a-z])|(?<=[a-z])(?=\d)', ' ', s)  # split 702flat -> 702 flat
    s = re.sub(r'\s+', ' ', s).strip()
    return s


def squash(s: str) -> str:
    """Remove all spaces: robust to random intra-word spaces ('r aigha d')."""
    return re.sub(r'[^a-z0-9]', '', s)


def head40(X):
    """First 40 chars: the property-type cue is usually at the start."""
    return [str(x)[:40] for x in X]


def sq(X):
    return [squash(x) for x in X]


def unhandled_non_ascii(s: str) -> Counter:
    """Non-ASCII chars that clean_address would silently drop or blank out."""
    s = unicodedata.normalize('NFKC', str(s)).translate(_PUNCT).translate(_CONF)
    out = Counter()
    for c in s:
        if ord(c) > 127 and unicodedata.category(c) not in ('Cf', 'Cc') and c != '\ufffd' and not c.isspace():
            out[c] += 1
    return out
