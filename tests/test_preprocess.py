import csv
from pathlib import Path
from preprocess import CONFUSABLES, clean_address, unhandled_non_ascii

DATA = Path(__file__).resolve().parent.parent / 'data' / 'train.csv'


def test_zero_width_removed():
    assert clean_address('Fla\u200bt\u200d-\u200c702') == 'flat-702'


def test_fullwidth_digits():
    assert clean_address('４０0６01') == '400601'


def test_homoglyphs_all_fold_to_ascii():
    for ch in CONFUSABLES:
        out = clean_address(ch)
        assert out.isascii() and out != '', ch


def test_cyrillic_and_greek_examples():
    assert clean_address('Flаt-702, Nоidа') == 'flat-702, noida'
    assert clean_address('Ναgpur') == 'nagpur'
    assert clean_address('flat κτυχ road') == 'flat ktux road'


def test_control_chars_become_spaces():
    assert clean_address('Flat\nNo 5') == 'flat no 5'
    assert clean_address('Flat\tNo 5') == 'flat no 5'
    assert clean_address('Flat\r\nNo 5') == 'flat no 5'


def test_idempotent():
    samples = ['  Flаt-702,Floоr-7 ４０0６01 ', 'Survey No. 31/9, Telangana - ７９010６', 'a\u200bb--c']
    for s in samples:
        once = clean_address(s)
        assert clean_address(once) == once


def test_dataset_has_no_unhandled_non_ascii():
    leftovers = {}
    with DATA.open(encoding='utf-8', newline='') as f:
        for row in csv.DictReader(f):
            leftovers.update(unhandled_non_ascii(row['property_address']))
    assert leftovers == {}, f'unhandled non-ASCII characters: {leftovers}'
