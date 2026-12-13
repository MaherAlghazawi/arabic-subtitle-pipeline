from subpipe.arabic import (
    RLM,
    add_rlm,
    arabic_punctuation,
    has_arabic,
    normalize_arabic,
    strip_diacritics,
    visible_length,
)


def test_strip_diacritics_and_tatweel():
    assert strip_diacritics("مُحَمَّدٌ") == "محمد"
    assert strip_diacritics("جـــميل") == "جميل"


def test_visible_length_ignores_diacritics_and_marks():
    assert visible_length("عيّنة") == 4
    assert visible_length(RLM + "سِمة") == 3
    assert visible_length("hello") == 5


def test_normalize_for_wer():
    assert normalize_arabic("أحمدُ إلى المدرسةِ") == normalize_arabic("احمد الي المدرسه")
    assert normalize_arabic("آمن، ومستشفى؟") == "امن ومستشفي"


def test_arabic_punctuation_only_in_arabic_text():
    assert arabic_punctuation("نعم, لا; لماذا?") == "نعم، لا؛ لماذا؟"
    assert arabic_punctuation("دفع 1,000 دولار") == "دفع 1,000 دولار"
    assert arabic_punctuation("yes, no?") == "yes, no?"


def test_rlm_inserted_once():
    assert add_rlm("مرحباً.") == RLM + "مرحباً."
    assert add_rlm(add_rlm("نعم")) == RLM + "نعم"
    assert add_rlm("") == ""


def test_has_arabic():
    assert has_arabic("ChatGPT هو") and not has_arabic("ChatGPT")
