from src.i18n import direction_label, label_name, normalize_lang, t


def test_normalize_lang_defaults_and_aliases():
    assert normalize_lang(None) == "ru"
    assert normalize_lang("RU") == "ru"
    assert normalize_lang("english") == "en"
    assert normalize_lang("unknown") == "ru"


def test_labels_and_directions():
    assert label_name("ru", 1) == "фишинг/спам"
    assert label_name("en", 0) == "legitimate"
    assert "фишинг" in direction_label("ru", "towards_phishing")
    assert "legitimate" in direction_label("en", "towards_legitimate")


def test_ui_strings_present_both_langs():
    for lang in ("ru", "en"):
        assert t(lang, "analyze")
        assert t(lang, "probability")
