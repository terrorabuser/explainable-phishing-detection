from src.preprocess import clean_text


def test_clean_lowercases_and_strips():
    assert clean_text("  Hello WORLD  ") == "hello world"


def test_clean_replaces_url_and_email():
    out = clean_text("Visit https://evil.example/phish now user@bank.com")
    assert "<url>" in out
    assert "<email>" in out
    assert "https" not in out


def test_clean_none_and_empty():
    assert clean_text(None) == ""
    assert clean_text("") == ""
