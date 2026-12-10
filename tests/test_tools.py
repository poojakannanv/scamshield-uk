"""Tests for the agent tools. Nothing here touches the network:
every network call is replaced with a small fake function."""

from datetime import date

import pytest

from scamshield.tools import (
    check_lookalike,
    check_urlhaus,
    domain_age,
    extract_links,
    is_safe_to_fetch,
    registered_domain,
    reporting_routes,
    unshorten,
)

# ---------------------------------------------------------------- links


@pytest.mark.parametrize(
    ("host", "expected"),
    [
        ("secure.login.barclays.co.uk", "barclays.co.uk"),
        ("www.royalmail-fees.com", "royalmail-fees.com"),
        ("tax.service.gov.uk", "service.gov.uk"),
        ("bit.ly", "bit.ly"),
        ("EXAMPLE.COM.", "example.com"),
    ],
)
def test_registered_domain(host, expected):
    assert registered_domain(host) == expected


def test_extract_links_finds_http_and_www_links():
    text = "Pay at https://royalmail-fees.example/pay. Or visit www.evri-rebook.example today"
    links = extract_links(text)
    assert [link["url"] for link in links] == [
        "https://royalmail-fees.example/pay",
        "http://www.evri-rebook.example",
    ]
    assert links[0]["host"] == "royalmail-fees.example"


def test_extract_links_strips_trailing_punctuation_and_duplicates():
    links = extract_links("See https://a.example/x, then https://a.example/x!")
    assert len(links) == 1
    assert links[0]["url"] == "https://a.example/x"


def test_extract_links_flags_shorteners():
    assert extract_links("click https://bit.ly/3abcd")[0]["is_shortener"] is True
    assert extract_links("click https://bbc.co.uk/news")[0]["is_shortener"] is False


def test_extract_links_on_plain_text():
    assert extract_links("Hi mum, my phone broke, this is my new number") == []


# ---------------------------------------------------------------- safe fetching


def fake_resolver(address):
    return lambda host, port: [(None, None, None, None, (address, 0))]


def test_public_address_is_safe():
    assert is_safe_to_fetch("https://bit.ly/abc", resolve=fake_resolver("67.199.248.10"))


@pytest.mark.parametrize(
    "address", ["127.0.0.1", "10.0.0.5", "192.168.1.1", "169.254.169.254", "::1"]
)
def test_internal_addresses_are_blocked(address):
    assert not is_safe_to_fetch("http://sneaky.example/", resolve=fake_resolver(address))


@pytest.mark.parametrize(
    "url",
    [
        "ftp://bit.ly/abc",
        "file:///etc/passwd",
        "http://user:pass@bit.ly/abc",
        "http://bit.ly:8080/abc",
        "http:///nohost",
    ],
)
def test_unusual_urls_are_blocked(url):
    assert not is_safe_to_fetch(url, resolve=fake_resolver("67.199.248.10"))


def test_unresolvable_host_is_blocked():
    def failing(host, port):
        raise OSError("no such host")

    assert not is_safe_to_fetch("http://nope.example/", resolve=failing)


# ---------------------------------------------------------------- unshorten


def fake_head(redirects):
    """redirects: {url: next_url}. Anything not listed answers 200."""

    def head(url):
        return (302, redirects[url]) if url in redirects else (200, None)

    return head


def always_safe(url):
    return True


def test_unshorten_follows_redirects_to_the_end():
    head = fake_head({"https://bit.ly/a": "https://t.co/b", "https://t.co/b": "https://evil.example/pay"})
    result = unshorten("https://bit.ly/a", head=head, is_safe=always_safe)
    assert result["status"] == "ok"
    assert result["final_url"] == "https://evil.example/pay"
    assert len(result["hops"]) == 3


def test_unshorten_handles_relative_redirects():
    head = fake_head({"https://bit.ly/a": "/landing"})
    assert unshorten("https://bit.ly/a", head=head, is_safe=always_safe)["final_url"] == (
        "https://bit.ly/landing"
    )


def test_unshorten_stops_on_a_redirect_loop():
    head = fake_head({"https://a.example/": "https://b.example/", "https://b.example/": "https://a.example/"})
    result = unshorten("https://a.example/", head=head, is_safe=always_safe, max_hops=4)
    assert result["status"] == "too_many_redirects"


def test_unshorten_refuses_to_follow_a_redirect_to_an_internal_address():
    head = fake_head({"https://bit.ly/a": "http://169.254.169.254/latest/meta-data"})
    visited = []

    def is_safe(url):
        visited.append(url)
        return "169.254" not in url

    result = unshorten("https://bit.ly/a", head=head, is_safe=is_safe)
    assert result["status"] == "blocked"
    assert visited[-1].startswith("http://169.254")


def test_unshorten_reports_network_errors():
    def broken(url):
        raise OSError("timed out")

    assert unshorten("https://bit.ly/a", head=broken, is_safe=always_safe)["status"] == "error"


# ---------------------------------------------------------------- domain age

TODAY = date(2026, 12, 10)


def rdap(registered):
    return lambda url: {
        "events": [
            {"eventAction": "last changed", "eventDate": "2026-12-01T00:00:00Z"},
            {"eventAction": "registration", "eventDate": registered},
        ]
    }


def test_old_domain():
    result = domain_age("www.bbc.co.uk", get_json=rdap("1996-08-01T00:00:00Z"), today=TODAY)
    assert result["status"] == "ok"
    assert result["domain"] == "bbc.co.uk"
    assert result["registered_on"] == "1996-08-01"
    assert result["is_new"] is False


def test_domain_registered_last_week_is_new():
    result = domain_age("royalmail-fees.com", get_json=rdap("2026-12-03T09:30:00Z"), today=TODAY)
    assert result["age_days"] == 7
    assert result["is_new"] is True


def test_domain_exactly_30_days_old_is_not_new():
    result = domain_age("x.com", get_json=rdap("2026-11-10T00:00:00Z"), today=TODAY)
    assert result["age_days"] == 30
    assert result["is_new"] is False


def test_unknown_domain():
    assert domain_age("nope.example", get_json=lambda url: None)["status"] == "not_found"


def test_record_without_registration_date():
    result = domain_age("x.com", get_json=lambda url: {"events": []})
    assert result["status"] == "no_registration_date"


def test_rdap_network_error():
    def broken(url):
        raise OSError("timed out")

    assert domain_age("x.com", get_json=broken)["status"] == "error"


# ---------------------------------------------------------------- lookalikes


@pytest.mark.parametrize(
    ("host", "brand"),
    [
        ("www.royalmail.com", "Royal Mail"),
        ("www.tax.service.gov.uk", "GOV.UK"),
        ("www.nhs.uk", "NHS"),
        ("bank.barclays.co.uk", "Barclays"),
    ],
)
def test_official_domains(host, brand):
    result = check_lookalike(host)
    assert result["verdict"] == "official"
    assert result["brand"] == brand


@pytest.mark.parametrize(
    ("host", "brand"),
    [
        ("royalmail-redelivery.example", "Royal Mail"),  # name as a word
        ("royalmailredelivery.com", "Royal Mail"),  # name glued to another word
        ("hmrc-refund-claim.example", "HMRC"),
        ("secure.barclays.co.uk.login-check.com", "Barclays"),  # real name as a subdomain
        ("barc1ays-secure.com", "Barclays"),  # 1 in place of l
        ("arnazon-prime.co.uk", "Amazon"),  # rn in place of m
        ("paypa1.com", "PayPal"),
        ("natwesst.com", "NatWest"),  # one extra letter
    ],
)
def test_imitations(host, brand):
    result = check_lookalike(host)
    assert result["verdict"] == "imitation"
    assert result["brand"] == brand
    assert host in result["reason"]


@pytest.mark.parametrize("host", ["bbc.co.uk", "my-local-bakery.com", "bit.ly"])
def test_unrelated_domains(host):
    assert check_lookalike(host)["verdict"] == "no_brand_match"


# ---------------------------------------------------------------- URLhaus


def test_urlhaus_is_skipped_without_a_key(monkeypatch):
    monkeypatch.delenv("URLHAUS_AUTH_KEY", raising=False)
    assert check_urlhaus("http://x.example/a")["status"] == "not_checked"


def test_urlhaus_listed_url():
    sent = {}

    def post(url, fields, headers):
        sent.update(url=url, fields=fields, headers=headers)
        return {"query_status": "ok", "threat": "malware_download", "url_status": "online"}

    result = check_urlhaus("http://bad.example/a.exe", auth_key="k", post=post)
    assert result == {
        "url": "http://bad.example/a.exe",
        "status": "listed",
        "threat": "malware_download",
        "url_status": "online",
    }
    assert sent["fields"] == {"url": "http://bad.example/a.exe"}
    assert sent["headers"] == {"Auth-Key": "k"}


def test_urlhaus_unlisted_url():
    result = check_urlhaus("http://x.example", auth_key="k", post=lambda *a: {"query_status": "no_results"})
    assert result["status"] == "not_listed"


def test_urlhaus_network_error():
    def broken(*args):
        raise OSError("timed out")

    assert check_urlhaus("http://x.example", auth_key="k", post=broken)["status"] == "error"


# ---------------------------------------------------------------- reporting


def test_text_scam_route():
    steps = reporting_routes("text")["steps"]
    assert any("7726" in step for step in steps)
    assert not any("Report Fraud" in step for step in steps)


def test_email_scam_route():
    assert any("report@phishing.gov.uk" in s for s in reporting_routes("email")["steps"])


def test_lost_money_adds_bank_and_report_fraud():
    steps = reporting_routes("text", lost_money=True)["steps"]
    assert any("bank" in step for step in steps)
    assert any("0300 123 2040" in step for step in steps)


def test_lost_money_in_scotland_goes_to_police_scotland():
    steps = reporting_routes("email", lost_money=True, in_scotland=True)["steps"]
    assert any("101" in step for step in steps)
    assert not any("0300 123 2040" in step for step in steps)


def test_unknown_channel_is_rejected():
    with pytest.raises(ValueError):
        reporting_routes("carrier pigeon")
