"""Tools the agent can call to check a suspicious message.

Each tool is a plain function that returns a dictionary, so it can be
unit tested on its own and later described to the LLM as a callable tool.

    extract_links      find the links in a message
    unshorten          follow a link shortener to its real destination
    domain_age         look up when a domain was registered (RDAP)
    check_lookalike    does the domain imitate a well-known UK brand?
    check_urlhaus      is the link on the URLhaus list of malware URLs?
    reporting_routes   where to report this kind of scam in the UK

Only the standard library is used. Anything that touches the network takes
the network function as a parameter, so tests can pass in a fake.
"""

import ipaddress
import json
import os
import re
import socket
import urllib.error
import urllib.parse
import urllib.request
from datetime import date, datetime

TIMEOUT_SECONDS = 4
USER_AGENT = "ScamShieldUK/0.1 (educational project)"

# --------------------------------------------------------------------------
# 1. Links
# --------------------------------------------------------------------------

_LINK = re.compile(r"(?:https?://|www\.)[^\s<>\"']+", re.IGNORECASE)
_TRAILING_PUNCTUATION = ".,;:!?)]}'\""

SHORTENERS = {
    "bit.ly", "tinyurl.com", "t.co", "goo.gl", "ow.ly", "is.gd", "buff.ly",
    "rebrand.ly", "cutt.ly", "shorturl.at", "rb.gy", "tiny.cc", "t.ly",
}  # fmt: skip

# Endings where the registered name is the label before a two-part suffix,
# for example "barclays.co.uk". Not a full public suffix list, but it covers
# the endings that matter for UK messages.
_TWO_PART_SUFFIXES = {
    "co.uk", "org.uk", "gov.uk", "ac.uk", "nhs.uk", "me.uk", "ltd.uk",
    "plc.uk", "net.uk", "sch.uk", "police.uk", "com.au", "co.nz", "co.in",
}  # fmt: skip


def registered_domain(host: str) -> str:
    """Reduce a host name to the part someone had to register.

    "secure.login.barclays.co.uk" -> "barclays.co.uk"
    "www.royalmail-fees.com"      -> "royalmail-fees.com"
    """
    labels = host.lower().strip(".").split(".")
    if len(labels) >= 3 and ".".join(labels[-2:]) in _TWO_PART_SUFFIXES:
        return ".".join(labels[-3:])
    return ".".join(labels[-2:])


def extract_links(text: str) -> list[dict]:
    """Find every link in the message, without visiting any of them."""
    links, seen = [], set()
    for match in _LINK.findall(text):
        url = match.rstrip(_TRAILING_PUNCTUATION)
        if not url.lower().startswith("http"):
            url = "http://" + url
        host = (urllib.parse.urlsplit(url).hostname or "").lower()
        if not host or url in seen:
            continue
        seen.add(url)
        domain = registered_domain(host)
        links.append(
            {
                "url": url,
                "host": host,
                "registered_domain": domain,
                "is_shortener": domain in SHORTENERS,
            }
        )
    return links


# --------------------------------------------------------------------------
# 2. Following shortened links safely
# --------------------------------------------------------------------------


def is_safe_to_fetch(url: str, resolve=socket.getaddrinfo) -> bool:
    """Only allow ordinary web addresses on the public internet.

    This server fetches a URL that a stranger typed in. Without this check
    someone could point it at an internal address (for example
    http://169.254.169.254/ or http://localhost/) and use our server to
    reach things it should never touch. That attack is called SSRF.
    """
    parts = urllib.parse.urlsplit(url)
    if parts.scheme not in ("http", "https") or not parts.hostname:
        return False
    if parts.username or parts.password:
        return False
    try:
        if parts.port not in (None, 80, 443):
            return False
        addresses = {info[4][0] for info in resolve(parts.hostname, None)}
    except (ValueError, OSError):
        return False
    return bool(addresses) and all(ipaddress.ip_address(a).is_global for a in addresses)


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """Stop urllib following redirects itself, so each hop can be checked."""

    def redirect_request(self, *args, **kwargs):
        return None


def _head(url: str) -> tuple[int, str | None]:
    """Send a HEAD request (headers only, no page body). Return (status, Location)."""
    request = urllib.request.Request(url, method="HEAD", headers={"User-Agent": USER_AGENT})
    opener = urllib.request.build_opener(_NoRedirect)
    try:
        with opener.open(request, timeout=TIMEOUT_SECONDS) as response:
            return response.status, response.headers.get("Location")
    except urllib.error.HTTPError as error:  # 3xx arrives here because of _NoRedirect
        return error.code, error.headers.get("Location")


def unshorten(url: str, head=_head, is_safe=is_safe_to_fetch, max_hops: int = 5) -> dict:
    """Follow redirects one hop at a time and report where the link ends up."""
    hops = [url]
    current = url
    try:
        for _ in range(max_hops):
            if not is_safe(current):
                return {"status": "blocked", "final_url": current, "hops": hops}
            status, location = head(current)
            if status not in (301, 302, 303, 307, 308) or not location:
                return {"status": "ok", "final_url": current, "hops": hops}
            current = urllib.parse.urljoin(current, location)
            hops.append(current)
    except (OSError, ValueError):
        return {"status": "error", "final_url": current, "hops": hops}
    return {"status": "too_many_redirects", "final_url": current, "hops": hops}


# --------------------------------------------------------------------------
# 3. Domain age (RDAP, the modern replacement for WHOIS)
# --------------------------------------------------------------------------

RDAP_URL = "https://rdap.org/domain/{domain}"
NEW_DOMAIN_DAYS = 30


def _get_json(url: str) -> dict | None:
    """GET a JSON document. Returns None when the server answers 404."""
    request = urllib.request.Request(
        url, headers={"User-Agent": USER_AGENT, "Accept": "application/rdap+json"}
    )
    try:
        with urllib.request.urlopen(request, timeout=TIMEOUT_SECONDS) as response:
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as error:
        if error.code == 404:
            return None
        raise


def domain_age(domain: str, get_json=_get_json, today: date | None = None) -> dict:
    """Look up when a domain was registered. Scam sites are usually days old."""
    domain = registered_domain(domain)
    result = {"domain": domain, "registered_on": None, "age_days": None, "is_new": None}
    try:
        record = get_json(RDAP_URL.format(domain=urllib.parse.quote(domain)))
    except (OSError, ValueError):
        return {**result, "status": "error"}
    if record is None:
        return {**result, "status": "not_found"}

    for event in record.get("events", []):
        if event.get("eventAction") == "registration" and event.get("eventDate"):
            try:
                registered = datetime.fromisoformat(
                    event["eventDate"].replace("Z", "+00:00")
                ).date()
            except ValueError:
                break
            age = ((today or date.today()) - registered).days
            return {
                "domain": domain,
                "status": "ok",
                "registered_on": registered.isoformat(),
                "age_days": age,
                "is_new": age < NEW_DOMAIN_DAYS,
            }
    return {**result, "status": "no_registration_date"}


# --------------------------------------------------------------------------
# 4. Lookalike domains
# --------------------------------------------------------------------------

# brand -> (names scammers put in fake domains, genuine domains)
BRANDS: dict[str, tuple[list[str], list[str]]] = {
    # GOV.UK comes first so that any gov.uk address is reported as GOV.UK
    "GOV.UK": (["govuk"], ["gov.uk"]),
    "Royal Mail": (["royalmail"], ["royalmail.com"]),
    "Evri": (["evri"], ["evri.com"]),
    "DPD": (["dpd"], ["dpd.co.uk", "dpd.com"]),
    "Yodel": (["yodel"], ["yodel.co.uk"]),
    "HMRC": (["hmrc"], ["gov.uk"]),
    "DVLA": (["dvla"], ["gov.uk"]),
    "NHS": (["nhs"], ["nhs.uk", "nhs.net"]),
    "TV Licensing": (["tvlicensing", "tvlicence", "tvlicense"], ["tvlicensing.co.uk"]),
    "Barclays": (["barclays"], ["barclays.co.uk", "barclays.com"]),
    "HSBC": (["hsbc"], ["hsbc.co.uk", "hsbc.com"]),
    "Lloyds Bank": (["lloyds", "lloydsbank"], ["lloydsbank.com", "lloydsbank.co.uk"]),
    "NatWest": (["natwest"], ["natwest.com"]),
    "Santander": (["santander"], ["santander.co.uk", "santander.com"]),
    "Nationwide": (["nationwide"], ["nationwide.co.uk"]),
    "Monzo": (["monzo"], ["monzo.com"]),
    "Starling Bank": (["starling", "starlingbank"], ["starlingbank.com"]),
    "Revolut": (["revolut"], ["revolut.com"]),
    "PayPal": (["paypal"], ["paypal.com", "paypal.co.uk"]),
    "Amazon": (["amazon"], ["amazon.co.uk", "amazon.com", "amazonaws.com"]),
    "Netflix": (["netflix"], ["netflix.com"]),
    "British Gas": (["britishgas"], ["britishgas.co.uk"]),
    "Vodafone": (["vodafone"], ["vodafone.co.uk", "vodafone.com"]),
    "Tesco": (["tesco"], ["tesco.com", "tescobank.com"]),
}

# Characters and pairs scammers swap in because they look alike.
_LOOKALIKE_CHARACTERS = [("rn", "m"), ("vv", "w"), ("0", "o"), ("1", "l"), ("3", "e"), ("5", "s")]


def _unswap(text: str) -> str:
    for fake, real in _LOOKALIKE_CHARACTERS:
        text = text.replace(fake, real)
    return text


def _one_edit_apart(a: str, b: str) -> bool:
    """True if a becomes b with one insert, delete, swap of neighbours or change."""
    if a == b or abs(len(a) - len(b)) > 1:
        return False
    if len(a) == len(b):
        diffs = [i for i in range(len(a)) if a[i] != b[i]]
        if len(diffs) == 1:
            return True
        return (
            len(diffs) == 2
            and diffs[1] == diffs[0] + 1
            and a[diffs[0]] == b[diffs[1]]
            and a[diffs[1]] == b[diffs[0]]
        )
    shorter, longer = sorted((a, b), key=len)
    return any(longer[:i] + longer[i + 1 :] == shorter for i in range(len(longer)))


def check_lookalike(host: str) -> dict:
    """Decide whether a host is official, an imitation of a brand, or neither."""
    host = host.lower().strip(".")
    result = {"host": host, "verdict": "no_brand_match", "brand": None, "reason": None}

    for brand, (_, official) in BRANDS.items():
        if any(host == d or host.endswith("." + d) for d in official):
            return {**result, "verdict": "official", "brand": brand,
                    "reason": f"{host} is on a genuine {brand} domain"}  # fmt: skip

    # Split "secure-barc1ays.login-help.com" into words: secure, barc1ays, login, help, com
    words = [w for w in re.split(r"[.\-_]", host) if w]
    for brand, (names, official) in BRANDS.items():
        for name in names:
            # the name as a whole word, or (for longer names) stuck to the front
            # or back of one, as in "royalmailredelivery"
            exact = name in words or (
                len(name) >= 6 and any(w.startswith(name) or w.endswith(name) for w in words)
            )
            swapped = any(_unswap(w) == name and w != name for w in words)
            typo = len(name) >= 6 and any(_one_edit_apart(w, name) for w in words)
            if exact or swapped or typo:
                how = (
                    f"uses the name '{name}'"
                    if exact
                    else f"is spelled to look like '{name}'"
                )
                return {
                    **result,
                    "verdict": "imitation",
                    "brand": brand,
                    "reason": f"{host} {how} but is not a genuine {brand} domain "
                    f"({', '.join(official)})",
                }
    return result


# --------------------------------------------------------------------------
# 5. URLhaus (abuse.ch list of URLs known to serve malware)
# --------------------------------------------------------------------------

URLHAUS_URL = "https://urlhaus-api.abuse.ch/v1/url/"


def _post_form(url: str, fields: dict, headers: dict) -> dict:
    request = urllib.request.Request(
        url,
        data=urllib.parse.urlencode(fields).encode("utf-8"),
        headers={"User-Agent": USER_AGENT, **headers},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=TIMEOUT_SECONDS) as response:
        return json.loads(response.read().decode("utf-8"))


def check_urlhaus(url: str, auth_key: str | None = None, post=_post_form) -> dict:
    """Ask URLhaus whether this exact URL is on its malware list.

    Needs a free Auth-Key from https://auth.abuse.ch/ in the URLHAUS_AUTH_KEY
    environment variable. Without one the check is skipped, not failed.
    URLhaus tracks malware downloads, so "not listed" does not mean safe.
    """
    auth_key = auth_key or os.environ.get("URLHAUS_AUTH_KEY")
    if not auth_key:
        return {"url": url, "status": "not_checked", "reason": "no URLHAUS_AUTH_KEY set"}
    try:
        answer = post(URLHAUS_URL, {"url": url}, {"Auth-Key": auth_key})
    except (OSError, ValueError):
        return {"url": url, "status": "error"}
    if answer.get("query_status") == "ok":
        return {
            "url": url,
            "status": "listed",
            "threat": answer.get("threat"),
            "url_status": answer.get("url_status"),
        }
    if answer.get("query_status") == "no_results":
        return {"url": url, "status": "not_listed"}
    return {"url": url, "status": "error"}


# --------------------------------------------------------------------------
# 6. Where to report it (UK)
# --------------------------------------------------------------------------

_REPORT_BY_CHANNEL = {
    "text": "Forward the text to 7726. It is free and reports it to your mobile provider.",
    "email": "Forward the email to report@phishing.gov.uk "
    "(the National Cyber Security Centre).",
    "call": "Text 7726 with the word 'Call' followed by the caller's number.",
    "messaging_app": "Block the sender and use the app's own report option "
    "(for example in WhatsApp).",
    "website": "Report the website to the National Cyber Security Centre at ncsc.gov.uk.",
}


def reporting_routes(channel: str, lost_money: bool = False, in_scotland: bool = False) -> dict:
    """Return the UK steps for reporting a scam received through `channel`.

    Sources: gov.uk "Avoid and report internet scams and phishing", Ofcom's
    7726 guidance and reportfraud.police.uk (Report Fraud replaced Action
    Fraud on 4 December 2025). Checked 10 December 2026.
    """
    if channel not in _REPORT_BY_CHANNEL:
        raise ValueError(f"channel must be one of {sorted(_REPORT_BY_CHANNEL)}")

    steps = [
        "Do not click any links, reply, or call numbers given in the message.",
        _REPORT_BY_CHANNEL[channel],
    ]
    if lost_money:
        steps.append(
            "Contact your bank straight away using the number on the back of your card."
        )
        steps.append(
            "Report it to Police Scotland by calling 101."
            if in_scotland
            else "Report it to Report Fraud at reportfraud.police.uk or on 0300 123 2040 "
            "(England, Wales and Northern Ireland)."
        )
    return {"channel": channel, "lost_money": lost_money, "steps": steps}
