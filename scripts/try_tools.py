"""Try the agent tools against the real internet.

The unit tests use fakes, so this script is the live check.
Run from the repository root:
    uv run python scripts/try_tools.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scamshield.tools import (  # noqa: E402
    check_lookalike,
    check_urlhaus,
    domain_age,
    extract_links,
    is_safe_to_fetch,
    reporting_routes,
    unshorten,
)

MESSAGE = (
    "Royal Mail: your parcel is held. Pay the £1.99 fee at "
    "https://royalmail-redelivery-fees.com/pay or see https://www.bbc.co.uk/news"
)

print("1. Links found")
links = extract_links(MESSAGE)
for link in links:
    print("  ", link)

print("\n2. Lookalike check")
for link in links:
    print("  ", check_lookalike(link["host"]))

print("\n3. Domain age (live RDAP lookups)")
for domain in ["bbc.co.uk", "royalmail.com", "google.com"]:
    print("  ", domain_age(domain))

print("\n4. Safe-to-fetch guard")
for url in ["https://www.bbc.co.uk/", "http://localhost/", "http://169.254.169.254/"]:
    print(f"   {url:32} -> {is_safe_to_fetch(url)}")

print("\n5. Unshorten (follows http://bbc.co.uk to wherever it redirects)")
print("  ", unshorten("http://bbc.co.uk"))

print("\n6. URLhaus (skipped unless URLHAUS_AUTH_KEY is set)")
print("  ", check_urlhaus("https://www.bbc.co.uk/"))

print("\n7. Reporting routes for a text where money was lost")
for step in reporting_routes("text", lost_money=True)["steps"]:
    print("   -", step)
