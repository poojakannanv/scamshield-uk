"""Text normalisation shared by training and the API.

The same function must run at training time and at prediction time,
otherwise the model sees different text from what it learned on.
"""

import re

# Order matters: URLs first, because they can contain digits and pound signs.
_URL = re.compile(r"(?:https?://|www\.)\S+", re.IGNORECASE)
_MONEY = re.compile(r"£\s?\d[\d,]*(?:\.\d+)?")
# Five or more digits, allowing single spaces inside (for example "07700 900123").
_LONG_NUMBER = re.compile(r"\d(?:\s?\d){4,}")

URL_TOKEN = "xxurl"
MONEY_TOKEN = "xxmoney"
NUMBER_TOKEN = "xxnumber"


def normalise(text: str) -> str:
    """Replace links, amounts of money and long numbers with fixed tokens.

    The model should learn "this message contains a link", not memorise
    one particular domain or phone number.
    """
    text = _URL.sub(f" {URL_TOKEN} ", text)
    text = _MONEY.sub(f" {MONEY_TOKEN} ", text)
    text = _LONG_NUMBER.sub(f" {NUMBER_TOKEN} ", text)
    return " ".join(text.split())


def prepare(text: str) -> str:
    """Normalise and lowercase. This is what the vectoriser is given."""
    return normalise(text).lower()
