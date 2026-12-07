from scamshield.preprocess import MONEY_TOKEN, NUMBER_TOKEN, URL_TOKEN, normalise


def test_url_is_replaced():
    assert normalise("Pay at https://royalmail-redelivery.example/pay now") == f"Pay at {URL_TOKEN} now"


def test_www_link_is_replaced():
    assert URL_TOKEN in normalise("visit www.win-prizes.example today")


def test_money_is_replaced():
    assert normalise("A fee of £1.45 is required") == f"A fee of {MONEY_TOKEN} is required"
    assert normalise("You won £5,000!") == f"You won {MONEY_TOKEN} !"


def test_phone_number_with_space_is_one_token():
    assert normalise("call 07700 900123 now") == f"call {NUMBER_TOKEN} now"


def test_short_numbers_are_kept():
    assert normalise("meeting moved to 2pm in room 3") == "meeting moved to 2pm in room 3"


def test_plain_text_is_unchanged():
    assert normalise("Running late, see you at the pub") == "Running late, see you at the pub"
