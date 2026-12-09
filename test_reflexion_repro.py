from lumen.util.money import to_cents


def test_negative_amount_is_converted_correctly():
    assert to_cents("-12,50") == -1250
    assert to_cents("-1.234,56") == -123456
    assert to_cents("-0,50") == -50