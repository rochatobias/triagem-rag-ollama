from __future__ import annotations

import pytest

from triagem.numbers import extract_numbers
from triagem.sanitize import InputStatus, mask_pii, validate_message


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("3.000 requisições", {"3000"}),
        ("mais de 500 mil registros", {"500000"}),
        ("atendimento 12h por dia", {"12"}),
        ("Três causas", {"3"}),
        ("até 24 horas úteis e 2 horas", {"24", "2"}),
        ("1,5 GB", {"1.5"}),
        ("veja faq-05 e faq-14", set()),
        ("salve como CSV UTF-8", set()),
        ("um usuário e uma conta", set()),
        ("sem números aqui", set()),
    ],
)
def test_extract_numbers(text, expected):
    assert extract_numbers(text) == expected


def test_mask_pii():
    text = "sou ana.souza+teste@exemplo.com.br, cpf 123.456.789-09, tel (11) 91234-5678"
    masked = mask_pii(text)
    assert "exemplo.com" not in masked and "123.456" not in masked and "91234" not in masked
    assert "[EMAIL]" in masked and "[CPF]" in masked and "[TELEFONE]" in masked


def test_mask_card_number_before_phone():
    masked = mask_pii("cartão 4111 1111 1111 1111 e cpf 12345678909")
    assert "[CARTAO]" in masked and "4111" not in masked and "[CPF]" in masked


@pytest.mark.parametrize("raw", ["", "   ", "\n\t", "???", "\x00\x01"])
def test_empty_or_noise_is_empty(raw):
    assert validate_message(raw, 100).status is InputStatus.EMPTY


def test_too_long_and_normalization():
    assert validate_message("a" * 101, 100).status is InputStatus.TOO_LONG
    v = validate_message("  oi   tudo\x07 bem  ", 100)
    assert v.status is InputStatus.OK and v.text == "oi tudo bem"


def test_extract_months():
    from triagem.numbers import extract_months

    assert extract_months("O app sai em Março ou em abril.") == {"marco", "abril"}
    assert extract_months("Configurações → Integrações; sem datas") == set()
    assert extract_months("maiores importações") == set()  # "maio" só como palavra inteira
