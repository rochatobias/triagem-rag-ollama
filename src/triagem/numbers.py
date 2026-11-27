"""Extração normalizada de valores numéricos (usada pelo portão 2 e pelos metadados).

A mesma função é aplicada ao FAQ e à resposta gerada; por isso a comparação é por valor
(unidades são ignoradas). Limitação conhecida: "15 dias" passaria se o trecho tiver
"15 usuários". A correção semântica é medida no eval por `deve_conter`.
"""

from __future__ import annotations

import re
import unicodedata

# Números por extenso que podem aparecer em respostas. "um/uma" ficam de fora: são artigos.
_WORDS: dict[str, int] = {
    "dois": 2,
    "duas": 2,
    "tres": 3,
    "quatro": 4,
    "cinco": 5,
    "seis": 6,
    "sete": 7,
    "oito": 8,
    "nove": 9,
    "dez": 10,
    "onze": 11,
    "doze": 12,
    "treze": 13,
    "catorze": 14,
    "quatorze": 14,
    "quinze": 15,
    "vinte": 20,
    "trinta": 30,
    "quarenta": 40,
    "cinquenta": 50,
    "sessenta": 60,
    "cem": 100,
    "mil": 1000,
}

# Dígitos com separador de milhar (3.000) ou decimal (1,5), opcionalmente seguidos de "mil".
# Não captura ids citados no texto ("faq-05").
_DIGITS = re.compile(
    r"(?<![\w-])(?<!faq-)(\d{1,3}(?:\.\d{3})+|\d+)(?:,(\d+))?(\s*mil\b)?",
    re.IGNORECASE,
)
_WORD = re.compile(r"\b(" + "|".join(sorted(_WORDS, key=len, reverse=True)) + r")\b")


def _strip_accents(text: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFKD", text) if not unicodedata.combining(c))


def _canon(value: float) -> str:
    return str(int(value)) if value == int(value) else f"{value:g}"


def extract_numbers(text: str) -> frozenset[str]:
    """Devolve os valores numéricos do texto em forma canônica ("3000", "1.5", "3")."""
    found: set[str] = set()
    plain = _strip_accents(text).lower()
    for m in _DIGITS.finditer(plain):
        integer = m.group(1).replace(".", "")
        value = float(f"{integer}.{m.group(2)}") if m.group(2) else float(integer)
        if m.group(3):
            value *= 1000
        found.add(_canon(value))
    without_digits = _DIGITS.sub(" ", plain)
    for m in _WORD.finditer(without_digits):
        found.add(_canon(_WORDS[m.group(1)]))
    return frozenset(found)


# Nomes de mês contam como prazo (requisito do portão 2: "todo número, prazo e valor").
# Anos e datas numéricas (2027, 12/2025) já são cobertos por extract_numbers.
_MONTHS = (
    "janeiro",
    "fevereiro",
    "marco",
    "abril",
    "maio",
    "junho",
    "julho",
    "agosto",
    "setembro",
    "outubro",
    "novembro",
    "dezembro",
)
_MONTH_RE = re.compile(r"\b(" + "|".join(_MONTHS) + r")\b")


def extract_months(text: str) -> frozenset[str]:
    """Nomes de mês no texto, normalizados (minúsculas, sem acento: "março" -> "marco")."""
    return frozenset(_MONTH_RE.findall(_strip_accents(text).lower()))
