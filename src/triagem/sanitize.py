"""Validação/normalização da entrada e máscara de dados sensíveis para log."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from enum import StrEnum

_EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
_CARD = re.compile(r"(?<!\d)\d(?:[ -]?\d){12,18}(?!\d)")
_CPF = re.compile(r"(?<!\d)\d{3}\.?\d{3}\.?\d{3}-?\d{2}(?!\d)")
_PHONE = re.compile(r"(?<!\d)(?:\(?\d{2}\)?\s?)?9?\d{4}-?\d{4}(?!\d)")
_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


class InputStatus(StrEnum):
    OK = "ok"
    EMPTY = "vazia"
    TOO_LONG = "longa_demais"


@dataclass(frozen=True)
class ValidatedInput:
    status: InputStatus
    text: str
    original_chars: int


def mask_pii(text: str) -> str:
    """Mascara e-mail, cartão, CPF e telefone (padrões brasileiros comuns)."""
    text = _EMAIL.sub("[EMAIL]", text)
    text = _CARD.sub("[CARTAO]", text)
    text = _CPF.sub("[CPF]", text)
    return _PHONE.sub("[TELEFONE]", text)


def validate_message(raw: str, max_chars: int) -> ValidatedInput:
    text = unicodedata.normalize("NFC", raw)
    text = _CONTROL.sub(" ", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    if not text or not any(ch.isalnum() for ch in text):
        return ValidatedInput(InputStatus.EMPTY, "", len(raw))
    if len(text) > max_chars:
        return ValidatedInput(InputStatus.TOO_LONG, text, len(raw))
    return ValidatedInput(InputStatus.OK, text, len(raw))
