"""Parser do FAQ interno -> chunks (1 entrada = 1 chunk).

Formato verificado em input/faq_interno.md: 2 linhas de cabeçalho, linha vazia, e então
pares pergunta/resposta em linhas alternadas, sem linha vazia entre eles.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from pathlib import Path

from triagem.numbers import extract_numbers

HEADER_LINES = 2


class FaqFormatError(ValueError):
    """O arquivo do FAQ não está no formato esperado."""


@dataclass(frozen=True)
class Chunk:
    faq_id: str
    question: str
    answer: str
    source_line: int
    revision: str | None
    numbers: frozenset[str] = field(default_factory=frozenset)

    @property
    def text(self) -> str:
        return f"{self.question}\n{self.answer}"


@dataclass(frozen=True)
class KnowledgeBase:
    title: str
    revision: str | None
    products: tuple[str, ...]
    chunks: tuple[Chunk, ...]
    content_hash: str

    def get(self, faq_id: str) -> Chunk:
        for chunk in self.chunks:
            if chunk.faq_id == faq_id:
                return chunk
        raise KeyError(faq_id)

    @property
    def ids(self) -> list[str]:
        return [c.faq_id for c in self.chunks]


def _parse_header(line: str) -> tuple[str | None, tuple[str, ...]]:
    rev = re.search(r"revis[aã]o:\s*(\d{2}/\d{4})", line, re.IGNORECASE)
    prod = re.search(r"Produtos vigentes:\s*(.+?)\.?\s*$", line)
    products: tuple[str, ...] = ()
    if prod:
        parts = re.split(r",\s*|\s+e\s+", prod.group(1))
        products = tuple(p.strip() for p in parts if p.strip())
    return (rev.group(1) if rev else None), products


def parse_faq(text: str, expected_entries: int | None = 18) -> KnowledgeBase:
    lines = text.splitlines()
    if len(lines) < HEADER_LINES:
        raise FaqFormatError("FAQ sem as 2 linhas de cabeçalho")
    title = lines[0].strip()
    revision, products = _parse_header(lines[1])

    body = [(i + 1, ln.strip()) for i, ln in enumerate(lines) if i >= HEADER_LINES and ln.strip()]
    if len(body) % 2:
        raise FaqFormatError(f"número ímpar de linhas no corpo ({len(body)}): par incompleto")

    chunks: list[Chunk] = []
    for n, idx in enumerate(range(0, len(body), 2), start=1):
        (q_line, question), (a_line, answer) = body[idx], body[idx + 1]
        if not question.endswith("?"):
            raise FaqFormatError(f"linha {q_line}: pergunta deveria terminar em '?': {question!r}")
        if answer.endswith("?"):
            raise FaqFormatError(f"linha {a_line}: resposta termina em '?' (pares desalinhados?)")
        chunks.append(
            Chunk(
                faq_id=f"faq-{n:02d}",
                question=question,
                answer=answer,
                source_line=q_line,
                revision=revision,
                numbers=extract_numbers(answer),
            )
        )

    if expected_entries is not None and len(chunks) != expected_entries:
        raise FaqFormatError(f"esperava {expected_entries} entradas, encontrei {len(chunks)}")

    digest = hashlib.sha256(text.encode()).hexdigest()[:16]
    return KnowledgeBase(title, revision, products, tuple(chunks), digest)


def load_faq(path: Path, expected_entries: int | None = 18) -> KnowledgeBase:
    return parse_faq(path.read_text(encoding="utf-8"), expected_entries)
