from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))

from triagem.config import Settings  # noqa: E402
from triagem.kb import KnowledgeBase, load_faq  # noqa: E402

FAQ_PATH = Path(__file__).resolve().parents[1] / "input" / "faq_interno.md"


@pytest.fixture(scope="session")
def kb() -> KnowledgeBase:
    return load_faq(FAQ_PATH)


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings(data_dir=tmp_path, tau_sim=0.3, tau_margin=0.0, top_k=3, _env_file=None)
