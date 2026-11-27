"""Configuração via variáveis de ambiente (prefixo nenhum; lê também `.env`).

Valores marcados [ASSUMIDO] são pontos de partida até serem substituídos por medição
(ver docs/plano.md e eval/resultados/).
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # Ollama (local). Verificado: docs/ambiente.md.
    ollama_url: str = "http://127.0.0.1:11434"
    gen_model: str = "llama3.1:8b"
    embed_model: str = "nomic-embed-text:v1.5"
    keep_alive: str = "30m"  # [ASSUMIDO] cobre uma sessão de demo/eval sem recarga.
    request_timeout_s: float = 300.0  # [ASSUMIDO] geração em CPU leva dezenas de segundos.
    seed: int = 42
    # Medido (eval/resultados/threads.json), leitura/geração em tok/s: 2 threads (escolha
    # automática do Ollama nesta CPU 4P+4E) = 18.5/6.2; 6 = 32.2/12.0; 8 = 36.3/12.4.
    # Checkpoint 2: 6 threads, deixando CPU livre para a gravação da demo. Env: NUM_THREAD.
    # None = deixa o Ollama decidir.
    num_thread: int | None = 6

    # Contexto e tetos de saída, a partir de eval/resultados/latencia_pipeline.json:
    # - pior prompt de geração (3 maiores trechos + mensagem no limite) = 1139 tokens;
    #   1139 + answer_num_predict (160) = 1299 < 2048. Se k ou max_message_chars mudarem,
    #   é preciso remedir.
    # - o JSON de intenção mediu 13–14 tokens; 32 dá folga sem custo (o modelo para no JSON).
    # - a maior resposta medida tem 110 tokens (n=14, nenhuma cortada). 160 = 110 + folga
    #   [ASSUMIDO]; o eval conta as respostas cortadas (done_reason == "length").
    num_ctx: int = 2048
    intent_num_predict: int = 32
    answer_num_predict: int = 160

    # Base de conhecimento e índice.
    faq_path: Path = ROOT / "input" / "faq_interno.md"
    faq_expected_entries: int = 18
    data_dir: Path = ROOT / "data"
    # Variante escolhida na calibração (eval/resultados/exp_embeddings.json): pergunta+resposta
    # SEM os prefixos de tarefa do model card (hit@1 relaxado 51/55 vs 45/55 com prefixo).
    embed_content: Literal["question", "question_answer"] = "question_answer"
    embed_use_prefix: bool = False

    # Busca e portões: configuração final aprovada no Checkpoint 3
    # (eval/resultados/comparacao.json e config_escolhida.json). τ_sim = ponto médio da faixa
    # de erro zero na calibração com k=1 (faixa 0,79..0,79: largura ~0, frágil). Margem não
    # usada (0): não ampliou a faixa em nenhum k (eval/resultados/calibracao.json).
    top_k: int = 1
    tau_sim: float = 0.79
    tau_margin: float = 0.0
    grounding_gate_enabled: bool = True

    # Regra de roteamento (Checkpoint 3): se a entrada mais similar for uma destas, escala
    # como incidente crítico. A faq-09 é orientação ao atendente (manda consultar a página
    # de status, mas não traz URL) e escalar incidentes foi decisão do Checkpoint 1.
    escalate_if_top1: list[str] = ["faq-09"]

    # Juiz LLM de fidelidade/completude (portão 3). Experimento do Checkpoint 3: só fica
    # ligado se cumprir o critério de sucesso registrado em docs/plano.md (§8).
    judge_enabled: bool = False
    judge_version: str = "v1"
    judge_num_predict: int = 24  # o JSON {"fiel":..,"completa":..} tem ~12 tokens

    # Validação de entrada.
    max_message_chars: int = 2000  # [ASSUMIDO] ~1 página de texto; acima disso, humano lê.

    @property
    def index_dir(self) -> Path:
        return self.data_dir / "index"

    @property
    def db_path(self) -> Path:
        return self.data_dir / "triagem.sqlite"


def get_settings() -> Settings:
    return Settings()
