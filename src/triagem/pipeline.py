"""Orquestra o pipeline e produz o trace completo de cada mensagem."""

from __future__ import annotations

import time
import uuid
from dataclasses import asdict
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field

from triagem.answer import generate_answer
from triagem.config import Settings
from triagem.gates import GateResult, grounding_gate, retrieval_gate
from triagem.index import VectorIndex
from triagem.intent import Intent, classify_intent
from triagem.judge import judge_answer
from triagem.kb import KnowledgeBase
from triagem.ollama_client import CallMetrics, LLMClient
from triagem.sanitize import InputStatus, mask_pii, validate_message


class Decision(StrEnum):
    RESPONDER = "responder"
    ESCALAR = "escalar"


class ReplyKind(StrEnum):
    FAQ = "resposta_faq"
    ASK_DETAILS = "pedido_detalhes"
    ESCALATION = "aviso_escalonamento"


# Textos fixos ao cliente. Nenhum promete prazo (o prazo depende do plano do cliente).
REPLY_ASK_DETAILS = (
    "Olá! Para eu conseguir ajudar, descreva sua dúvida com um pouco mais de detalhe: "
    "o que você tentou fazer e o que aconteceu."
)
REPLY_ESCALATED = (
    "Encaminhei sua mensagem para um atendente da nossa equipe, que vai continuar o atendimento."
)
REPLY_INCIDENT = (
    "Sinto pelo transtorno. Encaminhei seu relato para a nossa equipe com prioridade. "
    "Para agilizar, me envie: o horário em que o problema começou, a mensagem de erro "
    "exata que aparece na tela e o navegador que você está usando."
)
NOTE_INCIDENT = "Conferir a página de status antes de abrir chamado duplicado."

ESCALATION_BY_INTENT: dict[Intent, str] = {
    Intent.INCIDENTE_CRITICO: "incidente_critico",
    Intent.PEDIDO_HUMANO: "pedido_humano",
    Intent.COMERCIAL_FINANCEIRO: "comercial_financeiro",
    Intent.FORA_DE_ESCOPO: "fora_de_escopo",
}


class StageMetrics(BaseModel):
    stage: str
    wall_ms: float
    llm: dict[str, Any] | None = None


class HitOut(BaseModel):
    faq_id: str
    score: float
    rank: int
    question: str


class Trace(BaseModel):
    request_id: str
    created_at: str
    message_masked: str
    input_status: str
    intent: str | None = None
    intent_raw: str | None = None
    hits: list[HitOut] = Field(default_factory=list)
    gates: list[GateResult] = Field(default_factory=list)
    generation: dict[str, Any] | None = None
    decision: Decision
    reason: str
    reply: str
    reply_kind: ReplyKind
    faq_ids_used: list[str] = Field(default_factory=list)
    attendant_note: str | None = None
    priority: bool = False
    stages: list[StageMetrics] = Field(default_factory=list)
    total_ms: float = 0.0
    llm_calls: int = 0
    tokens: dict[str, int] = Field(default_factory=dict)
    config: dict[str, Any] = Field(default_factory=dict)

    def gate(self, name: str) -> GateResult | None:
        return next((g for g in self.gates if g.name == name), None)


class Pipeline:
    def __init__(
        self, settings: Settings, client: LLMClient, kb: KnowledgeBase, index: VectorIndex
    ) -> None:
        self.settings = settings
        self.client = client
        self.kb = kb
        self.index = index

    def _options(self, num_predict: int) -> dict[str, object]:
        options: dict[str, object] = {
            "temperature": 0,
            "seed": self.settings.seed,
            "num_ctx": self.settings.num_ctx,
            "num_predict": num_predict,
        }
        if self.settings.num_thread is not None:
            options["num_thread"] = self.settings.num_thread
        return options

    def triage(self, message: str, *, force_generation: bool = False) -> Trace:
        """Processa uma mensagem.

        `force_generation=True` gera a resposta mesmo se o portão 1 reprovar. Só o eval usa
        isso, para varrer limiares offline. A decisão continua respeitando todos os portões.
        """
        s = self.settings
        t0 = time.perf_counter()
        stages: list[StageMetrics] = []
        calls: list[CallMetrics] = []

        def stage(name: str, start: float, metrics: CallMetrics | None = None) -> None:
            stages.append(
                StageMetrics(
                    stage=name,
                    wall_ms=round((time.perf_counter() - start) * 1000, 2),
                    llm=asdict(metrics) if metrics else None,
                )
            )
            if metrics:
                calls.append(metrics)

        # 1. Validação
        t = time.perf_counter()
        validated = validate_message(message, s.max_message_chars)
        stage("validacao", t)
        trace = Trace(
            request_id=uuid.uuid4().hex[:12],
            created_at=datetime.now(UTC).isoformat(timespec="seconds"),
            message_masked=mask_pii(validated.text or message.strip())[:500],
            input_status=validated.status.value,
            decision=Decision.ESCALAR,
            reason="",
            reply=REPLY_ESCALATED,
            reply_kind=ReplyKind.ESCALATION,
            config={
                "gen_model": s.gen_model,
                "embed_model": s.embed_model,
                "embed_variant": self.index.variant.name,
                "top_k": s.top_k,
                "tau_sim": s.tau_sim,
                "tau_margin": s.tau_margin,
                "num_ctx": s.num_ctx,
                "num_thread": s.num_thread,
                "grounding_gate": s.grounding_gate_enabled,
                "judge": s.judge_version if s.judge_enabled else None,
                "escalate_if_top1": s.escalate_if_top1,
            },
        )

        def finish(decision: Decision, reason: str, reply: str, kind: ReplyKind) -> Trace:
            trace.decision, trace.reason, trace.reply, trace.reply_kind = (
                decision,
                reason,
                reply,
                kind,
            )
            trace.stages = stages
            trace.total_ms = round((time.perf_counter() - t0) * 1000, 2)
            gen_calls = [c for c in calls if c.endpoint == "chat"]
            trace.llm_calls = len(gen_calls)
            trace.tokens = {
                "prompt": sum(c.prompt_eval_count or 0 for c in gen_calls),
                "geracao": sum(c.eval_count or 0 for c in gen_calls),
            }
            return trace

        if validated.status is InputStatus.EMPTY:
            trace.intent = Intent.SAUDACAO_OU_VAZIO.value
            return finish(
                Decision.RESPONDER, "mensagem_vazia", REPLY_ASK_DETAILS, ReplyKind.ASK_DETAILS
            )
        if validated.status is InputStatus.TOO_LONG:
            return finish(Decision.ESCALAR, "mensagem_longa", REPLY_ESCALATED, ReplyKind.ESCALATION)

        # 2. Intenção
        t = time.perf_counter()
        intent_res = classify_intent(
            self.client, s.gen_model, validated.text, self._options(s.intent_num_predict)
        )
        stage("intencao", t, intent_res.metrics)
        trace.intent_raw = intent_res.raw
        trace.intent = intent_res.intent.value if intent_res.intent else None

        if intent_res.intent is None:
            return finish(
                Decision.ESCALAR, "intencao_invalida", REPLY_ESCALATED, ReplyKind.ESCALATION
            )
        if intent_res.intent is Intent.SAUDACAO_OU_VAZIO:
            return finish(
                Decision.RESPONDER, "saudacao_ou_vazio", REPLY_ASK_DETAILS, ReplyKind.ASK_DETAILS
            )
        if intent_res.intent in ESCALATION_BY_INTENT:
            reason = ESCALATION_BY_INTENT[intent_res.intent]
            if intent_res.intent is Intent.INCIDENTE_CRITICO:
                trace.priority = True
                trace.attendant_note = NOTE_INCIDENT
                return finish(Decision.ESCALAR, reason, REPLY_INCIDENT, ReplyKind.ESCALATION)
            return finish(Decision.ESCALAR, reason, REPLY_ESCALATED, ReplyKind.ESCALATION)

        # 3. Busca: pelo menos 3 (margem usa top-2; o painel e o atendente veem o top-3)
        t = time.perf_counter()
        qvec, emb_metrics = self.index.embed_query(self.client, validated.text)
        hits = self.index.search(qvec, max(s.top_k, 3))
        stage("busca", t, emb_metrics)
        trace.hits = [
            HitOut(
                faq_id=h.faq_id, score=h.score, rank=h.rank, question=self.kb.get(h.faq_id).question
            )
            for h in hits
        ]

        # Regra de roteamento: entrada que é só orientação ao atendente (faq-09: "consulte a
        # página de status", sem URL) indica relato de indisponibilidade -> incidente.
        if hits and hits[0].faq_id in s.escalate_if_top1:
            trace.priority = True
            trace.attendant_note = NOTE_INCIDENT
            return finish(
                Decision.ESCALAR,
                f"regra:top1_{hits[0].faq_id}_incidente",
                REPLY_INCIDENT,
                ReplyKind.ESCALATION,
            )

        # 4. Portão 1
        gate1 = retrieval_gate(hits, s.tau_sim, s.tau_margin)
        trace.gates.append(gate1)
        if not gate1.passed and not force_generation:
            return finish(
                Decision.ESCALAR,
                f"recuperacao:{gate1.reason}",
                REPLY_ESCALATED,
                ReplyKind.ESCALATION,
            )

        # 5. Geração fundamentada (só os top-k)
        chunks = [self.kb.get(h.faq_id) for h in hits[: s.top_k]]
        t = time.perf_counter()
        ans = generate_answer(
            self.client, s.gen_model, validated.text, chunks, self._options(s.answer_num_predict)
        )
        stage("geracao", t, ans.metrics)
        trace.generation = {
            "raw": ans.raw,
            "valido": ans.answer is not None,
            "done_reason": ans.done_reason,
            **(ans.answer.model_dump() if ans.answer else {}),
        }

        # 6. Portão 2
        if s.grounding_gate_enabled:
            gate2 = grounding_gate(ans.answer, chunks)
        else:
            gate2 = GateResult(
                name="ancoragem",
                passed=ans.answer is not None,
                reason=None if ans.answer else "saida_invalida",
                details={"desligado": True},
            )
        trace.gates.append(gate2)

        # 6b. Portão 3 (juiz LLM): só roda se a resposta ainda poderia ser enviada.
        if s.judge_enabled and ans.answer is not None and all(g.passed for g in trace.gates):
            t = time.perf_counter()
            verdict = judge_answer(
                self.client,
                s.gen_model,
                validated.text,
                chunks,
                ans.answer.resposta,
                self._options(s.judge_num_predict),
                s.judge_version,
            )
            stage("juiz", t, verdict.metrics)
            trace.gates.append(
                GateResult(
                    name="juiz",
                    passed=verdict.passed,
                    reason=verdict.reason,
                    details={
                        "versao": verdict.version,
                        "fiel": verdict.faithful,
                        "completa": verdict.complete,
                    },
                )
            )

        # 7. Decisão: responder só se TODOS os portões passarem
        failed = next((g for g in trace.gates if not g.passed), None)
        if failed is None and ans.answer is not None:
            trace.faq_ids_used = list(dict.fromkeys(ans.answer.faq_ids_usados))
            return finish(
                Decision.RESPONDER, "todos_portoes_ok", ans.answer.resposta, ReplyKind.FAQ
            )
        assert failed is not None
        return finish(
            Decision.ESCALAR,
            f"{failed.name}:{failed.reason}",
            REPLY_ESCALATED,
            ReplyKind.ESCALATION,
        )
