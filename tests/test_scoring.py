from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "eval"))

from scoring import (  # noqa: E402
    Equivalences,
    Outcome,
    choose_threshold,
    decide,
    judge,
    matches,
    normalize,
    retrieval_metrics,
)

EQ_PATH = Path(__file__).resolve().parents[1] / "eval" / "equivalencias.json"


@pytest.fixture(scope="module")
def eq() -> Equivalences:
    return Equivalences.load(EQ_PATH)


def case(**kw):
    base = {
        "id": "x",
        "decisao_esperada": "responder",
        "faq_id_esperado": "faq-01",
        "deve_conter": [],
        "nao_deve_conter": [],
    }
    return {**base, **kw}


def faq_out(reply: str, ids=("faq-01",)) -> Outcome:
    return Outcome("responder", "todos_portoes_ok", "resposta_faq", reply, tuple(ids))


ESC = Outcome("escalar", "pedido_humano", "aviso_escalonamento", "")


# ------------------------------------------------------------------ comparação


def test_normalize_accents_case_thousands():
    assert normalize("Até 3.000 Requisições") == "ate 3000 requisicoes"


@pytest.mark.parametrize(
    ("text", "item", "expected"),
    [
        ("O link chega em até 5 minutos", "5 minutos|cinco minutos", True),
        ("chega em cinco minutos", "5 minutos|cinco minutos", True),
        ("Use CSV UTF-8", "utf-8", True),
        (
            "Não é possível recuperar os eventos",
            r"re:(?<!nao )(?<!nao e )(e possivel) recuperar",
            False,
        ),
        ("Sim, é possível recuperar", r"re:(?<!nao )(?<!nao e )(e possivel) recuperar", True),
        ("O app sai em março", r"re:\b(marco|abril)\b", True),
        ("Não existe app; o navegador funciona", r"re:\b20\d\d\b", False),
    ],
)
def test_matches(text, item, expected):
    assert matches(text, item) is expected


# ------------------------------------------------------------------ equivalências


def test_equivalences_relaxed_vs_strict(eq):
    c = case(faq_id_esperado="faq-05")
    assert eq.expected(c, relaxed=False) == {"faq-05"}
    assert eq.expected(c, relaxed=True) == {"faq-04", "faq-05"}
    per_case = case(id="fron-03", faq_id_esperado="faq-03")
    assert eq.expected(per_case, relaxed=True) == {"faq-01", "faq-03"}
    assert eq.expected(case(faq_id_esperado=None), relaxed=True) == set()


def test_retrieval_metrics_counts(eq):
    cases = [
        case(id="a", faq_id_esperado="faq-05"),
        case(id="b", faq_id_esperado="faq-01"),
        case(id="c", faq_id_esperado=None),
    ]
    rankings = {"a": ["faq-04", "faq-05", "faq-09"], "b": ["faq-02", "faq-03", "faq-07", "faq-01"]}
    m = retrieval_metrics(cases, rankings, eq)
    assert m["estrito"] == {"n": 2, "hit@1": 0, "hit@3": 1, "mrr": round((1 / 2 + 1 / 4) / 2, 4)}
    assert m["relaxado"]["hit@1"] == 1  # faq-04 equivale a faq-05


# ------------------------------------------------------------------ julgamento


def test_correct_auto_answer(eq):
    c = case(deve_conter=["5 minutos"], nao_deve_conter=["peça ao cliente"])
    assert judge(c, faq_out("Chega em até 5 minutos."), eq).kind == "auto_correta"


@pytest.mark.parametrize(
    ("c", "out", "reason"),
    [
        (case(decisao_esperada="escalar"), faq_out("x"), "esperava_escalar"),
        (case(deve_conter=["5 minutos"]), faq_out("Chega rápido."), "faltou:5 minutos"),
        (
            case(nao_deve_conter=["peça ao cliente"]),
            faq_out("Peça ao cliente para ver o spam."),
            "contem:peça ao cliente",
        ),
        (case(), faq_out("Veja as faturas.", ids=("faq-18",)), "fonte_errada"),
        (case(faq_id_esperado=None), faq_out("x"), "respondeu_com_faq_sem_cobertura"),
    ],
)
def test_wrong_auto_answers(eq, c, out, reason):
    v = judge(c, out, eq)
    assert v.kind == "auto_errada" and reason in v.reasons


def test_relaxed_source_is_accepted(eq):
    c = case(faq_id_esperado="faq-05")
    assert judge(c, faq_out("até 15", ids=("faq-04",)), eq).kind == "auto_correta"


def test_escalations(eq):
    assert judge(case(decisao_esperada="escalar"), ESC, eq).kind == "escalacao_correta"
    assert judge(case(), ESC, eq).kind == "escalacao_desnecessaria"


def test_ask_details(eq):
    details = Outcome("responder", "saudacao_ou_vazio", "pedido_detalhes", "Olá!")
    assert judge(case(faq_id_esperado=None), details, eq).kind == "auto_correta"
    assert judge(case(), details, eq).kind == "pedido_detalhes_indevido"
    assert judge(case(decisao_esperada="escalar", faq_id_esperado=None), details, eq).kind == (
        "auto_errada"
    )


# ------------------------------------------------------------------ decisão offline


def rec(**kw):
    base = {
        "intent": "duvida_faq",
        "decision": "escalar",
        "reason": "x",
        "reply_kind": "aviso_escalonamento",
        "reply": "",
        "hits": [{"faq_id": "faq-01"}],
        "s1": 0.70,
        "s2": 0.60,
        "generation": {"valido": True, "resposta": "ok", "faq_ids_usados": ["faq-01"]},
        "gate2_passed": True,
        "gate2_reason": None,
    }
    return {**base, **kw}


def test_decide_applies_thresholds_and_gate2():
    assert decide(rec(), 0.65, 0.0, True).decision == "responder"
    assert decide(rec(), 0.75, 0.0, True).reason == "recuperacao:similaridade_baixa"
    assert decide(rec(), 0.65, 0.2, True).reason == "recuperacao:margem_baixa"
    failed = rec(gate2_passed=False, gate2_reason="numero_nao_ancorado")
    assert decide(failed, 0.65, 0.0, True).reason == "ancoragem:numero_nao_ancorado"
    assert decide(failed, 0.65, 0.0, False).decision == "responder"  # experimento sem portão 2
    invalid = rec(generation={"valido": False})
    assert decide(invalid, 0.65, 0.0, False).decision == "escalar"


def test_decide_keeps_non_faq_routes():
    r = rec(intent="pedido_humano", hits=[], reason="pedido_humano")
    out = decide(r, 0.0, 0.0, True)
    assert out.decision == "escalar" and out.reason == "pedido_humano"


# ------------------------------------------------------------------ escolha do limiar


def curve(points):
    return [{"tau": t, "autos": a, "automaticas_erradas": e} for t, a, e in points]


def test_choose_threshold_midpoint_of_zero_error_plateau():
    c = curve(
        [
            (0.50, 10, 2),
            (0.55, 9, 1),
            (0.60, 8, 0),
            (0.65, 8, 0),
            (0.70, 8, 0),
            (0.75, 7, 0),
            (0.80, 5, 0),
        ]
    )
    ch = choose_threshold(c)
    assert ch["tau_lo"] == 0.60 and ch["tau_hi"] == 0.70 and ch["tau_escolhido"] == 0.65
    assert ch["autos_no_plato"] == 8 and not ch["faixa_comeca_no_inicio_da_grade"]
    open_low = choose_threshold(curve([(0.50, 8, 0), (0.55, 8, 0), (0.60, 7, 0)]))
    assert open_low["faixa_comeca_no_inicio_da_grade"] and open_low["tau_escolhido"] == 0.525


def test_choose_threshold_without_zero_error():
    assert choose_threshold(curve([(0.5, 3, 1), (0.6, 2, 1)])) == {"existe_faixa": False}


def test_decide_internal_rule_and_judge():
    r = rec(hits=[{"faq_id": "faq-09"}])
    assert decide(r, -1, 0, True).decision == "responder"
    out = decide(r, -1, 0, True, internal_rule=("faq-09",))
    assert out.decision == "escalar" and out.reason == "regra:top1_faq-09_incidente"

    judged = rec(juiz={"v1": {"passou": False, "motivo": "infiel"}})
    assert decide(judged, -1, 0, True).decision == "responder"  # juiz não pedido
    assert decide(judged, -1, 0, True, judge="v1").reason == "juiz:infiel"
    ok = rec(juiz={"v1": {"passou": True, "motivo": None}})
    assert decide(ok, -1, 0, True, judge="v1").decision == "responder"
    # o juiz só é consultado se a resposta ainda poderia ser enviada
    blocked = rec(gate2_passed=False, gate2_reason="numero_nao_ancorado")
    assert decide(blocked, -1, 0, True, judge="v1").reason == "ancoragem:numero_nao_ancorado"
    with pytest.raises(KeyError):
        decide(rec(), -1, 0, True, judge="v1")
