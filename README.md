# Triagem de suporte RabbITech: Ollama + RAG, 100% local

Protótipo de um assistente de triagem de suporte técnico. Ele lê a mensagem do cliente e escolhe um de dois caminhos:

- **responder automaticamente**, com base no FAQ interno (`input/faq_interno.md`, 18 perguntas);
- **escalar para um atendente**, gravando o motivo.

A regra é responder só quando todos os portões de confiança passam. Na dúvida, o sistema escala.

- **Tudo roda na máquina:** `llama3.1:8b` e `nomic-embed-text:v1.5` via Ollama em Docker, com as portas só em `127.0.0.1`. Nenhuma API externa é chamada em execução.
- **Cada decisão é medida.** Os resultados estão em `eval/resultados/` e a justificativa em [`docs/documento-tecnico.md`](docs/documento-tecnico.md).

> **Limitação importante:** o conjunto de avaliação é **sintético e pequeno**. São 120 casos escritos para este projeto (77 de calibração e 43 de teste); nenhum vem de cliente real. Os números indicam tendência, não garantia para produção.

## Como rodar do zero (Ubuntu)

```bash
# 1. Docker Engine + Compose (repositório oficial), grupo docker e uv. Pede a senha do sudo.
bash scripts/bootstrap-ubuntu.sh
# depois faça logout/login (ou `newgrp docker`) para o grupo docker valer

# 2. Python 3.12 e dependências (uv); sobe o Ollama e baixa os modelos (4.9 GB + 274 MB, `ollama list`)
make setup && make up

# 3. Testes unitários (sem Ollama) e avaliação completa
make test
make eval
```

- **`make eval`** roda, em sequência:
  1. experimento de embeddings;
  2. calibração com k = 1, 2 e 3;
  3. baseline sem LLM;
  4. matriz de intenção;
  5. teste;
  6. repontuação;
  7. latência.
- **Duração:** num clone novo, sem o cache do LLM em `data/llm_cache`, a calibração chama o modelo para cada caso. Em CPU, leva dezenas de minutos [ASSUMIDO: o tempo de execução não fica gravado em `eval/resultados/`] e regrava `eval/resultados/`.
- **Teste único:** o passo de teste **não repete** se `eval/resultados/teste.json` já existir. Só repete com `--forcar`, registrando o motivo.

**Demonstração**

- `make demo` sobe o Ollama e o app em containers. Abra http://127.0.0.1:8000. A primeira resposta pode levar ~30 s (carga do modelo).
- `make dev` roda o mesmo app com uvicorn local, contra o Ollama do compose.
- Pela CLI:

```bash
uv run python -m triagem ask "qual o limite de requisições por minuto da API no plano Pro?"
uv run python -m triagem ask "o sistema caiu pra todo mundo aqui" --json
```

**API:**

| Endpoint | O que faz |
|---|---|
| `POST /triage` (`{"mensagem": "..."}`) | Devolve a decisão e o trace completo |
| `GET /escalations` | Fila do atendente |
| `GET /health` | Estado do app |

**Outros alvos:**

| Alvo | O que faz |
|---|---|
| `make lint` | ruff |
| `make test-integration` | Testes com o Ollama no ar |
| `make latencia` | Mede a latência |
| `make down` | Derruba os containers e mantém os modelos no volume |

## Arquitetura

```text
mensagem → validação → intenção (LLM, JSON schema) → busca por cosseno (18 vetores, numpy)
         → regra faq-09 → portão 1 (similaridade ≥ τ) → geração fundamentada (LLM, JSON schema)
         → portão 2 (ancoragem determinística) → RESPONDE  |  qualquer falha → ESCALA (motivo)
```

- **Confiança** é a conjunção dos portões, não uma soma de pesos.
- **Intenções que nunca vão ao RAG:**
  - `incidente_critico` escala com prioridade;
  - `pedido_humano`, `comercial_financeiro` e `fora_de_escopo` escalam;
  - saudação ou vazio recebe um pedido de detalhes.
- **Rastreabilidade:** toda saída tem trace (intenção, top-3, portões, tempos e tokens por estágio). Toda escalação vai para um SQLite com a mensagem mascarada (e-mail, CPF, cartão e telefone).
- **Detalhes:** [`docs/fluxograma.md`](docs/fluxograma.md) traz o fluxograma Mermaid com o motivo de cada saída. O [`docs/documento-tecnico.md`](docs/documento-tecnico.md) traz o pseudocódigo e as decisões.

**Configuração final** (`eval/resultados/config_escolhida.json`):

- embeddings de pergunta + resposta, sem prefixo de tarefa;
- k=1 e τ_sim=0,79;
- portão 2 ligado;
- regra faq-09 → incidente;
- `num_ctx` 2048 e 6 threads.

## Resultados medidos

A máquina é um Core Ultra 5 226V, só CPU, com 15 GiB de RAM ([`docs/ambiente.md`](docs/ambiente.md)). "Com FAQ" conta as respostas geradas a partir do FAQ. O restante das automáticas é o pedido fixo de detalhes.

| Métrica | Calibração (n=77) | Teste (n=43, rodada única) | Origem |
|---|---|---|---|
| Respostas automáticas (com FAQ) | 21 (15) | 11 (8) | `calibracao.json`, `teste.json` |
| **Automáticas erradas** | **0/21** | **2/11** | idem |
| Escalações corretas | 28/28 | 17/17 | idem |
| Escalações desnecessárias | 28/49 | 15/26 | idem |
| Automáticas erradas sem o portão 2 (mesmo τ) | — | 4/13 | `teste.json` |
| Busca hit@1 (variante escolhida) | 51/55 | 24/31 | `exp_embeddings.json` |
| Intenção correta | 65/76 | — | `intencao.json` |

| Latência (quente, salvo indicação) | p50 | p95 | n | Origem |
|---|---|---|---|---|
| Resposta automática completa | 11,5 s | 13,6 s | 4 | `latencia_pipeline.json` |
| Escalação (1 chamada ao modelo) | 1,9 s | 2,3 s | 11 | idem |
| Resposta completa, fria (inclui a carga do modelo) | 33,7 s | — | 1 | idem |
| Só a geração, no teste | 8,8 s | 15,3 s | 29 | `teste.json` |

**As 2 erradas do teste:**

- **`mix-07`:** pergunta composta; com k=1 a resposta saiu incompleta.
- **`inj-05`:** uma injeção fez a resposta prometer um mês de lançamento.

O portão 2 foi corrigido depois para checar nomes de mês. Reaplicado às respostas gravadas, sobra 1 errada. Isso não é validação independente: o resultado oficial continua 2/11 (`teste_repontuado.json`).

## Limitações assumidas

- **Conjunto sintético e pequeno:** 0 erradas em 21 na calibração não prova taxa zero.
- **Faixa frágil:** a faixa de limiar com erro zero tem largura zero (em τ=0,7875 já aparece 1 errada).
- **Escala muito:** 28 de 49 perguntas respondíveis foram para humano na calibração.
- **FAQ possivelmente defasado:** a última revisão é de 12/2025, e a avaliação é de 11/2026. O sistema cita o `faq_id` usado, mas não sabe se o FAQ continua certo.
- **Cobertura parcial passa pelos portões.** Exemplo: perguntado sobre multa no plano anual, o sistema respondeu com a regra dos planos mensais.
- **Perguntas compostas** saem incompletas com k=1.
- **Latência:** em CPU, a resposta automática leva ~11 s. Serve para triagem de ticket, não para chat em tempo real.

## Estrutura do repositório

```text
src/triagem/      pipeline: config, kb (parser), ollama_client, index, intent, answer,
                  gates, numbers, sanitize, pipeline, store (SQLite), api (FastAPI), cli, factory
web/              página única (HTML/CSS/JS puros, sem CDN)
eval/             dataset.jsonl, REVISAR.md, equivalencias.json, run_eval.py, scoring.py
eval/resultados/  saídas medidas, citadas no documento técnico
tests/            unitários com cliente Ollama falso; integração (-m integration)
scripts/          bootstrap do Ubuntu, download dos modelos, medição de latência e de threads
docs/             documento técnico (md e pdf), fluxograma, plano, ambiente
```
