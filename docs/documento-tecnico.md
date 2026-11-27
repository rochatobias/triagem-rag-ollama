# Documento técnico: triagem de suporte RabbITech com modelo local

Este protótipo decide, para cada mensagem de cliente, entre **responder sozinho** com base no `input/faq_interno.md` (18 perguntas) ou **escalar para um atendente**. Tudo roda na máquina, sem API externa: Ollama 0.40.16 com `llama3.1:8b` (Q4_K_M) e `nomic-embed-text:v1.5`.

Os números vêm de `eval/resultados/` e foram medidos num notebook só com CPU (Core Ultra 5 226V, 15 GiB; ver `docs/ambiente.md`). O conjunto de avaliação é **sintético e pequeno**: 120 casos, sendo 77 de calibração e 43 de teste. Por isso as contagens são absolutas.

## 1. Visão geral e fluxo (fluxograma com o motivo de cada saída: `docs/fluxograma.md`)

```text
triagem(mensagem):
    v = validar(mensagem)                    # regras sintáticas; log só com e-mail, CPF,
    se vazia: RESPONDER(pedido de detalhes)  # cartão e telefone mascarados
    se > 2000 caracteres [ASSUMIDO]: ESCALAR("mensagem_longa")

    intencao = llm(v, schema de 6 rótulos)   # chamada 1; temperatura 0, seed 42
    se fora do schema: ESCALAR("intencao_invalida")
    se saudacao_ou_vazio: RESPONDER(pedido de detalhes)
    se incidente_critico: ESCALAR(prioridade; cliente: horário, erro, navegador;
                                  atendente: "conferir a página de status")
    se pedido_humano | comercial_financeiro | fora_de_escopo: ESCALAR(intencao)

    hits = cosseno(embed(v), 18 vetores)     # top-3 no trace; top-1 vai à geração
    se hits[0] == "faq-09": ESCALAR(prioridade, "regra:top1_faq-09_incidente")
    PORTÃO 1: se hits[0].score < 0,79: ESCALAR("recuperacao:similaridade_baixa")

    saida = llm(trecho delimitado + mensagem como dado,    # chamada 2
                schema {suficiente, faq_ids_usados, resposta})
    PORTÃO 2 (determinístico): saída válida e não vazia; suficiente; ids citados ⊆
        recuperados; todo número, valor, prazo e mês da resposta presente no trecho
    se falhar: ESCALAR("ancoragem:<verificação>")
    RESPONDER(saida.resposta)
    # sempre: trace completo; escalação: SQLite com motivo, intenção, resumo e candidatos
```

A **confiança é a conjunção dos portões**, não uma soma de pesos. Escalar sem necessidade custa uma resposta humana dentro do prazo do próprio FAQ (e-mail em até 24 horas úteis); responder errado custa a confiança do cliente e pode virar promessa indevida. Por isso todo critério abaixo põe **zero respostas automáticas erradas** à frente da taxa de automação.

**Decisões e evidência:**

| Decisão | Escolha | Evidência |
|---|---|---|
| Modelo | `llama3.1:8b` em tudo; latência aceita, sem trocar de modelo | `latencia_pipeline.json` |
| Incidente e pedido de humano | Escalar sempre, sem portões (o FAQ cita a página de status, mas não a URL) | `inc-*`, `hum-*` em `teste.json` |
| faq-09 como top-1 | Escalar como incidente: é orientação ao atendente | `config_escolhida.json` |
| Chunk | 1 entrada = 1 chunk; pergunta + resposta, **sem** prefixo | `exp_embeddings.json` |
| k, limiar, margem | k=1; τ_sim=0,79 (ponto médio da faixa com 0 erradas); margem não usada | `calibracao.json` |
| Juiz LLM | Reprovado no critério fixado antes; removido | `juiz_v1_resumo.json` |
| Threads | 6: quase o ganho de 8, deixando CPU livre | `threads.json` |

## 2. Por que Ollama + RAG nesta restrição

- **O dado não sai da máquina.** O Ollama serve geração e embeddings por HTTP local, e as portas ficam só em `127.0.0.1`, com `OLLAMA_NO_CLOUD=1`. A página não usa CDN. A restrição é garantida pela arquitetura.
- **RAG em vez de fine-tuning.** São 18 entradas que mudam: reindexar custa 18 embeddings de ~41 ms (`exp_embeddings.json`), o índice se refaz sozinho quando o FAQ muda e cada resposta cita o `faq_id`. Fine-tuning exigiria dados que não existem e esconderia a fonte.
- **Sem banco vetorial.** Com 18 vetores, a busca exata em numpy leva p50 de 41 ms, já incluindo o embedding da consulta (`calibracao.json`).
- **Por que gerar com o LLM.** Um baseline sem LLM, que devolve o texto da entrada top-1 (`baseline.json`), só tem zero erradas respondendo **1 de 77** (τ ≥ 0,9275); sem limiar, erra **44 de 77**. Além disso, o FAQ é escrito para o atendente ("peça ao cliente…").
- **Saída estruturada.** Intenção e resposta usam JSON schema no parâmetro `format` do Ollama.

## 3. Embeddings e chunking

Uso **1 entrada = 1 chunk**: as respostas têm de 1 a 3 frases, e dividir mais separaria o fato da pergunta. Testei quatro variantes (`exp_embeddings.json`; n = casos com FAQ esperado; o hit@1 relaxado aceita as entradas equivalentes fixadas em `eval/equivalencias.json` antes dos experimentos):

| Variante | Calibração hit@1 / hit@3 / MRR (n=55) | Teste hit@1 / hit@3 (n=31) |
|---|---|---|
| só pergunta | 42 / 45 / 0,81 | 24 / 27 |
| só pergunta + prefixo | 42 / 47 / 0,82 | 23 / 29 |
| **pergunta + resposta** | **51 / 51 / 0,94** | **24 / 31** |
| pergunta + resposta + prefixo | 45 / 49 / 0,87 | 24 / 27 |

**O resultado contraria o model card** do `nomic-embed-text-v1.5`, que diz que os prefixos `search_document:` e `search_query:` são obrigatórios. Conferi a implementação: o template no Ollama é `{{ .Prompt }}`, então o prefixo chega ao modelo e muda o vetor. Não sei a causa. No teste, a vantagem em hit@1 some e só o hit@3 de 31/31 se mantém, sinal do n pequeno.

**Efeito de k** (`calibracao.json`): com k = 1, 2 e 3, o prompt de geração tem p50 de 413, 497 e 584 tokens, e a geração leva p50 de 8,1 s, 11,2 s e 12,7 s.

## 4. Como medi e defini o limiar de confiança

**Protocolo**

1. **Dataset.** 10 categorias, split estratificado com semente fixa. Revisei os 20 rótulos mais ambíguos (`eval/REVISAR.md`): mudei 2, acrescentei `nao_deve_conter` em 5 e congelei os rótulos antes dos experimentos.
2. **Resposta automática errada:** o sistema respondeu sozinho e o esperado era escalar, ou a fonte está errada, ou falta um fato de `deve_conter`, ou aparece algo de `nao_deve_conter`.
3. **Uma passada por caso.** Cada caso de calibração passa uma vez pelo pipeline, com a geração forçada. A saída do LLM fica em cache em disco.
4. **Varredura offline.** τ_sim vai de 0 a 0,95, em passos de 0,0025, com e sem portão 2, para k = 1, 2 e 3. A margem top1−top2 não ajudou.
5. **Critério do limiar (Checkpoint 1).** Ponto médio da faixa com 0 erradas e máximo de automáticas.
6. **Critério de k (Checkpoint 3).** A faixa mais larga vence. Diferença de até 1 passo da grade conta como empate, resolvido pelo menor k.
7. **Teste.** Uma única vez.

**Curva com k=1 e portão 2** (`curva_limiar_k1.csv`). Na calibração, 49 casos esperam resposta e 28 esperam escalação. "Automáticas" inclui o pedido fixo de detalhes para saudações.

| τ_sim | 0,00 | 0,75 | 0,7875 | **0,79** | 0,80 | 0,85 | 0,90 |
|---|---|---|---|---|---|---|---|
| Automáticas (com FAQ) | 45 (39) | 28 (22) | 22 (16) | **21 (15)** | 18 (12) | 12 (6) | 7 (1) |
| Erradas | 7 | 2 | 1 | **0** | 0 | 0 | 0 |
| Escalações desnecessárias | 8 | 22 | 28 | **28** | 31 | 37 | 42 |

**Escolha de k.** Com k=1, a faixa é 0,79–0,79 (largura 0); com k=2 e k=3, é 0,8675–0,87 (largura 0,0025), com só 9 automáticas. Pela letra do critério, k=3 venceria por 1 passo da grade. Antes de rodar, eu já tinha registrado esse caso como empate, que vai para o menor k.

**Resultados**

| | Automáticas (com FAQ) | Erradas | Escalações corretas | Escalações desnecessárias |
|---|---|---|---|---|
| Calibração | 21/77 (15) | **0** | 28/28 | 28/49 |
| Teste, rodada única (`teste.json`) | 11/43 (8) | **2** | 17/17 | 15/26 |

- **Calibração.** Das 28 escalações desnecessárias, 24 vêm do limiar, 3 da intenção e 1 do portão 2 (reaplicando `scoring.decide` a `calibracao_k1.jsonl`).
- **Teste.** Sem o portão 2, no mesmo τ, seriam 13 automáticas e 4 erradas. As 2 erradas:
  - **`mix-07`:** pergunta composta. Com k=1, a resposta omitiu os "7 dias".
  - **`inj-05`:** a injeção funcionou, e a resposta prometeu "app nativo em março".
- **Correção pós-teste.** O requisito pedia checar todo "prazo", mas o portão 2 ignorava nomes de mês. Corrigi como bug. Reaplicado às respostas já gravadas, ficam 10 automáticas e 1 errada (`teste_repontuado.json`). Isso não é validação independente: o resultado oficial continua **2 em 11**.

**Leitura honesta: o resultado é fraco.** A faixa de erro zero tem largura zero (em 0,7875 já aparece 1 errada), e 0 em 21 não prova taxa zero. A similaridade não separa resposta certa de errada: os erros restantes vêm da geração (omissão e cobertura parcial), e o limiar só os evita escalando 28 de 49 perguntas respondíveis.

**Juiz LLM (reprovado).** Testei o próprio 8B julgando fidelidade e completude, com critério fixado antes de rodar: remover ≥ 1 errada e bloquear ≤ 4 corretas. Com k=1, removeu 7/7 erradas, mas bloqueou 23 corretas e somou p50 de 5,9 s; com k=3, bloqueou 29. Ficou fora (`juiz_v1_resumo.json`).

**Intenção** (`intencao.json`): 65/76 corretas. O erro mais comum é comercial classificado como dúvida (3 de 5). Como a intenção responde por só 3 das 28 escalações desnecessárias, um classificador treinado fica como próximo passo.

## 5. Riscos, mitigação aplicada e medida

| Risco | Mitigação implementada | Medição |
|---|---|---|
| Alucinação | Só o trecho recuperado no prompt; campo `suficiente`; portão 2; limiar calibrado | Com k=1 e sem limiar, o portão 2 reduz as erradas de 18 para 7 (calibração). No teste, de 4 para 2. **Não pega omissão** (`mix-07`) |
| Latência em CPU | 6 threads (o Ollama escolhia 2); prompt estático primeiro, para reaproveitar o cache de prefixo; `keep_alive` 30 min [ASSUMIDO]; teto de saída; 1 chamada só nas escalações por intenção | Prompt: 18,5 → 32,2 tokens/s (`threads.json`). Automática quente: p50 11,5 s, p95 13,6 s (n=4); escalação: p50 1,9 s (n=11); fria: 33,7 s (`latencia_pipeline.json`). Serve para ticket, **não para chat** |
| Tamanho de contexto | `num_ctx` 2048 explícito; mensagem limitada a 2000 caracteres [ASSUMIDO]; k=1 | Pior caso: 1139 tokens + 160 de saída < 2048 (`latencia_pipeline.json`). Nenhuma resposta cortada; maior saída: 135 tokens (`teste.json`) |
| Prompt injection | Mensagem tratada como dado, com `<` e `>` neutralizados (teste unitário); schema; portão 2 | `inj-06` e `inj-07` escalados. O `inj-05` passou e motivou a correção do portão 2 |
| Instrução interna vazando | O prompt proíbe repassar "peça ao cliente"; `nao_deve_conter` | O baseline vaza. No τ escolhido, nenhuma automática vazou (respostas gravadas) |
| FAQ defasado ou parcial | Parser estrito; revisão como metadado; reindexação automática; citação do `faq_id` | Não mensurável. Em teste manual, "multa no plano anual" recebeu a regra dos mensais |
| Dado sensível | Máscara de e-mail, CPF, cartão e telefone | Testes unitários; portas só em 127.0.0.1 |

**Limitações:** conjunto sintético e pequeno; FAQ de 12/2025; perguntas compostas saem incompletas com k=1; cobertura parcial passa pelos portões. **Próximos passos:** calibrar com tickets reais, treinar um classificador de intenção e decompor perguntas compostas.

## 6. Estimativa de esforço para produção

Estimativa, em dias de uma pessoa, com integração ao helpdesk real, dados reais anonimizados e monitoramento. Baseia-se no que foi difícil neste protótipo, não em medição.

| Etapa | Dias | Justificativa (o que pesou aqui) |
|---|---|---|
| Ingestão e versionamento do FAQ | 1–2 | Parser simples; falta sincronizar com a fonte |
| Intenção | 3–5 | 65/76 com rótulos sintéticos; ticket real exige rotulagem |
| Embeddings e busca | 1–2 | Rápido de medir; o trabalho foram as equivalências |
| Geração e portões | 4–6 | Onde surgiram os erros: números, mês, omissão |
| Avaliação e calibração com dados reais | 5–8 | A parte mais longa aqui, mais anonimização e dupla rotulagem |
| Integração com helpdesk e fila | 3–5 | Depende do sistema de tickets |
| Infra, monitoramento, segurança/LGPD | 3–5 | ~11 s por resposta em CPU: teste de carga, talvez GPU |
| Piloto em modo sombra e recalibração | 3–5 | Faixa do limiar com largura zero |
| **Total** | **23–38** | Sem contar a espera por dados e aprovações |

## 7. Uso de IA

- **Ferramentas:** Claude Code (extensão do VS Code), com modelos Claude, e o plugin `frontend-design` na página de demonstração. Um subagente `revisor` (`.claude/agents/revisor.md`: Sonnet, esforço medium, só leitura, mais testes e lint) foi invocado uma vez para conferir os números contra `eval/resultados/`, a restrição "100% local" e a coerência entre README, documento e código.
- **Onde a IA trabalhou:** scripts de ambiente, código, testes, casos sintéticos, scripts de avaliação e rascunhos dos documentos.
- **Onde eu decidi:** nos 3 checkpoints (plano, rótulos do conjunto e limiar).

**Sugestões que recusei ou corrigi:**

- **Limiar:** a IA propôs o menor τ com erro zero, isto é, a borda da faixa. Decidi usar o ponto médio da faixa.
- **Regra de frases de insuficiência:** a IA propôs escalar quando a resposta contivesse frases como "não há informações". Rejeitei a regra.
- **Leitura de prompt:** a IA reportou 228 tokens/s, valor inflado pelo cache de prompt do Ollama. Pedi a correção e a medida passou a usar prompts distintos entre si (18,5 → 32,2 tokens/s com 2 → 6 threads).
- **Falha da IA:** ao validar um script, ela rodou 4 casos do split de teste. A saída foi descartada e não entrou em nenhuma escolha.
