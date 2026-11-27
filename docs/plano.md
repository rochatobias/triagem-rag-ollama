# Plano do protótipo (Fase 1)

Status: **aprovado no Checkpoint 1, com ajustes** (ver §7). Os números medidos vêm de `eval/resultados/` (ver `docs/ambiente.md`); os demais estão marcados `[ASSUMIDO]`.

## 1. Formato real do FAQ e parser

O formato foi conferido em `input/faq_interno.md`:

- Linha 1: título.
- Linha 2: revisão (`12/2025`) e lista de produtos vigentes.
- Linha 3: em branco.
- Linhas 4–39: **18 pares em linhas alternadas** (pergunta, resposta), **sem linha em branco entre eles**.
- Todas as 18 perguntas terminam em `?` e nenhuma resposta termina em `?`.

Funcionamento do parser (`kb.py`):

- Descarta as 2 linhas de cabeçalho e as linhas vazias, depois emparelha as linhas restantes.
- **Falha com erro explícito** quando o número de pares é diferente de 18, quando uma pergunta não termina em `?` ou quando uma resposta termina em `?`. Uma edição do FAQ que quebre o formato não passa em silêncio.
- O cabeçalho vira metadado do documento (`revisao`, `produtos_vigentes`), não chunk.

Campos de cada chunk:

| Campo | Exemplo | Uso |
|---|---|---|
| `faq_id` | `faq-01` … `faq-18` (ordem do arquivo) | citação, avaliação, trace |
| `pergunta`, `resposta` | texto literal | embedding e prompt |
| `linha_origem` | 4 | rastreabilidade |
| `revisao` | `12/2025` | aviso de defasagem |
| `fatos_numericos` | `{5 min, 30 min}` | portão 2 |

Normalização de `fatos_numericos`:

- Remove o separador de milhar (`3.000` → `3000`).
- Une número e unidade (`24 horas úteis`, `12h` → `12 horas`, `20 MB`, `500 mil`).
- Converte os números por extenso que aparecem no FAQ ("Três causas").
- O normalizador é testado contra **todas** as 18 respostas.

## 2. Pipeline

| # | Estágio | Entrada → saída | Por que é defensável |
|---|---|---|---|
| 1 | Validação | texto bruto → texto normalizado, ou desvio (vazio / longo demais) | Só regras sintáticas, sem julgamento. O log guarda a versão mascarada (e-mail, CPF). |
| 2 | Intenção | texto → `{intencao, justificativa}` via `format` = JSON schema | O LLM lida com paráfrase e gíria. O schema impede saída livre. A acurácia é medida no eval, por rótulo. |
| 3 | Busca | `search_query` → top-k `(faq_id, cos)` em numpy | Com 18 vetores, a busca exata é instantânea e auditável. Um banco vetorial não traria ganho. |
| 4 | Portão 1 (recuperação) | `s1`, `s2` → passa/falha | `s1 ≥ τ_sim` e `s1 − s2 ≥ τ_margem`, com os dois valores **calibrados** (§4). |
| 5 | Geração | trechos delimitados + mensagem como dado → `{resposta, faq_ids_usados, suficiente}` | `temperature 0` com `seed` fixa (reprodutível). O modelo pode dizer que o contexto não basta. `num_ctx` é escolhido pelo prompt medido. |
| 6 | Portão 2 (ancoragem) | saída + trechos → passa/falha | Determinístico: ids citados ⊆ recuperados, `suficiente`, e todo número da resposta ∈ `fatos_numericos` dos trechos citados. |
| 7 | Decisão | portões → `responder` / `escalar` | Responde **só se todos os portões passarem**. Não há pesos inventados. Toda escalação grava portão, motivo, resumo, intenção e candidatos (SQLite). |
| 8 | Trace | tudo acima | Inclui tempos e tokens por estágio, tirados dos campos do Ollama. |

Destino por intenção:

| Intenção | Destino |
|---|---|
| `duvida_faq` | RAG (estágios 3–7) |
| `incidente_critico` | escalar (prioridade) |
| `pedido_humano` | escalar |
| `comercial_financeiro` | escalar |
| `fora_de_escopo` | escalar |
| `saudacao_ou_vazio` | resposta fixa pedindo detalhes |

Regras determinísticas além da validação **só entram se o eval mostrar necessidade**. Cada uma terá o motivo registrado.

## 3. Embeddings e chunking: o que será testado

- **Unidade fixa: 1 entrada = 1 chunk.** As respostas têm de 1 a 3 frases. Dividir mais separaria fatos da pergunta a que pertencem.
- **Prefixos de tarefa.** O model card do `nomic-embed-text-v1.5` (Hugging Face, nomic-ai) diz que o texto "_must_ include a task instruction prefix": `search_document:` para documentos e `search_query:` para consultas. A página do modelo no Ollama não menciona prefixos. Por isso o teste compara as duas formas.

Matriz de experimentos (métricas: hit@1, hit@3, MRR, em **contagens absolutas**):

| Experimento | Variantes |
|---|---|
| Texto embutido | só a pergunta / pergunta + resposta |
| Prefixos | com / sem |
| k | 1, 2, 3 (com impacto medido em `prompt_eval_count` e no `num_ctx`) |
| Portão 2 | com / sem |

A escolha final sai do split de calibração, não deste plano.

## 4. Portão de confiança e calibração

- **Confiança = conjunção de portões.** Portão 1 (recuperação) E portão 2 (ancoragem) E intenção `duvida_faq` E `suficiente`.
- **Execução única, varredura offline.** Cada caso de calibração passa uma vez pelo pipeline, com `s1` e `s2`, intenção e saída da geração gravados. A geração roda mesmo quando o portão 1 reprovaria, para permitir a varredura. A grade `τ_sim × τ_margem` é então varrida offline. A curva "taxa automática × automáticas erradas" vai para `eval/resultados/`.
- **Automática errada.** Decidiu `responder` e ocorreu pelo menos um destes casos: (a) o esperado era `escalar`; (b) `faq_id_esperado ∉ faq_ids_usados`; (c) faltou um item de `deve_conter`; (d) apareceu um item de `nao_deve_conter`. A comparação ignora acentos e caixa e normaliza números.
- **Critério (decidido no Checkpoint 1).** Encontrar a faixa de limiares com **0 automáticas erradas** na calibração e escolher o **ponto médio** dessa faixa, não a borda. A curva completa e a taxa automática resultante são publicadas mesmo que a taxa fique baixa. Depois, validação **uma única vez** no split de teste, reportada sem reajuste.
- **Cache do eval.** As saídas do LLM ficam em cache em disco, com chave = hash(prompt + modelo + digest). A varredura de limiares e portões não reexecuta o modelo. O eval completo só é refeito quando muda o prompt ou o modelo.

## 5. Casos de borda vistos no FAQ

1. **Entradas que se sobrepõem.**
   - faq-04 e faq-05: limites de usuários repetidos.
   - faq-07 e faq-08: prazos de suporte.
   - faq-13 e faq-14: acesso à API e limites.
   - faq-10 e faq-16: exportação após o cancelamento.

   Nesses pares, **a margem top1−top2 é legitimamente pequena**: um `τ_margem` alto escalaria perguntas bem cobertas. Por isso o eval considera acerto citar qualquer uma das entradas equivalentes, e o `faq_id_esperado` poderá aceitar uma lista. Isso será definido com você na Fase 3.
2. **Orientações escritas para o atendente.** Exemplos: "peça ao cliente para conferir o spam", "confirme os três antes de escalar", "não abra chamado duplicado", "colete o arquivo… e escale", "Não prometa data de lançamento". A resposta precisa ser reescrita para o cliente, sem vazar instruções internas. A causa "suspenso por falta de pagamento" (faq-03) deve ser apresentada como possibilidade, nunca como diagnóstico da conta.
3. **Incidente crítico.**
   - faq-08 diz que incidentes que derrubam o serviço "não seguem essa fila".
   - faq-09 manda consultar a página de status, **mas o FAQ não traz a URL**. O sistema não pode inventar link.
   - Proposta: `incidente_critico` → escalar com prioridade.
4. **Encaminhamentos embutidos.** Importação acima de 20 MB vai para a Consultoria. Faturas com mais de 24 meses vão para o financeiro. Limites de API maiores são "negociados comercialmente". Nesses casos o sistema responde a parte coberta e não promete a parte encaminhada.
5. **Cobertura parcial.**
   - Multa de cancelamento: o FAQ só fala dos **planos mensais** e não diz nada do anual.
   - Exportação acima de 500 mil registros: "algumas horas", sem número.
   - Downgrade bloqueado por limite de usuários.
   - "Consultoria" é citada, mas nunca explicada.
6. **Fora da base.** Preço, reembolso, contrato/jurídico, LGPD, SSO/2FA, data de app nativo e integração com ferramentas específicas (Slack, Salesforce etc.).
7. **Defasagem.** O FAQ foi revisado em 12/2025 e a avaliação acontece em 11/2026. O risco fica no documento técnico e no README.

## 6. Riscos e perguntas em aberto

**Latência em CPU (medida, ver `docs/ambiente.md`).**

| Medida | Valor |
|---|---|
| Geração | ~6.5 tokens/s quente |
| Carga fria | 6.3 s |
| Embedding quente | ~0.05 s |

Cada mensagem `duvida_faq` faz 2 chamadas ao LLM (intenção + geração). Estimativa, **a medir**: se a resposta tiver ~150 tokens, só a geração leva ~23 s; somadas a intenção e a avaliação do prompt, o total deve passar de 30 s por mensagem. **Ainda não troquei de modelo.**

Alternativas para você decidir:

| Opção | Ganho | Custo / risco |
|---|---|---|
| a) Manter `llama3.1:8b` em tudo e limitar `num_predict` e o tamanho da resposta | Simples e alinhado ao briefing. Triagem de ticket é assíncrona (o SLA do e-mail é de 24 h úteis). | Demo lenta (dezenas de segundos). |
| b) Modelo menor **só na intenção** (`llama3.2:3b`, 2.0 GB, ou `qwen2.5:3b`, 1.9 GB; tags conferidas no registry, nada baixado) | Corta parte da latência. | Mais RAM: precisa caber junto com o 8B (hoje a folga é de ~4 GiB). A acurácia de intenção precisa ser medida. |
| c) Backend Vulkan na iGPU Intel (a imagem do Ollama já traz Vulkan; precisa passar `/dev/dri`) | Ganho possível. | **Desconhecido até medir.** Aumenta a complexidade do compose. |
| d) Trocar o modelo inteiro por um 3B | Mais rápido. | Mais risco de alucinação e de erro de formato. Exigiria refazer a calibração. |

**Minha recomendação:** a), medindo a latência real na Fase 2. Se ela for inviável, testo c) **antes** de b). É o único caminho que mantém um modelo só.

**Outros riscos:**

- **RAM.** O 8B carregado ocupa ~5.6 GB. A folga é de ~4 GiB com o VS Code e o navegador abertos.
- **`num_ctx`.** Hoje uso 4096 `[ASSUMIDO]`, que é o padrão documentado do Ollama. Depois ele vira o menor valor que cobre o `prompt_eval_count` máximo medido com k=3, mais `num_predict` e uma folga.
- **Prompt injection.** A mensagem do cliente vai delimitada e é tratada como dado. O schema de saída restringe a resposta, e o portão 2 barra números não ancorados. A eficácia será medida com casos dedicados.
- **Avaliação pequena e sintética.** n ≈ 90, com ~36 casos de teste. As contagens absolutas serão reportadas, e o README avisa da limitação.

## 7. Decisões do Checkpoint 1

1. **Latência:** opção a). O `llama3.1:8b` fica para tudo.
   - **Medição na Fase 2:** perguntas distintas entre si (sem cache), com leitura do prompt e geração separadas, p50/p95, a frio e a quente.
   - **Teto de saída:**
     - classificação: só o JSON curto;
     - resposta: teto definido pelo maior caso real medido.
   - **Uma passada só no modelo** para os escalonamentos que não chegam à geração. Isso também é medido.
   - **Se a latência for inviável:** volto ao checkpoint com os números. Vulkan/iGPU, no máximo, uma tentativa curta.
   - **3B:** uma rodada de referência só depois do Checkpoint 3, sem trocar de modelo.
2. **`incidente_critico` → escalar sempre.**
   - Ao cliente: pedido fixo de horário, mensagem de erro exata e navegador. Sem citar a página de status e sem prometer prazo.
   - Ao atendente: "conferir a página de status antes de abrir chamado duplicado".
   - O dataset mantém casos de fronteira: "não consigo entrar" (não crítico) vs. "fora do ar para todos" (crítico).
3. **`pedido_humano` → escalar sempre**, sem passar pelos portões.
4. **Limiar:** ponto médio da faixa de erro zero (ver §4).
5. **Equivalências:**
   - Grupos fixados em `eval/equivalencias.json` **antes** de qualquer experimento, só com entradas que contêm o fato exigido.
   - Métricas: hit@1 estrito e relaxado.
   - A correção da resposta continua decidida por `deve_conter`/`nao_deve_conter`.

## 8. Decisões do Checkpoint 3 (fixadas antes da rodada de comparação)

- **Regra de roteamento:** se a entrada mais similar for a faq-09, a mensagem é escalada como incidente crítico. A faq-09 é orientação ao atendente (manda consultar a página de status, mas não traz a URL), e escalar incidentes sempre foi decisão do Checkpoint 1. Configurável em `escalate_if_top1`.
- **Checagem por frases de insuficiência ("não há informações"): não implementada.** Se o juiz não resolver esses casos, eles entram como limitação.
- **Juiz LLM de fidelidade e completude (portão 3): experimento limitado.**
  - No máximo 2 versões de prompt. **Resultado:** a v1 foi reprovada (bloqueou 23 a 29 corretas) e o código foi removido; números em `eval/resultados/juiz_v1_resumo.json`.
  - **Critério de sucesso, fixado antes de rodar:** medido na calibração, sem limiar de similaridade, com o portão 2 e a regra ligados. O juiz precisa **remover pelo menos 1 resposta automática errada** e **bloquear no máximo 4 respostas automáticas corretas**.
  - De onde vem o 4: hoje, com k=3 e sem limiar, sobram 4 automáticas erradas. O teto de 4 corretas bloqueadas equivale a no máximo 1 resposta correta perdida por erro existente, ~13% das ~30 respostas corretas com conteúdo do FAQ. Para comparar, o limiar de similaridade que zerava esses erros bloqueava 27.
  - Se não atingir o critério, o juiz não entra, e o resultado é reportado.
  - A latência extra é medida a quente (p50/p95) e a frio (n=3).
- **Escolha de k, juiz e limiar (critério definido antes de rodar):**
  - Vence a combinação (k ∈ {1, 3}, com ou sem juiz) com a **faixa de erro zero mais larga**.
  - Empate → menor k. Segundo desempate → maior taxa de resposta automática.
  - O limiar é o ponto médio da faixa. A grade de τ vai de 0,00 a 0,95, com passo 0,0025.
  - Todas as combinações são mostradas.
- **Teste:** uma única rodada, só com a configuração final aprovada. Sem reajuste.
