# Fluxograma do pipeline

Configuração final: k=1, τ_sim=0,79, portão 2 ligado, regra faq-09 (`eval/resultados/config_escolhida.json`). Os códigos de motivo (`motivo: ...`) aparecem exatamente assim no trace, na fila do atendente e na tela.

```mermaid
flowchart TD
    A["Mensagem do cliente"] --> B{"1. Validação<br/>regras sintáticas"}
    B -->|"vazia"| R0["RESPONDE com pedido de detalhes<br/>motivo: mensagem_vazia"]
    B -->|"mais de 2000 caracteres"| E0["ESCALA<br/>motivo: mensagem_longa"]
    B -->|"ok; log só com e-mail, CPF,<br/>cartão e telefone mascarados"| C{"2. Intenção<br/>llama3.1:8b, JSON schema<br/>6 rótulos"}

    C -->|"saudacao_ou_vazio"| R1["RESPONDE com pedido de detalhes<br/>motivo: saudacao_ou_vazio"]
    C -->|"incidente_critico"| E1["ESCALA com PRIORIDADE<br/>motivo: incidente_critico<br/>cliente: pede horário, erro exato e navegador<br/>atendente: conferir a página de status"]
    C -->|"pedido_humano"| E2["ESCALA<br/>motivo: pedido_humano"]
    C -->|"comercial_financeiro"| E3["ESCALA<br/>motivo: comercial_financeiro"]
    C -->|"fora_de_escopo"| E4["ESCALA<br/>motivo: fora_de_escopo"]
    C -->|"JSON fora do schema"| E5["ESCALA<br/>motivo: intencao_invalida"]
    C -->|"duvida_faq"| D["3. Busca por cosseno<br/>nomic-embed-text, 18 entradas<br/>top-3 no trace"]

    D --> F{"top-1 é a faq-09?<br/>orientação interna sobre incidente"}
    F -->|"sim"| E6["ESCALA com PRIORIDADE<br/>motivo: regra:top1_faq-09_incidente"]
    F -->|"não"| G{"4. Portão 1: recuperação<br/>s1 ≥ τ_sim = 0,79?"}
    G -->|"não"| E7["ESCALA<br/>motivo: recuperacao:similaridade_baixa"]
    G -->|"sim"| H["5. Geração fundamentada, 2ª chamada ao LLM<br/>só o trecho top-1 entre delimitadores<br/>mensagem do cliente tratada como dado<br/>saída: suficiente, faq_ids_usados, resposta"]

    H --> I{"6. Portão 2: ancoragem<br/>verificações determinísticas"}
    I -->|"falhou uma verificação"| E8["ESCALA<br/>motivo: ancoragem:saida_invalida, resposta_vazia,<br/>contexto_insuficiente, sem_citacao,<br/>citacao_nao_recuperada, numero_nao_ancorado<br/>ou prazo_nao_ancorado"]
    I -->|"todas passaram"| R2["7. RESPONDE automaticamente<br/>motivo: todos_portoes_ok"]

    E0 & E1 & E2 & E3 & E4 & E5 & E6 & E7 & E8 --> Q[("Fila do atendente (SQLite)<br/>motivo, intenção, resumo mascarado,<br/>trechos candidatos")]

    classDef auto fill:#e1efe6,stroke:#2f7a4c,color:#1f5a36
    classDef esc fill:#f6ead6,stroke:#9a5b00,color:#6e4100,stroke-dasharray:4 3
    class R0,R1,R2 auto
    class E0,E1,E2,E3,E4,E5,E6,E7,E8 esc
```

Como ler:

- **Confiança** é a conjunção dos portões. A resposta automática com conteúdo do FAQ (R2) só sai se a intenção for `duvida_faq`, o top-1 não for a faq-09 e os portões 1 e 2 passarem.
- **Portão 2**, verificação por verificação:
  - a saída segue o schema e a resposta não está vazia;
  - o modelo declarou `suficiente = true`;
  - os ids citados estão entre os recuperados;
  - todo número, valor, prazo e nome de mês da resposta aparece no trecho citado.
- **Motivos que não aparecem na configuração final:** `gates.py` ainda define `recuperacao:margem_baixa` (com `tau_margin` = 0, nunca dispara) e `recuperacao:sem_resultados` (índice vazio; o parser exige 18 entradas).
- **Chamadas ao modelo:** escalações por intenção fazem 1 chamada ao LLM. Uma resposta automática faz 2 (intenção e geração) e mais 1 embedding.
- **Trace:** toda saída devolve intenção, top-3 com scores, resultado de cada portão, decisão, motivo e tempos e tokens por estágio (`POST /triage`).
