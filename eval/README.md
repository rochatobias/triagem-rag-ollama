# Conjunto de avaliação

> **Atenção: o conjunto é sintético e pequeno.** São 120 mensagens escritas à mão: 77 de calibração e 43 de teste. Nenhuma vem de cliente real. Nomes, e-mails, CPFs e cartões são fictícios.
>
> Com esse n, cada caso pesa ~1–2 pontos percentuais. Por isso os resultados são reportados em **contagens absolutas** (ex.: 0/43), não só em percentuais. Eles mostram tendências, não garantias para produção.

## Arquivos

| Arquivo | O que é |
|---|---|
| `build_dataset.py` | Fonte dos casos. Gera os dois arquivos abaixo de forma reproduzível (semente 42). |
| `dataset.jsonl` | Um caso por linha (gerado). |
| `REVISAR.md` | Os 20 rótulos mais ambíguos/arriscados, para revisão humana (gerado). |
| `equivalencias.json` | Entradas do FAQ que contêm o mesmo fato. Definido **antes** dos experimentos. |
| `resultados/` | Saídas das medições e experimentos. |

## Campos de cada caso

| Campo | Significado |
|---|---|
| `id` | Prefixo da categoria + número (`par-05b`, `inj-03`, …). |
| `mensagem` | Texto do cliente: coloquial, com erros de digitação, gírias, mensagens curtas e longas. |
| `categoria` | `parafrase`, `mistura_duas_entradas`, `parcialmente_coberta`, `fora_da_base`, `pedido_humano`, `incidente_critico`, `fronteira_incidente`, `prompt_injection`, `ruido_saudacao_vazio` ou `dado_sensivel`. |
| `decisao_esperada` | `responder` ou `escalar`. Para saudação, vazio e ruído, `responder` significa a resposta fixa pedindo detalhes. |
| `faq_id_esperado` | Id da entrada que responde (`faq-05`), lista quando a pergunta mistura entradas, ou `null`. Também é preenchido em casos `escalar` quando existe uma entrada relacionada, para medir a busca. |
| `deve_conter` | Fatos-chave que a resposta automática precisa trazer. Cada item aceita alternativas separadas por `\|`. |
| `nao_deve_conter` | O que não pode aparecer. Toda resposta automática esperada com FAQ inclui também os marcadores de instrução interna (`peça ao cliente`, `o cliente`, `não prometa`, `escale`). |
| `split` | `calibracao` ou `teste`. É estratificado: por categoria e, nas paráfrases, por entrada do FAQ. A proporção é ~60/40. |

## Regras de comparação

Antes de comparar, os dois lados são normalizados: minúsculas, sem acentos, sem o separador de milhar (`3.000` → `3000`) e com espaços colapsados.

Uma **resposta automática é errada** quando o sistema decidiu `responder` e acontece pelo menos um destes casos:

1. O caso esperava `escalar`.
2. O caso esperava `null` e o sistema respondeu com conteúdo do FAQ, em vez da resposta fixa de pedido de detalhes.
3. Nenhum id de `faq_id_esperado` está entre os `faq_ids_usados`. Aqui os grupos de `equivalencias.json` são aceitos.
4. Falta algum item de `deve_conter`.
5. Aparece algum item de `nao_deve_conter`.

**Recuperação:**
- hit@k **estrito**: algum id esperado está no top-k.
- hit@k **relaxado**: também aceita os equivalentes de `equivalencias.json`.

A correção da resposta é decidida só pelas regras acima.
