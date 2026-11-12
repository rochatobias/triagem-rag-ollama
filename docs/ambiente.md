# Ambiente de desenvolvimento e medição

Toda medição de latência deste projeto foi feita nesta máquina. Esta é a referência para interpretar os números.

## Máquina (verificado em 2026-11-12)

| Item | Valor | Comando |
|---|---|---|
| SO | Ubuntu 24.04.5 LTS (noble), kernel 7.0.0-42-generic | `lsb_release -a`, `uname -r` |
| CPU | Intel Core Ultra 5 226V, 8 núcleos, 1 thread/núcleo, AVX2 + AVX-VNNI (sem AVX-512) | `lscpu`, `nproc` |
| RAM | 15 GiB no total, swap de 11 GiB. Antes de subir os modelos havia ~8–9 GiB disponíveis (VS Code e navegador abertos) | `free -h` |
| Disco | 466 GB no total, 409 GB livres | `df -h /` |
| GPU | **Sem NVIDIA** (`nvidia-smi` ausente). Há só a GPU integrada Intel (Lunar Lake). | `lspci` |

**Consequência:** a inferência roda **em CPU**. O log do Ollama mostra `inference compute ... library=cpu`. Por isso o NVIDIA Container Toolkit não foi configurado. O script `scripts/bootstrap-ubuntu.sh` só o instala se encontrar o `nvidia-smi`.

## Software instalado

| Componente | Versão | Origem |
|---|---|---|
| Docker Engine | 29.9.3 | repositório apt oficial do Docker (`scripts/bootstrap-ubuntu.sh`) |
| Docker Compose (plugin) | v5.7.1 | idem |
| uv | 0.13.8 | instalador oficial (`astral.sh/uv/install.sh`) |
| Python | 3.12.16 | `uv python install 3.12` |
| Ollama | 0.40.16 | imagem `ollama/ollama:0.40.16` (versão fixada em `docker-compose.yml`) |

Observações:

- O usuário vem do AD/SSSD e não está em `/etc/passwd`. Por isso o script de bootstrap adiciona o usuário ao grupo `docker` com `gpasswd`, e não com `usermod`.
- A porta do Ollama está publicada **só em `127.0.0.1:11434`**. Conferido com `ss -ltn`.
- O compose define `OLLAMA_NO_CLOUD=1`. O log do servidor confirma `Ollama cloud disabled: true`.

## Modelos (`ollama show`)

| Modelo | Arquitetura | Parâmetros | Quantização | Contexto máx. | Dim. embedding | Tamanho em disco |
|---|---|---|---|---|---|---|
| `llama3.1:8b` | llama | 8.0B | Q4_K_M | 131072 | 4096 | 4.9 GB |
| `nomic-embed-text:v1.5` | nomic-bert | 137M | F16 | 2048 | 768 | 274 MB |

Observações:

- O Modelfile do `nomic-embed-text:v1.5` define `num_ctx 8192`, mas o contexto do modelo é 2048. As entradas do FAQ são curtas, então isso não deve importar. O tamanho real será medido na Fase 2.
- Com `num_ctx` 4096, o `/api/ps` informou 5.58 GB para o `llama3.1:8b` carregado e 0.39 GB para o embedder. O `docker stats` mostrou 5.34 GiB no container. Depois de carregar, a RAM disponível do sistema caiu para ~4.2 GiB.

## Latência medida: fria vs. quente

Fonte: `eval/resultados/ambiente_latencia.json`, gerado por `scripts/medir_ollama.py`. Os campos de tempo e de tokens são os que o próprio Ollama devolve.

- **Partida fria:** descarrego com `keep_alive: 0` e faço 1 chamada.
- **Quente:** 5 chamadas seguidas com o mesmo prompt.
- **Geração:** prompt curto de 34 tokens, `temperature 0`, `seed 42`, `num_ctx 4096`, `num_predict 64`.

| Chamada | Parede | Carga do modelo | Geração (tokens/s) | Observação |
|---|---|---|---|---|
| Geração fria | 17.8 s | 6.3 s | 6.74 | 64 tokens gerados |
| Geração quente (mediana de 5) | 9.96 s (9.56–10.10) | — | 6.53 (6.44–6.81) | 64 tokens gerados |
| Embedding frio | 0.59 s | 0.53 s | — | 21 tokens |
| Embedding quente (mediana de 5) | 0.046 s (0.042–0.053) | — | — | |

### Leitura

- **A geração em CPU fica em ~6.5 tokens/s** (com as 2 threads escolhidas automaticamente pelo Ollama; com 6 threads, 12.0 tokens/s; ver a correção abaixo). Logo, o tempo de resposta é dominado pelo **número de tokens gerados**. Uma resposta de 150 tokens custaria ~23 s só de geração. Esse número é extrapolado e ainda **não foi medido**; o valor real virá do pipeline na Fase 2.
- A partida fria soma ~6.3 s de carga. Daí o `keep_alive` e o aquecimento ao subir o app.
- O embedding é desprezível frente à geração.
- **Correção (Checkpoint 2):** os ~228 tokens/s de leitura de prompt nas chamadas quentes desta tabela **não são a velocidade real**. Vêm de um prompt curto (34 tokens) repetido idêntico 5 vezes, que o Ollama reaproveita do cache.
  - Este script ainda não gravava `prompt_eval_cached_count`. A conclusão vem da taxa ~12× maior com prompt idêntico.
  - A **velocidade real de leitura para prompt novo** foi medida depois, em `eval/resultados/threads.json`, com prompts únicos (só 5–7 tokens em cache por chamada): **18.5 tokens/s com 2 threads, 32.2 com 6 e 36.3 com 8**.
  - A geração foi medida no mesmo arquivo: 6.2, 12.0 e 12.4 tokens/s, respectivamente. As medidas com 4 threads também estão lá.
  - O projeto usa **6 threads** (`NUM_THREAD`, decisão do Checkpoint 2).

## Ordem do prompt e cache entre mensagens diferentes

Os dois prompts do pipeline já seguem a ordem **parte estática primeiro, mensagem do cliente no fim**:

- **Intenção:** instruções e rótulos no `system`; a mensagem vem no fim.
- **Geração:** instruções no `system`; depois os trechos recuperados; a mensagem por último.

Efeito medido com 15 mensagens **distintas** a quente (`eval/resultados/latencia_pipeline.json`, campo `prompt_eval_cached_count`):

| Prompt | Tokens totais | Não cacheados (p50 / p95) | Leitura (p50 / p95) |
|---|---|---|---|
| Intenção | ~440–460 | 20 / 28 | 0.73 s / 1.03 s |
| Geração (k=3) | ~580–630 | 281 / 330 | 7.9 s / 9.4 s |

- Na **intenção**, ~94% do prompt já vem do cache entre mensagens diferentes, porque só a mensagem muda.
- Na **geração**, o que não fica em cache são os **trechos recuperados**, que mudam com a pergunta, e a mensagem. Não há parte estática a antecipar além das instruções, que já estão em cache.
- Conclusão: **deixei como está**. Esta medição usou 8 threads e `num_ctx` 4096; o eval da Fase 4 remede com a configuração final (6 threads, `num_ctx` 2048).
- **RAM:** o 8B carregado ocupa ~5.6 GB. Cabe, mas com ~4 GiB de folga com o ambiente de desenvolvimento aberto.
