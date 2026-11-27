# Ambiente de medição

Todas as medições do projeto foram feitas nesta máquina. Os números de latência só valem para ela.

## Máquina e software

| Item | Valor |
|---|---|
| SO | Ubuntu 24.04.5 LTS |
| CPU | Intel Core Ultra 5 226V: 8 núcleos (4 de desempenho + 4 de eficiência), AVX2 e AVX-VNNI |
| RAM | 15 GiB |
| GPU | Sem NVIDIA: inferência em **CPU** (o log do Ollama registra `library=cpu`) |
| Ollama | 0.40.16 (imagem `ollama/ollama:0.40.16`), porta só em 127.0.0.1, `OLLAMA_NO_CLOUD=1` |
| Docker / Compose / uv / Python | 29.9.3 / v5.7.1 / 0.13.8 / 3.12 |

## Modelos (`ollama show`)

| Modelo | Parâmetros | Quantização | Contexto máx. | Dimensão | Memória carregado (`/api/ps`, `num_ctx` 2048) |
|---|---|---|---|---|---|
| `llama3.1:8b` | 8.0B | Q4_K_M | 131072 | 4096 | 5.31 GB |
| `nomic-embed-text:v1.5` | 137M | F16 | 2048 | 768 | 0.39 GB |

## Threads (`eval/resultados/threads.json`, `scripts/medir_threads.py`)

Cada chamada usou um prompt único, para não haver reaproveitamento do cache de prompt do Ollama.

| `num_thread` | Leitura do prompt (tokens/s) | Geração (tokens/s) |
|---|---|---|
| 2 (escolha automática do Ollama nesta CPU) | 18.5 | 6.2 |
| 4 | 30.0 | 10.2 |
| **6 (usado)** | **32.2** | **12.0** |
| 8 | 36.3 | 12.4 |

Usamos 6 threads (`NUM_THREAD`) para deixar CPU livre durante a demo. Com 8, a geração ganha só ~4% (12,4 contra 12,0 tokens/s).

## Latência da configuração final (`eval/resultados/latencia_pipeline.json`, `scripts/medir_pipeline.py`)

Configuração: k=1, `num_ctx` 2048, 6 threads, mensagens distintas entre si.

| Caminho | p50 | p95 | n |
|---|---|---|---|
| Resposta automática (intenção + busca + geração), quente | 11.5 s | 13.6 s | 4 |
| Escalação com uma passada no modelo, quente | 1.9 s | 2.3 s | 11 |
| Resposta completa, fria (inclui a carga do modelo) | 33.7 s | — | 1 |
| Escalação, fria | 19.4 s e 21.3 s | — | 2 |

O n é pequeno. Amostras maiores do mesmo pipeline estão em `eval/resultados/teste.json` (`latencia`, n=29 gerações): geração p50 8.8 s, p95 15.3 s.

O Ollama reaproveita o prefixo do prompt já processado. A parte estática dos prompts (instruções) vem primeiro e a mensagem do cliente por último. Por isso, entre mensagens diferentes, a intenção relê só ~20–40 tokens.
