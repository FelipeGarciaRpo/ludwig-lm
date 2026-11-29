<div align="center">

# Ludwig 2

**A 2B-parameter Mixture-of-Experts language model with 0.49B active parameters, trained from scratch on free Kaggle GPUs and open down to the last log line.**

![License](https://img.shields.io/badge/license-Apache--2.0-blue)
![Status](https://img.shields.io/badge/status-phase%20T3-orange)
![Parameters](https://img.shields.io/badge/params-1.94B%20total%20%2F%200.49B%20active-6f42c1)
![Hardware](https://img.shields.io/badge/trained%20on-Kaggle%202%C3%97T4-20BEFF)
![Languages](https://img.shields.io/badge/languages-EN%20%2B%20ES-2ea44f)

**English** · [Español](README.es.md)

</div>

> **Status, November 27, 2026.** Design v1.2 is approved: Ludwig 2 is stored in the AFMoE format of Arcee's Trinity models, which runs in llama.cpp unpatched. The trunk started on November 18, relayed across Kaggle accounts (checkpoints on Hugging Face with a lock, a backup on Kaggle, [notebook](notebooks/tronco_relevo_2xT4.ipynb)), and passed the gate G0. From step ~1,250 its expert balance broke in the first 5 MoE layers, where the balancing bias ended up choosing the experts of every token. It began when the router's level fell, which the router z-loss sped up ([`docs/DECISIONS.md`](docs/DECISIONS.md), P29–P31). On November 25 the trunk restarted from step 0 without that loss, with the bias's step 10× smaller after step 500 and a stop if the balance breaks. After that run's first turn, it restarts once more as `tronco3`, with 3 dense layers before the first MoE layer instead of 1, as DeepSeek-V3 does and as Trinity Large did to fix the same collapse (P32). With 44 experts per MoE layer instead of 40 (Pipe's condition: no fewer total parameters), the model has 1.938B total parameters, with the same 0.491B active. Its router's level still falls without the z-loss, so from November 26 a floor keeps each MoE layer's level above 1.5 (P34). That run stopped itself at step 944 with its balance broken again. An independent review found no bug, and one cause behind both breaks: the bias cancels an extra score that each expert gets from the part of the router's input common to all tokens, which moves and shrinks during training, and SMEBU follows it with steps of a fixed size, too slow in one run and too coarse in the other ([`results/diagnostico_moe/`](results/diagnostico_moe/), P35). On November 27 the trunk restarts as `tronco4`: the bias moves toward the value that balances each step's tokens, with no step size, and the router's experts are kept at equal offsets. Training runs at **3,300–3,600 tokens/s on 2×T4, ~1,900–2,100 h for 25B tokens**, at ×1, Ludwig 1's learning rate. The 64K tokenizer is fixed ([`tokenizer/`](tokenizer/)), and the trunk's data are pre-tokenized shards built on Kaggle's CPU ([notebook](notebooks/t1_shards_cpu.ipynb)). **There are no weights yet.** This repository documents the project from its first test.

## Why Ludwig 2

- **Made for your PC.** 0.49B active parameters per token, ~1.1 GB at 4-bit, and a KV cache 3× smaller than full attention at 16K, because 20 of its 26 layers only look at the last 2,048 tokens.
- **Trained on free compute.** Two T4 GPUs on Kaggle, relayed between friends who each run turns on their own account.
- **English and Spanish.** 24% Spanish in the trunk, 60/40 with English in natural language, and 25–30% in fine-tuning. [Why 24%?](#why-24-spanish)
- **Reasons, at its scale.** `<think>` from day one, 10–22% math, Python as a calculator, and short chain-of-thought fine-tuning.
- **Open all the way:** weights, code, the data recipe with exact manifests, full training logs, intermediate checkpoints, and the things that went wrong.

## The model

| | |
|---|---|
| Parameters | **1.938B total, 0.491B active** per token (3 dense layers and 44 experts since P32; the first two runs had 1 and 40: 1.906B) |
| Shape | 26 layers × width 1024: the first 3 are dense, the other 23 are MoE (P32; the first two runs had 1 dense and 25 MoE) |
| Attention | GQA (16 query / 4 KV heads of 64), QK-norm, sigmoid output gate |
| Local and global layers | 3 local layers (sliding window of 2,048 tokens, RoPE θ = 10K) per global layer (no positional encoding): 20 local, 6 global |
| Feed-forward | 44 routed experts (SwiGLU 512; 40 in the first two runs), top-4, + 1 shared expert (SwiGLU 2048); the chosen experts' weights sum to 4 (`route_scale` 4.0 since P36). Each dense layer is a SwiGLU 4096 |
| Router | Sigmoid in FP32 with an expert bias (no auxiliary loss needed for balance), plus a small sequence-wise loss. Since P35 the bias follows a quantile rule (the value that balances each step's tokens) and the experts are kept at equal offsets; the first three runs used SMEBU. No token dropping |
| Norms | Depth-scaled sandwich norm: an RMSNorm before and after every sublayer |
| Vocabulary | 64K, own BPE, tied embeddings (scaled by √d at the input) |
| Context | 2K → 4K in the trunk, 16K in v1, 32K from 250B tokens |
| Size | ~2.0 GB in Q8_0, ~1.1 GB in Q4_0. KV cache 136 MiB at 16K, against 416 MiB if every layer were global |
| Format | Hugging Face `AfmoeForCausalLM` (Arcee Trinity) → GGUF with stock llama.cpp |

```mermaid
flowchart TB
    E["64K embeddings × √d, tied to the output head"]
    subgraph L["decoder layer, × 26 · 3 local : 1 global"]
        direction TB
        N1["RMSNorm"] --> ATT["gated GQA attention<br/>16 q / 4 kv heads · QK-norm<br/>local: window 2048 + RoPE · global: no RoPE"]
        ATT --> P1["RMSNorm"]
        P1 --> A1(("+"))
        A1 --> N2["RMSNorm"]
        N2 --> R["router · FP32 sigmoid + expert bias<br/>top-4 of 44 experts"]
        R --> EX["4 routed experts<br/>SwiGLU 512"]
        N2 --> SH["shared expert<br/>SwiGLU 2048"]
        EX --> A2(("+"))
        SH --> A2
        A2 --> P2["RMSNorm"]
        P2 --> A3(("+"))
        A1 --> A3
    end
    E --> N1
    E --> A1
    A3 --> H["final norm → LM head: token t+1"]
```

### Where it comes from

Ludwig 2 takes its **shape** from Meta's MobileMoE-M (deep and thin) and its **block** from Arcee's Trinity Nano, a 6B-total, 1B-active MoE with the same width of 1024, trained with Muon on 10T tokens. Against MobileMoE-M:

| | MobileMoE-M (Meta) | Ludwig 2 |
|---|---|---|
| Shape | 26 × 1024, GQA 16/4 | Same |
| Total / active | 2.82B / 528M | 1.94B / 491M |
| Vocabulary | 128K (Llama 3) | 64K, half the head |
| QK-norm, output gate | Not mentioned | Both |
| Router | Sigmoid, no auxiliary loss | Sigmoid with an expert bias that follows a quantile rule (P35) |
| Optimizer, schedule | AdamW, cosine | Muon, WSD |
| Precision | BF16 | FP16 (T4) with an FP32 residual stream |
| Training tokens | ~6T + 500B mid-training | 25B (v1) → 1T |
| Context | 8K | 16K → 32K |
| Runs in | ExecuTorch, custom op | transformers and stock llama.cpp |

Meta trained ~260 times more tokens than our v1, so Ludwig 2 v1 will be compared token for token with public intermediate checkpoints (for example OLMoE and Pythia at ~25B tokens), not head to head with MobileMoE-M.

## Training program

One trunk with a constant learning rate and a stationary data mix. Each public version is a short cooldown branch off the trunk, and the trunk keeps going.

```mermaid
flowchart LR
    T0["T0 tests<br/>format · speed · FP16"] --> G0{"gate G0"}
    G0 --> TR["trunk<br/>constant LR · stationary mix"]
    TR -->|"22.5B"| V1["branch → Ludwig 2 · 25B"]
    TR -->|"45B"| V2["branch → 50B"]
    TR -->|"90B"| V3["branch → 100B"]
    TR -->|"225B → 900B"| V4["250B · 500B · 750B · 1T<br/>needs TPU or H100"]
```

| Version | New tokens | 2×T4 hours | Weeks of relay |
|---|---|---|---|
| Ludwig 2 · 25B | 25B | 1,750–2,800 | 12–20 |
| Ludwig 2 · 50B | 27.5B | 1,900–3,000 | 13–21 |
| Ludwig 2 · 100B | 55B | 4,200–6,600 | 29–46 |
| 250B → 1T | 1,060B | Out of Kaggle's reach | ~2,100–3,700 h of TPU v5e-8 for the full program |

Before each new phase, five checks must pass: previous version published, validation loss on its expected curve, healthy experts, no memorization in repeated sources, and hardware for the whole phase. **1T is a goal, not an obligation**: every version up to 100B is publishable on its own. Details in [`docs/es/DISENO.md`](docs/es/DISENO.md) §7.

## Results so far

### T0.1: the first format (CPU, November 11, 2026)

v1.1 stored the model as `Qwen3NextForCausalLM` with every layer in full attention (format A). A tiny model in that format converts to GGUF, but **stock llama.cpp crashes on load**: it treats `qwen3next` as a hybrid model even when no layer is recurrent, and asserts on a buffer that was never allocated (`GGML_ASSERT(buffer)`). With a 3-line patch everything passes: probabilities within 1.9e-6, greedy 4/4, MTP speculative decoding 4/4 ([`patches/README.md`](patches/README.md), [`results/t0_1_stock.json`](results/t0_1_stock.json), [`results/t0_1_patched.json`](results/t0_1_patched.json)). A model that only runs on a patched llama.cpp does not run in Ollama or LM Studio, so v1.2 moved to a format that needs no patch.

### Bench v1: speed and memory on 2×T4 (Kaggle, November 11, 2026)

A separate PyTorch implementation of the same shape ([`results/banco_t4_v1/banco_t4_v1.py`](results/banco_t4_v1/banco_t4_v1.py)), with FSDP2, FP16 and Muon, run on random data and a short synthetic training:

| | Result |
|---|---|
| 26 × 1024, 40 experts, 8 sequences of 2K per GPU | **3,856 tokens/s**, peak 13.2 GiB (13.8 reserved), **1,801 h for 25B tokens** |
| Wider shapes (16 × 1280, 11 × 1536, 6 × 2048) | At most 1.11× faster: depth stays |
| 48 / 60 experts | −24% / −31% speed: 40 stays |
| Bandwidth between the two T4s | 3.2 GB/s |
| 60 FP16 training steps | Loss 11.27 → 1.79, no skipped steps, no NaN; but the busiest expert reached 8.4× the mean load |

Raw output: [`results/banco_t4_v1/`](results/banco_t4_v1/). What it settles and what it does not: [`docs/es/BITACORA.md`](docs/es/BITACORA.md).

### T0.1-C: the AFMoE format (CPU, November 11, 2026)

A tiny `AfmoeForCausalLM` with Ludwig 2's layout, run with prompts longer than its sliding window and a deliberately large expert bias, matches transformers on **stock** llama.cpp: next-token probabilities within 5.9e-5, greedy 4/4, expert bias respected ([`scripts/smoke_format_afmoe.py`](scripts/smoke_format_afmoe.py), [`results/t0_1c_afmoe.json`](results/t0_1c_afmoe.json)). Two settings are mandatory for that: `mup_enabled` (llama.cpp always scales the embeddings by √d) and `route_norm`. On November 25 the same test passed with 3 dense layers instead of 1, the only change P32 makes to the real model: probabilities within 4.0e-6, greedy 4/4 ([`configs/tiny_afmoe_d3.json`](configs/tiny_afmoe_d3.json), [`results/t0_1c_afmoe_d3.json`](results/t0_1c_afmoe_d3.json)).

### T0.2 v2: the real training stack on 2×T4 (Kaggle, November 12, 2026)

The real 1.906B model in the transformers class, FSDP2 over the two T4s, FP16, Muon + AdamW, the balancing losses and the expert bias, on synthetic data ([`notebooks/t0_2v2_afmoe_2xT4.ipynb`](notebooks/t0_2v2_afmoe_2xT4.ipynb), [`results/t0_2v2_intento2/`](results/t0_2v2_intento2/)). Each speed piece was switched off once against the base:

| Measurement | tokens/s | vs base | Peak reserved |
|---|---|---|---|
| Base: padded-bmm experts, FP32 residual, FP16 gradients, prefetch, 8 sequences of 2K per GPU | 2,930 | — | 14.33 GiB |
| One matmul per expert (a loop) | 3,436 | +17.3% | 14.30 GiB |
| Muon's momentum in CPU RAM | 2,831 | −3.4% | 12.76 GiB |
| FP16 residual stream | 2,918 | −0.4% | 13.67 GiB |
| FP32 gradients between the GPUs | 2,762 | −5.7% | 14.33 GiB |
| No prefetch | 2,734 | −6.7% | 14.33 GiB |
| 4 sequences per GPU | 2,242 | −23.5% | 12.77 GiB |
| 4K / 16K context | 2,240 / 1,228 | | 14.33 GiB |

- **Training configuration:** the loop plus the momentum in RAM. Measured separately, together they should give ~3,300 tokens/s (~2,100 h for 25B tokens) at ~12.7 GiB reserved, under the 13.5 GiB limit of gate G0.
- **Checkpoint:** 11.29 GiB, saved in 54 s and loaded in 48 s, restored exactly.
- **Balancing,** 60 steps of synthetic text: SMEBU with λ = 0.01 ended with the busiest expert at 2.41× the mean load; the fixed-sign update of bench v1 at 7.57×. No FP16 step was skipped in any measurement.

### T0.3 + T2: learning rate and FP16 stability (Kaggle, November 13–15, 2026)

The real model and the real training loop ([`scripts/train.py`](scripts/train.py)) at ×0.5, ×1 and ×2 Ludwig 1's learning rates (Muon 1.5e-3, AdamW 5e-4): 400 steps of 0.25M tokens each (~105M tokens), one per Kaggle account, in parallel ([`notebooks/t0_3_t2_lr_2xT4.ipynb`](notebooks/t0_3_t2_lr_2xT4.ipynb), [`results/t0_3_t2/`](results/t0_3_t2/)). Until the 64K tokenizer is ready they use FineWeb-Edu and SmolLM2's tokenizer, compared in bits per byte.

| | ×0.5 | ×1 (Ludwig 1) | ×2 |
|---|---|---|---|
| Validation, bits per byte, after the decay | 1.3470 | 1.2223 | **1.1516** |
| tokens/s, last hour | 3,601 | 3,428 | 3,293 |
| Busiest expert over a 50-step window, worst after step 150 | 1.24× | 1.60× | 4.22× (step 320); 1.11× at step 400 |

- **Stable:** no NaN, no skipped step, FP16 scale fixed at 32,768, 12.92 GiB reserved, and the save-and-resume test bit-exact in all three.
- **×2 wins the short horizon,** but short runs favour high learning rates: the best LR falls as training gets longer.
- **The second round measured that:** ×4 at 400 steps, and ×1 and ×2 continued at constant LR.
  - ×4 is the best at 400 steps (1.1284), but its expert balance diverges instead of converging.
  - At equal steps, ×2's lead over ×1 falls from 6.65% at step 300 to 1.01% at step 800.
  - ×1 reaches 1.0094 at step 1,100, inside its decay.
- **The trunk trains at ×1, Ludwig 1's recipe:** that is what the rule fixed in advance gives ([`scripts/lr_horizon.py`](scripts/lr_horizon.py); [`docs/DECISIONS.md`](docs/DECISIONS.md), P9 and P25).
- **Read later (P29):** both 1,200-step runs had their expert balance broken by step 800 (×1 from step 544, ×2 from 470), by the same router z-loss that broke the first trunk. ×1 stays as the safe choice.
- **Identical runs differ by ≤0.11%** after 300 steps, because GPU sums are not bit-for-bit repeatable. This does not affect the resume checks (P28).
- **The speed differences are the machines,** not the LR: within each run the speed does not move with the expert load.

### The 64K tokenizer (Kaggle CPU, November 14, 2026)

Byte-level BPE with 65,536 tokens and Qwen2's split regex, trained in 56 minutes on a 1.2 GB sample of the trunk mix's 23 sources ([`tokenizer/`](tokenizer/), [`results/tokenizador_64k/con_transweb/`](results/tokenizador_64k/con_transweb/)):

| | Ludwig 2 (64K) | SmolLM2 (49K) | OLMoE (50K) | Qwen3 (151K) |
|---|---|---|---|---|
| Bytes per token, trunk mix | **4.159** | 3.551 | 3.719 | 4.034 |
| Bytes per token, Spanish | **4.598** | 2.934 | 3.350 | 3.790 |
| Tokens per word, English / Spanish | 1.37 / 1.33 | 1.38 / 2.08 | 1.36 / 1.83 | 1.35 / 1.61 |

- **Unseen text:** on this repository's documents and code, it uses 20% fewer tokens than SmolLM2 in Spanish, 7% fewer in English and 12% fewer in Python.
- **llama.cpp (T0.1b):** in the AFMoE format, 17 of 17 test strings tokenize as in Hugging Face, and llama.cpp detects every special id ([`results/t0_1b_tokenizer.json`](results/t0_1b_tokenizer.json)). The vocabulary's hash is new to llama.cpp, so GGUFs are converted with [`scripts/convert_gguf.py`](scripts/convert_gguf.py) for now.

## Data

| | English web | Code | Math | Knowledge | Textbooks | Spanish | Instructions and reasoning |
|---|---|---|---|---|---|---|---|
| **Trunk** (mix v3) | 31% | 28% | 10% | 3% | 2% | 24% | 2% |
| **Branches** | 26% | 25% | 22% | 4% | — | 10% | 13% |

- **Sources:**
  - English: FineWeb-Edu and DCLM (deduplicated), FinePhrase, Wikipedia, StackExchange and Cosmopedia.
  - Spanish: FineWeb2-HQ, TransWeb-Edu, Wikipedia, and UN and Europarl parallel text.
  - Code: Stack-Edu's permissively licensed files, with their content from Common Pile; The Stack v1 for HTML and CSS; StarCoderData notebooks; Stack Overflow.
  - Math: FineMath 4+ and InfiWebMath 4+.
  - Instructions: OpenMathReasoning and OpenAssistant.

  The full table is in [`docs/es/DISENO.md`](docs/es/DISENO.md) (4.2–4.4), with the review behind it in [`results/datos_tronco_v3/`](results/datos_tronco_v3/).
- **Licenses:** open human text and outputs of permissively licensed open models only. **Never outputs of closed APIs.** Weights are released only after a source-by-source audit of the data card.
- **Model-written text:** capped by type in the trunk (free generation ≤5%, rewriting ≤10%, translation ≤10%, ≤20% in total; v3 sits at 18.5%) and at 35% of each branch, from at least 3 teacher families.
- **Decontamination** against 16 benchmarks in English and Spanish, with exact hashes of 13-grams of tokens. Each source's validation documents are never trained on.
- **Pre-tokenized once (T1)** into 256 MiB shards of uint16 ids, with a manifest of hashes ([`scripts/build_shards.py`](scripts/build_shards.py), recipe in [`configs/data_v3.json`](configs/data_v3.json)):
  - MeCo source tags, kept out of the loss;
  - FIM on 10% of the code;
  - the chat template, with `<think>` as a token, on the reasoning traces.

  Built in one session or in several, the shards are identical byte for byte.

### Why 24% Spanish

- **The goal is a fully bilingual model.** 24% of the trunk puts natural language at 60/40 English/Spanish: ~5.4B Spanish tokens in v1's trunk.
- **Not 90/10.** The result that a dominant language helps the other, with 90/10 beating 50/50, comes from cloned languages. The precedent for a small, truly bilingual model is CroissantLLM (1.3B), trained 1:1 on English and French. SmolLM3 did well in Spanish with 12% multilingual web.
- **The cost:** human-written English web drops to 25% of the trunk.
- **It is measured** with bits per byte per domain from step 0, plus MGSM, Belebele, Global-MMLU, HellaSwag and Flores. If Spanish lags, the branches raise it without touching the trunk.

## Quick start

### Run the tests on your machine (CPU)

```bash
git clone https://github.com/FelipeGarciaRpo/ludwig-lm && cd ludwig-lm
pip install -r requirements.txt

# T0.1-C: the AFMoE format against llama.cpp (clones and builds llama.cpp the first time, ~15–25 min)
python scripts/smoke_format_afmoe.py

# T0.1b: the 64K tokenizer in llama.cpp, in the AFMoE format (builds llama-tokenize the first time)
python scripts/smoke_tokenizer.py

# The training stack (FSDP2, Muon, balancing, checkpoint), 2 processes on CPU with a tiny model
torchrun --nproc_per_node 2 scripts/bench_afmoe.py --config configs/tiny_afmoe.json \
    --seq 64 --micro 2 --steps 2 --ckpt-test --out /tmp/t0_2v2_cpu.jsonl

# The training loop and its data reader: a resumed run must equal an uninterrupted one bit for bit (~1–4 min)
python scripts/test_train_cpu.py

# T1: the shard builder on a small local Hub, the shard reader and training on shards (~1–3 min)
python scripts/test_shards_cpu.py

# The relay: the lock and its fence, the backup, and three turns on three "accounts" that must equal an
# uninterrupted run bit for bit (~1–3 min)
python scripts/test_relay_cpu.py
```

### Run them on Kaggle

| Notebook | Accelerator | Time | What you get |
|---|---|---|---|
| [`tronco_relevo_2xT4.ipynb`](notebooks/tronco_relevo_2xT4.ipynb) | GPU T4 x2 | ~11.5 h per turn | A turn of the trunk; also the G0's relay dry run (~15 min) and its 16K test |
| [`t1_shards_cpu.ipynb`](notebooks/t1_shards_cpu.ipynb) | None (CPU) | ~10 min (plan), then about 6 sessions of ~11 h | The trunk's 168 shards (22.5B tokens), ~28 per session, to keep as private Kaggle datasets |
| [`t0_3_t2_lr_2xT4.ipynb`](notebooks/t0_3_t2_lr_2xT4.ipynb) | GPU T4 x2 | ~9.5 h per run | `results/t0_3_t2/<run>.jsonl` and `.png`, and the checkpoint before the decay |
| [`t0_2v2_afmoe_2xT4.ipynb`](notebooks/t0_2v2_afmoe_2xT4.ipynb) | GPU T4 x2 | ~1–1.25 h | `results/t0_2v2.jsonl` (done: [`results/t0_2v2_intento2/`](results/t0_2v2_intento2/)) |
| [`t0_1_formato_mtp_tokenizador.ipynb`](notebooks/t0_1_formato_mtp_tokenizador.ipynb) | None (CPU) | ~15–25 min | Format A and tokenizer checks, kept as a record: the tokenizer check is now `scripts/smoke_tokenizer.py` (T0.1b) |

In each notebook set `REPO_URL` to your clone (or upload the repo as a Kaggle dataset and leave it empty), turn **Internet on**, and run all cells. Internet access requires a phone-verified Kaggle account. `t0_2_velocidad_memoria_2xT4.ipynb` measured format A and is kept only as a record.

## Repository

```
ludwig-lm/
├── tokenizer/      # the 64K tokenizer, fixed: recipe, control tokens and compression in its README
├── ludwig_lm/      # afmoe.py: the model (AFMoE), its kernel, losses and balancer · muon.py · data.py: parquet reader
│                   # · shards.py: T1's shards and their reader · sources.py, build.py: the shard builder
│                   # · relay.py: the relay's lock, uploads and backup
│                   # · checkpoint.py: checkpoints with a verified resume · model.py: format A (fallback)
├── configs/        # ludwig2_afmoe_d3.json (the real model: 3 dense layers, 44 experts), ludwig2_afmoe.json (1 and 40: the first two runs),
│                   # tiny_afmoe.json, tiny_afmoe_d3.json, tiny_afmoe_d3_rs4.json (tests), data_v3.json (the trunk's data), tronco_v1.json … tronco_v4.json (the trunk's runs);
│                   # ludwig2.json, tiny.json (format A)
├── scripts/        # train.py (the training loop) and test_train_cpu.py, build_shards.py (T1) and test_shards_cpu.py,
│                   # test_relay_cpu.py, toy_router_loop.py (P29),
│                   # train_tokenizer.py, smoke_tokenizer.py (T0.1b),
│                   # bench_afmoe.py (T0.2 v2), smoke_format_afmoe.py (T0.1-C),
│                   # make_notebooks.py, convert_gguf.py, format-A tools
├── notebooks/      # Kaggle notebooks, generated by scripts/make_notebooks.py
├── patches/        # llama.cpp patch for format A and its technical note
├── results/        # raw reports of every test: the evidence behind each claim
└── docs/           # DECISIONS.md (English), es/DISENO.md (full design), es/BITACORA.md (log of every run)
```

## Roadmap to v1

- [x] Design v1.1, after an external critique ([`docs/es/DISENO.md`](docs/es/DISENO.md))
- [x] **T0.1** Format A: crashes stock llama.cpp, passes with a patch
- [x] **Bench v1** on 2×T4: 3,856 tokens/s, shape and expert count confirmed
- [x] **T0.1-C** AFMoE format: passes on stock llama.cpp
- [x] **v1.2** AFMoE format approved
- [x] **T0.2 v2** The real training stack on 2×T4: the loop and momentum in RAM, ~3,300 tokens/s expected
- [x] **T0.3 + T2** Learning rate and FP16 stability: two rounds, all stable; the trunk trains at ×1, Ludwig 1's recipe
- [x] **Tokenizer** 64K BPE, fixed ([`tokenizer/`](tokenizer/)): 4.16 bytes per token on the trunk mix
- [x] **T0.1b** The final tokenizer in llama.cpp: identical tokenization, every special id detected
- [x] **Data mix v3** Sources and splits closed, code included ([`results/datos_tronco_v3/`](results/datos_tronco_v3/))
- [ ] **T1** Data: the builder and the shard reader are ready and tested ([`scripts/build_shards.py`](scripts/build_shards.py)); the build takes about 6 Kaggle CPU sessions, and the first one has made 28 of the 168 shards ([notebook](notebooks/t1_shards_cpu.ipynb))
- [x] **Relay** Checkpoints on Hugging Face with a lock, a backup on Kaggle, tested on three turns ([notebook](notebooks/tronco_relevo_2xT4.ipynb))
- [x] **G0** Gate: the relay's dry run, 50 steps at 16K, and the trunk's turns 1 and 5 (≥6 h sustained, uploads, a resume on another account)
- [ ] **T3** Trunk to 22.5B tokens: restarted from step 0 on November 25, after the first run's expert balance broke at step ~1,250 (P29, P30), and again after one turn as `tronco3`, with 3 dense layers (P32). `tronco3` stopped at step 944; on November 27 the trunk restarts as `tronco4`, with a balancer that has no step size (P35)
- [ ] **T4** v1 branch: 2.5B tokens, 16K
- [ ] **T5** SFT, GGUF, evaluation: **Ludwig 2 · 25B released**

## How to help

- **Lend T4 hours.** Run relay turns on *your own* Kaggle account with the relay notebook (coming with T3). Never share credentials.
- **Spanish.** Data sources, evaluation sets, and native-speaker review of the outputs.
- **Runtimes.** Test the GGUF in MLX, vLLM, Ollama or LM Studio once it exists.
- **Review.** Issues with questions or criticism are welcome, and so are stars.

## Documentation

- [`docs/DECISIONS.md`](docs/DECISIONS.md): every decision, why, and the evidence behind it (English).
- [`docs/es/DISENO.md`](docs/es/DISENO.md): the full design document with numbers and sources (Spanish).
- [`docs/es/BITACORA.md`](docs/es/BITACORA.md): every run and decision, in order (Spanish).
- [`patches/README.md`](patches/README.md): the llama.cpp crash with format A, its cause, and the fix.

## The name

After Ludwig Boltzmann. Ludwig 2 is the second model of the family: Ludwig 1 is a ~200M dense model trained on 8B tokens, and Ludwig 2 reuses its learning rate and data loader.

## License

Code: [Apache-2.0](LICENSE). Weights: Apache-2.0 is the plan, decided per release after the data-license audit.

## Citation

```bibtex
@software{ludwig2_2026,
  author = {García, Felipe},
  title  = {Ludwig 2: a 2B-parameter open MoE language model trained on free GPUs},
  year   = {2026},
  note   = {https://github.com/FelipeGarciaRpo/ludwig-lm}
}
```

## Acknowledgements

Built on [PyTorch](https://pytorch.org), [transformers](https://github.com/huggingface/transformers) and [llama.cpp](https://github.com/ggml-org/llama.cpp). The design leans on published work by Meta (MobileMoE, MobileLLM-R1), Arcee (Trinity and its AFMoE block), Qwen (gated attention), DeepSeek (aux-loss-free balancing, R1), Moonshot AI (Muon at scale) and Hugging Face (FineWeb, SmolLM). The full source list is in [`docs/es/DISENO.md`](docs/es/DISENO.md) §13.
