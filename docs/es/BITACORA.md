# Bitácora de Ludwig 2

Todo lo que se corre, se mide o se decide, en orden. Cada entrada dice qué se hizo, dónde corrió, qué archivos dejó y qué se concluyó. Las decisiones vigentes están en [`docs/DECISIONS.md`](../DECISIONS.md) y el diseño completo en [`DISENO.md`](DISENO.md).

---

## 2026-11-11 · Diseño v1.0 y v1.1

- **v1.0:** 26 capas × 1024, MoE de 40 expertos top-4 + experto compartido, formato `Qwen3NextForCausalLM` (formato A), MTP, Muon + AdamW, FP16, tronco con ramas. Receta de datos adaptada del plan del modelo grande.
- **Crítica externa (ChatGPT) → v1.1:**
  - Nombre más preciso: arquitectura propia guardada en el formato de Qwen3-Next.
  - Momento de Muon en bf16 y plan B de 32 expertos.
  - Compuerta G0 antes del tronco.
  - A/B de formato A contra B (GLM-4.5).
  - Español de 4% a 10%.
  - Topes de datos sintéticos.
  - Auditoría de licencias antes de publicar pesos.
  - Condiciones para pasar de una fase a la siguiente.
- **Dónde:** chat de diseño.

## 2026-11-11 · T0.1: formato A en CPU

- **Qué:** un modelo diminuto con la estructura de Ludwig 2 en formato A se entrena, se exporta, se convierte a GGUF y se compara contra llama.cpp (`scripts/smoke_format.py`).
- **Dónde:** sandbox del chat de diseño, llama.cpp `dd6b945`.
- **Resultado:** llama.cpp sin cambios **se cae** al cargar el modelo (`GGML_ASSERT(buffer)`): trata `qwen3next` como híbrido aunque ninguna capa sea recurrente. Con un parche de 3 líneas todo pasa: probabilidades a 1.9e-6, greedy 4/4 y MTP especulativo 4/4.
- **Archivos:** `results/t0_1_stock.json`, `results/t0_1_patched.json`, `patches/`.
- **Conclusión:** el formato A solo corre en un llama.cpp parchado. Eso es un riesgo para publicar.

## 2026-11-11 · Banco v1 en 2×T4 (Kaggle)

- **Qué:** banco de pruebas con un modelo propio en PyTorch, escrito por otro chat. Tiene router sigmoide con bias (sin pérdida auxiliar), compuerta, 1.ª capa densa, residuo en FP32, MoE con bmm y relleno, y Block AttnRes opcional. No usa `ludwig_lm/`.
- **Dónde:** Kaggle, 2× Tesla T4, torch 2.11 + CUDA 13.0, 31 GiB de RAM, 4 CPUs. Duró 43 min.
- **Archivos:** `results/banco_t4_v1/banco_t4_v1.py` (copia congelada) y `results/banco_t4_v1/`.

| Medición | Resultado |
|---|---|
| Matmul FP16 en una T4 | 21.8–27.0 TFLOPS de 65 teóricos. Las matrices grandes no van más rápido: la T4 está limitada por potencia |
| Comunicación entre las dos GPUs | 3.2 GB/s (all-gather, P2P activo) |
| 26 × d1024, 40 expertos, 8 secuencias por GPU | **3,856 tokens/s**, pico 13.2 GiB (reservado 13.8): **1,801 h para 25B** |
| 16 × d1280 / 11 × d1536 / 6 × d2048 | 4,267 / 4,287 / 3,866 tokens/s. La profunda es 1.11× más lenta que la más rápida |
| 48 expertos | Solo cabe con 4 secuencias: 2,926 tokens/s (−24%) |
| 60 expertos | Solo cabe con el momento en la RAM y 4 secuencias: 2,670 tokens/s (−31%) |
| MoE con un matmul por experto | 3,329 tokens/s, 14% menos que bmm con relleno |
| Block AttnRes | 2,389 tokens/s, pero con 4 secuencias contra 8: la comparación no es justa |
| 60 pasos en FP16 con datos sintéticos | Pérdida 11.27 → 1.79, 0 pasos saltados, 0 NaN, escala fija en 16,384 |
| Balance del router en esos 60 pasos | El experto más cargado llegó a 8.4× el promedio |
| KDA (Kimi Linear) | No se probó: faltó instalar `fla-core`, donde están los kernels |

- **Lo que queda decidido con esto:** la forma 26 × 1024 se queda, y 40 expertos también. FP16 es estable al menos en corridas cortas.
- **Lo que hay que corregir antes de creerle:**
  - **El bmm.** Sus pruebas de velocidad usaron tokens aleatorios, así que el router quedó balanceado: es el mejor caso del bmm. Con desbalance, el bmm rellena todos los expertos hasta la carga del más cargado, y eso explica parte de los 2,465 tokens/s del entrenamiento corto.
  - **El costo de partir el micro-lote** (~20–25%) se dedujo: no se midió 40 expertos con 4 secuencias.
  - **El bias de balanceo** se mueve 0.001 por paso con un signo fijo. En 60 pasos casi no alcanza a moverse.
  - **La memoria** está justa para 3 meses: 13.8 de ~14.5 GiB utilizables.
- **Tiempo realista:** 1,801 h es el ritmo puro. Con datos reales, evaluación, guardados, reinicios de sesión y la fase de 16K, planear **~2,000 h (~14–15 semanas de relevo)**.
- **Análisis del otro chat**, resumido: está de acuerdo con la forma y los 40 expertos. Atribuye la caída con 48 y 60 expertos a la comunicación por PCIe. Diagnosticó bien el error de instalación de KDA (lo verifiqué: `flash-linear-attention` 0.6.0 depende de `fla-core`, que trae `fla.ops`). Considera injusta la medición de AttnRes. Propone un banco v2 con KDA bien instalado, AttnRes optimizado, el momento en la RAM, gradientes en FP16 y arreglos del router.

## 2026-11-11 · T0.1-C: formato AFMoE en CPU

- **Por qué:** el modelo del banco v1 (compuerta + router sigmoide con bias + capa densa + experto compartido) no cabe en el formato A ni en el B. Buscando en transformers 5.22.2 y llama.cpp, **`AfmoeForCausalLM`** (Arcee Trinity) tiene todo eso y corre en llama.cpp sin parches. Sí cambia dos cosas: lleva normas a la entrada y a la salida de cada subcapa, y alterna 3 capas locales (ventana deslizante con RoPE) con 1 global (sin RoPE).
- **Qué:** `scripts/smoke_format_afmoe.py` con `configs/tiny_afmoe.json`. Los prompts son más largos que la ventana, y el bias de los expertos se puso grande a propósito para que cambie qué expertos se eligen.
- **Dónde:** sandbox del chat de diseño, llama.cpp `dd6b945` **sin cambios**.
- **Resultado:** todo pasa. Recarga idéntica, conversión a GGUF, probabilidades a 5.9e-5, greedy 4/4, y llama.cpp respeta el bias de los expertos.
- **Dos detalles obligatorios del formato:**
  - **`mup_enabled: true`:** el grafo de llama.cpp siempre multiplica los embeddings por √d.
  - **`route_norm: true`:** transformers siempre normaliza los pesos del top-k, y llama.cpp solo lo hace con esa bandera.
  - Sin ellos, las salidas no coinciden.
- **Archivos:** `results/t0_1c_afmoe.json`, `configs/ludwig2_afmoe.json` (el modelo real: **1.906B totales, 0.491B activos**, 6 capas globales de 26).

## 2026-11-11 · Propuesta v1.2 (pendiente de aprobación de Pipe)

1. **Formato AFMoE en lugar de Qwen3-Next.**
   - **Corre en llama.cpp sin parche** (T0.1-C).
   - **Trinity Nano es el precedente:** 6B totales y 1B activos, ancho 1024, 56 capas. Usa Muon, router sigmoide, compuerta, normas sándwich y 3 capas locales por 1 global. Se entrenó con 10T tokens sin picos de pérdida.
   - **Junta lo que querían los dos chats:** la compuerta de este y el router sigmoide con bias del otro.
   - **Pierde el MTP**, porque el grafo de AFMoE en llama.cpp no lo tiene.
   - **Gana caché KV:** a 16K son 136 MiB contra 416.
2. **Balanceo:** bias sin pérdida auxiliar actualizado con **SMEBU** (Trinity), en lugar del signo fijo, más una pérdida auxiliar por secuencia de 1e-4. El λ se calibra en la T0.3.
3. **AttnRes y KDA fuera de la v1.**
   - En llama.cpp solo existen dentro de la arquitectura Kimi-K3 (MLA + KDA + MoE latente).
   - transformers no tiene una clase nativa para ellos.
   - Los kernels de KDA en la T4 no están probados.
   - Quedan como línea de investigación, fuera del camino crítico.
4. **Entrenar con la clase de transformers más nuestras piezas de velocidad:**
   - MoE con bmm registrado en la interfaz de expertos de transformers.
   - Residuo en FP32.
   - Gradientes en FP16 entre GPUs.
   - Prefetch explícito de FSDP2.
   - Momento de Muon en la RAM como opción.
   - Lo mide la **T0.2 v2**.
5. **El notebook T0.2 del formato A ya no se corre.** Lo reemplaza la T0.2 v2. Además, su prueba de `batched_mm` se quedaría sin memoria: ese kernel de transformers copia los pesos de los expertos para cada token.

**Siguiente paso:** con el visto bueno de Pipe, pasar el modelo y el entrenamiento a AFMoE y armar la T0.2 v2 (~1 h de 2×T4).

## 2026-11-12 · Entran los archivos crudos del banco v1

- **Qué:** se copiaron sin editar `resultados.json`, `reporte.txt` y `logs/` de la salida del notebook en Kaggle (el zip que bajó Pipe). Quedan junto a la copia congelada del script y `salida_kaggle.txt`.
- **Dónde:** PC de Pipe (Windows), sin acelerador: solo se copiaron archivos.
- **Archivos:** `results/banco_t4_v1/resultados.json`, `results/banco_t4_v1/reporte.txt` y `results/banco_t4_v1/logs/` (22 logs; 10 salieron vacíos de Kaggle).
- **Conclusión:** la evidencia del banco v1 queda completa. Ojo con una línea: `reporte.txt` dice que los kernels de KDA no corren en FP16, pero el error real fue `ModuleNotFoundError: No module named 'fla.ops'` (`salida_kaggle.txt`, líneas 61–79). Vale lo de la entrada del banco v1: KDA no se probó.
- **Siguiente paso:** sigue pendiente el visto bueno de Pipe a la propuesta v1.2.

## 2026-11-12 · v1.2 aprobada

- Pipe aprobó la propuesta v1.2.
- **Formato:** AFMoE.
- **Balanceo:** SMEBU más una pérdida pequeña por secuencia.
- **Fuera de la v1:** el MTP, AttnRes y KDA.
- **Entrenamiento:** la clase de transformers más las piezas de velocidad.
- `docs/DECISIONS.md` marca con ⛔ las decisiones que quedan reemplazadas (D02, D03, la RoPE parcial de D04, el router de D05 y D07). El cuerpo de `DISENO.md` se reescribe con los números de la T0.2 v2.

## 2026-11-12 · T0.2 v2 lista para Kaggle

- **Qué se construyó:**
  - **`ludwig_lm/afmoe.py`.** Envuelve `AfmoeForCausalLM` sin cambiar el formato del checkpoint:
    - kernel de expertos con bmm y relleno, registrado en la interfaz de expertos de transformers;
    - router en FP32 que anota sus decisiones sin contarlas dos veces cuando el checkpointing recalcula;
    - `expert_bias` como buffer replicado;
    - balanceador SMEBU o de signo;
    - pérdidas: CE por bloques con la cabeza atada, z-loss de salida, pérdida por secuencia y z-loss del router;
    - inicialización con las normas de salida en 1/√26.
  - **`ludwig_lm/muon.py`.**
    - Distingue el `q_proj` de AFMoE, que no trae la compuerta adentro.
    - Manda el router a AdamW.
    - Puede guardar el momento en la RAM de la CPU como DTensor sobre una malla de CPU, para que el checkpoint distribuido lo guarde completo.
  - **`scripts/bench_afmoe.py`.** Banco del entrenamiento real:
    - modelo construido directo en cada GPU y luego fragmentado;
    - FSDP2 con gradientes en FP16 y prefetch explícito;
    - residuo en FP32 con autocast;
    - modo de 60 pasos con el texto de Markov del banco v1;
    - prueba del checkpoint completo, que incluye el bias y el momento del balanceador.
  - **`notebooks/t0_2v2_afmoe_2xT4.ipynb`**, generado como siempre desde `scripts/make_notebooks.py`.
- **Probado en CPU** (sandbox del chat de diseño, 2 procesos gloo, modelo diminuto):
  - El bmm con relleno da **exactamente** lo mismo que los expertos de transformers.
  - El router anota una vez por capa MoE aunque el checkpointing lo recalcule.
  - Con autocast, el residuo se queda en FP32.
  - SMEBU y el signo mueven el bias en la dirección correcta.
  - Las tres variantes de kernel y precisión corren.
  - El checkpoint se restaura exacto: pesos, bias y momento del balanceador.
  - En 40 pasos con texto de Markov, SMEBU (λ = 0.01) terminó con la carga máxima en 2.27× el promedio y 0 expertos sin tokens. El signo fijo (0.001) terminó en 3.63× con 1 experto sin tokens.
- **Lo que solo se puede probar en las T4:**
  - el momento en la CPU (memoria fijada y malla de CPU);
  - los gradientes en FP16 por NCCL;
  - la memoria real con 8 secuencias de 2K;
  - 16K de contexto.
- **Un cambio de memoria:** la pérdida va en bloques de 1,024 tokens, no de 4,096. Con 64K de vocabulario, un bloque de 4,096 pide ~3.8 GB temporales.
- **Siguiente:** correr el notebook en Kaggle (GPU T4 x2) y guardar `results/t0_2v2.jsonl`.

## 2026-11-12 · T0.2 v2, primer intento: sin memoria

- **Dónde:** Kaggle, 2× T4, torch 2.11 + CUDA 13.0, código `10a7d88` subido como dataset.
- **Resultado:** las mediciones de la A a la F se quedaron sin memoria en el primer micro-paso, antes de medir nada. Salida: `results/t0_2v2_intento1/`.
- **Causas** (dos errores del código, no de la T4):
  1. transformers inicia el router de AFMoE en cero. Todos los puntajes valen 0.5, así que los 16,384 tokens eligen los mismos 4 expertos, y el bmm con relleno reservó espacio para 16,384 tokens en los 40 expertos: 1.25 GiB por buffer (A, D, E, F) y 640 MiB (C).
  2. En la T4, SDPA con `enable_gqa` cae a un kernel que guarda los pesos de atención B×H×T×T en FP32: los 2.00 GiB de la medición B, en la primera capa global.
- **Arreglo** (patch 0004):
  - El router arranca con N(0, 0.02).
  - En GPUs anteriores a Ampere se repiten las cabezas KV en vez de usar `enable_gqa`.
  - Atención causal directa cuando la ventana cubre la secuencia.
  - Loop por experto si el más cargado pasa de 2× el promedio.
  - El notebook baja a 4 secuencias si 8 no caben, y los entrenamientos van con 4 × 2.
- **Probado en CPU:**
  - El bmm y el loop dan exactamente lo mismo que transformers, en salidas y gradientes.
  - Al inicio, la carga máxima quedó en 1.5–1.8× el promedio, en vez de 4× (modelo diminuto).
  - La atención causal directa da los mismos logits.
- **Siguiente:** subir el código nuevo como versión del dataset y repetir la T0.2 v2.

## 2026-11-12 · T0.2 v2, primer intento: lo que agrega el log completo

- **Qué:** la entrada anterior se escribió antes de que terminara la corrida. El log completo (`results/t0_2v2_intento1/salida_kaggle.txt`) muestra que se quedaron sin memoria **las 13 mediciones**, no solo de la A a la F:
  - G (4 secuencias) completó el paso 0, con la carga máxima en 10.00× el promedio (el máximo posible con top-4 de 40), y se cayó en el paso 1 pidiendo 542 MiB.
  - J, K, L y M pidieron los mismos 1.25 GiB que la A.
  - H (4K) pidió 1 GiB, e I (16K), 16 GiB.
- **Dónde:** PC de Pipe, leyendo el log. No corrió nada.
- **Pregunta abierta:** los 16 GiB de la I son 1 × 16 × 16,384² × 4 bytes, una matriz de atención completa en FP32, y el 1 GiB de la H no cuadra con ninguna de las dos causas. El patch 0004 solo quita la máscara cuando la ventana cubre toda la secuencia (hasta 2K): a 4K y 16K las capas locales siguen recibiendo una máscara explícita, y su memoria en la T4 no se ha medido.
- **Siguiente:** en el segundo intento, mirar primero la H y la I.

## 2026-11-12 · T0.2 v2, segundo intento: todo cabe

- **Qué:** la T0.2 v2 completa con el código `60a341f` (patch 0004). Un primer arranque se cayó a los 10 s porque el dataset no estaba agregado al notebook (`IndexError` al buscar `ludwig_lm/`) y no midió nada.
- **Dónde:** Kaggle, 2× T4, torch 2.11 + CUDA 13.0, código subido como dataset. Duró 68 min.
- **Archivos:** `results/t0_2v2_intento2/salida_kaggle.txt` (el log, copiado del visor de Kaggle). Falta agregar el `t0_2v2.jsonl` de la salida del notebook.
- **Resultado:** las 13 mediciones terminaron bien, con 0 pasos saltados en FP16. En los entrenamientos de 60 pasos, la escala de la pérdida se quedó en 32,768 y no hubo expertos muertos.

| Medición | tokens/s | Frente a A | Pico reservado |
|---|---|---|---|
| A · base: bmm con relleno, residuo FP32, gradientes FP16, prefetch, 8 × 2K por GPU | 2,930 | — | 14.33 GiB |
| B · loop por experto | 3,436 | +17.3% | 14.3 GiB |
| C · residuo FP16 | 2,918 | −0.4% | 13.67 GiB |
| D · gradientes FP32 | 2,762 | −5.7% | 14.33 GiB |
| E · sin prefetch | 2,734 | −6.7% | 14.33 GiB |
| F · momento en la RAM de la CPU | 2,831 | −3.4% | 12.76 GiB |
| G · 4 secuencias por GPU | 2,242 | −23.5% | 12.77 GiB |
| H · 4K, 4 secuencias | 2,240 | | 14.33 GiB |
| I · 16K, 1 secuencia | 1,228 | | 14.33 GiB |
| J · checkpoint completo | 2,754 | | 14.32 GiB |

- **Checkpoint (J):** 11.29 GiB; guardar tomó 53.6 s y cargar 47.8 s; la restauración fue exacta.
- **Balanceo** (60 pasos de texto de Markov, 4 secuencias × 2 micro-pasos):

| | Pérdida | Carga máx/media al final (pico) | tokens/s |
|---|---|---|---|
| K · signo fijo, 0.001 | 11.35 → 1.86 | 7.57 (7.97) | 1,995 |
| L · SMEBU, λ = 0.01 | 11.35 → 1.87 | 2.41 (6.47) | 2,318 |
| M · SMEBU, λ = 0.001 | 11.35 → 1.86 | 6.86 (7.64) | 1,991 |

- **Lo que muestran los números:**
  - La pregunta abierta de la entrada anterior queda respondida: 4K y 16K caben.
  - La base da ~2,370 h para 25B (16.9 semanas a 140 h/semana), dentro del rango del diseño (1,750–2,800 h).
  - El loop por experto le gana al bmm con relleno por 17.3%. En el banco v1, con otro modelo, había sido al revés.
  - A, B, D, E, H, I y J llegan a 14.3 GiB reservados o más: la alarma del diseño (5.4) y casi el techo de la T4 (14.56 GiB). La G0 pide un pico ≤ 13.5 GiB: en estas pruebas cortas solo lo cumplen F, G y los entrenamientos de 4 × 2. F también pasa los 2,600 tokens/s de la G0.
  - Solo SMEBU con λ = 0.01 mantiene el balanceo (2.41× al final), y es el más rápido entrenando. La pérdida es la misma en los tres.
- **Preguntas para el chat de diseño:** qué piezas van al entrenamiento real (B y F no se midieron juntas), con cuánto margen de memoria, y si SMEBU con λ = 0.01 queda fijo.
- **Siguiente:** el chat de diseño fija las piezas, el micro-lote y el balanceo. Después viene la T0.3 (estabilidad en FP16 con el LR pico).

## 2026-11-12 · Entra el `t0_2v2.jsonl` del segundo intento

- **Qué:** se agregó la salida del notebook, con una fila por medición. Las 13 filas coinciden con el log en tokens/s y en memoria reservada.
- **Dónde:** PC de Pipe, sin acelerador.
- **Archivos:** `results/t0_2v2_intento2/t0_2v2.jsonl`. Llegó copiado a mano, con fines de línea de Windows y sin el salto final; se guardó con los fines de línea del notebook. Pesa 18,807 bytes, lo mismo que muestra Kaggle (18.81 kB), y el texto no cambió.
- **Lo que agrega al log:**
  - **Memoria asignada** además de la reservada: la base asigna 12.17 GiB (reserva 14.33), la medición más alta es la I a 16K con 12.92 GiB, y con el momento en la CPU (F) son 10.45 GiB.
  - **MFU:** 7.37% en la base, 8.65% con el loop y 3.59% a 16K.
- **Pregunta abierta:** la G0 (5.7) no dice si su tope de 13.5 GiB es de memoria reservada o asignada. Con la asignada, todas las mediciones lo cumplen; con la reservada, solo F, G y los entrenamientos de 4 × 2. El banco v1 usaba la reservada.
- **Siguiente:** el mismo de la entrada anterior.

## 2026-11-13 · Respuestas a la T0.2 v2 y bucle de entrenamiento (patches 0005 y 0006)

- Qué: el chat de diseño respondió las preguntas de la T0.2 v2 y mandó el bucle de entrenamiento real.
- Respuestas:
  1. Piezas: loop por experto + residuo FP32 + gradientes FP16 + prefetch + momento de Muon en la RAM,
     8 × 2K por GPU. Sin el momento en la RAM el loop reserva 14.3 GiB y no pasa la G0. Juntas: ~3,300 tokens/s
     y ~12.7 GiB esperados; la T0.3 + T2 mide la combinación.
  2. SMEBU λ = 0.01 queda; se revisa con texto real (sigue si la carga máx/media < 3 y no muere ningún experto).
  3. El tope de 13.5 GiB de la G0 es memoria reservada, como el banco v1.
- Cambios: scripts/train.py (bucle real), ludwig_lm/data.py (lector provisional hasta la T1),
  ludwig_lm/checkpoint.py (reanudación verificada bit a bit + hash del primer lote), scripts/test_train_cpu.py,
  notebooks/t0_3_t2_lr_2xT4.ipynb; DECISIONS (P2a, P5a, D16a, P6–P8), DISENO y READMEs.
- Errores corregidos (P8): el embedding del EOS (id 0) quedaba fijo por padding_idx; set_state_dict pasaba el
  momento de Muon a FP32 al cargar (la prueba J de la T0.2 v2 no revisaba su tipo).
- Dónde: chat de diseño; probado en CPU, 2 procesos, modelo diminuto: test_train_cpu.py da PASS.
- Pendiente: el LR pico de Ludwig 1 (el barrido está centrado en 1e-3 / 3e-4, los de Trinity Nano).
- Siguiente: 3 corridas en paralelo (cuentas 1–3): lr-x0.5/0.5, lr-x1/1.0, lr-x2/2.0.

## 2026-11-13 · El barrido de la T2 usa el LR del Ludwig 1 (patch 0007)

- Qué: la receta del Ludwig 1 es el ×1: Muon 1.5e-3 (3× la base; el A/B del 31 de octubre eligió ×3),
  AdamW 5e-4, weight decay 0.1 aplicado con el LR de AdamW también a las matrices de Muon. Antes el decay de
  Muon usaba su propio LR: con estos picos habría decaído 3 veces más rápido que en el Ludwig 1.
- La escala de Muon ya era la misma en los dos (Moonlight, 0.2·√max(filas, columnas)): los LR se comparan directo.
- Corridas: lr-x0.5 = 7.5e-4 / 2.5e-4 · lr-x1 = 1.5e-3 / 5e-4 · lr-x2 = 3e-3 / 1e-3 (Muon / AdamW).
  Calentamiento de 100 pasos y enfriamiento en el último 20%, como en el Ludwig 1.
- Dónde: chat de diseño; test_train_cpu.py da PASS, con una prueba nueva del weight decay.
- Resuelto: el pendiente del LR pico del Ludwig 1 de la entrada anterior.

## 2026-11-13 · Pruebas en CPU de los patches 0005–0007 en el PC

- **Qué:** las pruebas que piden las reglas del repo antes del push: pyflakes, la prueba lógica de `bench_afmoe.py` con `--ckpt-test` y `scripts/test_train_cpu.py`.
- **Dónde:** PC de Pipe, Windows sin GPU: Python 3.12, torch 2.15.0+cpu, transformers 5.22.2, 2 procesos con gloo.
- **Resultado:** todo pasa. pyflakes, sin errores; `bench_afmoe.py`, `status=ok` y checkpoint restaurado exacto; `test_train_cpu.py`, **PASS** en todas sus comprobaciones, incluidas la del weight decay de Muon y la reanudación bit a bit.
- **Problema de Windows:** `torchrun` no arranca con torch 2.15. Sus dos formas de coordinar los procesos (`--standalone` y la estática) crean el `TCPStore` sin pasar `use_libuv`, y torch para Windows no trae libuv; `USE_LIBUV=0` solo lo lee `init_process_group`. Las pruebas se corrieron lanzando los 2 procesos a mano con las variables que pone `torchrun` (`RANK`, `WORLD_SIZE`, `MASTER_ADDR`, `MASTER_PORT`) y `PYTHONUTF8=1` (la consola de Windows no imprime el "≈" de la línea `[result]`), sin cambiar el código ni las comprobaciones. En Kaggle, que es Linux, no aplica.
- **Siguiente:** las tres corridas de la T0.3 + T2 en Kaggle.

## 2026-11-13 · El repo pasa a público

- **Qué:** el repo se publica en GitHub, en `FelipeGarciaRpo/ludwig-lm`. Antes se rehízo el repositorio de GitHub desde cero y se limpió el historial: salió un archivo de notas de trabajo, que queda solo en el PC de Pipe, y se ajustó la redacción de unas frases de la bitácora, de los notebooks y del encabezado de la copia del banco v1. No cambió ningún dato, resultado ni línea de código.
- **Dónde:** PC de Pipe.
- **Identificadores:** al limpiar el historial cambiaron los de todos los commits menos el primero. Los zips del código que se subieron a Kaggle se armaron con los identificadores viejos:

| Antes | Ahora | Qué es |
|---|---|---|
| `cc3dbd4` | `10a7d88` | código del primer intento de la T0.2 v2 |
| `5735d38` | `60a341f` | código del segundo intento de la T0.2 v2 |
| `51f037e` | `52f5b0e` | código de las tres corridas de la T0.3 + T2 |

- **Siguiente:** el chat de diseño trabaja sobre el repo público en vez de recibir bundles. Los resultados de la T0.3 + T2 se registran con el código `52f5b0e`.

## 2026-11-14 · T0.3 + T2: las tres corridas de LR

- **Qué:** tres corridas de 400 pasos (~105M tokens) con el LR del Ludwig 1 ×0.5, ×1 y ×2 (Muon 7.5e-4 / 1.5e-3 / 3e-3; AdamW 2.5e-4 / 5e-4 / 1e-3), con FineWeb-Edu y el tokenizador de SmolLM2 como provisionales.
- **Dónde:** Kaggle, 2× T4, en tres cuentas; torch 2.11 + CUDA 13.0; código `52f5b0e` subido como dataset. Duraron entre 8.1 y 8.9 h.
- **Archivos:** `results/t0_3_t2/`: un `.jsonl` por corrida, su prueba de guardado y reanudación y su gráfica. Los `.jsonl` llegaron copiados a mano, con fines de línea de Windows; se guardaron con los del notebook, y el de ×0.5 coincide con su log en los pasos y evaluaciones que se compararon. Los logs de Kaggle no se guardaron.

| | ×0.5 | ×1 (Ludwig 1) | ×2 |
|---|---|---|---|
| Val, bits por byte, antes del enfriamiento | 1.4013 | 1.2879 | 1.2119 |
| Val, bits por byte, al final | 1.3470 | 1.2223 | **1.1516** |
| tokens/s en la última hora | 3,601 | 3,428 | 3,293 |
| Carga máx/media desde el paso 100: media / máx / pasos sobre 3 | 1.64 / 2.99 / 0 | 1.79 / 3.15 / 1 | 2.70 / 7.27 / 65 |
| Ganancia máxima de qk | 1.14 | 1.29 | 1.59 |

- **Resultado:**
  - Las tres son estables: 0 NaN, 0 pasos saltados por FP16 o por picos, 0 alarmas y la escala de FP16 fija en 32,768.
  - Memoria pico: 12.92 GiB reservados (12.17 asignados) en las tres.
  - La prueba de guardado y reanudación salió exacta en las tres: el estado bit a bit, el primer lote y la validación.
  - Ninguna evaluación encontró expertos muertos. Hubo expertos sin tokens en algunos pasos solo durante el calentamiento.
- **Regla de decisión (P6, fijada antes de correr):** las tres cuentan. Gana ×2: ×1 queda 6.1% arriba y ×0.5, 17% arriba, así que no hay empate. Como ×2 es un extremo, la regla pide correr ×4 antes de decidir.
- **Preguntas abiertas para el chat de diseño:**
  - En ×2 el balanceo no cumple la condición de SMEBU (carga máx/media bajo 3): 65 de 300 pasos pasan de 3, con un pico de 7.27. En ×0.5 y ×1 sí la cumple.
  - La velocidad baja con el desbalance: ×2 va 8.6% más lento que ×0.5 (~2,109 h para 25B, contra ~1,929).
  - La ganancia de qk sube con el LR (1.59 en ×2). En un tronco 200 veces más largo hay que vigilarla.
- **G0 (5.7):** con datos provisionales ya se cumplen tres de las cinco condiciones: más de 6 h sin NaN y con la escala estable, más de 2,600 tokens/s y menos de 13.5 GiB. Faltan los guardados en Hugging Face con la reanudación en otra cuenta y los 50 pasos a 16K, y todo con el lector y el tokenizador reales.
- **Siguiente:** el chat de diseño decide si se corre ×4, como pide la regla, y qué hacer con el balanceo de ×2. Mientras, el tokenizador de 64K corre en Kaggle, en CPU.

## 2026-11-14 · Segunda ronda de la T2 y regla del LR del tronco (patch 0008)

- Qué: el chat de diseño revisó la primera ronda y preparó la segunda.
- Lectura de la primera ronda:
  - La diferencia de velocidad entre corridas es de las máquinas: dentro de cada corrida la velocidad no
    cambia con la carga (correlación −0.07 / +0.17 / +0.01 desde el paso 100; ×2 va igual de rápido con
    la carga en 7.2× que en 2.1×).
  - En ×2 sí hubo un episodio de desbalance: las ventanas de 50 pasos que terminan en 300 y 320 llegaron
    a 3.6× y 4.2×; SMEBU lo corrigió en ~30 pasos y en el 400 todas las capas quedan bajo 1.11×. El balanceo
    se juzga por capa en esa ventana, y λ escala con el LR: 0.01 × el multiplicador (P2b).
  - La ganancia de qk crece casi lineal con el LR constante y se frena con el enfriamiento.
- Decisión (P9, fijada antes de la segunda ronda): el mejor LR baja con la duración del entrenamiento
  (exponente ~0.32 en la literatura, para AdamW y para Muon). Se mide aquí con lr-x4 (400 pasos, λ 0.04)
  y lr-x1-1200 / lr-x2-1200 (siguen ×1 y ×2 desde el paso 320 hasta 1,200, con λ 0.01).
  scripts/lr_horizon.py lo lleva a los 25B del tronco; con la primera ronda sola da ×1.
- Cambios: scripts/lr_horizon.py; notebook con LAMBDA, PRUEBA y REANUDAR = "auto"; DECISIONS (P6a, P2b, P9),
  recuadro del DISENO y READMEs con los resultados de la primera ronda.
- Dónde: chat de diseño; probado en CPU: test_train_cpu.py da PASS y la continuación en dos sesiones con
  REANUDAR = "auto" sale exacta.
- Siguiente: la segunda ronda en tres cuentas.

## 2026-11-14 · Tokenizador de 64K: corrida completa

- **Qué:** `tokenizador_64k_v1_2.py` en Kaggle, completo: muestra de 1.2 GB de las 23 fuentes de la mezcla v3, con barrido de 0.3, 0.6 y 1.2 GB. Antes pasó una prueba en modo rápido, cuya salida no se guardó.
- **Dónde:** Kaggle, CPU, sin GPU; tokenizers 0.23.3. Tardó 56 min, con 4.7 GB de RAM pico.
- **Archivos:** `results/tokenizador_64k/con_transweb/`: el tokenizador (`tokenizer.json`, sha1 `0b7da8fdb062`), su reporte y una copia del script.
- **Resultado:**
  - Pasan todas las pruebas del script: 65,536 tokens, los ids especiales en orden (EOS 0, pad 1, `<think>` 4, FIM 10–13), los 256 bytes, ida y vuelta exacta y ningún token de control desde texto crudo. En el PC se repitieron por separado, con el mismo resultado, y el sha1 coincide.
  - Bytes por token: inglés 4.496, español 4.598, código 3.708, matemática 3.413. En la mezcla del tronco, 4.159, contra 3.551 de SmolLM2, 3.719 de OLMoE y 4.034 de Qwen3 (151K).
  - Tokens por palabra: 1.37 en inglés y 1.33 en español (SmolLM2: 1.38 y 2.08).
  - En textos que no vio (los documentos y el código del repo), usa 20% menos tokens que SmolLM2 en español, 7% menos en inglés y 12% menos en Python.
  - 236 tokens no aparecen en 100 MB de texto (0.36%).
  - La muestra alcanza: de 0.3 a 1.2 GB, la compresión del tronco sube solo de 4.151 a 4.159. Las otras mezclas de la muestra quedan a menos de 0.2%.
- **Ojo:** la corrida usó TransWeb-Edu (9% de la muestra), aunque se había acordado `USAR_TRANSWEB = False` mientras no se confirme su traductor.
- **Siguiente:** decidir si se repite sin TransWeb-Edu (~1 h de CPU) antes de fijarlo. Después, el tokenizador entra a la T1 y a la G0.

## 2026-11-14 · Rutas de la T0.1 antes de publicar

- **Qué:** en los tres resultados crudos de la T0.1 (`results/t0_1_stock.json`, `t0_1_patched.json` y `t0_1c_afmoe.json`), la ruta de la máquina donde corrió la prueba se cambió por `/home/user/` en todo el historial, por decisión de Pipe antes de publicar el repo. Es la única excepción a la regla de no editar resultados crudos: no cambió ningún número ni ninguna otra línea, y los tres archivos se leen igual que antes.
- **Dónde:** PC de Pipe.
- **Identificadores:** al reescribir el historial cambiaron otra vez los de todos los commits menos el primero, y las referencias de los documentos ya apuntan a los nuevos. Para los zips que están en Kaggle:

| Zip en Kaggle | Ahora | Qué es |
|---|---|---|
| `51f037e` | `52f5b0e` | código de la primera ronda de la T0.3 + T2 |
| `292f882` | `3e4f66c` | código de la segunda ronda de la T2 |

- **Siguiente:** publicar el repo.

## 2026-11-14 · Tokenizador fijado, T0.1b y rutas sin usuario (patch 0009)

- **Qué:**
  - El tokenizador de 64K queda fijado tal como salió (P10) y vive en `tokenizer/`. El script que lo hizo pasa a `scripts/train_tokenizer.py`, sin cambios.
  - No se repite sin TransWeb-Edu: su traductor es Mistral-7B-Instruct-v0.1 (Apache 2.0) y el dataset es ODC-By, así que es 🟢 (D20).
  - La T0.1b, con `scripts/smoke_tokenizer.py`: el tokenizador final en llama.cpp, en el formato AFMoE.
  - `load_tokenizer` pasa al modo datos de verdad (P11). Con `encode_special_tokens` solo, un `<think>` escrito en una página web salía como el id 4.
  - `configs/ludwig2_afmoe.json` queda con padding 1 y BOS 0 (P12).
  - `train.py` y el notebook de la T0.3 + T2 escriben las rutas de Kaggle sin el usuario (`/kaggle/input/notebooks/<usuario>/…`): en los `.jsonl`, en lo que imprimen y en los metadatos del checkpoint.
  - Al reanudar, los argumentos se comparan sin el usuario por los dos lados. Así, un checkpoint viejo, con el usuario, no marca cambios falsos.
- **Dónde:** chat de diseño, en CPU. llama.cpp `61dbf49` (13 nov 2026), compilado solo `llama-tokenize`: 8 min con 2 núcleos.
- **Archivos:**
  - `tokenizer/`: los 4 archivos de `results/tokenizador_64k/con_transweb/` y un README.
  - `scripts/train_tokenizer.py`, `scripts/smoke_tokenizer.py` y `results/t0_1b_tokenizer.json`.
- **Resultado:**
  - La T0.1b pasa:
    - El pre-tokenizador es `qwen2`.
    - 17 de 17 textos tokenizan igual que en Hugging Face: prosa en inglés y español, código, LaTeX, chat, `<think>`, herramientas y FIM.
    - llama.cpp detecta BOS 0, EOS 0, fin de turno 3, padding 1 y los seis de FIM, y para de generar en 0, 3, 13, 14 y 15.
  - `test_train_cpu.py` da PASS, con dos pruebas nuevas: el tokenizador real en modo datos (ningún id de control desde texto, ida y vuelta exacta) y las rutas sin usuario.
- **Ojo:**
  - La primera corrida de la T0.1b falló por tres cosas. Dos eran del arnés:
    - `llama-tokenize` interpreta escapes por defecto: el `\to` de LaTeX se volvió tabulador + `o`. Ahora va con `--no-escape`.
    - En el llama.cpp actual, los tokens especiales solo salen en el log con `-lv 4`.
  - La tercera era real: sin `bos_token_id` en el config, llama.cpp toma como BOS el id 11, que aquí es `<|fim_middle|>`.
  - Esa primera corrida no se guardó: medía el arnés, no el tokenizador.
  - El hash del vocabulario (`b01d3ee0…`) es nuevo para llama.cpp. Hasta que se registre (un PR que escribe Pipe), los GGUF se convierten con `scripts/convert_gguf.py`.
  - La segunda ronda de la T2 sigue con su zip (`3e4f66c`): nada de esto la toca. Sus `.jsonl` que ya traen el usuario se enmascaran al subirlos, con su nota (regla 6).
- **Siguiente:** el relevo con los checkpoints en Hugging Face y respaldo en Kaggle, y el lector de la T1.

## 2026-11-14 · Verificación independiente del tokenizador, en `results/`

- **Qué:**
  - Los números de la verificación con textos que el tokenizador nunca vio ya estaban en la entrada del tokenizador y ahora en los README, pero faltaba su archivo crudo (regla 1).
  - Se repitió sobre los documentos y el código del repo en `3e4f66c`, el commit de cuando se corrió por primera vez, y dio lo mismo.
- **Dónde:** el PC de Pipe, en CPU, con tokenizers 0.23.3. El tokenizador de SmolLM2 se bajó de Hugging Face.
- **Archivos:** `results/tokenizador_64k/verificacion_textos_repo.txt`.
- **Resultado:**
  - El sha1 coincide con el reporte, los ids 0–255 están en orden y en modo datos ninguna cadena de control escrita en el texto sale como id de control. La ida y vuelta es exacta.
  - Frente a SmolLM2 usa 20.4% menos tokens en español (`DISENO.md` y `BITACORA.md`), 7.2% menos en inglés (`README.md` y `DECISIONS.md`) y 12.0% menos en Python (`ludwig_lm/` y `scripts/`).
- **Ojo:** el patch 0009 no traía `README.es.md` ni la fila de `results/t0_1b_tokenizer.json` en `results/README.md`. Se agregaron aparte, con el mismo contenido que `README.md`.
- **Siguiente:** nada; la entrada solo cierra la regla 1 para esos números.

## 2026-11-14 · Segunda ronda de la T2: ×4 a 400 pasos

- **Qué:** la corrida ×4 de la segunda ronda (P9): Muon 6e-3 y AdamW 2e-3, SMEBU con λ = 0.04 (P2b) y 400 pasos de 0.25M tokens, igual que la primera ronda, con FineWeb-Edu y el tokenizador de SmolLM2 como provisionales.
- **Dónde:** Kaggle, 2× T4, con el código del zip `292f882` (= `3e4f66c`). Duró 8.2 h.
- **Archivos:**
  - `results/t0_3_t2/lr-x4.jsonl`, `lr-x4-prueba.jsonl` y `lr-x4.png`.
  - Los `.jsonl` llegaron con CRLF y sin salto final, como en la primera ronda. Se restauraron (231,348 y 8,937 bytes) y se revisaron fila por fila: 413 y 14 filas, con los pasos 0–399 seguidos.
  - No traen rutas con usuario: la corrida empezó de cero.
- **Resultado:**

| | ×0.5 | ×1 | ×2 | ×4 |
|---|---|---|---|---|
| Val, bits por byte, antes del enfriamiento | 1.4013 | 1.2879 | 1.2119 | 1.1884 |
| Val, bits por byte, al final | 1.3470 | 1.2223 | 1.1516 | **1.1284** |
| tokens/s en la última hora | 3,601 | 3,428 | 3,293 | 3,588 |
| Ganancia máxima de qk | 1.14 | 1.29 | 1.59 | 2.14 |
| Entropía del router al final | 3.450 | 3.262 | 2.865 | 2.185 |

  - **Estable:**
    - Sin NaN y sin pasos saltados.
    - Escala de FP16 fija en 32,768 y 12.92 GiB reservados.
    - La prueba de reanudación es exacta: el estado y el primer lote coinciden y la val sale igual.
  - **×4 gana a 400 pasos,** 2.0% por debajo de ×2. La parábola en log2 del LR tiene su mínimo en ×3.81 a 105M tokens.
  - **`scripts/lr_horizon.py` con las cuatro da ×1 para el tronco:** ×0.94 con el exponente 0.32 de la literatura. El exponente propio sale de las corridas de 1,200 pasos.
- **Preguntas abiertas para el chat de diseño:**
  - **Balanceo por ventanas (P2b):** en ×4 ninguna ventana pasa de 3; la mayor es 2.30, en la capa 14 y el paso 320. Pero en las capas 4–15 la media sube durante toda la corrida (1.08 en el paso 100, 1.49 en el 200, 1.90 en el 400) y no baja en el enfriamiento. En ×1 y ×2, esas capas bajan a 1.02 en el paso 400.
  - **Balanceo por paso:** desde el paso 100, la carga máx/media de ×4 pasa de 3 en 289 de 300 pasos (media 6.40, máxima 8.32). Con la entropía del router más baja de las cuatro, el router se concentra más cuanto más alto es el LR.
  - **qk:** la ganancia sigue subiendo con el LR (2.14 en ×4).
- **Siguiente:** esperar lr-x2-1200 y lr-x1-1200 y volver a correr `scripts/lr_horizon.py` (P9). lr-x1-1200 corre desde cero: hasta el paso 320 tiene el mismo calendario y los mismos datos que el ×1 de la primera ronda, así que sus evaluaciones de los pasos 50 a 300 deberían coincidir.

## 2026-11-14 · Segunda ronda de la T2: ×2 de 320 a 800 pasos (se queda ahí)

- **Qué:**
  - lr-x2-1200 siguió desde el checkpoint del paso 320 del ×2 de la primera ronda, con λ = 0.01 y el LR de ×2 fijo. El enfriamiento empezaba en el paso 960.
  - La sesión llegó al paso 800 y paró por tiempo (pausa en el 801).
  - Pipe decidió no reanudarla, porque el notebook no dejaba retomarla.
- **Dónde:** Kaggle, 2× T4, con el código del zip `292f882` (= `3e4f66c`). Duró 11.2 h.
- **Archivos:**
  - `results/t0_3_t2/lr-x2-320-800.jsonl` (tag `lr-x2-1200`), `lr-x2-320-800-prueba.jsonl` y `lr-x2-320-800.png`.
  - Los `.jsonl` llegaron con CRLF y sin salto final. Se restauraron (277,108 y 8,945 bytes) y se revisaron fila por fila: 497 y 14 filas, con los pasos 320–800 seguidos.
  - El `.jsonl` traía dos veces el usuario de Kaggle en la ruta de reanudación (`args.resume` y la fila `resume`). Se cambió por `<usuario>` (regla 6), y es el único cambio.
- **Resultado:**
  - **La reanudación fue exacta:** el estado y el primer lote coinciden, y la val del paso 320 da 1.2119, igual que en la primera ronda.
  - **Estable:**
    - Sin NaN y sin pasos saltados.
    - Escala de FP16 fija en 32,768 y 12.9 GiB reservados.
    - 3,152 tokens/s, en una máquina más lenta.
  - **Val en bits por byte, con el LR fijo:** 1.1572 (paso 400), 1.1179 (500), 1.0933 (600), 1.0733 (700) y 1.0563 (800). En el paso 400, la corrida de la primera ronda, que ya había enfriado, daba 1.1516.
  - **qk y router:** la ganancia de qk sube sin parar, de 1.54 (paso 320) a 2.00 (600) y 2.48 (800). La entropía del router baja de 2.89 a 2.38.
  - **Balanceo (P2b):** las capas 4–15 quedan en ~1.04, pero la capa 0 pasa de 3 en tres ventanas (3.21 en el paso 400, 4.13 en el 450 y 3.35 en el 650), como en la primera ronda. Por paso, la carga máx/media pasa de 3 en 405 de 481 pasos (media 3.98).
- **Ojo (para el chat de diseño):**
  - Sin el enfriamiento, esta corrida no cuenta para `scripts/lr_horizon.py`, que solo usa corridas terminadas. Si lr-x1-1200 tampoco llega al paso 1,200, la regla P9 se queda con el exponente de la literatura, o sea ×1.
  - Propuesta: comparar ×1 y ×2 en el mismo paso, antes del enfriamiento, hasta el paso 800. En la primera ronda, la brecha antes del enfriamiento (6.3%) fue casi igual a la del final (6.1%).
- **Siguiente:** lr-x1-1200 sigue desde el paso 530 por ~7 h, hasta cerca del paso 850.

## 2026-11-15 · Datos del tronco: mezcla v3 y fuentes cerradas

- **Qué:**
  - Pipe eligió la mezcla v3 el 13 de noviembre. Esa decisión no había quedado registrada en la bitácora, y el diseño y los README seguían con la mezcla anterior, que daba 10% al español.
  - Una revisión independiente, hecha en otro chat, cerró los ocho puntos abiertos de la v3 el 14 de noviembre. El 15 midió cuánto del código permisivo de Stack-Edu trae Common Pile. Pipe aceptó sus recomendaciones.
  - Se reescribieron la sección 4 del diseño, su línea de objetivos (sección 1), D17–D19 y los dos README, y se agregaron las decisiones P13–P17.
- **Dónde:** en el chat de la revisión, leyendo shards de Hugging Face. Nada corrió en Kaggle.
- **Archivos:** `results/datos_tronco_v3/revision_fuentes.txt` y `common_pile.txt`. Son el texto recibido sin editar; solo se quitó la línea de destinatarios.
- **Resultado:**
  - **Mezcla del tronco:** inglés 36, español 24, código 28, matemática 10 e instrucción 2, dimensionada para 100B. La revisión no cambió el porcentaje de ningún bloque.
  - **Código:** `common-pile/stackv2_edu_filtered` trae ~90% de los archivos permisivos de Stack-Edu en Python, JS y TS: ≈5.30B / 2.39B / 1.39B tokens, que son 1.9 / 2.7 / 2.5 pasadas a 90B. Reemplaza la descarga de Software Heritage y el recorrido de The Stack v3, y el correo a Software Heritage pasa a ser opcional. HTML y CSS salen de The Stack v1, como en el tokenizador.
  - **DCLM se queda.** La nota de "solo para investigación" de su ficha se anota en la ficha de datos.
  - **Ya tienen fuente:** StackExchange, los notebooks, el texto paralelo (ONU y Europarl), la instrucción (OpenMathReasoning y OpenAssistant) y Stack Overflow.
  - **Texto escrito por modelos:** topes por tipo; la v3 queda en 18.5% del tronco.
  - **No hay prueba proxy de mezcla antes del tronco** (P17). En su lugar, bits por byte por dominio desde el paso 0, revisados a 1B y a 2.25B tokens.
- **Siguiente:** el patch de la T1 del chat de diseño: el pre-tokenizado con estas fuentes. De Common Pile basta bajar los shards de esos lenguajes, ~45 GB.

## 2026-11-15 · Segunda ronda de la T2: ×1 hasta el paso 1,110, y la comparación con ×2

- **Qué:**
  - lr-x1-1200 corrió desde cero con el LR de ×1: 1,200 pasos planeados, con el enfriamiento desde el paso 960.
  - Fueron dos sesiones, de los pasos 0–566 y 567–1,109. Paró por tiempo en el 1,110, 90 pasos antes de terminar el enfriamiento.
- **Dónde:** Kaggle, 2× T4, con el código del zip `292f882` (= `3e4f66c`). Las sesiones duraron 11.3 h y 11.2 h.
- **Archivos:**
  - `results/t0_3_t2/lr-x1-1200.jsonl` (trae las dos sesiones), `lr-x1-1200-prueba.jsonl` y `lr-x1-1200.png`.
  - Los `.jsonl` llegaron con CRLF y sin salto final. Se restauraron (642,509 y 8,939 bytes) y se revisaron fila por fila: 1,144 y 14 filas, con los pasos 0–1,109 seguidos.
  - La ruta de reanudación traía dos veces el usuario de Kaggle. Se cambió por `<usuario>` (regla 6).
- **Resultado:**
  - **Estable:**
    - Sin NaN, sin pasos saltados y sin alarmas. La escala de FP16 subió de 32,768 a 65,536.
    - 3,676 y 3,543 tokens/s, con 12.92 GiB reservados.
    - La reanudación en el paso 567 fue exacta, en el estado y en el primer lote.
  - **Val en bits por byte:** 1.0670 (paso 800), 1.0438 (960, antes del enfriamiento) y 1.0094 (1,100).
  - **×1 contra ×2 en el mismo paso, los dos con el LR fijo:** la ventaja de ×2 baja de 6.65% (paso 300) a 4.09% (400), 2.69% (500), 1.79% (600), 1.35% (700) y 1.01% (800).
  - **El método de P9, aplicado a los valores de antes del enfriamiento:** el mejor LR pasa de ×4.25 (paso 320) a ×1.67 (paso 800). El exponente entre esos dos puntos (~1.0) es mucho más alto que el de la literatura (0.32) y no sirve para extrapolar: llevado a 25B daría ×0.02.
  - **`scripts/lr_horizon.py`** no cuenta esta corrida ni la de ×2, porque ninguna terminó el enfriamiento. Así, la regla P9 se queda con el exponente de la literatura y da **×1**.
  - **Balanceo (P2b):** después del calentamiento ninguna ventana pasa de 3 (la mayor es 1.66, en el paso 850). Por paso, la carga máx/media pasa de 3 en 482 de 1,010 pasos (media 3.01).
  - **qk:** la ganancia sube más lento que en ×2: 1.69 en el paso 800 (en ×2, 2.48) y 1.84 en el 1,100.
  - **Repetición:**
    - Con el mismo código, torch, GPU y datos, lr-x1-1200 no repite bit a bit al ×1 de la primera ronda: los pasos difieren desde el 1 (ce 11.30633 contra 11.30634).
    - Las evaluaciones de los pasos 50 a 300 quedan a 0.11% o menos (paso 300: 1.31315 contra 1.31285).
    - Hay un no determinismo chico en GPU entre corridas. La reanudación sí es exacta.
- **Preguntas abiertas para el chat de diseño:**
  - Confirmar ×1 para el tronco: lo da la regla, y la brecha con ×2 se cierra rápido.
  - El no determinismo en GPU: de dónde sale (por ejemplo, operaciones con sumas atómicas en el backward) y si afecta a la G0, que al reanudar en otra cuenta compara el hash del primer lote.
- **Siguiente:** la T1 y el relevo (patch 0010), y después la G0.

## 2026-11-15 · T1: el constructor de shards y su lector (patch 0010)

- **Qué:**
  - El pre-tokenizado que aprobó Pipe, con las fuentes de la mezcla v3 (P18–P24):
    - `scripts/build_shards.py` (con `ludwig_lm/sources.py` y `ludwig_lm/build.py`) convierte las fuentes en shards de 256 MiB de ids uint16, en cuatro etapas: `plan`, `prepare`, `val` y `train`.
    - La receta, con los ids del Hub, las columnas, los pesos, los dominios de evaluación y los 16 benchmarks, es `configs/data_v3.json`.
  - El lector de shards (`ludwig_lm/shards.py`) entra en `train.py` con `--shards`:
    - la validación por dominio (inglés, español, Python, JS y matemática), con un bits por byte por dominio en cada evaluación;
    - `--meta` para las etiquetas de MeCo;
    - un paro ordenado si se acaban los shards adjuntos.
  - La pérdida acepta una máscara (`ludwig_lm/losses.py`), porque MeCo deja los metadatos fuera de la pérdida. Sin máscara, el cálculo es el mismo de siempre.
  - `notebooks/t1_shards_cpu.ipynb`: la construcción en la CPU de Kaggle, con `plan` primero y después 3 sesiones de 56 shards.
- **Dónde:** chat de diseño, en CPU, sin Hugging Face (no responde desde ahí). Todo se probó sobre un Hub sintético local.
- **Archivos:** los de arriba y `scripts/test_shards_cpu.py`. El tokenizador asigna sus ids reservados 16 y 17 a las etiquetas (`tokenizer/README.md`; `tokenizer.json` no cambia).
- **Resultado:**
  - `test_shards_cpu.py` da PASS (48 revisiones):
    - 10 shards construidos en una sesión y en dos (6 + 4) son idénticos byte a byte.
    - Cada fuente queda a 0.12 puntos o menos de su peso.
    - La página con la pregunta del benchmark sale, y la frase plantilla no cuenta.
    - Ninguna URL entra en dos fuentes, ni una página junto a su reescritura.
    - FIM, la plantilla de chat, la limpieza de código y de HTML, Stack Overflow y OpenAssistant salen como deben.
    - El lector reanuda exacto, también en el modo sin etiquetas.
    - Entrenar con shards y reanudar es bit a bit.
  - `test_train_cpu.py` sigue en PASS.
  - Velocidad del constructor: 460–760K tokens/s con 2 núcleos, con texto sintético.
- **Ojo:**
  - **Cambios al diseño:**
    - La validación son los primeros documentos del último archivo, y el resto de ese archivo sí entrena (P19). Con archivos enteros, el código habría perdido 8% del Python, 6% del JavaScript y 20% del TypeScript.
    - La descontaminación usa hashes exactos en vez de un filtro de Bloom (P20).
  - **Escrito de memoria:** varios nombres de archivos y columnas de la receta, sobre todo los de los benchmarks, y Stack Exchange, Stack Overflow, la ONU y Europarl. Para eso está `plan`: lo que salga ❌ se corrige en la receta, no en el código.
  - **El no determinismo de la segunda ronda nace en el primer backward:**
    - El paso 0 es idéntico en las dos corridas: ce 11.32779, norma del gradiente 3.4302, el mismo lote.
    - El paso 1 ya difiere en el quinto decimal.
- **Siguiente:**
  - El patch 0011: el relevo con Hugging Face, respaldo en Kaggle y candado.
  - En Kaggle: `plan` y después las 3 sesiones de construcción.

## 2026-11-15 · El relevo, el LR del tronco y el plan de la G0 (patch 0011)

- **Qué:**
  - El relevo que aprobó Pipe (P26), con Hugging Face como principal y Kaggle de respaldo: `ludwig_lm/relay.py` y `notebooks/tronco_relevo_2xT4.ipynb`.
    - **El candado** es un *lease* de 2 h en `lock.json`, que se renueva cada 30 min y con cada subida. La valla es el commit con `parent_commit`.
    - **Un checkpoint cada 3 h**, subido mientras entrena, en un solo commit con el índice, la rotación (quedan 2) y la renovación del candado.
    - **Al final de cada turno:** respaldo en el dataset de Kaggle que toque, aplastado del historial y entrega del candado.
  - **El LR del tronco: ×1 (P25).** Los argumentos del tronco quedan en `configs/tronco_v1.json`: 46,800 pasos, 22.536B tokens.
  - **El plan de la G0 (P27):** G0-0, el ensayo del relevo; G0-1, la prueba de 16K; G0-2 y G0-3, los dos primeros turnos del tronco.
  - **El no determinismo de la segunda ronda (P28):** empieza en el primer backward y no afecta la G0.
- **Dónde:** chat de diseño, en CPU, sin Hugging Face ni Kaggle. Un almacén local hizo de Hugging Face, y una carpeta, de Kaggle.
- **Archivos:**
  - `ludwig_lm/relay.py`, `configs/tronco_v1.json` y `scripts/test_relay_cpu.py`.
  - `notebooks/tronco_relevo_2xT4.ipynb`, generado con `make_notebooks.py`.
- **Resultado:**
  - `test_relay_cpu.py` da PASS (23):
    - El candado se niega mientras vive el *lease*. Vencido, otra sesión lo toma, y la primera falla en su próximo commit.
    - Un commit sobre una cabeza vieja se rechaza, y el aplastado deja solo el árbol nuevo.
    - Los respaldos se turnan.
    - Tres turnos en tres "cuentas" dan bit a bit la corrida sin cortes, con reanudación exacta desde el respaldo y desde el almacén.
    - El turno libera el disco: el checkpoint de partida y los locales viejos ya no están cuando se arma el respaldo.
  - Las celdas del notebook (un turno del tronco y el ensayo) corrieron completas contra el almacén local.
  - `test_train_cpu.py` y `test_shards_cpu.py` siguen en PASS.
- **Ojo:**
  - Al terminar sus pasos, `train.py` solo guarda con `--save-final`. La config del tronco lo lleva, porque de ese checkpoint sale la rama. Lo encontró la prueba.
  - **El disco:** en el peor momento, un turno habría tenido ~57 GiB en `/tmp`: el checkpoint de partida, 3 locales y el tar del respaldo, contra los ~73 GB de disco de Kaggle. Quedó en dos checkpoints como máximo (~23 GiB):
    - el de partida se borra después del primer guardado del turno;
    - `keep` 1 en local, porque Hugging Face guarda 2 y los respaldos otros 2;
    - antes del respaldo, solo queda el último.

    La celda de preparación avisa si hay menos de 30 GiB libres.
  - **Lo que solo se puede probar en Kaggle es la G0-0:**
    - la velocidad de subida de ~11 GB a Hugging Face y a Kaggle;
    - `kaggle datasets version` con el token de cada cuenta;
    - el montaje de los datasets de respaldo.
  - **Antes del primer turno, Pipe crea:**
    - la organización y el repo privado del relevo, y el de prueba;
    - los dos datasets de respaldo, vacíos y con los amigos como colaboradores.

    Y fija `COMMIT`.
- **Siguiente:** aplicar 0010 y 0011; el `plan` de la T1 y las 3 sesiones de construcción; después la G0.

## 2026-11-15 · Patches 0010 y 0011: las pruebas en el PC

- **Qué:** se aplicaron los patches 0010 (la T1) y 0011 (el relevo, el LR del tronco y el plan de la G0) sobre `0abcb97`, y se corrieron las pruebas en CPU.
- **Dónde:** el PC de Pipe, en Windows y en CPU. Para que torchrun arranque en Windows, los 2 procesos se lanzan a mano: el código y las pruebas del repo no cambian.
- **Resultado:**
  - pyflakes limpio y notebooks en sincronía.
  - `bench_afmoe.py` en CPU: restauración exacta.
  - `test_train_cpu.py` y `test_relay_cpu.py`: PASS.
  - `test_shards_cpu.py` falla en Windows: `_Files.find` (`ludwig_lm/shards.py`) compara `str(h).endswith(name)`, y en Windows las rutas usan `\` mientras el nombre del manifiesto usa `/`. Con `h.as_posix().endswith(name)`, probado solo en una copia local, da PASS completo. En Kaggle, que es Linux, no pasa.
- **Pregunta abierta para el chat de diseño:** cambiar esa comparación por `as_posix()` en un próximo patch, para que la prueba también pase en Windows.
- **Siguiente:** el `plan` de la T1 en Kaggle con este commit.

## 2026-11-15 · T1, sesión 0: el plan, y dos benchmarks corregidos en la receta

- **Qué:** la sesión 0 de la T1 (`FASE = "plan"`) en Kaggle, con el commit `f971c9b`. Lee el primer archivo de cada fuente y de cada benchmark, y no construye nada.
- **Dónde:** Kaggle, CPU (4 núcleos, 31 GB de RAM). Duró ~2.5 min.
- **Archivos:** `results/t1/plan_intento1_salida_kaggle.txt`, el log copiado del visor de Kaggle.
- **Resultado:**
  - 43 de 45 entradas salieron ✅: las 29 fuentes del tronco y 14 de los 16 benchmarks, con las columnas que espera la receta.
  - `hellaswag-es` y `flores` salieron ❌ ("no files under ''"). Sus archivos son `.jsonl`, y a su entrada en la receta le faltaba `"format": "jsonl"`, así que el constructor buscaba `.parquet`. HellaSwag en español está en `alexandrainst/m_hellaswag`, en `data/es/val.jsonl`. Flores+ está en `dev/` y `devtest/`, como `eng_Latn.jsonl` y `spa_Latn.jsonl`.
  - **Arreglo en `configs/data_v3.json`, antes del primer shard (regla de la T1):** `"format": "jsonl"` en las dos, y `"prefix": "data/es/"` en `hellaswag-es`.
  - Se comprobó contra los archivos reales de Hugging Face con `select_files`: la receta vieja no encuentra nada, y la nueva encuentra `data/es/val.jsonl` y los cuatro de Flores+. Las columnas (`ctx` y `endings`; `text`) ya estaban bien.
  - **Los ejemplos de código del plan muestran otros lenguajes** (PHP en `python`, Java en `javascript`, Swift en `typescript`, Rust en `sql` y `shell`). No es un error: el plan enseña la primera fila del primer archivo, que en Common Pile cae en el límite con el lenguaje anterior, y el constructor filtra cada lenguaje por la lista de archivos permisivos de Stack-Edu.
- **Siguiente:** repetir el `plan` con el commit nuevo. Si sale todo ✅, la sesión 1 de construcción con ese mismo commit.

## 2026-11-16 · T1: el notebook imprime su avance cada 5 minutos

- **Qué:** la sesión 1 de la T1 (commit `a52a76d`) lleva más de 2 h en `[prepare]` sin imprimir nada.
  - Esa etapa baja de Stack-Edu la lista de archivos permisivos de cada lenguaje, y solo escribe una línea al terminar cada uno.
  - Sus parquet vienen en grupos de 1,000 filas (SQL: 2,505 grupos y 10 columnas), así que leerlos con `HfFileSystem` son miles de pedidos chicos. Desde el PC, el de SQL (0.26 GB) tardó 328 s, 0.7 MB/s.
  - A ese ritmo, los seis lenguajes (~6.9 GB) toman ~2.5–3 h, una sola vez: las sesiones siguientes reutilizan `prep/`.
- **Cambio:**
  - En `notebooks/t1_shards_cpu.ipynb`, generado con `make_notebooks.py`, `correr()` imprime cada `LATIDO` = 300 s una línea ⏱ con lo que baja la red, la CPU, la RAM, el tamaño de la salida, los archivos de `prep/` y los shards.
  - Es código de la celda, no del repo: con `COMMIT = a52a76d` en la celda, el constructor y los shards no cambian, y el chequeo de `builder_commit` entre sesiones sigue igual.
- **Siguiente:**
  - Las sesiones 2 y 3 usan el notebook nuevo con el mismo `COMMIT`.
  - Bajar los parquet de Stack-Edu enteros sería mucho más rápido. Queda como pregunta para el chat de diseño, para después de la T1, porque el código no cambia entre sesiones.

## 2026-11-16 · T1: Stack-Edu se lee en orden y una sola vez (patch 0012)

- **Qué:** la sesión 1 de la T1 se quedaba horas en `[prepare]`, bajando ~12 MB/s sin avanzar.
  - La sesión A iba por el segundo archivo de Python a las 2.9 h, recibió un HTTP 503 y murió.
  - La B había bajado 23.7 GB a los 35 min, cuando los seis lenguajes de Stack-Edu suman 6.9 GB.
- **La causa:** `Permissive.build` leía cada archivo con `ParquetFile.read`.
  - Antes de pyarrow 26, eso lee cada columna, a lo largo de todos los grupos de filas, en su propio hilo.
  - Los hilos piden posiciones lejanas del mismo archivo remoto, y la única ventana de lectura anticipada del archivo (4 MiB) se rellena en la posición de cada uno. Cada pedazo de ~20 KB cuesta un bloque entero.
  - **Medido en local,** con un archivo como los de Stack-Edu (grupos de 1,000 filas) detrás de una ventana como la de `HfFileSystem`:

    | pyarrow | Bajado |
    |---|---|
    | 19 | ~163× el archivo |
    | 21 | 37–136×: varía de una corrida a otra, según cómo se turnen los hilos |
    | 26 | 1.0×, porque junta las columnas de cada grupo en una sola lectura |

  - En Kaggle, con 4 núcleos, el ritmo de la A da ~100–200×: uno o dos archivos de Python de ~0.5 GB en 2.8 h, a ~12 MB/s. A ese ritmo, los seis lenguajes eran más de un día de descarga, más de lo que dura una sesión.
- **Cambio** (`ludwig_lm/sources.py`):
  - **`read_columns`** lee un archivo grupo por grupo, en un solo hilo: 1.02× el archivo con pyarrow 19, 21 y 26. `Permissive.build` lo usa, e imprime una línea por archivo con su velocidad.
  - **Las filas de las fuentes** (`iter_rows`) también se leen en un hilo: estaban en ~1.2–1.3× y quedan en 1.02×.
  - **16 MiB por pedido** en vez de 4, así que hay 4 veces menos pedidos al Hub.
  - **Reintentos:**
    - Un error pasajero (conexión caída, tiempo agotado, 429 o 5xx) se reintenta hasta 10 veces, con esperas de 5 s a 2 min (~12 min en total), y el aviso queda en el log.
    - Un 404 o un 401 falla de una.
    - Antes, la lista de Stack-Edu no tenía reintentos, así que un 503 tumbaba la sesión (probablemente lo que mató a la A). Las filas esperaban ~75 s en total.
  - **`shards.py`:** `as_posix()` en `_Files.find`, para que `test_shards_cpu.py` pase en Windows.
  - **El notebook de la T1** imprime las versiones de pyarrow, fsspec y huggingface_hub.
- **Dónde:** chat de diseño, en CPU, sin Hugging Face. Las mediciones con pyarrow 19 y 21 corrieron en entornos aparte.
- **Resultado:**
  - `test_shards_cpu.py` suma 5 chequeos:
    - la lista de Stack-Edu y las filas de un archivo con grupos de 1,000 filas, leídas a través de una ventana como la de `HfFileSystem`, bajan ≤1.1× el archivo;
    - un 503 a mitad de archivo se reintenta y da la misma lista, o las mismas filas;
    - un 404 no se reintenta.
  - Los 5 pasan también con pyarrow 19 y 21.
- **Ojo:**
  - El código del constructor cambió, así que el `COMMIT` de la T1 pasa a ser el de este patch, para las 3 sesiones. Como todavía no hay shards, no se pierde nada.
  - La sesión B no puede terminar `[prepare]` con el código viejo: hay que detenerla.
- **Siguiente:** repetir la sesión 1 con el commit nuevo. `[prepare]` debería tardar ~15 min, y en el log debe salir una línea por archivo de Stack-Edu, a la velocidad de la red.

## 2026-11-16 · Patch 0012: las pruebas en el PC, y una corrección

- **Qué:** se aplicó el patch 0012 sobre `2f4c718` y se corrieron las pruebas en CPU.
- **Dónde:** el PC de Pipe, en Windows y en CPU, con los 2 procesos lanzados a mano.
- **Resultado:**
  - pyflakes limpio y notebooks en sincronía.
  - `bench_afmoe.py`: restauración exacta.
  - `test_shards_cpu.py` (53 revisiones), `test_train_cpu.py` (36) y `test_relay_cpu.py` (23): PASS. La de shards ya pasa en Windows, con el `as_posix()` del patch.
  - **La lectura nueva, contra Stack-Edu de verdad:** `read_columns` sobre `SQL/train-00000-of-00001.parquet` (261 MB) hizo 10 pedidos y bajó 264 MB, 1.01× el archivo, en 358 s.
- **Corrección a la entrada del latido (2026-11-16):**
  - Los 0.7 MB/s medidos desde el PC eran el ancho de banda del PC, no pedidos de más. Aquí pyarrow es 26.0.1, que ya junta las columnas de cada grupo, así que en el PC el código anterior tampoco multiplicaba la lectura.
  - En Kaggle, con un pyarrow anterior al 26, sí la multiplicaba: es la causa que encontró el 0012.
- **Siguiente:** la sesión 1 de la T1 otra vez, con el commit nuevo.

## 2026-11-16 · T1, sesión 1: `prepare` en 47 min, y SQL estaba en otro shard

- **Qué:** la sesión 1 de la T1 con el commit `3260960` (patch 0012).
- **Dónde:** Kaggle, CPU (4 núcleos, 31 GB), con pyarrow 23.0.1, fsspec 2025.12.0 y huggingface_hub 1.33.0.
- **Archivos:**
  - `results/t1/sesion1_intento1_salida_kaggle.txt`, el log.
  - `results/t1/common_pile_lenguajes_0085_0091.txt`, la medición de los shards hecha desde el PC.
- **Resultado:**
  - **pyarrow < 26 en Kaggle,** como dijo el diagnóstico del 0012.
  - **`[prepare]` terminó en 47 min (2,830 s).** Cada archivo de Stack-Edu bajó una vez, a 2–4 MB/s; dos timeouts se reintentaron solos. Quedaron los permisivos de Python (4,563,384), JavaScript (2,596,127), TypeScript (1,703,720), Markdown (7,176,540), SQL (397,805) y Shell (1,394,774), y la descontaminación: 7,048,101 13-gramas de 16 benchmarks, con 1,240 descartados como plantillas.
  - **`[val]`:** 22 fuentes bien, hasta CSS. Falló en SQL: "its last file gave no validation document".
  - **La causa:** la receta buscaba SQL en el shard `0086` de Common Pile, que es Rust. Leyendo el comienzo de los shards 0085–0091 y el 0088 entero, el orden es Ruby (0085), Rust (0086), Shell (0087–0088), SQL (dentro del 0088, de la fila 217,222 a la 605,833: 388,612 filas), Swift (desde el final del 0088 hasta el 0090) y TypeScript (0091–0094). El mapa de la revisión independiente ponía SQL en el 0086.
  - **Arreglo en `configs/data_v3.json`, antes del primer shard:** el rango de SQL pasa de `[86, 86]` a `[88, 88]`. Shell queda en `[86, 88]`. `select_files` sobre el Hub elige `stack-edu-0088.json.gz` para SQL.
- **Siguiente:** la sesión 1 otra vez, de cero, con el commit nuevo. `prepare` se rehace (~47 min) y después vienen la validación y los shards.

## 2026-11-16 · T1, sesión 1: 6 shards, y un error en el caché de etiquetas

- **Qué:** la sesión 1 de la T1 con el commit `2d79a37` (SQL en el shard 0088).
- **Dónde:** Kaggle, CPU (4 núcleos), con pyarrow 23.0.1.
- **Archivos:** `results/t1/sesion1_intento2_salida_kaggle.txt`, el log.
- **Resultado:**
  - **`[prepare]` en 22 min,** con la red de Kaggle a ~20 MB/s.
  - **`[val]` completa:** las 29 fuentes, con SQL y Shell desde el shard 0088.
  - **`[train]`: 6 shards (0–5).** El primero tardó 43.6 min y los otros 22–24 min cada uno, a 94–101K tokens/s, con la CPU al ~35% de 4 núcleos y la red a ~2 MB/s.
  - **Después del shard 5, `KeyError: 'northjersey.com'`.** El caché de etiquetas MeCo se vaciaba al pasar de 200,000 dominios justo después de guardar el nuevo, y la línea siguiente lo buscaba. Le tocó al dominio 200,001.
- **Arreglo (`ludwig_lm/build.py`):**
  - El caché se vacía antes de guardar la etiqueta nueva. Es solo un caché: cada etiqueta sale igual con o sin él, así que los shards no cambian, y `BUILDER_VERSION` y el `build_id` siguen iguales.
  - Se comprobó con una simulación: el bucle viejo falla en cuanto se llena el caché, y el nuevo da lo mismo que sin caché.
- **Para seguir desde los 6 shards:**
  - El notebook de la T1 suma `OTRO_COMMIT`, que pasa `--allow-code-change`.
  - La sesión siguiente usa el commit nuevo con `OTRO_COMMIT = True`, porque el manifiesto guarda `builder_commit = 2d79a37`. Las que vengan después también, mientras el manifiesto no cambie ese campo.
- **Ojo:**
  - A ~23 min por shard, una sesión de 10.7 h da ~27 shards, no 56, así que los 168 piden 6–7 sesiones.
  - El tronco gasta ~1 shard por turno (~137M tokens en 11 h a ~3,450 tokens/s), así que la T1 va muy por delante.
  - Con la CPU al ~35%, el constructor corre casi todo en un solo hilo. Queda como pregunta para el chat de diseño.
- **Siguiente:**
  - Con la salida de esta sesión (los 6 shards y su estado), el dataset `ludwig2-tronco-v3-1`.
  - La sesión siguiente con el commit nuevo.
  - En paralelo, la G0-0 y la G0-1.

## 2026-11-17 · T1: 20 shards, Stack Overflow colado en StackExchange, y se reconstruye

- **Qué:** la sesión 1 de la T1 con `454673c`, que empezó de cero, construyó 20 shards. Antes del primer turno del tronco se revisaron su reporte y sus muestras, como pide el notebook.
- **Dónde:** Kaggle, CPU. Duró 10.2 h, a 30.6 min por shard en promedio, contando `prepare` y la validación.
- **Archivos:**
  - `results/t1/build_367d680a/report_00020.json` y `muestras.txt`.
  - Llegaron copiados a mano, con CRLF y sin salto final. Se restauraron como los escribe el constructor: el JSON con su salto final y las muestras sin él.
- **Resultado:**
  - **La mezcla es exacta:** cada una de las 29 fuentes quedó a 0.001 puntos o menos de su peso.
  - **Los formatos salen bien en todas las fuentes:**
    - la plantilla de chat con `<think>` en las trazas de matemática y en OpenAssistant;
    - FIM en ~11% del código;
    - las etiquetas MeCo;
    - el texto paralelo frase por frase;
    - los notebooks con sus marcas.
  - **El problema:** las 3 muestras de `stackexchange` son de Stack Overflow.
    - `skip_sites` compara `stackoverflow.com` distinguiendo mayúsculas, y el repo escribe `data/Stackoverflow.com/`.
    - Ese sitio es el 69% de los bytes (335 de 758 archivos) y, en orden alfabético, va tercero.
    - El 1.5% de StackExchange del tronco habría sido casi todo Stack Overflow durante toda la v1, y además duplicado con la fuente de Stack Overflow (1.0%).
- **Arreglo en la receta (`configs/data_v3.json`):**
  - `contains` elige por archivo los sitios de la red salvo Stack Overflow y su meta: 422 archivos, 6.06 GB, 342 sitios. El archivo de validación sigue siendo el mismo.
  - `skip_sites` suma `Stackoverflow.com`, como segundo filtro por URL.
- **Por qué se reconstruye:**
  - La receta cambia, así que cambia el `build_id` y el build no puede seguir. Ningún turno del tronco usó esos shards.
  - Los 20 shards viejos sirven solo para la G0-0 y la G0-1, que prueban el relevo y la memoria a 16K, no los datos. Después se borran, para no adjuntarlos al tronco por error.
- **Preguntas abiertas para el chat de diseño:**
  - La descontaminación saca 12,743 documentos de Python (4.3%) y 15,076 de OpenMathReasoning (29% de los que no salen por largos). ¿Es lo esperable, o hay falsos positivos en código?
  - OpenMathReasoning descarta 708,197 trazas por largas (más de 2K), contra 36,356 que entran.
- **Siguiente:** la sesión 1 de cero, con el commit nuevo, `OTRO_COMMIT = False` y sin datasets de entrada. Su salida va a un dataset con otro nombre.

## 2026-11-17 · Los notebooks traen los nombres reales de Hugging Face y el commit vigente

- **Qué:**
  - La G0-0 falló con un 404 en `ludwig-lm/ludwig2-relevo-prueba`, el nombre de ejemplo del notebook. Al importarlo de nuevo, la primera celda había vuelto a sus valores por defecto.
  - Antes, el `plan` con `75cd3a0` confirmó el arreglo de StackExchange (422 archivos, 6.1 GB). Sus únicos ❌ fueron los datasets con términos (The Stack, StarCoderData y Flores+), con un 401: el secreto de Kaggle tenía el token viejo, ya borrado.
- **Cambio en `make_notebooks.py`:**
  - El relevo trae por defecto `HF_REPO = ludwig-v2-lm/ludwig-v2-lm-1` y `HF_REPO_PRUEBA = ludwig-v2-lm/ludwig-v2-lm-1-relevo-prueba`.
  - Los dos notebooks traen `COMMIT = 75cd3a0…` en vez de `main`.
  - `RESPALDO` sigue con `DUENO`, porque el usuario de Kaggle no entra al repo (regla 6). Es código de celda: el commit del tronco sigue siendo `75cd3a0`.
- **Siguiente:** la G0-0 con los nombres reales, y la T1 con el token nuevo en el secreto.

## 2026-11-17 · G0-0: el repo de prueba tenía restos, y la celda se arregla para poder repetirla

- **Qué:** la G0-0 (`MODO = "prueba-relevo"`) con los nombres reales de Hugging Face, sobre el código `75cd3a0`.
- **Dónde:** Kaggle, 2×T4, 2.3 min.
- **Archivo:** `results/g0/g0_0_con_restos_salida_kaggle.txt`, con el usuario de Kaggle enmascarado.
- **Resultado: ❌, pero no por el relevo.**
  - El repo de prueba ya tenía el paso 20 con la etiqueta `prueba-relevo`, de una corrida anterior cuyo log no llegó. La sesión A siguió desde ahí y, como tiene pedido parar en el 20, se detuvo sin dar un paso: no subió ni respaldó nada. La prueba pide 3 subidas y un respaldo de A.
  - Todo lo que corrió funcionó:
    - el candado, tomado y soltado dos veces;
    - la descarga del paso 20 desde Hugging Face, en 1–2 s;
    - la reanudación de B, exacta en el estado y en el primer lote;
    - 10 pasos a ~10K tokens/s;
    - la subida del paso 30 (0.13 GiB en 3 s), el respaldo en `ludwig2-respaldo-a` (5 s), el aplastado y la entrega.
  - Las líneas de `train.py` salen dos veces en el log. No son dos procesos: `train.py` solo imprime desde el rank 0, así que es el visor de Kaggle el que muestra dos veces la salida del subproceso.
- **Dos fallas de la celda, arregladas en `make_notebooks.py`.** Solo cambia la celda: el código del relevo es el mismo y el commit sigue siendo `75cd3a0`.
  - **No se podía repetir.** Usaba siempre la etiqueta `prueba-relevo`, así que cada corrida seguía desde lo que dejó la anterior, en Hugging Face y en los respaldos. Ahora cada una usa la suya, `prueba-relevo-<fecha y hora>`, y no ve las anteriores. Se comprobó en el PC con el relevo real (`LocalStore`) sobre un repo con los pasos 20 y 30 viejos: A empieza de cero, y el índice termina con el 20 y el 30 nuevos.
  - **La subida del paso 10 era cuestión de suerte.** La sesión miraba el disco cada 10 s, y el modelo diminuto va del paso 10 al 20 en ~3 s. Si no miraba justo en ese hueco, solo subía el 20, y la prueba fallaba con 2 subidas de 3. Ahora mira cada 0.5 s, como `scripts/test_relay_cpu.py`.
  - Además, la celda imprime cada condición con ✅ o ❌, y lo que Kaggle muestra montado de cada respaldo (si `checkpoint.tar` llega como un `.tar`).
  - La celda nueva se probó en el PC con un relevo simulado: da ✅ en una corrida limpia y ❌ en una como esta, con sus tres razones.
- **Preguntas abiertas para el chat de diseño:**
  - Revisar estos cambios de la celda.
  - La G0-0 nunca sigue desde un respaldo de Kaggle. B sigue desde Hugging Face, porque el respaldo de A es una versión nueva del dataset, y una sesión solo ve las versiones que estaban montadas al empezar. Seguir desde Kaggle solo se prueba en CPU, con un Kaggle simulado.
- **Siguiente:** repetir la G0-0 con el notebook regenerado, y después la G0-1.

## 2026-11-17 · G0-0 ✅, y Kaggle desempaca el `checkpoint.tar` de los respaldos

- **Qué:** la G0-0 con la celda de `186de96`, sobre el código `75cd3a0`.
- **Dónde:** Kaggle, 2×T4, 3.7 min.
- **Archivo:** `results/g0/g0_0_salida_kaggle.txt`, con el usuario de Kaggle enmascarado.
- **Resultado: ✅, las 8 condiciones.**
  - A empezó de cero. Subió el paso 10 mientras entrenaba y el 20 al pausar, respaldó el 20 en `ludwig2-respaldo-a`, aplastó y soltó.
  - Con el candado tomado, una segunda sesión recibió *ocupado*.
  - B siguió desde Hugging Face en el paso 20, exacta en el estado y en el primer lote. Subió el 30, lo respaldó, aplastó y soltó.
  - El índice de Hugging Face rotó como en la prueba del PC con restos: el 10 nuevo sacó al 20 viejo, y el 20 nuevo al 30 viejo.
  - Tiempos con 0.13 GiB: subidas de 4.5–7.8 s, salvo la del paso 10 (52.3 s, sin causa clara); respaldos de 15 s; descarga de 7.7 s. La velocidad con ~11 GB se verá en el primer turno del tronco.
  - Los pasos 20–29 de B y sus evaluaciones dan los mismos números que en la corrida con restos, que siguió desde el paso 20 de otra corrida: el modelo diminuto da lo mismo en dos sesiones de Kaggle, a la precisión del log.
- **Lo que mostró el respaldo montado (línea 15 del log):**
  - Kaggle desempacó `checkpoint.tar`. El dataset tiene `checkpoint.json` y una carpeta `checkpoint/step_000030/` con el checkpoint, y ya no tiene el `.tar`.
  - `KaggleBackup.copies()` busca `checkpoint.tar` junto a `checkpoint.json`, así que nunca encuentra un respaldo:
    - un turno nunca sigue desde Kaggle. Si la subida final a Hugging Face falla, el siguiente sigue desde la subida anterior, de hasta 3 h antes;
    - con `SIN_CANDADO = True`, el turno no encuentra nada, empieza de cero, y su respaldo reemplaza al de `ludwig2-respaldo-a`;
    - `target()` elige siempre `ludwig2-respaldo-a`, así que los respaldos no se turnan.
  - La prueba del relevo en CPU no lo veía: su Kaggle simulado guarda el `.tar` tal cual.
  - Falta saber si `.metadata`, el archivo oculto que necesita `dcp.load`, sobrevivió al desempacado. La lista de esta corrida no muestra archivos ocultos.
- **Cambio en `make_notebooks.py`:** la lista de lo montado en cada respaldo pasa a la celda de preparación, y ahora incluye los archivos ocultos. Sale en todos los modos, así que la G0-1 dirá si está `.metadata`, si se le adjunta `ludwig2-respaldo-a`. Es solo una impresión: si falla, no detiene el turno.
- **Error del relevo, para el chat de diseño.** Hay que arreglarlo antes del primer turno del tronco, porque después el commit queda fijo. Opciones:
  - que `copies()` acepte también la carpeta desempacada, y que el turno la lea donde está, sin copiarla a `/tmp`;
  - si `.metadata` no sobrevive, subir también una copia con otro nombre y rehacer la carpeta en `/tmp` con enlaces;
  - que el Kaggle simulado de `scripts/test_relay_cpu.py` desempaque como el real;
  - una prueba en Kaggle que siga desde un respaldo montado, porque la G0-0 no lo hace.
- **Siguiente:** la G0-1 con `ludwig2-respaldo-a` adjunto, el arreglo del respaldo, y la T1 con el token nuevo.

## 2026-11-17 · G0-1 ✅: 16K cabe, y el `.metadata` sobrevive en el respaldo

- **Qué:** la G0-1 (`MODO = "g0-16k"`): 50 pasos del modelo real a 16K de contexto, con `configs/tronco_v1.json` y sin guardar. Es la condición 5 de la G0.
- **Dónde:** Kaggle, 2×T4, 26 min, con el notebook de `62c4210` sobre el código `75cd3a0`.
- **Archivo:** `results/g0/g0_1_salida_kaggle.txt`, con el usuario de Kaggle enmascarado.
- **Resultado: ✅, sin falta de memoria.**
  - Pico de 13.40 GiB reservada, bajo los 13.5 de la G0, con 0.1 GiB de margen.
  - 1,227 tokens/s. La T0.2 v2 dio 1,228 tokens/s a 16K, con 14.33 GiB reservada. La alarma de menos de 2,500 tokens/s es esperable a 16K.
  - La validación bajó de 4.1131 a 2.5028 bits por byte en 50 pasos (1.6M tokens), sin saltos de FP16.
- **Para mirar en el primer turno del tronco:** la carga máx/media de los expertos subió de 4.89 a 10.00 en el paso 15, y bajó a 3.5 hacia los pasos 45–49. Con 40 expertos y 4 por token, 10 es el techo: en alguna capa, todos los tokens eligieron al mismo experto. Parece el transitorio del arranque, con el sesgo de SMEBU corrigiendo. La alarma del diseño salta solo si la carga pasa de 3 durante 500 pasos seguidos.
- **El respaldo (línea 12 del log):** el `.metadata` de DCP sobrevivió al desempacado de Kaggle, en `checkpoint/step_000030/`. Así que el arreglo del relevo es el simple: que `copies()` acepte la carpeta desempacada y que el turno la lea donde está, sin copiarla a `/tmp`. No hace falta subir una copia con otro nombre.
- **Estado de la G0:** G0-0 ✅ y G0-1 ✅. Faltan los dos primeros turnos del tronco (G0-2 y G0-3).
- **Antes del primer turno:**
  - el arreglo del respaldo, con un commit nuevo para el tronco. La T1 sigue con `75cd3a0`, el mismo en sus tres sesiones;
  - los shards de la T1 nueva;
  - no adjuntar los shards viejos (build `367d680a`). El notebook elige el manifiesto con más shards, así que si se adjuntan junto con un build nuevo más corto, el turno entrenaría con los viejos.

## 2026-11-18 · T1, reconstrucción: la sesión 1 hizo 28 shards

- **Qué:** la sesión 1 de la T1 reconstruida (`FASE = "construir"`, de cero), con el arreglo de StackExchange de `75cd3a0`.
- **Dónde:** Kaggle, CPU. Duró 10.39 h, a 22.25 min por shard contando `prepare` y la validación. Paró por el tope de horas, no por `SHARDS = 56`.
- **Archivo:** `results/t1/sesion1_reconstruccion_resumen_salida_kaggle.txt`, el final del log con la tabla por fuente. El resto del log, el reporte, las muestras y el manifiesto llegan aparte.
- **Resultado:**
  - 28 shards (3.76B tokens) y 8.7 GB de salida.
  - Las 29 fuentes quedaron en su peso exacto, a dos decimales.
  - Cuadra con el build viejo de 20 shards multiplicado por 1.4:
    - los documentos, la descontaminación y el FIM (~11% del código) crecen ×1.4;
    - los repetidos crecen ×1.9–2.25, lo esperable cuando cada documento nuevo se compara con todos los ya vistos;
    - OpenMathReasoning sigue descartando ~19 trazas largas por cada una que entra (971,437 contra 50,098). Ya está anotado como pregunta abierta.
  - **StackExchange:** los documentos que se excluyen por estar en la validación (`writers.stackexchange.com`) suben de 119 a 1,290. En el build viejo, el 69% de los bytes era Stack Overflow; ahora el constructor lee los 342 sitios de la red, en orden barajado. Cuadra con el arreglo, pero la prueba son las muestras.
- **La cuenta de sesiones:** a 28 shards por sesión, los 168 del tronco son unas 6 sesiones, no 3 de 56. No apura, porque el tronco gasta ~1 shard por turno.
  - Se corrigen DISENO, los README y el notebook.
  - P18 en `DECISIONS.md` (3 sesiones de 56) queda para el chat de diseño.
- **Cambio en `make_notebooks.py`:**
  - El notebook de la T1 dice ~28 shards por sesión.
  - Los datasets nuevos se llaman `ludwig2-shards-1`, `-2`, …, para no confundirlos con los del build viejo (`ludwig2-tronco-v3-*`).
  - El notebook del tronco pide todos los `ludwig2-shards-*` y ninguno viejo.
- **Siguiente:**
  - el dataset `ludwig2-shards-1` con la salida de esta sesión;
  - las muestras y el reporte, para revisarlos antes del primer turno;
  - la sesión 2 de la T1, con el mismo `COMMIT` y `ludwig2-shards-1` como entrada.

## 2026-11-18 · El relevo lee los respaldos como los deja Kaggle

- **Qué:** el arreglo del error de los respaldos que encontró la G0-0 (entradas del 2026-11-17). Pipe lo aprobó. Commit `3b9c114`.
- **Cambio en `ludwig_lm/relay.py`:**
  - `KaggleBackup.copies()` reconoce lo que deja Kaggle: `checkpoint.json` en la raíz del dataset y la carpeta `checkpoint/step_XXXXXX/`. La cuenta solo si su `meta.json` es del mismo paso y está el `.metadata` de DCP. Una copia que todavía traiga `checkpoint.tar` también cuenta.
  - Un turno que sigue desde Kaggle lee esa carpeta donde está montada, sin copiar ~11 GB a `/tmp` (evento `in_place`). `train.py` solo la lee.
  - Un turno solo borra su punto de partida si es una copia dentro de su carpeta de trabajo.
- **Cambio en `scripts/test_relay_cpu.py`:** el Kaggle simulado hace lo que hace el real: desempaca, no deja el `.tar` y deja todo de solo lectura, como `/kaggle/input`.
  - La prueba revisa la copia desempacada y la empacada, y que no cuente una copia sin `.metadata`.
  - La sesión 2 sigue desde el respaldo leyéndolo donde está, y los pasos 0–11 siguen idénticos bit a bit a la corrida sin cortes.
  - Con el `relay.py` anterior, la parte del respaldo falla en 3 condiciones: no encuentra ninguna copia.
- **Cambio en `make_notebooks.py`:**
  - Un modo nuevo, `prueba-respaldo`. Sigue desde el respaldo de la última `prueba-relevo` sin Hugging Face ni candado, como un turno con `SIN_CANDADO`. Entrena 10 pasos del modelo diminuto y respalda en el otro dataset. Es lo único que prueba en Kaggle real que un turno puede seguir desde un respaldo.
  - Con `SIN_CANDADO = True`, si no hay ningún respaldo del tronco montado, el turno se niega a entrenar desde cero.
  - El `COMMIT` del tronco pasa a `3b9c114` y es el de todos sus turnos. La T1 sigue con `75cd3a0`, el mismo en todas sus sesiones.
- **Pruebas en el PC:**
  - pyflakes;
  - la prueba lógica de `bench_afmoe.py`, con el checkpoint exacto;
  - `test_relay_cpu.py`: PASS, 27 condiciones;
  - `test_train_cpu.py`: PASS, 36 condiciones;
  - la celda de `prueba-respaldo` con el `Session` real, un `/kaggle/input` falso con el respaldo desempacado (paso 30) y un `train.py` simulado: ✅ en sus 6 condiciones, y respalda en el dataset B.
- **Para el chat de diseño:** revisar el arreglo, la prueba nueva y el freno de `SIN_CANDADO`.
- **Siguiente:** la `prueba-respaldo` en Kaggle. El respaldo de la última G0-0 (paso 30) se entrenó con el build viejo, así que lleva como entradas solo `ludwig2-tronco-v3-2` y los dos respaldos. Después se pueden borrar los datasets viejos.

## 2026-11-18 · T1: las muestras del build nuevo, y StackExchange ya no es Stack Overflow

- **Qué:** la revisión de lo que dejó la sesión 1 de la reconstrucción, antes del primer turno del tronco, como pide el notebook.
- **Dónde:** el PC.
- **Archivos:** `results/t1/build_386755d6/`, con `manifest.json`, `report_00028.json`, `prepare.json` y `muestras.txt`.
  - Llegaron copiados a mano, con CRLF y sin salto final. A `prepare.json` le faltaba su primera línea (`{`).
  - Se restauraron como los escribe el constructor. Cada JSON coincide byte a byte con lo que el constructor escribe para su contenido, así que llegaron completos. Las muestras no se pueden comprobar así.
- **Resultado:**
  - Build `386755d60af32507`, con el constructor de `75cd3a0` y el tokenizador `0b7da8fdb062`.
  - 28 shards de 134,217,728 tokens, cada uno con su sha256, y la validación de las 29 fuentes (31.8M tokens).
  - Cada fuente quedó en su peso exacto.
  - La descontaminación son los mismos 7,048,101 13-gramas de 16 benchmarks. `prepare` tardó 16 min.
  - **StackExchange:** sus 3 muestras son de `rpg.stackexchange.com`, con la etiqueta MeCo del sitio, la pregunta y sus respuestas. Ya no es Stack Overflow.
    - Que las tres sean del mismo sitio es lo esperable: el constructor baraja los archivos de la fuente, cada archivo es de un solo sitio, y un archivo da para más de un shard.
  - Los formatos salen bien:
    - la plantilla de chat con `<think>` en OpenMathReasoning y en OASST, cerrada con `<|im_end|>`;
    - FIM en orden prefijo-sufijo-medio;
    - las etiquetas MeCo;
    - Europarl y la ONU frase por frase, en las dos direcciones;
    - los notebooks con sus marcas.
- **Corrección:** el constructor sí termina `muestras.txt` con un salto de línea, porque cada muestra termina en `\n`. La entrada del 2026-11-17 dijo lo contrario. Se agregó ese salto al `muestras.txt` de `build_367d680a`.
- **Conclusión:** el build sirve para el tronco.
- **Cambio en `make_notebooks.py`:** la G0-0 y `prueba-respaldo` escriben en los respaldos reales, y cada versión de un dataset de respaldo guarda un solo checkpoint. Una vez que empiece el tronco, una de esas pruebas reemplazaría su respaldo. El notebook ahora advierte que son solo para antes del primer turno.
- **Siguiente:** la `prueba-respaldo`, y después el primer turno del tronco (G0-2) con `ludwig2-shards-1`.

## 2026-11-18 · G0-0 ✅ con el commit del tronco, y la prueba del respaldo sin su dataset

- **Qué:** la G0-0 otra vez, ahora con `3b9c114` (el relevo que lee los respaldos desempacados) y los shards del build nuevo (`ludwig2-shards-1`). Después, un primer intento de `prueba-respaldo`.
- **Dónde:** Kaggle, 2×T4. La G0-0 tardó 2 min.
- **Archivo:** `results/g0/g0_0_3b9c114_salida_kaggle.txt`, con el usuario de Kaggle enmascarado.
- **Resultado de la G0-0: ✅, las 8 condiciones,** sobre el commit con el que va a correr el tronco.
  - Subidas de 0.13 GiB en 4.1–5.8 s y respaldos en 7–8 s. A y B respaldaron en `ludwig2-respaldo-a`, porque una sesión no ve las versiones que crea ella misma.
  - Al empezar, `copies()` ya veía en ese dataset el paso 30 de la G0-0 anterior, desempacado y con su `.metadata`. Era de otra etiqueta, así que no contaba.
- **`prueba-respaldo`, primer intento:** no llegó a entrenar. El notebook no tenía adjunto `ludwig2-respaldo-a`, que es donde quedó el respaldo de la G0-0, y la celda se detuvo con su aviso, como debe. El log no se guardó.
- **Siguiente:** repetir `prueba-respaldo` con los dos respaldos adjuntos. Después, el primer turno del tronco.

## 2026-11-18 · Los respaldos borran sus versiones viejas: cada turno en un notebook nuevo

- **Qué:** Pipe repitió la `prueba-relevo` con un dataset de respaldo nuevo, `ludwig2-respaldo-a2`, y pasó. Al editar el mismo notebook para la `prueba-respaldo`, Kaggle dijo que `ludwig2-respaldo-a2` ya no estaba disponible.
  - Antes, otro intento de `prueba-respaldo` se había detenido con su aviso: `RESPALDO` apuntaba a `ludwig2-respaldo-a2`, que solo tenía el `.txt` del principio, y no a `ludwig2-respaldo-a`, donde estaba el respaldo de la G0-0.
- **Por qué:** cada respaldo sube una versión nueva del dataset con `kaggle datasets version -d`, y `-d` borra las versiones viejas. Así el espacio de Kaggle no se llena con checkpoints de 11 GB. El notebook tenía adjunta la versión del `.txt`, que la prueba borró.
- **Consecuencia para el tronco:** cada turno va en un notebook nuevo, con las entradas recién agregadas. Si un turno no ve la última versión de los dos respaldos, no puede seguir desde Kaggle, y `target()` elige mal dónde respaldar.
- **Cambio en `make_notebooks.py`:** las instrucciones del turno y de `prueba-respaldo` lo dicen.
- **Siguiente:** `prueba-respaldo` en un notebook nuevo, con `ludwig2-shards-1`, `ludwig2-respaldo-a2` y `ludwig2-respaldo-b`. Esos dos son los respaldos del tronco desde ahora.

## 2026-11-18 · `prueba-respaldo`: el arreglo funciona en Kaggle; la corrida fue sin GPU y con `DUENO`

- **Qué:** antes, Pipe repitió la `prueba-relevo` con `ludwig2-respaldo-a2`, y salió todo ✅ (ese log no llegó). Después corrió la `prueba-respaldo` con `3b9c114`, desde el respaldo que esa prueba dejó en `ludwig2-respaldo-a2`: paso 30, shards del build nuevo.
- **Dónde:** Kaggle, pero sin acelerador. `nvidia-smi` no estaba, y `train.py` corrió en CPU: 2 procesos, ~35 tokens/s, 12 min.
- **Archivo:** `results/g0/prueba_respaldo_cpu_salida_kaggle.txt`, con el usuario de Kaggle enmascarado.
- **Resultado: 4 ✅ y 2 ❌. Los dos ❌ vienen de cómo se lanzó la prueba.**
  - ✅ **El arreglo funciona en Kaggle real.** Encontró el respaldo desempacado y siguió desde él en el paso 30, leyéndolo donde está montado (`in_place`), sin copiarlo. El primer lote fue idéntico al guardado, y entrenó hasta el paso 40.
  - ❌ **Estado exacto.** La huella del estado son sumas en float64 de cada tensor, hechas en el dispositivo del tensor. Al cargar se calcularon en CPU y al guardar en GPU, y la misma suma redondea distinto en cada una. El modelo se cargó bien: la validación en el paso 30 da 3.3214 bits por byte, igual que en GPU.
  - ❌ **El respaldo.** Eligió bien el otro dataset (`ludwig2-respaldo-b`), pero `RESPALDO` decía `DUENO/ludwig2-respaldo-b`, el ejemplo del notebook, y la subida falló. El evento guarda solo el principio del error, que son las barras de progreso de `kaggle`, así que la causa no se ve en el log.
- **Cambio en `make_notebooks.py`:** la celda de preparación se detiene si no hay GPU, y también si `RESPALDO` todavía dice `DUENO` en los modos que respaldan (`tronco`, `prueba-relevo`, `prueba-respaldo`). En un turno del tronco, cualquiera de los dos errores habría costado el turno o su respaldo.
- **Para el chat de diseño:** `backup_failed` guarda los primeros 200 caracteres del error, que con `kaggle` son barras de progreso. Convendría guardar el final, pero cambiarlo mueve el commit del tronco. Queda como pregunta.
- **Siguiente:** repetir la `prueba-respaldo` con GPU y el usuario de Pipe en `RESPALDO`. Después, el primer turno del tronco.

## 2026-11-18 · `prueba-respaldo` ✅: un turno puede seguir desde Kaggle, y arranca el tronco

- **Qué:** la `prueba-respaldo` repetida con GPU y con `RESPALDO` apuntando a los datasets de Pipe (`ludwig2-respaldo-a2` y `ludwig2-respaldo-b`), sobre `3b9c114`.
- **Dónde:** Kaggle, 2×T4, ~2.5 min.
- **Archivo:** `results/g0/prueba_respaldo_salida_kaggle.txt`, el final del log (líneas 60–76).
- **Resultado: ✅, las 6 condiciones.**
  - Siguió desde el respaldo de Kaggle en el paso 30, leyéndolo donde está montado, sin copiarlo.
  - El estado y el primer lote fueron exactos.
  - Entrenó hasta el paso 40 y respaldó en el otro dataset, `ludwig2-respaldo-b`.
  - Queda probado en Kaggle real el arreglo de `3b9c114`, y que los respaldos se turnan.
- **Estado de la G0:** pasaron la G0-0 (sobre `3b9c114`), la G0-1 y la prueba del respaldo. Faltan los dos primeros turnos del tronco, la G0-2 y la G0-3.
- **Cómo arranca el tronco:**
  - con el código `3b9c114`, el mismo en todos los turnos;
  - con los shards de `ludwig2-shards-1` (build `386755d60af32507`);
  - con los respaldos `ludwig2-respaldo-a2` y `ludwig2-respaldo-b`;
  - cada turno en un notebook nuevo, con las entradas recién agregadas;
  - desde ahora no se corren `prueba-relevo` ni `prueba-respaldo`, porque escribirían sobre los respaldos del tronco.
- **Siguiente:** el primer turno del tronco (G0-2), en la cuenta de Pipe. El segundo (G0-3), en la cuenta de un amigo, para probar la reanudación entre cuentas.

## 2026-11-19 · Tronco, turno 1 (G0-2): 549 pasos y las condiciones de la G0; el candado no se soltó

- **Qué:** el primer turno del tronco, desde cero, en la cuenta 1. Es la G0-2.
- **Dónde:** Kaggle, 2×T4, del 2026-11-18 a las 23:04 al 2026-11-19 a las 10:10 UTC (11.1 h de sesión).
- **Archivo:** `results/tronco/turno01_cuenta-1_salida_kaggle.txt`, con el usuario de Kaggle enmascarado. Faltan el `.jsonl` y el `.relevo.json` del turno (regla 10).
- **Resultado:**
  - Pasos 0–549 (143.9M tokens) en 10.97 h de entrenamiento.
  - 3,656 tokens/s en la última hora y un pico de 12.91 GiB reservada.
  - Ningún salto de FP16: la escala se quedó en 32,768 todo el turno.
  - La entropía cruzada bajó de 11.33 a 5.00. El LR sube hasta el paso 2,000, así que el turno terminó en ×0.27 del pico.
  - La carga de los expertos quedó entre 1.3 y 1.9 veces la media, sin el pico que tuvo la G0-1.
  - 4 subidas de 11.29 GiB (pasos 151, 303, 455 y 549), de 74 a 115 s cada una.
  - El respaldo en `ludwig2-respaldo-a2` tardó 265 s. El cierre entero tomó ~7 min de los 45 que reserva el turno.
  - **Condiciones de la G0 en este turno: 1–4 ✅.** La reanudación en otra cuenta le toca al turno 2.
- **El candado no se soltó:**
  - Justo después del aplastado, la entrega falló con `Conflict: … moved from 0ad1034e`. El checkpoint 549 quedó completo en Hugging Face y en el respaldo; solo el candado siguió tomado.
  - **Causa probable:** `super_squash_history` no devuelve el commit nuevo, así que el relevo lee la cabeza con `repo_info` justo después. Con dos checkpoints de 11 GB en el repo, esa lectura habría llegado desactualizada, y la entrega con ese padre se rechazó. En las G0-0, con el repo de prueba chico, no pasó.
  - El candado vence solo a las 2 h de su última renovación (la subida del paso 549): el 2026-11-19 a las 12:05 UTC. Un turno que se lance antes se niega a entrenar, como debe.
- **Cambio en `make_notebooks.py`:**
  - Si la entrega falla, la celda del turno espera 30 s, vuelve a leer la cabeza y suelta el candado, pero solo si sigue siendo de su sesión. Lo intenta hasta 6 veces.
  - Usa el `Lock` del relevo tal cual, así que el `COMMIT` del tronco no cambia.
  - Se probó con el `LocalStore`: suelta el candado propio, no toca uno ajeno y sobrevive a un intento fallido.
- **Para el chat de diseño:** el arreglo de fondo está en `relay.py`: reintentar la entrega con la cabeza nueva. Pero eso cambia el `COMMIT` del tronco, así que primero se decide en `DECISIONS.md`.
- **Siguiente:**
  - el `.jsonl` y el `.relevo.json` del turno;
  - el turno 2 (G0-3) en la cuenta de un amigo, después de las 12:05 UTC;
  - la sesión 2 de la T1.

## 2026-11-21 · Tronco, turno 2: del paso 549 al 1083, y el candado se soltó al reintentar

- **Qué:** el segundo turno del tronco, otra vez en la cuenta 1. Además llegaron los `.jsonl` y `.relevo.json` de los turnos 1 y 2.
- **Dónde:** Kaggle, 2×T4, 10.78 h de entrenamiento.
- **Archivos:** en `results/tronco/`:
  - `turno01_cuenta-1.jsonl` y `.relevo.json`;
  - `turno02_cuenta-1.jsonl`, `.relevo.json` y `_final_salida_kaggle.txt` (el final del log).

  Llegaron con CRLF y se restauraron; cada fila se reconstruye byte a byte, así que llegaron completos. El usuario de Kaggle, en el respaldo de los `.relevo.json`, quedó enmascarado.
- **Resultado:**
  - **Siguió desde el respaldo de Kaggle** (`ludwig2-respaldo-a2`, paso 549), leyéndolo donde está montado: estado exacto y primer lote idéntico. Es la primera reanudación del tronco, y salió desde Kaggle porque Hugging Face y el respaldo empataban en el paso 549.
  - Cargar el checkpoint tomó 688.5 s, o sea 11.3 GB a ~17 MB/s. El montaje de Kaggle es lento para archivos grandes.
  - Pasos 549–1083 (140M tokens), a 3,642 tokens/s en la última hora, con un pico de 12.90 GiB.
  - Ningún salto de FP16. La escala de pérdida subió de 32,768 a 65,536 en el paso 1000, tras un tramo largo sin desbordes.
  - **Un pico de pérdida en el paso 731:** entropía cruzada de 5.94, contra una media de 4.62 (unas 4.9 desviaciones). El freno del diseño se saltó ese paso sin actualizar, y en el 732 ya estaba en 4.39.
  - **Validación:** 1.7153 bits por byte en el paso 549 y 1.1534 en el 1000 (inglés 1.44, español 1.34, Python 0.96, JS 0.82, matemática 1.15). Ningún experto muerto, y la entropía del router baja de 3.65 a 3.36.
  - 4 subidas, y el respaldo en `ludwig2-respaldo-b`: los dos respaldos se turnan.
  - La entrega del candado volvió a fallar después del aplastado. La celda la reintentó a los 30 s y lo soltó al primer intento, así que el arreglo del notebook funciona.
- **Para el chat de diseño:**
  - Cuando Hugging Face y el respaldo empatan, que es siempre, el relevo lee de Kaggle. Este turno tardó 11.5 min en cargar. Preferir Hugging Face en el empate se puede hacer en el notebook, sin tocar el `COMMIT`, pero falta medir una descarga de 11 GB.
  - El ✅ de "reanudación en otra cuenta" de la celda solo mira que la reanudación sea exacta, no que la cuenta sea otra. Este turno fue de la misma cuenta, así que la G0 sigue esperando un turno de otra cuenta.
- **Siguiente:** el turno 3, que ya arrancó; un turno en la cuenta de un amigo; la sesión 2 de la T1.

## 2026-11-25 · Tronco: el turno que siguió del paso 3131 se detuvo por picos de pérdida

- **Qué:** un turno del tronco que siguió desde el paso 3131. Entre el turno 2 y este corrieron otros turnos que todavía no tienen sus archivos en el repo. Al empezar, Hugging Face tenía el paso 3131, `ludwig2-respaldo-a2` el 1608 y `ludwig2-respaldo-b` el 2151.
- **Dónde:** Kaggle, 2×T4. Entrenó 4.74 h.
- **Archivo:** `results/tronco/pasos_3131-3348_salida_kaggle.txt`, el log, con el usuario de Kaggle enmascarado.
- **Resultado:**
  - **Siguió desde Hugging Face,** porque los respaldos de Kaggle eran más viejos. Bajó el checkpoint de 11.29 GiB en 55.4 s y lo cargó en 28 s, con el estado y el primer lote exactos. Son 83 s en total, contra los 688 s que tardó el turno 2 leyendo el respaldo desde el montaje de Kaggle.
  - Validación en el paso 3131: 0.8853 bits por byte (inglés 1.19, español 1.08, Python 0.67, JS 0.57, matemática 0.85).
  - **Se detuvo solo en el paso 3348,** con el estado `stopped_spikes`. Saltó tres picos de pérdida en 37 pasos: 3.04 en el 3311, 3.72 en el 3333 y 3.04 en el 3347, con la pérdida alrededor de 2.6. La regla del diseño (5.4) salta un pico de más de 4σ y detiene la corrida con 3 picos en 200 pasos.
  - Al detenerse no guardó: el último checkpoint es el 3270, subido a Hugging Face a las 3.1 h.
  - **La carga de los expertos está muy desbalanceada.** Estuvo entre 7.3 y 8.3 veces la media durante todo el turno, contra 1.3–1.9 en los turnos 1 y 2. El techo, con 40 expertos y 4 por token, es 10.
    - La entropía del router bajó a 2.60: era 3.36 en el paso 1000, y el máximo es 3.69.
    - La ganancia qk subió a 2.25: era 1.25 en el paso 1000.
    - La velocidad bajó de ~3,600 a ~3,300 tokens/s.
  - Ningún salto de FP16. La escala está en 262,144 y la norma del gradiente en ~0.13.
  - **El respaldo falló.** La subida a `ludwig2-respaldo-a2` llegó al 99% y `kaggle` devolvió un error. El evento guarda solo el principio del mensaje, que son barras de progreso, así que la causa no se ve. Los respaldos de Kaggle siguen en los pasos 1608 y 2151.
  - La entrega del candado volvió a fallar, y el reintento la soltó al primer intento.
- **Por qué no basta con lanzar el siguiente turno:** seguiría desde el 3270 con el mismo estado y los mismos datos, así que lo más probable es que vuelva a encontrar los mismos picos y se detenga en el mismo lugar.
- **Para el chat de diseño, antes del siguiente turno:**
  - el desbalance de los expertos, que habría empezado después del paso 1083, quizás cuando el LR llegó al pico en el paso 2000;
  - los picos y la regla que detiene la corrida;
  - qué cambiar en `configs/tronco_v1.json`, que se decide primero en `DECISIONS.md`.
- **Siguiente:**
  - los `.jsonl` y `.relevo.json` de los turnos desde el 3, para ver cuándo empezó el desbalance;
  - revisar el espacio de Kaggle, porque los respaldos dejaron de actualizarse;
  - la decisión del chat de diseño.

## 2026-11-25 · Tronco, turnos 3 a 7: el balanceo de los expertos se rompió desde el paso ~1200

- **Qué:** los registros de los turnos 3 a 7, y el análisis de la serie completa del tronco (pasos 0–3348).
- **Dónde:** el PC. Los turnos corrieron en Kaggle, 2×T4.
- **Archivos:**
  - `results/tronco/turno03_cuenta-1` a `turno07_cuenta-1`, cada uno con su `.jsonl` y su `.relevo.json`. Se restauraron como los anteriores (cada fila se reconstruye byte a byte), con los usuarios de Kaggle enmascarados.
  - `scripts/resumen_tronco.py`, que resume todos los turnos de `results/tronco/`, y su salida, `results/tronco/resumen_t01-t07.txt`.
  - El log del turno 7 es `results/tronco/pasos_3131-3348_salida_kaggle.txt`.
- **Los turnos:**
  - Turno 3: pasos 1083–1608. Turno 4: 1608–2151. Turno 5: 2151–2633, detenido por picos. Turno 6: del 2601 (el último checkpoint del 5) al 3131. Turno 7: 3131–3348, detenido por picos.
  - El turno 6 volvió a encontrar en el paso 2632 el pico que detuvo al 5: con el mismo estado y los mismos datos, el pico se repite.
  - El turno 5 corrió en otra cuenta de Kaggle aunque dice "cuenta 1", porque su respaldo apuntó al usuario de esa cuenta. Su reanudación desde el respaldo de Kaggle fue exacta.
  - Todas las reanudaciones fueron exactas.
  - Los respaldos de los turnos 5, 6 y 7 fallaron. El del 5, por el usuario equivocado en `RESPALDO`. Los del 6 y el 7, al 99%, con la causa cortada en el mensaje.
- **Cuándo se rompió el balanceo** (`resumen_t01-t07.txt`):
  - Hasta el paso ~1150, la carga máx/media por paso estuvo en ~1.5 y la mínima en ~0.6.
  - Desde el paso ~1200 (turno 3, con el LR en ×0.6), la carga mínima cae a 0: desde el 1400, en cada paso hay algún experto sin tokens. La máxima pasa de 2 desde el paso 1249, de 3 desde el 1335 y de 5 desde el 1767, y llega a ~7.8.
  - Está en las primeras 5 capas MoE. En la ventana de 1000 pasos, su experto más cargado tiene 1.5 veces la media (paso 2000) y 1.7 (paso 3000), y las otras 20 capas ~1.00. Que la ventana se vea casi pareja y cada paso no quiere decir que los expertos que acaparan van rotando.
  - La entropía del router baja de 3.36 (paso 1000) a 2.60, y la velocidad cae de ~3,650 a ~3,300 tokens/s.
  - No empezó con el LR en el pico (paso 2000), sino en ×0.6. Después siguió creciendo.
  - Hubo 16 picos de pérdida en los turnos 2–7, casi todos chicos: ~0.35–1 por encima de la media, con σ ~0.08.
- **Explicación más probable** (falta confirmarla en un checkpoint):
  - El router usa scores sigmoide, y elige el top-k de score + el sesgo de SMEBU.
  - El z-loss del router, pensado para routers softmax, penaliza logsumexp(logits)² y empuja todos los logits hacia abajo. `z_router` bajó de 15 a ~0.8, y el quiebre empezó cuando pasó de ~0.9.
  - Con los logits en la cola de la sigmoide, los pesos de la compuerta, que están normalizados, casi no dependen de su nivel, así que la entropía cruzada no frena la deriva. AdamW, que es el que actualiza el router, convierte ese gradiente chico pero constante en pasos del tamaño del LR.
  - Con los scores cada vez más chicos, las diferencias entre expertos se achican, y el sesgo de SMEBU, que es igual para todos los tokens, termina decidiendo. Casi todos los tokens van a los mismos expertos; SMEBU los castiga, y en el paso siguiente gana otro grupo.
  - Los picos de pérdida serían una consecuencia de esos cambios bruscos de expertos.
- **Propuesta para el chat de diseño:**
  1. **Confirmar antes de cambiar.** Cargar el checkpoint 3270 en Kaggle y medir, por capa, el nivel de los logits del router, la diferencia de score entre el 4.º y el 5.º experto, y el rango del sesgo. Si en las capas 0–4 el sesgo es mucho mayor que esa diferencia, la explicación queda confirmada.
  2. **Seguir desde el 3270 con:**
     - el z-loss del router en 0 (`router_z`); DeepSeek-V3 no lo usa con scores sigmoide;
     - el sesgo de los expertos y su momento en cero al reanudar, con un flag nuevo en `train.py`, para que vuelvan a decidir los scores;
     - SMEBU con `lam` 0.001 en vez de 0.01, para que el sesgo no vuelva a dominar;
     - el `seq_aux` en 1e-3 en vez de 1e-4, una fuerza de balanceo que sí depende de cada token.
  3. **El LR, sin cambios por ahora.** El problema empezó en ×0.6 y la validación siguió bajando (0.9604 en el paso 2000, 0.8853 en el 3131). Si el balanceo no se recupera con lo anterior, se revisa.
  4. **La regla de los picos, opcional:** detener con 5 picos en 200 pasos en vez de 3, mientras el router se recupera.
  - No hay checkpoint de antes del quiebre: Hugging Face tiene el 3131 y el 3270, y los respaldos, el 1608 y el 2151. Volver al 1608 perdería ~1,660 pasos, y ahí la carga ya estaba en ~4.5.
  - Todo esto cambia `configs/tronco_v1.json` y `train.py`, y con eso el `COMMIT` del tronco. Primero se decide en `DECISIONS.md`.
- **Siguiente:** que el chat de diseño decida, y no lanzar turnos hasta entonces. Revisar quién corrió los turnos 5 a 7, que cada cuenta tenga su `CUENTA` y permiso de edición en los dos respaldos, y que `RESPALDO` lleve siempre el usuario de Pipe.

## 2026-11-25 · El router rompió el primer tronco, y el tronco vuelve a empezar (patch 0013)

- **Qué:** el diagnóstico del desbalance de los expertos del primer tronco (P29), la decisión (P30) y la sonda que lo confirma (P31). También lo que hace falta para el nuevo arranque.
- **Dónde:** chat de diseño, en CPU, con los `.jsonl` de `results/tronco/` y de `results/t0_3_t2/`.
- **El diagnóstico (P29):**
  - **El quiebre depende del nivel del router, no del paso ni del LR.** Empieza con el mismo `z_router` (~0.85, con λ 0.01) en dos corridas con calendarios muy distintos:
    - el tronco, en el paso 1249;
    - `lr-x1-1200` de la T2, con 100 pasos de calentamiento, en el 544.

    `lr-x2` se rompió con z ≈ 1.0–1.3, y `lr-x4`, con λ 0.04, con z ≈ 2.2. Las corridas que nunca bajaron de z ≈ 1.5 nunca se rompieron.
  - **El mecanismo:**
    1. El z-loss del router (1e-4 × logsumexp²) empuja todos los logits hacia abajo.
    2. Los pesos de la compuerta están normalizados entre los 4 expertos elegidos, así que la entropía cruzada no ve el nivel de los logits.
    3. AdamW convierte ese gradiente chico pero constante en pasos del tamaño del LR.
    4. Los scores sigmoide se hunden en la cola, y la diferencia entre el 4.º y el 5.º score de cada token se achica con ellos.
    5. SMEBU mueve el sesgo hasta λ por paso. Cuando λ es varias veces esa diferencia, un paso del sesgo re-enruta a casi todos los tokens a la vez. Los acaparadores se castigan y gana el grupo siguiente: el lazo da vueltas.
  - **Un modelo de juguete del lazo lo reproduce** (`scripts/toy_router_loop.py`, `results/tronco/toy_router_loop.txt`): scores sigmoide, top-4 de score + sesgo, y SMEBU.
    - Con λ 0.01, el experto más cargado queda en 1.1× mientras λ/brecha ≤ 3.9, tambalea con 10 (2.8× de media, 6.8× de máximo) y colapsa con 27 (8.6× y 9.8×, de un techo de 10, turnándose).
    - Con λ 0.001 aguanta una brecha 10 veces más chica.
  - **La T2 comparó corridas rotas:** `lr-x1-1200` se rompió en el paso 544 y `lr-x2-320-800` en el 470, antes del paso 800 que compara la P25. ×1 se queda, porque es la opción segura.
- **La decisión (P30):** el tronco vuelve a empezar desde el paso 0 como `tronco2` (`configs/tronco_v2.json`).
  - Sin z-loss del router (`router_z` 0, ahora también por defecto). El z-loss de salida se queda, porque la cabeza sí es una softmax.
  - SMEBU con λ 0.01 hasta el paso 500 (arranque rápido) y 0.001 después (el γ de DeepSeek-V3).
  - `seq_aux` 1e-3 en vez de 1e-4.
  - Evalúa cada 250 pasos.
  - El LR, los datos y el resto, igual.
- **Por qué de cero y no desde el 3270:**
  - No queda ningún checkpoint de antes del quiebre: Hugging Face tiene el 3131 y el 3270, y los respaldos, el 1608 y el 2151.
  - En el 3270, el sesgo llevaba ~2,000 pasos eligiendo los expertos de todos los tokens en las primeras 5 capas MoE.
  - Empezar de cero cuesta ~3,350 pasos: ~3 días de relevo, 3.7% del tronco. A cambio, la corrida tiene una sola configuración desde el paso 0, y prueba el arreglo justo donde falló. Pipe prefería reentrenar para que los expertos queden limpios.
- **Archivos:**
  - `ludwig_lm/afmoe.py`: la salud del router por capa: la brecha mediana y cuántas veces decide el sesgo.
  - `scripts/train.py`:
    - el cambio de λ (`--lam-final`, `--lam-steps`);
    - la salud del router en cada paso y, por capa, en cada evaluación;
    - la alarma de brecha;
    - la parada por balanceo (`--balance-stop`), que guarda, igual que ahora la parada por picos;
    - `--eval-only`;
    - `router_z` 0 por defecto.
  - `ludwig_lm/relay.py`: cada corrida rota solo sus checkpoints, bajo `checkpoints/<etiqueta>/`.
  - `configs/tronco_v2.json`.
  - `scripts/toy_router_loop.py` y su salida.
  - El notebook del tronco: `tronco2` y el `MODO` `sonda`.
- **Resultado:**
  - `test_train_cpu.py` PASS (41): el cambio de λ en el paso 3; la parada por balanceo, que guarda donde paró; y `--eval-only`, que da la evaluación de B en el paso 3 bit a bit, router incluido, sin dar un paso.
  - `test_relay_cpu.py` PASS (29): una corrida con etiqueta nueva empieza de cero y deja los checkpoints de la otra.
  - `test_shards_cpu.py` PASS (53).
  - La celda de la sonda corrió completa contra el almacén local del test del relevo.
- **Ojo:**
  - **El `COMMIT` del `tronco2` es el de este patch,** en todos sus turnos.
  - **No borrar el 3131 ni el 3270** de Hugging Face antes de que corra la sonda. Los respaldos de Kaggle del primer tronco se reemplazan con los del `tronco2`.
  - **Qué mirar en el turno 1 del `tronco2`:**
    - `z_router` (ahora solo se registra) no debería bajar como en el primer tronco;
    - el `λ/gap` del log, por debajo de ~2;
    - el experto más cargado, en ~1.5× la media.
  - En el primer tronco, la ganancia qk subió a 2.25 en 3,000 pasos. No cambia nada todavía, pero hay que vigilarla.
- **Siguiente:** aplicar 0013, la sonda del 3270 en cualquier cuenta, y el turno 1 del `tronco2`.

## 2026-11-25 · Patch 0013: el tronco empieza de nuevo como tronco2; las pruebas y su COMMIT

- **Qué:**
  - Se aplicó el patch 0013 (`35b1816`). El tronco vuelve a empezar desde el paso 0 como `tronco2` (P29–P31), con el router corregido.
  - Encima va un cambio en el relevo (`a9286c4`): cuando un respaldo falla, el error muestra lo que dijo `kaggle` y no sus barras de progreso. Pipe lo aprobó.
- **Dónde:** el PC, en CPU.
- **Pruebas con el 0013:**
  - pyflakes y los notebooks en sincronía;
  - la prueba lógica de `bench_afmoe.py`, con el checkpoint exacto;
  - `test_train_cpu.py` (41), `test_relay_cpu.py` (29) y `test_shards_cpu.py` (53), todas PASS;
  - `scripts/toy_router_loop.py` reproduce byte a byte `results/tronco/toy_router_loop.txt`.
- **Pruebas con el cambio del respaldo:** `test_relay_cpu.py` (30, con un respaldo rechazado cuyo error sí se ve), `test_train_cpu.py` (41) y la prueba lógica de `bench_afmoe.py`.
- **La evidencia del P29, comprobada con los `.jsonl` del repo.** El criterio es la carga máx/media por encima de 3 en el 80% de 50 pasos, desde el paso 150.
  - Con λ 0.01, se rompieron las corridas cuyo `z_router` bajó de ~1.3: el ×2 de 400 pasos en el paso 266 (1.31), el ×1 de 1,200 pasos en el 618 (0.77) y el tronco en el 1335 (0.79).
  - El ×0.5 y el ×1 de 400 pasos no se rompieron. Su `z_router` no bajó de 3.31 y 1.46.
  - Con λ 0.04 (×4), se rompió en el paso 150, con 2.18.
  - Depende del nivel del router frente a λ, no del paso ni del LR.
- **El `COMMIT` del tronco2 es `a9286c4`**, el mismo en todos sus turnos.
  - El notebook ya lo trae y usa `configs/tronco_v2.json`.
  - La T1 sigue con `75cd3a0`.
  - Los checkpoints 3131 y 3270 del primer tronco quedan en Hugging Face, bajo su etiqueta.
- **Siguiente:**
  - antes, revisar el espacio de Kaggle y que cada cuenta del relevo tenga permiso de edición en los dos respaldos;
  - la sonda sobre el checkpoint 3270 (P31);
  - el turno 1 del tronco2.

## 2026-11-25 · La sonda del checkpoint 3270 (P31): λ/brecha no separa las capas rotas, el rango del sesgo sí

- **Qué:** la sonda del router (`MODO = "sonda"`) sobre el checkpoint 3270 del primer tronco, con `a9286c4`.
- **Dónde:** Kaggle, 2×T4, 4 min.
- **Archivo:** `results/tronco/sonda-tronco-3270_salida_kaggle.txt`, con el usuario de Kaggle enmascarado. Falta su `.jsonl`.
- **Resultado:**
  - El checkpoint bajó en 52 s y cargó exacto. La validación da 0.8812 bits por byte.
  - **λ/brecha es bajo en todas las capas:** 0.6–1.6 en las capas MoE 0–4 y 0.5–2.5 en las otras 20. La brecha mediana entre el score del 4.º y el del 5.º experto tampoco es menor en las capas rotas: 0.0096, contra 0.011.
  - **Lo que separa a las capas 0–4:**
    - el rango del sesgo: 0.23–0.42, contra 0.03–0.14 en las demás. Es 22–60 veces la brecha, contra 4–17;
    - el sesgo cambia los expertos del 92–100% de los tokens, contra el 37–66%;
    - el experto más cargado recibe 4.5–7.6 veces la media, contra 1.4–1.85.
- **Conclusión:**
  - El P31 decía que el P29 queda confirmado si λ/brecha sale alto (≳5) en las capas 0–4 y bajo en las demás. No sale.
  - Las capas 0–4 sí están dominadas por el sesgo, pero por su tamaño acumulado, no por el paso λ frente a la brecha.
  - Es el estado del paso 3270, ~2,000 pasos después del quiebre; el comienzo pudo ser distinto.
- **Para el chat de diseño** (el P31 dice que, si la sonda contradice al P29, se decide de nuevo antes del paso ~1,000 del tronco2):
  - ¿Alcanza el arreglo del tronco2? El `seq_aux` 1e-3 actúa sobre el router mismo, que es lo que haría falta si el sesgo está compensando una preferencia del router por ciertos expertos, igual para todos los tokens.
  - La alarma de λ/brecha no habría avisado en este estado; la parada por balanceo (3×) sí. Las evaluaciones del tronco2 registran por capa el rango del sesgo y la brecha, así que su cociente se puede vigilar.
  - Los checkpoints 1608 (`ludwig2-respaldo-a2`) y 2151 (`ludwig2-respaldo-b`) están más cerca del comienzo del quiebre, pero el tronco2 los reemplaza en sus dos primeros respaldos. Para sondearlos, la sonda tendría que leerlos desde Kaggle.
- **Siguiente:** el turno 1 del tronco2, según el plan. Sus evaluaciones muestran el sesgo por capa cada 250 pasos. La decisión del chat va antes del paso ~1,000.

## 2026-11-25 · El sesgo no causó el quiebre: era más chico justo cuando empezó

- **Qué:** el tamaño del sesgo de SMEBU (`bias_abs_max`, el máximo sobre todas las capas, registrado en cada paso) y `z_router`, por tramos del primer tronco. Sale de `results/tronco/turno01` a `turno07_cuenta-1.jsonl`.
- **Dónde:** el PC.
- **Resultado** (medias por tramo):

  | Pasos | Sesgo (máx) | `z_router` | Carga máx/media |
  |---|---|---|---|
  | 0–550 (sano) | 0.317 (0.416) | 10.24 | 1.50 |
  | 550–1100 (sano) | 0.226 (0.350) | 2.50 | 1.51 |
  | 1150–1300 (el quiebre) | 0.146 (0.179) | 0.88 | 1.85 |
  | 1300–2000 | 0.222 (0.443) | 0.71 | 4.63 |
  | 2000–3348 | 0.392 (0.563) | 0.86 | 7.02 |

- **Conclusión:**
  - Con un sesgo de 0.3–0.4, los expertos estaban balanceados mientras `z_router` estaba alto (turno 1). El quiebre empezó con el sesgo en su punto más chico y `z_router` en ~0.88.
  - El tamaño del sesgo no lo causó: creció después del quiebre, persiguiendo el desbalance. Es lo que la sonda vio en el paso 3270, donde el rango del sesgo separa a las capas rotas.
  - Lo que cambió en el quiebre fue el nivel del router, como dice el P29. El test del P31 (λ/brecha en el 3270) medía el estado final, no la causa.
  - `z_router` bajó de 1.5 hacia el paso ~1000, unos 250 pasos antes del quiebre. En todas las corridas fue la señal previa: con λ 0.01, ninguna que se quedó por encima de ~1.5 se rompió.
- **Siguiente:** proponer al chat de diseño mostrar `z_router` en cada línea del turno, con una alarma si baja de 1.5, antes del turno 1 del tronco2.

## 2026-11-25 · Vigilar el nivel del router: el retoque aprobado, y el COMMIT del tronco2 pasa a 048efa5

- **Qué:** el chat de diseño aprobó vigilar el nivel del router en vez de λ/brecha, con un agregado. La receta del tronco2 no cambia. Commit `048efa5`.
  - **Cada paso:** la línea `[train]` muestra `z_router`. Con `--z-router-alarm` (1.5 en `configs/tronco_v2.json`), salta una alarma si se queda debajo durante 50 pasos. El primer tronco lo cruzó ~250 pasos antes de su quiebre.
  - **Cada evaluación** registra por capa MoE el nivel como `z` y como `lse` con signo. Un promedio de 25 capas puede esconder 5 que se hunden, y `z`, que es un cuadrado, volvería a subir si el router cayera por debajo de 0.
  - **Aviso por capa:** cada evaluación marca la capa donde el sesgo decide más del 80% de los tokens, el rango del sesgo pasa de 20× la brecha o el experto más cargado pasa de 2×. Son los umbrales de la sonda: las capas sanas llegaron a 66%, 17× y 1.85×, y las rotas empezaron en 92%, 22× y 4.49×.
  - λ/brecha se sigue registrando, pero no es una señal de salud.
- **`DECISIONS.md`:**
  - P29: se corrige el mecanismo. Los routers de las capas rotas tenían preferencias comunes a todos los tokens, y el sesgo necesario se achicó con el nivel del router. Lleva la tabla del sesgo, con λ en el 6.9% del sesgo justo antes del quiebre del tronco y en el 5.2% en `lr-x1-1200`, contra ~3% en las corridas ×2.
  - P30: la vigilancia pasa a ser el nivel del router.
  - P31: ❌, con los números de la sonda.
- **Notebook:** el `COMMIT` del tronco2 pasa a `048efa5`, y las instrucciones del turno dicen qué mirar mientras corre.
- **Pruebas en el PC:** pyflakes, notebooks en sincronía, la prueba lógica de `bench_afmoe.py` (checkpoint exacto), `test_train_cpu.py` (43, con la alarma de `z_router` y el nivel por capa) y `test_relay_cpu.py` (30).
- **Siguiente:** el turno 1 del tronco2. En sus evaluaciones (pasos 250 y 500) se mira sobre todo las capas MoE 0–4. Si una capa se acerca a los umbrales, o `z_router` baja de forma sostenida, se avisa al chat de diseño.

## 2026-11-25 · Pregunta abierta: qué hace la literatura con el router sigmoide y las primeras capas MoE

- **Qué:** una revisión de papers durante el turno 1 del tronco2, porque `z_router` baja de forma sostenida, aunque más lento que en el primer tronco. La pregunta: cómo mantienen otros el nivel del router, y si el tronco2 hace lo suficiente.
- **Dónde:** el PC (lectura de papers; no corrió nada).
- **Lo que dicen:**
  - **ST-MoE** ([2202.08906](https://arxiv.org/abs/2202.08906)) hizo el router z-loss para routers softmax, para que los logits no crezcan. Ninguno de los papers leídos lo usa para frenar una caída del nivel.
  - **DeepSeek-V3** ([2412.19437](https://arxiv.org/abs/2412.19437)): sigmoide normalizada entre los expertos elegidos, el sesgo solo para elegir, γ 0.001 (0 al final), pérdida por secuencia α 1e-4, sin router z-loss, 3 capas densas de 61.
  - **Trinity Large** ([2602.17004](https://arxiv.org/abs/2602.17004), de donde salen AFMoE y SMEBU): sus primeras corridas fallaron como el primer tronco ("routing behavior drifted and expert load became increasingly uneven, eventually resulting in collapsed experts"; MaxVio estable y luego una subida de golpe). Lo arreglaron con seis cambios a la vez, sin ablaciones: SMEBU (λ 5e-4, β 0.5, κ 2), BF16 en vez de MXFP8, z-loss 1e-6 (no dicen si del router o de la salida; por un bug entrenaron con 0, y valores mayores desestabilizaban), pérdida por secuencia 1e-4, capas densas de 3 a 6 (de 60) y máscara dentro de cada documento.
  - **Sigma-MoE-Tiny** ([2512.16248](https://arxiv.org/abs/2512.16248), 1 experto de 96): con el sesgo de DeepSeek, el sesgo de las capas bajas crece hasta dominar los scores y un experto se lleva casi todos los tokens. Lo arreglaron activando más expertos en las 8 primeras capas (8, 8, 6, 6, 4, 4, 2, 2) y con una pérdida de balanceo global de 1e-3.
- **Comparación con el tronco2** (`configs/tronco_v2.json`, `configs/ludwig2_afmoe.json`):

  | | DeepSeek-V3 | Trinity Large | Tronco2 |
  |---|---|---|---|
  | Router z-loss | no | 0 por el bug; luego 1e-6 | 0 |
  | Paso del sesgo | 0.001 | 5e-4 | 0.01 hasta el paso 500, luego 0.001 |
  | Pérdida por secuencia | 1e-4 | 1e-4 | 1e-3 |
  | Capas densas | 3 de 61 | 6 de 60 | 1 de 26 |

- **Pregunta abierta para el chat de diseño:** en Trinity, en Sigma-MoE y en el primer tronco (capas MoE 0–4), el punto débil son las primeras capas MoE. Si el tronco2 se rompe y hay que reiniciar, ¿se agregan capas densas o se activan más expertos en las primeras capas? Eso solo cambia con un reinicio. El paso del sesgo, la pérdida por secuencia y un piso para el nivel del router sí pueden cambiar entre turnos.
- **Siguiente:** las evaluaciones de los pasos 250 y 500 del turno 1.

## 2026-11-25 · Tres capas densas: el tronco vuelve a empezar como tronco3 (patch 0014)

- **Qué:** la respuesta del chat de diseño a la pregunta abierta de `f515922`, que era cómo evitar que los routers vuelvan a colapsar (P32–P33).
- **Dónde:** chat de diseño, en CPU. Leí las fuentes: el informe de Trinity Large (§6 y tabla 2) y el de Sigma-MoE-Tiny (§2.2.2 y §3.5.2).
- **Lo que confirman las fuentes:**
  - **Trinity Large:** su enrutado derivó hasta colapsar los expertos. Lo arreglaron con seis cambios a la vez y sin ablaciones; uno fue pasar de 3 a 6 capas densas (de 60). Del z-loss de 1e-6 que metieron a mitad de corrida no dice si era del router o de la salida, pero lo calculan con el kernel fusionado de la entropía cruzada (§3.3) y hablan del logit máximo, lo que apunta a la salida.
  - **Sigma-MoE-Tiny:** con el sesgo de DeepSeek, el sesgo de las capas bajas crece hasta que los scores del router dejan de importar, y el experto con más sesgo se lleva casi todos los tokens: lo mismo que la sonda vio en las capas MoE 0–4 del primer tronco. También vieron que la pérdida de balanceo, en esas capas, se satisface volviendo uniformes las probabilidades sin balancear los tokens. Es una razón para vigilar que el `seq_aux` 1e-3 no aplane los scores de las primeras capas.
- **Lo que vimos en el tronco2:** sano en el paso 220 (carga 1.4–1.6), pero el nivel del router baja aun sin z-loss: `z_router` 13.31 en el paso 220, contra 11.01 del primer tronco, ~45% del ritmo. El z-loss aceleraba una caída que no causaba él solo. Lo que se ve encaja con que la entropía cruzada afila la compuerta bajando el nivel, pero eso no está medido.
- **La decisión (P32):** el tronco vuelve a empezar como `tronco3`, con 3 capas densas en vez de 1 (`configs/ludwig2_afmoe_d3.json`).
  - 1.793B parámetros totales, contra 1.906B; los mismos 0.491B activos, porque el FFN denso (4,096) es tan ancho como los 4 expertos compartidos y los 4 elegidos de 512.
  - El MoE empieza en la capa 3, después de las dos capas MoE que peor se rompieron.
  - El resto de la receta es la del `tronco2`.
  - Es el momento más barato, porque solo se pierde el primer turno del `tronco2`.
- **El piso (P33):** `--router-floor` y `--router-floor-lse`, una pena (τ − lse medio)² por capa por debajo de τ = 1.2. Está apagado en `tronco_v3.json`; encenderlo es un cambio de config y un commit nuevo.
- **Archivos:**
  - `ludwig_lm/afmoe.py` y `scripts/train.py`: el piso, y su término en cada paso.
  - `configs/ludwig2_afmoe_d3.json` y `configs/tronco_v3.json`.
  - El notebook del tronco: `tronco3`, y la sonda con la config de cada etiqueta.
  - `scripts/test_train_cpu.py`: los dos modelos con sus capas y sus conteos, y la corrida F con el piso encendido.
  - `configs/tiny_afmoe_d3.json` y `results/t0_1c_afmoe_d3.json`: la prueba del formato con 3 capas densas.
- **Resultado:**
  - `test_train_cpu.py` PASS: los dos modelos dan 1.906B y 1.793B; sin piso, su término es 0; con τ encima del nivel, el lse medio en el paso 8 sube de 2.077 a 2.665.
  - `test_relay_cpu.py` y `test_shards_cpu.py` PASS.
  - `smoke_format_afmoe.py --config configs/tiny_afmoe_d3.json`, contra llama.cpp `dd6b945` sin cambios: C1–C5 PASS, probabilidades a 4.0e-6, greedy 4/4. El formato sigue sirviendo con 3 capas densas.
- **Ojo:**
  - **El turno 1 del `tronco2` termina normal.** Sus evaluaciones de los pasos 250 y 500 muestran cómo van sus primeras capas con 1 capa densa.
  - **El `COMMIT` del `tronco3` es el de este patch,** en todos sus turnos.
  - **Hugging Face guarda 2 checkpoints por etiqueta.** Para no acercarse a los 100 GB:
    - borrar el 3131 del `tronco` (el 3270 queda para el registro);
    - del `tronco2`, borrar el más viejo cuando termine su turno 1, y el otro cuando el `tronco3` pase el paso ~1,500 sano.
  - **En cada evaluación del `tronco3`:**
    - que el lse de sus primeras capas MoE no baje más rápido que el de las demás;
    - que el sesgo no decida más del ~80% de sus tokens.
- **Siguiente:** aplicar 0014, que no toca el turno que corre porque ese usa su propio `COMMIT`. Cuando el turno 1 del `tronco2` suelte el candado, el turno 1 del `tronco3`.

## 2026-11-25 · El 0014 aplicado con 44 expertos, la condición de Pipe

- **Qué:** se aplicó el patch 0014 (P32–P33). Pipe aprobó reiniciar con una condición: que el modelo no tenga menos parámetros totales que el `tronco2` (1.906B). Con 3 capas densas y 40 expertos quedaba en 1.793B. Con 44 expertos por capa MoE queda en **1.938B**, con los mismos 0.491B activos (P32).
- **Dónde:** el PC.
- **Las opciones,** contadas con `LudwigAfmoe` en `meta`, todas con 3 capas densas salvo donde se dice:

  | Opción | Totales | Activos |
  |---|---|---|
  | 40 expertos (el 0014) | 1.793B | 0.491B |
  | 43 expertos | 1.902B | 0.491B |
  | **44 expertos** | **1.938B** | 0.491B |
  | 46 expertos | 2.010B | 0.491B |
  | 2 capas densas y 42 expertos | 1.925B | 0.491B |
  | 40 expertos y 28 capas | 1.939B | 0.523B |

- **Por qué 44:**
  - Es el número más chico que pasa de 1.906B.
  - El cálculo por token es el mismo: cada token sigue pasando por 4 expertos. En el banco v1, los matmul de expertos rindieron 27.0 TFLOPS con 40 y 26.7 con 60 (`results/banco_t4_v1/reporte.txt`).
  - La memoria sube ~0.15 GiB por GPU (estimado con 5.26 bytes por parámetro y por GPU): ~13.1 GiB reservados a 2K, donde el primer tronco llegó a 12.91, y ~13.5 a 16K, donde la G0-1 midió 13.40 (`results/g0/g0_1_salida_kaggle.txt`). 13.5 es el límite de la G0. Con 46 expertos, 16K iría a ~13.9.
- **Pruebas en el PC:**
  - pyflakes y notebooks en sincronía;
  - `test_train_cpu.py`: PASS, 47 checks, con los conteos de 1.906B y 1.938B y el piso, que sube el lse medio de 2.077 a 2.665;
  - `test_relay_cpu.py`: PASS, 30 checks, con una etiqueta nueva que empieza de cero;
  - la prueba lógica de `bench_afmoe.py`, con `tiny_afmoe.json` y `tiny_afmoe_d3.json`: checkpoint exacto.
- **Además:**
  - Las filas "Forma" y "FFN" de los README todavía decían 1 capa densa y 25 MoE.
  - **El turno 1 del `tronco2` no llega al paso 500.** A ~80 s por paso, sus 11 h terminan cerca del paso 490, y al final de un turno no se evalúa. Su control son las evaluaciones de los pasos 0 y 250 y las líneas `[train]`.
  - **En Hugging Face no se toca nada mientras corre un turno.** Un commit externo, como borrar un archivo desde la web, hace fallar la renovación del candado (`parent_commit`): el relevo lo toma como candado perdido y detiene el entrenamiento sin respaldo final.
  - **El espacio en Hugging Face:** cada checkpoint pesa ~11.5 GB, y un turno sube 4 (cada 3 h y al final), que quedan en el historial hasta el aplastado del final del turno. El turno 1 del `tronco3` empieza con 4 (2 del `tronco` y 2 del `tronco2`) y llega a ~91 GB. Lo que se borra entre turnos sigue ocupando espacio hasta el aplastado del turno siguiente. Por eso el 3131 del `tronco` y el más viejo del `tronco2` se borran antes del turno 1 del `tronco3`: si no, su turno 2 empezaría con 6 checkpoints y pasaría de 100 GB.
- **El `COMMIT` del `tronco3`** es el de este commit, en todos sus turnos.
- **Siguiente:** cuando el turno 1 del `tronco2` suelte el candado, guardar sus archivos, borrar en Hugging Face el 3131 del `tronco` y el más viejo del `tronco2`, y lanzar el turno 1 del `tronco3`.

## 2026-11-26 · El piso del router se enciende en el tronco3 (patch 0015)

- **Qué:** la respuesta del chat de diseño al turno 1 del `tronco3` y a su pregunta: el piso del P33 se enciende antes de que haga falta (P34).
- **Dónde:** chat de diseño, en CPU.
- **Lo que mostró el turno 1,** según el relevo:
  - 498 pasos y 130.5M tokens en 10.96 h, a 3,330 tokens/s, con pico de 13.11 GiB y 0 saltos de FP16;
  - val bpb 2.3009 en el paso 250, contra 2.3015 del `tronco2`;
  - carga de 1.47–1.79× en los últimos 80 pasos.
- **El nivel del router sigue bajando:**
  - `z_router` 15.84 en el paso 0, 15.41 en el 120, 11.71 en el 420 y 10.78 en el 480;
  - en lse, −0.70 desde el paso 0, contra −1.36 del primer tronco en el mismo paso;
  - en los últimos 60 pasos, ~0.05 cada 20 pasos, cerca del ~0.06 del primer tronco entre los pasos 250 y 650.
  - El LR sigue en calentamiento (×0.24 en el paso 480, ×0.50 en el ~990). Si la caída crece con él, la media llega a lse ~1.5 (z ~2.2) al final del turno 2 y a ~1.2 hacia el paso 1,050.
- **La decisión (P34):** el piso se enciende con τ = 1.5 y peso 0.01, desde el primer turno que corra este commit.
  - Vale cero mientras el lse medio de cada capa MoE esté sobre τ: la corrida F0 da la misma pérdida, la misma norma del gradiente y los mismos niveles del router que sin piso.
  - τ = 1.5 y no 1.2: con el piso, cada capa queda en z ≥ ~2.1. Eso está sobre todos los quiebres de la P29, menos el de `lr-x4` (2.2, con un λ 40 veces el del tronco después del paso 500). Y la alarma de `z_router` (1.5) queda como aviso de que el piso falló.
  - Peso 0.01: a 0.05 bajo τ, empuja hacia arriba más o menos lo que el z-loss del primer tronco empujaba hacia abajo al principio.
- **Archivos:**
  - `configs/tronco_v3.json`: `router_floor` 0.01 y `router_floor_lse` 1.5;
  - el notebook del tronco: qué mirar con el piso encendido;
  - `scripts/test_train_cpu.py`: la corrida F0.
- **Resultado:** `test_train_cpu.py` PASS, 48 checks, con F0; `test_relay_cpu.py` y `test_shards_cpu.py` PASS.
- **Ojo:**
  - **Si el turno 2 todavía no arrancó,** arranca con este commit. El 272 del `tronco2` se borra antes, entre turnos.
  - **Si ya arrancó,** en Hugging Face no se toca nada mientras corre, y el piso entra en el turno 3. La excepción: que la evaluación del paso 498 muestre una capa con lse por debajo de 2.8, porque a ese ritmo llegaría a ~1.0 antes del final del turno. Entonces se corta el turno apenas termina esa evaluación, se suelta el candado a mano y se relanza con este commit.
  - **Desde ahora, en cada evaluación:**
    - las capas que llegan al piso deben quedar a menos de 0.1 bajo τ; si una queda más abajo, el peso sube ×3;
    - si una capa sale marcada en dos evaluaciones seguidas (el sesgo decide más del 80% de sus tokens, o su experto más cargado pasa de 2× la media), λ después del paso 500 baja de 0.001 a 5e-4, el de Trinity Large.
  - En cada paso, `router_floor` vale 0 hasta que una capa llega al piso.
- **Siguiente:** el turno 2 del `tronco3` con este commit, o el 3 según lo de arriba.

## 2026-11-25 · tronco2: el turno 1 se cancela, y Hugging Face se limpia

- **Qué:** Pipe canceló el turno 1 del `tronco2` cuando se decidió el `tronco3` (P32), para no gastar más GPU. Después, una celda en un notebook de Kaggle limpió Hugging Face entre turnos.
- **Dónde:** Kaggle (el turno, 2×T4; la limpieza, CPU).
- **El turno cancelado:** su última subida a Hugging Face fue el checkpoint 272. Cada subida lleva también el `.jsonl` del entrenamiento hasta ese momento, así que el log del turno está en `logs/20261126-cuenta-1-d73cbd62.jsonl` de Hugging Face, con la evaluación del paso 250. Todavía no está en `results/`.
- **La limpieza:** la celda revisa el candado, borra los checkpoints y pone el índice al día en un solo commit, y aplasta el historial.
  - Primero corrió en seco, para mostrar qué haría.
  - El candado seguía tomado por la sesión cancelada, así que se soltó a mano en el mismo commit.
  - Se borraron el 3131 del `tronco` y el 136 del `tronco2`; quedaron el 3270 y el 272.
  - Con el historial aplastado, ese espacio se liberó en el momento.
- **Siguiente:** bajar el log del `tronco2` a `results/tronco/tronco2/`.

## 2026-11-26 · tronco3: turno 1, pasos 0–498

- **Qué:** el primer turno del `tronco3` (P32), desde el paso 0.
- **Dónde:** Kaggle 2×T4, cuenta 1, código `020ba9c`, shards `ludwig2-shards-1` (build `386755d6`), respaldos `ludwig2-respaldo-a2` y `-b`.
- **Archivos:** `results/tronco/tronco3/turno01_cuenta-1.jsonl` (una fila por evento) y `.relevo.json` (los eventos del relevo). Llegaron con CRLF y sin el último salto de línea, y se restauraron; cada fila se re-serializa byte por byte. El usuario de Kaggle del error del respaldo queda como `<usuario>`.
- **Resultado:**
  - 498 pasos y 130.5M tokens en 10.96 h, a 3,330 tokens/s en la última hora, con pico de 13.11 GiB reservados y 0 saltos de FP16. Cuatro subidas a Hugging Face: 137, 274, 412 y 498.
  - Val bpb 4.0500 en el paso 0 y 2.3009 en el 250.
  - **El router en el paso 250, por capa MoE:**
    - lse de 3.59 a 3.85, el más bajo en la capa MoE 7. Las capas MoE 0–2, que son las 3–5 del modelo, están en 3.77, 3.68 y 3.67;
    - el sesgo decide el 96–99% de los tokens en todas las capas, y su rango es 21–32× la brecha;
    - el experto más cargado va de 1.16 a 1.56× (capas MoE 0–4: 1.20–1.27×).
    - El aviso por capa marcó las 23, por los dos primeros criterios.
  - **`z_router`:** 15.84 en el paso 0, 15.41 en el 120, 13.86 en el 240, 11.94 en el 400 y 10.50 en el 497.
  - **El sesgo más grande:** 0.30 en el paso 240, 0.41 en el 400 y 0.54 en el 497. El primer tronco tenía 0.39 en el 400 y 0.40 en el 500 (`results/tronco/turno01_cuenta-1.jsonl`).
  - **La carga máx/media por paso**, entre los pasos 400 y 497: de 1.36 a 2.19, con media 1.54.
  - **El respaldo falló.** `kaggle datasets version` subió los archivos, y Kaggle respondió 403 Forbidden al crear la versión nueva de `ludwig2-respaldo-a2`. Los respaldos de los turnos 6 y 7 del primer tronco ya habían fallado al 99% en ese mismo dataset, con la causa cortada; probablemente es lo mismo. Hugging Face tiene el 412 y el 498, y los dos respaldos siguen con el 1608 y el 2151 del primer tronco.
  - El candado se soltó y el historial se aplastó. Las condiciones 1–4 de la G0 se cumplieron.
- **Conclusión:** el turno está sano. El nivel del router sigue bajando, a ~la mitad del ritmo del primer tronco, y el chat de diseño encendió el piso desde el turno 2 (P34, patch 0015).
- **Pregunta abierta para el chat de diseño:** el aviso por capa marca las 23 capas desde el paso 250 por el criterio del 80% (el sesgo decide el 96–99%), con el experto más cargado bajo 1.6×. La regla de la P34 que baja λ a 5e-4 tras dos evaluaciones marcadas se cumpliría en la del paso 498 sin que ninguna capa esté desbalanceada.
- **Siguiente:** borrar el 272 del `tronco2` en Hugging Face y lanzar el turno 2 con el `COMMIT` `e074712`. Revisar por qué Kaggle rechaza el respaldo.

## 2026-11-26 · tronco3: turno 2, pasos 498–944, detenido por balanceo roto

- **Qué:** el segundo turno del `tronco3`, con el piso del router encendido (P34).
- **Dónde:** Kaggle 2×T4, cuenta 1, código `e074712`. Siguió desde el 498 de Hugging Face, con el estado y el primer batch idénticos.
- **Archivos:** `results/tronco/tronco3/turno02_cuenta-1.jsonl` y `.relevo.json`. Se restauraron de CRLF, y el usuario de Kaggle del error del respaldo queda como `<usuario>`.
- **Resultado:**
  - 447 pasos en 9.26 h, a 3,554 tokens/s de media, con pico de 13.13 GiB y 0 saltos de FP16. Un pico de pérdida saltado, en el paso 731.
  - λ pasó de 0.01 a 0.001 en el paso 500.
  - **Desde el paso 500 subió el experto más cargado por paso.** Su media en tramos de 50 pasos fue 1.87 (pasos 498–547), 2.16, 2.37, 2.66, 2.54, 2.62, 2.84, 3.08 y 3.33 (898–944). La del menos cargado bajó de 0.42 a 0.15.
  - **Vista en una ventana de pasos, la carga parece pareja.** En la evaluación del paso 750, la ventana da de 1.17 a 1.38× por capa, y el batch de validación, hasta 2.61× (capa MoE 0). Los expertos que acaparan se turnan, como en el primer tronco (P29).
  - **El router en el paso 750:** lse de 1.84 a 3.02 por capa, con el más alto en la MoE 0 y el más bajo en la MoE 16. El sesgo decide el 94–100% de los tokens.
  - **El sesgo más grande siguió creciendo:** 0.54 en el paso 500, 0.62 en el 750 y 0.66 en el 944.
  - **El piso empezó a actuar hacia el paso 850** (`router_floor` mayor que 0).
  - Val bpb 1.7911 en el paso 498, 1.7878 en el 500 y 1.3715 en el 750. 0 expertos muertos.
  - **La parada:** en el paso 944, el experto más cargado pasaba de 3× en 40 de los últimos 50 pasos (alarma `expert_balance_broke`). El turno guardó el 945 y se detuvo.
  - **Hugging Face se llenó.** Subieron el 644 y el 790. Las subidas siguientes fallaron 6 veces: "Private storage limit reached for org ludwig-v2-lm". El respaldo de Kaggle volvió a fallar con 403, así que el 945 se perdió. En Hugging Face quedan el 644 y el 790 del `tronco3`.
  - El candado se soltó al primer reintento.
- **Pregunta abierta:** el balanceo se rompió con dos recetas distintas.
  - El primer tronco, con λ 0.01, se rompió cuando bajó el nivel del router.
  - El `tronco3`, con λ 0.001, se rompió con el nivel todavía alto.
  - En los dos, el sesgo decide casi todos los tokens de todas las capas desde los primeros cientos de pasos. Pipe pide una revisión independiente del código y de los datos.
- **Siguiente:** no se lanza el turno 3 hasta tener el diagnóstico. Antes hay que liberar espacio en Hugging Face y arreglar el respaldo de Kaggle.

## 2026-11-27 · Por qué se rompe el balanceo: una revisión independiente de los dos troncos

- **Qué:** la revisión independiente que pidió Pipe después del turno 2 del `tronco3` (la pregunta abierta de la entrada anterior): el código del router y del balanceador, los logs de los dos troncos y de la T2, y un banco de pruebas en CPU con un modelo chico.
- **Dónde:** el PC (CPU de 6 núcleos, torch 2.15.0, transformers 5.22.2), con el código `015d2c0`. Nada corrió en Kaggle.
- **Archivos:** `results/diagnostico_moe/`, con su fila en `results/README.md`:
  - `analisis_logs.py` y `analisis_logs.txt`: cada número que el diagnóstico saca de `results/tronco/` y de `results/t0_3_t2/`;
  - `calib_init.py`, `calib_real.py` y sus `.txt`: qué parte común de los logits del router reproduce los números de las evaluaciones del `tronco3`;
  - `potencia_elegidos.py` y su `.txt`: cuánto pesan los expertos elegidos frente a los compartidos en un bloque MoE del tamaño real;
  - `moe_lab.py`, con `prep_data.py`, `lab_report.py`, `lab_table.py` y `lab_extra.py`: el banco. Entrena un AFMoE de 7M parámetros (ancho 128, 1 capa densa y 5 MoE, 44 expertos, top-4 y 4 compartidos) con el router, las pérdidas, Muon/AdamW y el `ExpertBalancer` del repo, sobre texto local, y mide el router por experto;
  - `runs/`, un `.jsonl` por corrida del banco, y `banco_resumen.txt`, sus tablas;
  - `referencia_arreglo.py`: el arreglo como se escribió primero, antes de implementarlo.
  - **Rutas enmascaradas:** la fila `config` de cada corrida traía dos rutas locales del PC, la de los datos y la del repo. Se guardan como `<datos>` y `<repo en 015d2c0>`, y es lo único que cambia en esos archivos. El corpus no entra al repo: es texto y código de terceros que estaba en el PC.
- **El código:** no hay bug en el balanceador. Se revisó el signo de la actualización, el conteo entre micro-pasos y entre las dos GPUs, los tokens enmascarados (cuentan para la carga, y está bien: ocupan expertos), el centrado, el momentum, el momento en que se aplica, la precisión (FP32) y la reanudación.
- **Lo que dicen los logs** (`analisis_logs.txt`):
  - **El `tronco3` se rompió con el cambio de λ.** En el paso 500, λ pasó de 0.01 a 0.001. El piso valió cero hasta el paso 813, así que fue lo único que cambió. El experto menos cargado de cada paso bajó de 0.60× la media (pasos 495–504) a 0.46× (505–514).
  - **La carga dejó de ser ruido.** La autocorrelación de `load_max_over_mean` entre un paso y el siguiente pasó de −0.01 (pasos 300–497) a 0.85 (500–699) y 0.93 (700–944). El 0.93 es sin la fila del paso 731, un pico de pérdida saltado que `train.py` registra con carga 0.0; con esa fila da 0.84.
  - **El sesgo iba hacia donde debía, pero lento.** Entre las evaluaciones de los pasos 250 y 498, con λ 0.01, su rango creció en las 23 capas MoE (0.14 en promedio); entre el 498 y el 750 se achicó en las 23 (0.11 en promedio). En la ventana de los pasos 500–749, los expertos extremos de cada capa (1.17–1.38× y 0.64–0.83×) recorrieron 0.08–0.16 según la propia regla de SMEBU, y λ 0.001 da como máximo 0.25.
  - **El primer tronco se rompió por el otro lado.** En los pasos 1200–1229, 27 de 28 cambios seguidos de `load_min_over_mean` invierten el signo; hasta el 1230 inclusive, 27 de 29. En los pasos 600–1149 lo hace el 65%, y pasos independientes dan 67%. `lr-x1-1200` hace lo mismo en los pasos 520–559 (34 de 38). Es un lazo que se pasa de largo en cada paso: λ 0.01 quedó grueso cuando los scores se achicaron.
  - **El nivel baja sin z-loss.** El lse medio del `tronco3` va de 3.98 a 3.23 en el paso 498 y a 2.29 en el 750. Hasta el paso 944 bajó ~2.1, contra ~2.7 del primer tronco, que sí tenía z-loss del router.
- **El mecanismo:**
  - El router es lineal y sin bias: el logit del experto i para el token t es w_i · x_t. La parte de x que es igual para todos los tokens (su media) le da a cada experto un puntaje extra fijo, w_i · x_media: su *offset*. Son las "preferencias comunes a todos los tokens" de la P31, y no se aprenden.
  - El sesgo existe para cancelar las diferencias entre los offsets. Por eso decide el 94–100% de los tokens también en una corrida sana.
  - Los offsets se mueven mientras la red aprende, y se achican cuando baja el nivel. SMEBU los sigue con pasos de tamaño fijo en unidades de score: hace falta un paso grande mientras los scores son grandes y los offsets se mueven, y uno chico cuando los scores son chicos. Ningún λ fijo sirve todo el camino.
  - **En el `tronco3`** (`calib_init.txt`, `calib_real.txt`): la carga sin sesgo del paso 0 (1.83–3.88× por capa) sale con ~5–10% de parte común. La brecha, el rango del sesgo y la fracción de tokens que decide el sesgo salen, en el paso 250, con ~41% de la varianza de los logits, y en el 498, con ~50–64%. Es un ajuste, no una medición.
- **El banco** (`banco_resumen.txt`). Las cargas son la del experto más cargado y la del menos cargado de cada paso, en veces la media, promediadas sobre los pasos 300–500. Su piso es ~1.6× porque sus pasos son de 4,096 tokens.
  - Arranca como el `tronco3`: lse 3.95–4.05, brecha 0.013 y carga inicial 2.6–3.6×.
  - La parte común de la entrada del router pasa de 11% a 68% en 100 pasos y baja a 17% en el paso 500. La dispersión de los offsets va de 0.23 a 0.50 logits.
  - En los primeros 50 pasos, a los offsets los mueve la entrada: 0.0085 logits por paso, contra 0.0008 de las filas del router. Después pesan parecido. El nivel lo bajan las filas del router, y el gradiente de la entropía cruzada sola ya empuja hacia abajo.
  - El sesgo que balancearía el lote se mueve ~0.001 por paso en promedio, y 0.002–0.004 en los expertos más rápidos.
  - SMEBU con λ 0.01: 1.62× / 0.53×. Con λ 0.001 desde el paso 150, la receta del `tronco3`: 2.25× / 0.24×.
  - Con los offsets iguales y ese mismo calendario: 1.66× / 0.52×. Es la prueba causal: sin offsets, el paso lento alcanza.
  - La regla por cuantiles con los offsets iguales: 1.60× / 0.54×. El rango del sesgo baja de 0.38 a 0.13, y el sesgo decide el 53% de los tokens en vez del 94%. Aplicada en el paso 250 de una corrida con SMEBU: 1.59× / 0.55×, con un paso de transición (2.54× / 0.06×) y la pérdida igual.
  - Forzando la caída del nivel (z-loss del router 0.003: el lse va de 3.1 a 0.8 entre los pasos 100 y 300), en esos 200 pasos: SMEBU 0.01 da 1.84× / 0.46×; SMEBU 0.04 se rompe (2.95× / 0.25×, con picos de 4.9×); la regla por cuantiles con los offsets iguales, 1.75× / 0.49×.
  - La pérdida de validación en el paso 400 está entre 3.51 y 3.53 en todas esas corridas.
- **Las hipótesis del pedido:**
  - (a) λ 0.001 es lento: confirmada. Es lo que detuvo al `tronco3`.
  - (b) El router aprende preferencias comunes: las tiene, pero no las aprende. Salen de la parte común de su entrada.
  - (c) `route_scale` 1.0 deja a los elegidos con poco peso: cierto, pero no causa la rotura. Con 4 compartidos y 1.0, los 4 elegidos salen de un bloque con el 6% de la potencia de los compartidos (`potencia_elegidos.txt`); la configuración de DeepSeek-V3 da 78%. En el banco, 4.0 da el mismo balance y una pérdida de validación 0.6% menor en el paso 400 (3.499 contra 3.520). Subirlo en el paso 250 cuesta +0.085 de pérdida durante ~50 pasos si se hace de golpe, y nada visible con una rampa de 100 pasos.
  - (d) La caída del nivel: real, y no la causa el z-loss, que solo la aceleraba.
  - (e) Un bug en el balanceador: descartada.
- **Conclusión:** las dos roturas son el mismo lazo por lados opuestos, y la raíz está en lo que el sesgo tiene que cancelar. El arreglo tiene dos piezas: que el paso del sesgo salga en las unidades de los propios scores (la regla por cuantiles), y que el router no tenga offsets distintos por experto.
- **Lo que no se pudo comprobar:**
  - La parte común del modelo real es un ajuste a sus logs. La mide la sonda del checkpoint 790.
  - El banco es un modelo de 7M parámetros con texto local. No reproduce el colapso total del primer tronco con λ 0.01, solo con 0.04, porque sus scores no se achican tanto. Esa parte se apoya en los logs reales.
  - Las corridas del banco no son reproducibles bit a bit (hilos): dos corridas iguales difieren en ~0.005 de pérdida.
- **Siguiente:** el patch con las dos piezas, sus pruebas y los dos modos del notebook, en la entrada que sigue.

## 2026-11-27 · Patch de la P35: la regla por cuantiles y los offsets iguales; el tronco vuelve a empezar como `tronco4`

- **Qué:** el arreglo que salió de la revisión de la entrada anterior, y la decisión P35.
  - **`--balance quantile`** (`bias_targets` y `ExpertBalancer` en `ludwig_lm/afmoe.py`). En cada paso y capa MoE calcula, para cada experto, el sesgo con el que recibiría justo su parte de una muestra de los tokens del paso, y mueve el sesgo la mitad del camino (`--balance-damp` 0.5). SMEBU y el signo siguen disponibles y dan los mismos números que antes.
    - La muestra son 512 tokens por GPU y micro-paso (`--balance-sample`; 8,192 por paso), con un salto fijo y un desfase que depende del paso y del micro-paso. No usa números al azar, así que una corrida reanudada toma los mismos.
    - Las dos GPUs reciben las dos muestras con un all-reduce y ordenan el mismo tensor: llegan al mismo sesgo bit a bit. Cada paso lo comprueba (`bias_ranks_equal`), con la alarma `expert_bias_differs_between_gpus`.
    - No guarda nada entre pasos: el checkpoint tiene las mismas claves que con SMEBU.
  - **`--router-offsets equal`** (`equalise_offsets`). Después de cada paso del optimizador, las filas del router de cada capa MoE pierden un décimo (`--router-offsets-rate` 0.1) de las diferencias entre los offsets de los expertos, a lo largo de la media de la entrada del router en ese paso. Las filas están repartidas entre las GPUs por FSDP2: cada una edita las suyas, con la media de la entrada y la de las filas contra ella reducidas entre GPUs y micro-pasos. Tampoco guarda estado.
  - **`--bias-reset-step N`:** al final del paso N iguala los offsets del todo y pone el sesgo en cero en vez de actualizarlo. Es para aplicar los offsets iguales a una corrida que ya los tiene, como hace la prueba sobre el 790. Va por número de paso, no "al reanudar": una corrida reanudada sigue igual bit a bit a una sin cortes, y pasado ese paso no hace nada.
  - **Registro nuevo.** Cada paso: `bias_step_max`, el mayor movimiento del sesgo. Cada evaluación, por capa MoE: `router_common` (la parte de la entrada del router común a todos los tokens), `router_offset_std` y `router_specific_std` (cuánto difieren los offsets entre expertos, y cuánto varía un logit entre tokens), `score_mean_min`/`max`, `score_sd_min`/`max` y `bias_score_corr`.
  - **`configs/tronco_v4.json`:** la corrida nueva, `tronco4`. Es el modelo y la receta del `tronco3` con `balance` quantile y `router_offsets` equal desde el paso 0, sin el calendario de λ. `configs/tronco_v3.json` no cambia: queda como el registro del `tronco3`.
  - **El notebook del tronco:** el turno pasa a `tronco4`. La `sonda` apunta al 790 del `tronco3` e imprime la tabla nueva. El modo nuevo `prueba-arreglo` entrena 26 pasos desde ese checkpoint con la receta del `tronco3` más el arreglo y el reinicio del sesgo en el paso 790, sin guardar ni subir nada y sin candado. Evalúa cada 5 pasos, compara cada paso con el mismo paso del turno original e imprime cada condición con ✅ o ❌.
  - **Documentos:** la P35 en `DECISIONS.md`, con notas en la P29, la P30, la P32 y la P34; el recuadro nuevo, la tabla de alarmas y la fila T3 de `DISENO.md`; el estado, la fila del router y la T3 de los dos README.
- **Dónde:** el PC (CPU de 6 núcleos, torch 2.15.0, transformers 5.22.2). Nada corrió en Kaggle.
- **Archivos:** `ludwig_lm/afmoe.py`, `scripts/train.py`, `scripts/test_train_cpu.py`, `scripts/make_notebooks.py` y `notebooks/tronco_relevo_2xT4.ipynb`, `configs/tronco_v4.json`, `docs/DECISIONS.md`, `docs/es/DISENO.md`, los dos README; en `results/diagnostico_moe/`, `banco_patch.txt` y las corridas `P35_from0`, `P35b_from0` y `P35b_midrun_250` de `runs/`.
- **Un cambio sobre la marcha:** la primera versión de los offsets iguales los quitaba completos en cada paso, con la media de ese solo paso. En el banco, con la implementación del repo, eso balanceó peor que SMEBU: en los pasos 100–300, 1.99× / 0.40× contra 1.79× / 0.45× de SMEBU (`P35_from0` en `banco_patch.txt`). La media de un paso es la parte común más lo que es propio del texto de ese paso, y al quitarla entera las filas y el sesgo siguen al texto de cada paso. Con un décimo por paso: 1.73× / 0.49× en esos mismos pasos y 1.62× / 0.54× en los pasos 300–500, como el prototipo del diagnóstico (`P35b_from0`).
- **Pruebas en el PC:**
  - `python -m pyflakes ludwig_lm scripts`: sin errores. Los notebooks están en sincronía con `scripts/make_notebooks.py`.
  - `scripts/test_train_cpu.py`: PASS, 69 comprobaciones. Las nuevas:
    - la regla por cuantiles balancea un lote fijo con scores cerca de 0.5 y cerca de 0.002 con el mismo ajuste (de 3.59× a 1.00×);
    - Q (cuantiles), O (offsets iguales) y X (los dos, con el sesgo en cero en el paso 4) corren con FSDP2 en dos procesos, con el mismo sesgo en los dos en todos los pasos;
    - QR, OR y XR reanudan bit a bit, XR pasando por el paso del reinicio; XS salta ese paso como pico de pérdida, y los offsets y el sesgo se reinician igual;
    - O4: con un cuarto por paso, los offsets quedan entre los de la corrida sin igualar y los de la corrida que los quita completos;
    - un paso con un score o una entrada del router no finitos deja el sesgo y las filas del router como estaban;
    - T hace en CPU lo que la `prueba-arreglo` hace en Kaggle: reanuda un checkpoint guardado con SMEBU y offsets libres, con la regla por cuantiles, los offsets iguales y el reinicio en ese mismo paso, y no guarda nada. El estado carga exacto; el primer paso da la misma pérdida que en la corrida original, y al final de ese paso el sesgo queda en cero y los offsets igualados.
  - **Las corridas viejas no cambian:** las 11 corridas de `test_train_cpu.py` que ya existían (SMEBU, 118 filas) dan, valor por valor, los mismos números antes y después del patch en todo lo que ya se registraba.
  - La prueba lógica de `bench_afmoe.py` con `tiny_afmoe.json` y `tiny_afmoe_d3.json`: checkpoint exacto.
  - El reporte de la `prueba-arreglo` (la tabla por paso y las condiciones) se corrió sobre los `.jsonl` de una corrida reanudada de `test_train_cpu.py`: lee todas las columnas que usa.
  - **El banco con la implementación del repo** (`results/diagnostico_moe/banco_patch.txt` y las corridas `P35b_*`; pasos 300–500): desde el paso 0, 1.62× / 0.54×, con el rango del sesgo en 0.14 (0.38 con SMEBU) y el sesgo decidiendo el 55% de los tokens (94% con SMEBU); encendida en el paso 250 de una corrida con SMEBU, con el reinicio, 1.62× / 0.53×, después de un solo paso en 2.41× / 0.26×, y con la pérdida de entrenamiento a menos de 0.01 de la de la corrida con SMEBU en todos los pasos alrededor del cambio.
  - **No corrieron:**
    - `test_relay_cpu.py` y `test_shards_cpu.py`: el patch no toca `ludwig_lm/relay.py` ni el lector de shards.
    - Los dos modos del notebook, `sonda` y `prueba-arreglo`: necesitan las dos T4, los shards y el checkpoint de Hugging Face. Su primera corrida en Kaggle es también su prueba.
    - `torchrun`: en Windows no arranca con torch 2.15, y los dos procesos de cada prueba se lanzaron a mano, como en las entradas anteriores.
- **Ojo:**
  - **El `COMMIT` del notebook** sigue siendo el del `tronco3`. Hay que poner el hash con el que quede este patch al aplicarlo, antes de correr la sonda: los modos nuevos necesitan este código.
  - **La P35 está escrita para el reinicio como `tronco4`.** Si al final se sigue el `tronco3` desde el 790, el código ya lo soporta: `configs/tronco_v3.json` llevaría `balance` quantile, `balance_damp` 0.5, `router_offsets` equal, `router_offsets_rate` 0.1 y `bias_reset_step` 790, sin `lam_final` ni `lam_steps`, y el notebook volvería a leer esa config. Es lo que hace la `prueba-arreglo` durante 26 pasos.
  - **El espacio de Hugging Face y el respaldo de Kaggle** (turno 2 del `tronco3`) se resuelven aparte. La sonda y la prueba no guardan ni suben nada, así que no dependen de eso; el primer turno del `tronco4` sí.
- **Pregunta abierta para el chat de diseño: `route_scale`.** Con `route_scale` 1.0, los 4 expertos elegidos salen de cada bloque MoE con el 6% de la potencia del experto compartido, que tiene el ancho de 4 expertos (`potencia_elegidos.txt`); con 4.0, con la misma. No causó la rotura, y este patch no lo cambia. Es lo único de la receta que solo un paso 0 cambia gratis: en el banco (`banco_resumen.txt`), 4.0 desde el paso 0 da el mismo balanceo y 3.499 contra 3.520 de pérdida de validación en el paso 400, y subirlo de golpe en el paso 250 cuesta +0.085 de pérdida durante ~50 pasos. Antes de usarlo, la T0.1-C tiene que pasar con un `route_scale` distinto de 1: nunca corrió así.
- **Siguiente:**
  1. Aplicar el patch y fijar el `COMMIT` del notebook.
  2. La `sonda` del 790 (~10 min) y la `prueba-arreglo` (~40 min), cada una en su notebook. Sus `.jsonl` y lo que imprimen van a `results/tronco/`.
  3. Si pasan, el turno 1 del `tronco4`.

## 2026-11-27 · `route_scale`: más corridas del banco, y lo que falta para decidirlo

- **Qué:** la pregunta que la P35 dejó abierta. Cuatro corridas más del banco de `results/diagnostico_moe/`, todas desde el paso 0, y la configuración para probar el formato con un `route_scale` distinto de 1. No cambia el modelo ni la receta del `tronco4`: eso lo decide el chat de diseño.
- **Dónde:** el PC (CPU de 6 núcleos, torch 2.15.0, transformers 5.22.2). Nada corrió en Kaggle.
- **Archivos:**
  - en `results/diagnostico_moe/`, `banco_route_scale.txt` y cuatro corridas en `runs/`: `R25_routescale25` (2.5 con SMEBU), `P35b_from0_rs4` (4.0 con la regla por cuantiles y los offsets iguales, como el `tronco4`), y otra semilla con SMEBU, `A_base_seed1` (1.0) y `R_routescale4_seed1` (4.0). Las rutas locales de su fila `config` van enmascaradas, como en las demás;
  - `configs/tiny_afmoe_d3_rs4.json`: `tiny_afmoe_d3.json` con `route_scale` 4.0, para la T0.1-C.
- **Por qué importa:** los pesos de los 4 expertos elegidos suman `route_scale`. Con 1.0 salen de cada bloque MoE con el 6% de la potencia del experto compartido, que tiene el ancho de 4 expertos; con 2.5, con el 39%; con 4.0, con la misma (`potencia_elegidos.txt`, al inicio). La norma de salida del bloque no lo compensa: escala la suma de los dos.
- **Resultado** (`banco_route_scale.txt`): la pérdida de validación en los pasos 100, 200, 300 y 400.

| Corrida | `route_scale` | Paso 100 | Paso 200 | Paso 300 | Paso 400 |
|---|---|---|---|---|---|
| SMEBU 0.01 (`A_base`) | 1.0 | 7.077 | 5.322 | 4.162 | 3.520 |
| SMEBU 0.01 (`R25_routescale25`) | 2.5 | 7.063 | 5.306 | 4.143 | 3.506 |
| SMEBU 0.01 (`R_routescale4`) | 4.0 | 7.063 | 5.308 | 4.137 | 3.499 |
| El arreglo de la P35 (`P35b_from0`) | 1.0 | 7.076 | 5.321 | 4.150 | 3.515 |
| El arreglo de la P35 (`P35b_from0_rs4`) | 4.0 | 7.063 | 5.304 | 4.132 | 3.496 |
| SMEBU 0.01, semilla 1 (`A_base_seed1`) | 1.0 | 7.094 | 5.327 | 4.139 | 3.544 |
| SMEBU 0.01, semilla 1 (`R_routescale4_seed1`) | 4.0 | 7.082 | 5.313 | 4.112 | 3.527 |

- **Lo que se ve:**
  - En las tres parejas, 4.0 queda por debajo de 1.0 en las cuatro evaluaciones. En el paso 400 la diferencia es de 0.017 a 0.021 (0.5–0.6%).
  - 2.5 queda entre los dos en los pasos 300 y 400.
  - El balanceo no cambia: el experto más cargado y el menos cargado de cada paso dan 1.62–1.63× y 0.53–0.54× la media en los pasos 300–500 con la semilla 0, y 1.66× / 0.50–0.51× con la semilla 1.
- **Cuánto vale ese número:**
  - Dos corridas iguales del banco difieren en ~0.005 de pérdida, así que cada pareja está fuera de ese ruido.
  - Entre las dos semillas, la misma receta difiere en 0.024 (con 1.0) y 0.028 (con 4.0) en el paso 400, más que el efecto: lo que se sostiene es la comparación dentro de cada pareja, que comparte la inicialización y el orden de los datos.
  - Es un modelo de 7M parámetros en 500 pasos. No dice cuánto vale en el modelo real ni a 25B tokens. Sí dice que no se ve un costo, ni en la pérdida ni en el balanceo.
- **Por qué decidirlo ahora:** es lo único de la receta que solo un paso 0 cambia gratis. Subirlo a mitad de una corrida cambia la función de un paso al siguiente: en el banco, de golpe en el paso 250 costó +0.085 de pérdida durante ~50 pasos; con una rampa de 100 pasos no se vio (`banco_resumen.txt`).
- **El formato:**
  - Leído en el código de llama.cpp (rama `master`, 27 de noviembre): `conversion/afmoe.py` escribe `route_scale` en el GGUF como `expert_weights_scale`, y `build_moe_ffn` (`src/llama-graph.cpp`) multiplica por ese valor los pesos de los expertos elegidos después de normalizarlos. Es el mismo orden que usa transformers 5.22.2 (`AfmoeTokenChoiceRouter.forward`) y el router de `ludwig_lm/afmoe.py`.
  - No está probado: la T0.1-C siempre corrió con 1.0. La prueba es `python scripts/smoke_format_afmoe.py --config configs/tiny_afmoe_d3_rs4.json --out results/t0_1c_afmoe_rs4.json`, donde corre la T0.1: necesita llama.cpp compilado, y eso corre en Kaggle.
- **Pruebas en el PC:** `python -m pyflakes ludwig_lm scripts` sin errores. La prueba lógica de `bench_afmoe.py` con `configs/tiny_afmoe_d3_rs4.json` da el checkpoint exacto, y en ese modelo los pesos de los expertos elegidos suman 4.0. El patch no toca `ludwig_lm/` ni `scripts/train.py`.
- **Siguiente:** lo decide el chat de diseño, antes del primer turno del `tronco4`. Si es que sí:
  1. la T0.1-C de arriba, que tiene que pasar;
  2. una copia de `configs/ludwig2_afmoe_d3.json` con `route_scale` 4.0, con su línea en `test_trunk_model`, y `configs/tronco_v4.json` apuntando a ella;
  3. la decisión en `DECISIONS.md`.

## 2026-11-29 · La sonda y la prueba del arreglo en el 790 del tronco3, y `route_scale` 4.0 en el tronco4 (P36)

- **Qué:** las dos corridas que la P35 pedía antes del `tronco4`, y la decisión de Pipe sobre `route_scale`.
- **Dónde:** Kaggle 2×T4, código `4a57879`. Ninguna de las dos guardó, subió nada ni tomó el candado.
- **La sonda del 790** (`MODO = "sonda"`):
  - la parte común de la entrada del router baja con la profundidad: 40–49% en las capas MoE 0–7 y 9% en la 22;
  - los offsets de los expertos van de 0.27 a 0.66 logits, contra 0.49–1.00 entre tokens;
  - la correlación entre el sesgo y el score medio de cada experto va de −0.93 a −0.99 en las 23 capas.
  - El diagnóstico de la P35 queda medido en el modelo real.
- **La prueba del arreglo** (`MODO = "prueba-arreglo"`: 26 pasos desde el 790, con la regla por cuantiles y los offsets iguales): las nueve condiciones en ✅.
  - En los últimos 15 pasos, el más cargado quedó en 1.66× de media y el menos cargado en 0.52×. El turno original, en esos mismos pasos, tenía 2.6–3.4× y 0.19–0.32×.
  - El balanceo volvió en 4 pasos: el más cargado fue 2.59, 1.94, 1.71, 1.57 y 1.45.
  - La pérdida, en los mismos 15 lotes, quedó igual que en el turno original (−0.000).
  - De los offsets quedó el 28% en la capa mediana, y ahí el sesgo decide el 60% de los tokens.
  - Las dos GPUs tuvieron el mismo sesgo en todos los pasos. Memoria: 13.33 GiB reservados. Val bpb 1.3123 en el paso 790 y 1.2849 en el 815.
  - El nivel del router bajó en algunas capas (la MoE 3, de 2.71 a 2.16): al quitar los offsets, el lse baja solo.
- **Archivos:** los `.jsonl` de las dos corridas (`sonda-tronco3-790.jsonl` y `prueba-arreglo-tronco3-790.jsonl`) quedaron en la salida de Kaggle; todavía no están en `results/`.
- **La decisión (P36):** el `tronco4` corre con `route_scale` 4.0 (`configs/ludwig2_afmoe_d3_rs4.json`), porque solo el paso 0 lo cambia gratis. La prueba del formato (la T0.1-C con `configs/tiny_afmoe_d3_rs4.json`) queda para después. Si llama.cpp lo aplicara mal, la exportación multiplica por 4 la proyección de salida de cada experto elegido y escribe 1.0.
- **El notebook:** `RESPALDO` trae por defecto `ludwig2-respaldo-a2`, el que se usa desde el G0.
- **Pruebas en el PC:** pyflakes, notebooks en sincronía, `test_train_cpu.py` PASS (con el modelo nuevo y su conteo, 1.938B) y la prueba lógica de `bench_afmoe.py` con `tiny_afmoe_d3_rs4.json` (checkpoint exacto).
- **El `COMMIT` del `tronco4`** es el de este commit desde su turno 1. La mejora del relevo (borrar en el momento lo que rota) no cambia el entrenamiento, y entra con un `COMMIT` nuevo antes del turno 2.
- **Siguiente:** borrar en Hugging Face el 644 del `tronco3` (el 790 queda de respaldo hasta que el `tronco4` pase sano el paso ~1,500) y lanzar el turno 1 del `tronco4`.

## 2026-11-29 · El relevo libera en el momento cada checkpoint que rota (P37)

- **Qué:** la mejora del relevo que la entrada anterior dejó para antes del turno 2 del `tronco4`, y la decisión P37 (`DECISIONS.md`, con una nota en la P26).
  - **Por qué:** borrar un checkpoint del árbol no libera su espacio en Hugging Face, y aplastar el historial al final del turno tampoco lo libera en el momento. Los archivos LFS de los checkpoints rotados seguían guardados (`HfApi.list_lfs_files` los seguía listando) hasta que Hugging Face los limpió, mucho después.
    - Cada checkpoint pesa 11.46 GiB, 12.3 GB (`results/tronco/tronco3/turno02_cuenta-1.relevo.json`), y un turno sube 4: uno cada 3 h y el último.
    - Durante un turno se juntaban los 2 que quedan, los 4 nuevos (~74 GB) y los 12.3 GB del checkpoint de otra corrida que se guarda a propósito de respaldo.
    - Una subida con ~73.4 GB guardados pasó, y la siguiente, que llegaba a ~85.8 GB, falló con "Private storage limit reached".
  - **El cambio** (`ludwig_lm/relay.py`): justo después del commit que rota un checkpoint, la sesión borra para siempre sus archivos guardados (`Session.purge`), con `permanently_delete_lfs_files(..., rewrite_history=False)`. El pico de un turno queda en los 2 que quedan más el que sube (~37 GB), más el respaldo de la otra corrida: ~49 GB.
  - **Qué se borra:** solo los archivos LFS que Hugging Face lista bajo `checkpoints/<etiqueta>/step_XXXXXX/` del checkpoint rotado y cuyo SHA-256 no está en ninguna ruta del árbol recién subido. Un mismo archivo guardado puede servir a dos rutas (los mismos bytes en dos checkpoints): si un checkpoint que queda u otra corrida lo usa, se queda. Nunca se tocan los checkpoints que quedan, las otras corridas, los `checkpoints/step_XXXXXX` sin etiqueta del primer tronco ni los logs.
  - **Cuándo no se borra nada:** el árbol se lee en la cabeza de la sesión, con los metadatos de cada archivo. Tiene que ser ese mismo commit, tener cada archivo que la subida agregó, con su tamaño, y no tener nada bajo la carpeta rotada. Si no, o si algo falla, queda un evento (`purge_failed` o `purge_skipped`) y el turno sigue: esos archivos los libera Hugging Face después, como antes.
  - **El candado:** borrar sin reescribir el historial no hace commit, así que la cabeza no se mueve. La sesión la revisa después de cada borrado. Si se movió igual, adopta la nueva mientras el `lock.json` de ahí siga siendo suyo, o si no se puede leer (el commit de justo antes renovó el candado por 2 h). Si es de otra sesión, se queda con la suya, y su siguiente commit falla como con cualquier candado perdido.
  - **Eventos nuevos en el `.relevo.json`:** `purge` (el paso, la ruta, los archivos, los GB y cuántos se quedan por compartidos), `purge_skipped`, `purge_failed`, `purge_moved_head` y `purge_head_unknown`. `Session(..., purge=False)` lo apaga.
- **Dónde:** el PC (CPU de 6 núcleos, torch 2.15.0, transformers 5.22.2, huggingface_hub 2.4.0). Nada corrió en Kaggle ni tocó Hugging Face.
- **Archivos:** `ludwig_lm/relay.py`, `scripts/test_relay_cpu.py` y `docs/DECISIONS.md`.
- **Pruebas en el PC:**
  - `python -m pyflakes ludwig_lm scripts`: sin errores.
  - `scripts/test_relay_cpu.py`: PASS, 46 comprobaciones; las 30 de antes siguen pasando. Las 16 nuevas:
    - después de una rotación se borran exactamente los archivos del checkpoint rotado, y en el momento. Los que tienen los mismos bytes que uno de un checkpoint que queda o de otra corrida se quedan, y el evento da el paso, la ruta, los archivos y los GB;
    - rotar el checkpoint sin etiqueta del primer tronco no borra nada, y todas las versiones del log se quedan;
    - un árbol que no se puede leer, uno viejo, un listado que falla o un commit que dejó la carpeta rotada no borran nada;
    - un borrado que falla, aunque sea después de borrar, deja un evento, y la subida siguiente hace commit sobre la misma cabeza;
    - una cabeza que se movió con el borrado se adopta si el candado sigue siendo de la sesión o no se puede leer, también si el borrado falla después de moverla. Si la cabeza no se puede leer, la sesión se queda con la suya. Si el candado de la cabeza nueva es de otra sesión, no se adopta, y el siguiente commit falla;
    - `HFStore`, sobre un `HfApi` falso, lee el árbol de ese mismo commit con los metadatos de cada archivo, rechaza otro commit o un árbol sin metadatos, y borra con `rewrite_history=False`;
    - dos turnos enteros con un sustituto de `train.py` que guarda 4 checkpoints: con todos los borrados fallando, y con todos moviendo la cabeza, el turno entrena hasta el final, sube cada checkpoint y suelta el candado;
    - con el modelo diminuto, la sesión 2 borra justo los pasos 3 y 6 que rota (6 archivos de cada uno; ninguno era compartido). Las sesiones que no rotan nada no borran nada, y todo el árbol se sigue leyendo.
  - Cada protección se probó también al revés: quitándola a propósito, solo en memoria, alguna comprobación falla.
  - `torchrun` no arranca en Windows con torch 2.15: los dos procesos de cada entrenamiento se lanzaron a mano, como en las entradas anteriores.
  - **Lo que no se pudo probar en el PC:** que en Hugging Face `rewrite_history=False` deje la cabeza donde está y que el espacio baje en el momento. Es lo que se sigue de la documentación de la API; lo confirma el primer turno con este código.
- **Ojo:**
  - Este código solo borra lo que rota cada turno. Lo que rotaron los turnos anteriores con el código viejo, el turno 1 del `tronco4` incluido, sigue guardado hasta que Hugging Face lo recoja.
  - Los 73.4 y 85.8 GB se leyeron en Hugging Face y no están en `results/`.
  - `docs/es/DISENO.md` todavía dice que el aplastado mantiene el espacio bajo ~68 GB de los 100 GB privados. Queda para el chat de diseño.
- **Siguiente:**
  1. Fijar el `COMMIT` del notebook en este commit antes del turno 2 del `tronco4`.
  2. Entre el turno 1 y el 2, con el candado suelto, listar lo guardado en Hugging Face y borrar una vez lo que el turno 1 rotó, que ya no está en el árbol.
  3. En el turno 2, revisar en el `.relevo.json` que cada subida que rota venga seguida de su `purge`, sin `purge_failed` ni `purge_moved_head`, y listar después lo guardado para ver que bajó.

## 2026-11-29 · tronco4: turno 1, pasos 0–540

- **Qué:** el primer turno del `tronco4` (P35 y P36), desde el paso 0.
- **Dónde:** Kaggle 2×T4, cuenta 1, código `d3822be`, shards `ludwig2-shards-1` (build `386755d6`), respaldos `ludwig2-respaldo-a2` y `-b`.
- **Archivos:** `results/tronco/tronco4/turno01_cuenta-1.jsonl` y `.relevo.json`. Se restauraron de CRLF, y el usuario de Kaggle del dataset del respaldo queda como `<usuario>`.
- **Resultado:**
  - 540 pasos y 141.6M tokens en 10.96 h, a 3,621 tokens/s de media, con pico de 13.13 GiB, 0 saltos de FP16 y 0 picos de pérdida.
  - **Contra el turno 1 del `tronco3`, en los mismos lotes** (498 pasos con el mismo hash), la CE de entrenamiento fue más baja en cada paso desde el 40. De media: −0.056 en los pasos 40–199, −0.030 en los 200–399 y −0.033 en los 400–497.
  - **Val bpb:** 2.2882 en el paso 250 (el `tronco3`: 2.3009) y 1.7750 en el 500 (el `tronco3`: 1.7878, en su turno 2).
  - **El balanceo:** entre los pasos 400 y 539, el experto más cargado por paso tuvo media 1.51× (un paso llegó a 3.06×) y el menos cargado, 0.62×. El `tronco3`, en los pasos 400–497: 1.54×.
  - **El router, en las evaluaciones de los pasos 250 y 500:**
    - el sesgo decide el 34–77% y el 35–72% de los tokens; el `tronco3`, el 96–99% y el 97–100%;
    - los offsets de los expertos miden 0.03–0.09 y 0.04–0.10 logits, y la diferencia entre tokens creció de 0.54–0.57 a 0.54–0.78;
    - el nivel (lse) va de 3.44 a 3.77 y de 2.61 a 3.46; la capa más baja es la MoE 3.
  - El sesgo más grande terminó en 0.235; el `tronco3`, en 0.54 en el paso 497. El piso no actuó en ningún paso.
  - Subidas: 149, 298, 448 y 540. **El respaldo en `ludwig2-respaldo-a2` funcionó**, el primero desde el turno 4 del primer tronco: esta vez corrió en la cuenta dueña de los datasets. El candado se soltó al primer reintento.
  - Las condiciones 1–4 de la G0 se cumplieron.
- **Conclusión:** el arreglo de la P35 funciona desde el paso 0, y `route_scale` 4.0 no costó nada: la pérdida va por debajo de la del `tronco3` en los mismos lotes.
- **Siguiente:** borrar en Hugging Face lo que este turno rotó con el código viejo (el 149 y el 298) y lanzar el turno 2 con el `COMMIT` `0db2b46` (P37).

## 2026-11-29 · La limpieza entre los turnos 1 y 2 del tronco4 confirma la P37 en el repo real

- **Qué:** la limpieza de lo que el turno 1 rotó con el código viejo (el 149 y el 298), hecha como la hace el relevo desde la P37: borrar para siempre sin reescribir el historial (`rewrite_history=False`) y mirar después la cabeza del repo.
- **Dónde:** Kaggle, CPU, entre turnos y con el candado suelto.
- **Archivos:** `results/tronco/tronco4/limpieza_turnos_1_2_salida_kaggle.txt`.
- **Resultado:**
  - Se borraron 24.62 GB en 10 archivos, y lo guardado bajó en el momento de 61.55 a 36.93 GB, lo que usa la versión actual: el 790 del `tronco3` y el 448 y el 540 del `tronco4`.
  - La cabeza del repo no se movió a los 0, 60 y 180 s.
  - Con esto quedan comprobadas en Hugging Face las dos cosas que la P37 no pudo probar en el PC: el borrado no hace commit, así que no toca el candado, y libera el espacio en el momento.
- **Siguiente:** el turno 2 del `tronco4`, con el `COMMIT` `0db2b46`. En su `.relevo.json`, cada subida que rota tiene que venir seguida de su `purge`.

## 2026-11-30 · tronco4: turno 2, pasos 540–1042

- **Qué:** el segundo turno del `tronco4`, el primero con la mejora del relevo (P37).
- **Dónde:** Kaggle 2×T4, cuenta 1, código `0db2b46`. Siguió desde el 540 del respaldo de Kaggle (`ludwig2-respaldo-a2`), leído donde Kaggle lo monta, con el estado y el primer lote idénticos.
- **Archivos:** `results/tronco/tronco4/turno02_cuenta-1.jsonl` y `.relevo.json`. Se restauraron de CRLF, y el usuario de Kaggle del dataset del respaldo queda como `<usuario>`.
- **Resultado:**
  - 502 pasos en 10.91 h, a 3,383 tokens/s de media, con pico de 13.33 GiB y 0 saltos de FP16.
  - Hubo un pico de pérdida saltado en el paso 731, el mismo lote que el `tronco3` también saltó (5.93 aquí, 5.98 allá): viene del dato, no del modelo.
  - **Contra el turno 2 del `tronco3`, en los mismos lotes** (405 pasos), la CE fue más baja en todos: −0.045 de media, y la diferencia más chica fue −0.023.
  - **Val bpb:** 1.7118 en el paso 540, 1.3520 en el 750 (el `tronco3`: 1.3715) y 1.1452 en el 1000 (el primer tronco: 1.1534).
  - **El balanceo:**
    - entre los pasos 900 y 1041, el experto más cargado por paso tuvo media 1.51× y el menos cargado, 0.61×;
    - hubo pasos sueltos por encima de 2.2× (el más alto, 3.77× en el 1020), cada uno seguido de pasos normales;
    - en la evaluación del paso 1000, la carga de la ventana fue de 1.00–1.01× en las 23 capas.
  - **El router:**
    - el sesgo decide el 40–62% de los tokens en el paso 750 y el 42–67% en el 1000;
    - los offsets miden 0.05–0.12 y 0.08–0.12 logits, y la diferencia entre tokens creció hasta 0.52–1.10.
  - **El nivel llegó al piso y se quedó ahí:**
    - el piso actuó en 205 pasos, desde el 730;
    - en el paso 1000, las capas MoE 5–12 están en lse 1.44–1.49, a menos de 0.1 de τ = 1.5, como preveía la P34. Las primeras y las últimas están más arriba (hasta 2.45);
    - `z_router` medio pasó de 8.00 en el paso 540 a ~3.0–3.2 entre los pasos 920 y 1040.
  - **La mejora del relevo:** cada una de las 4 subidas (679, 818, 958 y 1042) borró en el momento el checkpoint que rotó (el 448, el 540, el 679 y el 818: 5 archivos y 12.31 GB cada uno), sin `purge_failed` ni `purge_moved_head`. En Hugging Face quedan el 958 y el 1042 del `tronco4` y el 790 del `tronco3`.
  - El respaldo fue a `ludwig2-respaldo-b` (el 1042). El candado se soltó al primer reintento, y las condiciones 1–4 de la G0 se cumplieron.
- **Conclusión:** el `tronco4` pasó sano los pasos 500–1000, donde se rompió el `tronco3`, con la pérdida por debajo en cada lote y el nivel sostenido por el piso.
- **Siguiente:** el turno 3 (pasos ~1042–1,550), por donde se rompió el primer tronco (~1,250). Si pasa sano el ~1,500, se borra el 790 del `tronco3`.

## 2026-11-30 · tronco4: turno 3, pasos 1042–1584, sano donde se rompió el primer tronco

- **Qué:** el tercer turno del `tronco4`, por los pasos ~1,250 y 1,500, donde se rompió el primer tronco.
- **Dónde:** Kaggle 2×T4, cuenta 1, código `0db2b46`. Siguió desde el 1042 del respaldo `ludwig2-respaldo-b`, con el estado y el primer lote idénticos.
- **Archivos:** `results/tronco/tronco4/turno03_cuenta-1.jsonl` y `.relevo.json`. Se restauraron de CRLF, y el usuario de Kaggle del dataset del respaldo queda como `<usuario>`.
- **Resultado:**
  - 542 pasos en 10.93 h, a 3,643 tokens/s en la última hora, con pico de 13.33 GiB y 0 saltos de FP16.
  - Se saltaron dos picos de pérdida, en los pasos 1158 y 1159: son los mismos lotes que el primer tronco también saltó (5.23 y 5.06 allá, 5.20 y 5.04 aquí). Vienen del dato.
  - **Contra el primer tronco, en los mismos lotes,** la CE fue más baja: −0.014 de media en los pasos 1042–1248 (en el 100% de los lotes), −0.010 en los 1249–1400 (100%) y −0.009 en los 1401–1583 (99%).
  - **El balanceo,** como media del experto más cargado por paso: 1.53× (pasos 1042–1248), 1.50× (1249–1400) y 1.51× (1401–1583). El primer tronco, en esos mismos tramos: 1.61×, 2.82× y 4.10×.
  - **Val bpb:** 1.1294 en el paso 1042, 1.0623 en el 1250 y 1.0116 en el 1500. La carga de la ventana fue de 1.01–1.02× en todas las capas.
  - **El router:**
    - el sesgo decide el 38–72% (paso 1250) y el 36–79% (paso 1500) de los tokens;
    - los offsets miden 0.08–0.17 logits.
  - **El nivel:**
    - `z_router` se quedó entre 2.61 y 2.93 todo el turno, y el piso actuó en los 542 pasos;
    - el lse de la capa más baja fue 1.41 (paso 1042), 1.37 (1250) y 1.43 (1500). En el 1250 quedó una vez a más de 0.1 de τ, y en el 1500 volvió a estar dentro.
  - **La mejora del relevo:** las 4 subidas (1192, 1342, 1493 y 1584) borraron cada una el checkpoint que rotaban. El respaldo fue a `ludwig2-respaldo-a2` (el 1584).
- **Conclusión:** el `tronco4` pasó sano el ~1,250 y el 1,500, por los mismos lotes en los que el balanceo del primer tronco se rompió. El 790 del `tronco3`, que se guardaba de respaldo, ya no hace falta.
- **Siguiente:** el turno 4 (pasos ~1584–2,130), por el final del warmup en el paso 2,000. Si el lse de alguna capa vuelve a quedar bajo 1.4 en una evaluación, se propone triplicar el peso del piso.

## 2026-12-01 · tronco4: turno 4, pasos 1584–2097, por el final del warmup

- **Qué:** el cuarto turno del `tronco4`, por el paso 2,000, donde termina el warmup.
- **Dónde:** Kaggle 2×T4, cuenta 1, código `0db2b46`. Siguió desde el 1584 del respaldo `ludwig2-respaldo-a2`, con el estado y el primer lote idénticos. Leerlo donde Kaggle lo monta tardó 1,279 s, contra 183–210 s en los turnos anteriores.
- **Archivos:** `results/tronco/tronco4/turno04_cuenta-1.jsonl` y `.relevo.json`. Se restauraron de CRLF, y el usuario de Kaggle del dataset del respaldo queda como `<usuario>`.
- **Resultado:**
  - 513 pasos en 10.61 h, a 3,560 tokens/s en la última hora, con pico de 13.33 GiB y 0 saltos de FP16. La escala de pérdida subió a 131,072.
  - Se saltaron picos de pérdida en los pasos 1703 y 2047: el primer tronco los tuvo en los mismos pasos, así que vienen del dato.
  - **El LR llegó a su máximo en el paso 2,000,** y desde ahí queda constante hasta el decay.
  - **Val bpb:** 1.0011 en el paso 1584, 0.9803 en el 1750 y 0.9565 en el 2000.
  - **El balanceo:**
    - el experto más cargado por paso tuvo media 1.49× (pasos 1584–1800), 1.54× (1800–2000) y 1.47× (2000–2097);
    - su autocorrelación entre pasos seguidos fue +0.16, +0.16 y 0.00: la carga no tiene memoria;
    - el menos cargado, 0.61–0.63×. La carga de la ventana fue ≤ 1.04× en las evaluaciones.
  - **El nivel:** `z_router` entre 2.65 y 2.88, y el lse de la capa más baja entre 1.41 y 1.45.
  - **Lo que hay que vigilar: los offsets de las capas MoE 0 y 1 crecieron con el LR.**
    - En la capa 0 midieron 0.03 (paso 250), 0.04 (500), 0.10 (1000), 0.17 (1500), 0.21 (1750) y 0.26 (2000), y la capa 1 siguió lo mismo.
    - En esas capas, el sesgo pasó de decidir el 34% de los tokens al 88–90%, y el aviso por capa las marca desde el paso 1750.
    - El balanceo no lo muestra. Las otras capas siguen en offsets de 0.18–0.20 o menos.
  - **La mejora del relevo:** las 4 subidas (1731, 1878, 2025 y 2097) borraron cada una lo que rotaban. El respaldo fue a `ludwig2-respaldo-b` (el 2097), y el candado se soltó al primer intento.
- **Conclusión:** el `tronco4` pasó sano el final del warmup.
  - La igualación de los offsets (un décimo por paso) no alcanza a sostenerlos en las dos primeras capas MoE mientras el LR sube. Con el LR ya constante deberían quedarse quietos.
  - Si en las evaluaciones de los pasos 2,250 o 2,500 pasan de ~0.3, se propone subir `router_offsets_rate` de 0.1 a 0.2, probándolo antes en el banco de `results/diagnostico_moe/`.
- **Siguiente:** el turno 5 (pasos ~2097–2,630). Pasa por los lotes malos que detuvieron al primer tronco (pasos 2226, 2257, 2511, 2530 y 2632). Si la parada por picos salta cerca del 2632, guarda y el turno siguiente continúa.

## 2026-12-01 · tronco4: turno 5, pasos 2097–2624, el primero con el LR constante

- **Qué:** el quinto turno del `tronco4`, el primero entero con el LR constante. Pasó por los lotes malos de los pasos 2226–2530, los mismos del primer tronco.
- **Dónde:** Kaggle 2×T4, cuenta 1, código `0db2b46`. Siguió desde el 2097 del respaldo `ludwig2-respaldo-b`, con el estado y el primer lote idénticos. Leerlo tardó 213 s (1,279 s en el turno 4).
- **Archivos:** `results/tronco/tronco4/turno05_cuenta-1.jsonl` y `.relevo.json`. Se restauraron de CRLF, y el usuario de Kaggle del dataset del respaldo queda como `<usuario>`.
- **Resultado:**
  - 527 pasos en 10.92 h, a 3,550 tokens/s en la última hora, con pico de 13.33 GiB y 0 saltos de FP16.
  - **Picos de pérdida:** se saltaron los de los pasos 2226, 2257, 2511 y 2530. Son los mismos lotes que en el primer tronco, con casi la misma CE (3.29, 3.37, 3.24 y 3.13 aquí; 3.29, 3.38, 3.25 y 3.14 allá). Nunca hubo más de 2 en la ventana de 200 pasos.
  - **Contra el primer tronco, en los mismos lotes,** la CE fue más baja: −0.0070 de media en los pasos 2097–2299 (en el 100% de los lotes), −0.0074 en los 2300–2499 (99%) y −0.0086 en los 2500–2623 (99%).
  - **Val bpb:** 0.9450 en el paso 2097, 0.9302 en el 2250 y 0.9109 en el 2500.
  - **El balanceo:**
    - el experto más cargado por paso tuvo media 1.51×, 1.51× y 1.52× en esos tres tramos (el primer tronco, en los mismos pasos: 6.41×, 6.77× y 6.94×);
    - 15 de los 527 pasos pasaron de 2×, sueltos (el mayor, 3.72× en el 2613): la autocorrelación entre pasos seguidos fue +0.29, +0.18 y +0.05;
    - el menos cargado, 0.60–0.61×. La carga de la ventana fue ≤ 1.03× en las evaluaciones.
  - **El nivel:** `z_router` subió despacio, de 2.83–3.15 (pasos 2097–2299) a 3.08–3.40 (2500–2623). El lse de la capa más baja fue 1.44 (paso 2097), 1.45 (2250) y 1.42 (2500).
  - **Los offsets de las capas MoE 0 y 1 dejaron de crecer con el LR constante:** 0.24 y 0.25 en el paso 2097, 0.18 y 0.19 en el 2250, 0.20 y 0.21 en el 2500. No hace falta subir `router_offsets_rate`.
  - **Lo que sigue en vigilancia: la capa MoE 0.**
    - El sesgo decide ahí el 84% (paso 2097), el 85% (2250) y el 92% (2500) de los tokens, y su rango fue 19×, 17× y 26× la brecha.
    - Por paso, la capa donde el sesgo decide más es la 0 en casi todos los pasos desde el 2400. Esa fracción sube despacio: media de 0.69 en los pasos 1100–1199, 0.87 en los 2000–2099 y 0.90 en los 2500–2599.
    - Son los valores con que empezaron las capas rotas del primer tronco en la sonda de la P31 (92% y 22×). Pero allá el experto más cargado estaba en 4.49×, y aquí en 1.43× (validación del paso 2500).
    - El sesgo más grande no crece de forma sostenida: sube unas decenas de pasos y vuelve (0.22 → 0.42 entre los pasos 2519 y 2545, 0.21 en el 2609).
    - La diferencia del router entre tokens en esa capa crece: 0.69 logits en el paso 2000 y 0.90 en el 2500.
  - **El relevo:** las 4 subidas (2243, 2389, 2535 y 2624) borraron cada una el checkpoint que rotaban. El respaldo fue a `ludwig2-respaldo-a2` (el 2624), y el candado se soltó al primer intento.
- **Conclusión:** el `tronco4` va sano con el LR constante, y en los mismos lotes sigue por delante del primer tronco. En la capa MoE 0 el sesgo hace casi todo el trabajo del balanceo, y lo logra: la carga está bien.
- **Siguiente:** el turno 6 (pasos ~2624–3,150).
  - La ventana de picos de `train.py` empieza vacía en cada turno, porque no va en el checkpoint. El pico del 2632, que en el primer tronco fue el tercero de la ventana y lo detuvo, aquí será el primero. Después vienen el 2775 y el 2928, con 2 en la ventana como mucho.
  - En el turno 7 vienen tres en 37 pasos (3311, 3333 y 3347). Si se repiten, ese turno se detiene en el 3348 con `stopped_spikes`. Desde el commit `35b1816`, `train.py` guarda en ese paso, y el relevo sube y respalda el último checkpoint sea cual sea el estado: el turno siguiente sigue desde ahí.
  - Si en la capa MoE 0 el experto más cargado de la validación pasa de 2×, el tercer umbral de la P31, se estudia antes de seguir.

## 2026-12-02 · tronco4: turno 6, pasos 2624–3173

- **Qué:** el sexto turno del `tronco4`. Pasó por el lote del paso 2632, el que detuvo al primer tronco, y por los de los pasos 2775 y 2928.
- **Dónde:** Kaggle 2×T4, cuenta 1, código `0db2b46`. Siguió desde el 2624 del respaldo `ludwig2-respaldo-a2`, con el estado y el primer lote idénticos. Leerlo tardó 617 s.
- **Archivos:** `results/tronco/tronco4/turno06_cuenta-1.jsonl` y `.relevo.json`. Se restauraron de CRLF, y el usuario de Kaggle del dataset del respaldo queda como `<usuario>`.
- **Resultado:**
  - 549 pasos en 10.80 h, a 3,733 tokens/s en la última hora (5% más que el turno 5), con pico de 13.33 GiB y 0 saltos de FP16. La escala de pérdida subió a 262,144.
  - **Picos de pérdida:** se saltaron los de los pasos 2632, 2775 y 2928, con 1, 2 y 2 en la ventana. Como la ventana empieza vacía en cada turno, el 2632 contó como el primero, no como el tercero que detuvo al primer tronco.
  - **Contra el primer tronco, en los mismos lotes,** la CE fue más baja: −0.0087 de media en los pasos 2624–2799, −0.0092 en los 2800–2999 y −0.0093 en los 3000–3172, en el 100% de los lotes.
  - **Val bpb:** 0.9055 en el paso 2624, 0.8992 en el 2750 y 0.8854 en el 3000 (el primer tronco: 0.8898 en el 3000).
  - **El balanceo:** el experto más cargado por paso tuvo media 1.51×, 1.50× y 1.49× en esos tramos (el primer tronco, en los mismos pasos: 7.20×, 7.38× y 7.69×). 14 de los 549 pasos pasaron de 2× (el mayor, 2.67× en el 2922). La carga de la ventana fue ≤ 1.03×.
  - **El nivel:** `z_router` entre 3.14 y 3.71, subiendo. El lse de la capa más baja fue 1.46, 1.45 y 1.49.
  - **La capa MoE 0 se calmó:** el sesgo decide el 93%, el 89% y el 88% de sus tokens, y sus offsets bajaron de 0.21 a 0.18.
  - **Lo nuevo que vigilar: la capa MoE 1.**
    - Al router le gusta cada vez más un experto: el puntaje medio más alto de la capa pasó de 0.17 (paso 2500) a 0.18 (2624), 0.26 (2750) y 0.33 (3000), y su desviación entre tokens, de 0.17 a 0.38.
    - El balanceo lo frena con un sesgo cada vez mayor: el rango del sesgo de la capa pasó de 0.26 a 0.34, 0.59 y 0.81, o sea de 21× a 73× la brecha. El sesgo y el puntaje medio de cada experto se correlacionan −0.97.
    - El sesgo más grande por paso, en todas las capas, promedió 0.35 en los pasos 2600–2699, 0.52 en los 2700–2799 y luego 0.67, 0.74, 0.75 y 0.78 (pasos 3100–3172): crece cada vez más despacio.
    - La carga de esa capa sigue bien: 1.64× en la validación del paso 3000. El sesgo decide el 86% de sus tokens, igual que en el 2624. Sus offsets subieron de 0.21 a 0.27, y la diferencia entre tokens, de 0.85 a 1.01 logits.
    - Los 73× están muy por encima de los 22× con que empezaron las capas rotas del primer tronco. Pero ese umbral salió de SMEBU, que mueve el sesgo con un paso fijo; la regla del cuantil lo lleva hasta donde haga falta para balancear, así que el rango puede crecer sin que la carga se rompa.
  - **El relevo:** las 4 subidas (2777, 2932, 3086 y 3173) borraron cada una el checkpoint que rotaban. El respaldo fue a `ludwig2-respaldo-b` (el 3173), y el candado se soltó al primer intento.
- **Conclusión:** el `tronco4` sigue sano y, en los mismos lotes, le saca cada vez más ventaja al primer tronco. En la capa MoE 1, el router y el sesgo tiran de un experto en sentidos contrarios; por ahora el balanceo gana.
- **Pregunta abierta:** ¿hasta dónde crece el sesgo de la capa MoE 1? Si en las evaluaciones de los pasos 3250 o 3500 el sesgo más grande pasa de ~1.0, o la carga de esa capa en la validación pasa de 2×, se prepara un cambio para el turno siguiente, probado antes en el banco de `results/diagnostico_moe/`. Los candidatos: más `seq_aux`, que empuja al router mismo a repartir, o una igualación más rápida de los offsets.
- **Siguiente:** el turno 7, desde el paso 3173 y con el mismo código. Si se repiten los picos del primer tronco en los pasos 3311, 3333 y 3347, se detiene en el 3348 con `stopped_spikes` y guarda; el turno siguiente sigue desde ahí.

## 2026-12-02 · Las muestras del tronco (P38)

- **Qué:** Pipe pidió ver cada cierto tiempo cómo responde el modelo, sin que los turnos se vuelvan lentos. Ahora, después de cada evaluación, el tronco continúa los 8 textos de `configs/muestras_v1.json`, 64 tokens cada uno y siempre con el token más probable. El log los imprime en líneas `[sample]` y el `.jsonl` los guarda en una fila `samples`.
- **Dónde:** en el PC, en CPU (las pruebas). El código es el commit `3c22be6`, y el notebook del tronco lo usa como `COMMIT` desde el primer turno que se importe después de este cambio. Si el turno 7 arrancó antes, corre con `0db2b46`.
- **Cómo:**
  - `LudwigAfmoe.forward(..., next_at=…)` devuelve los logits del token siguiente en las posiciones que se le piden, con los mismos estados y la misma cabeza que la pérdida, y sin que el router registre nada.
  - Las dos GPUs hacen las mismas pasadas, porque FSDP2 junta los pesos de cada capa para las dos. Cada una continúa 4 textos, rellenados a la derecha, algo que un modelo causal nunca lee. No hay caché de KV: lo que cuesta cada pasada es sobre todo juntar los pesos.
  - No se mueve nada de la corrida: ni gradientes, ni optimizador, ni balanceo, ni escala de pérdida, ni generadores aleatorios. Si el archivo de textos no se puede leer, no hay muestras; solo corren si las dos GPUs leyeron los mismos textos; y si falla escribirlas, queda una línea en el log.
  - La receta (`configs/tronco_v4.json`) gana `samples` y `sample_tokens` (64). Al reanudar, `changed_args` no los cuenta, porque los checkpoints anteriores no los tenían.
- **Pruebas:**
  - `scripts/test_train_cpu.py` da PASS, con cuatro comprobaciones nuevas: rellenar a la derecha deja los logits de cada fila como los de la fila sola; su entropía cruzada sobre una secuencia es la del forward; una corrida con muestras es idéntica, bit a bit, a una sin ellas (pasos, pérdidas, gradientes, balanceo y evaluaciones); y escribe las muestras después de cada evaluación, y una corrida reanudada a la mitad escribe las mismas, token por token.
  - `scripts/bench_afmoe.py --ckpt-test`, con 2 procesos en CPU: la restauración del checkpoint es exacta.
  - Con el tokenizador de 64K, los textos miden entre 5 y 26 tokens, y cada uno vuelve idéntico al decodificarlo.
- **En el notebook del tronco:** la guía de qué mirar explica las líneas `[sample]`. El aviso `[eval] watch` ahora dice que las capas MoE 0 y 1 están en observación y cuándo avisar.
- **Conclusión:** las muestras no cambian el entrenamiento. Se estima que cuestan 0.5–1 min por evaluación, y hay 3 por turno.
- **Siguiente:** el primer turno con el `COMMIT` nuevo; en su log, la primera línea `[sample]` de cada evaluación dice cuántos segundos tomaron. Si pasan de ~2 min, se bajan los tokens.

## 2026-12-02 · tronco4: turno 7, pasos 3173–3348, el primero con muestras

- **Qué:** el séptimo turno del `tronco4` y el primero con las muestras (P38). Se detuvo en el paso 3348 por los tres picos de datos que también detuvieron ahí al primer tronco.
- **Dónde:** Kaggle 2×T4, cuenta 1. Arrancó después del cambio, así que corrió con el código `3c22be6` y ya escribió muestras (la entrada de la P38 dejaba abierto si iba a correr con `0db2b46`). Siguió desde el 3173 del respaldo `ludwig2-respaldo-b`, con el estado y el primer lote idénticos. Leerlo tardó 710 s.
- **Archivos:** `results/tronco/tronco4/turno07_cuenta-1.jsonl` y `.relevo.json`. Se restauraron de CRLF, y el usuario de Kaggle del dataset del respaldo queda como `<usuario>`.
- **Resultado:**
  - 175 pasos en 3.76 h, a 3,461 tokens/s de media, con pico de 13.33 GiB y 0 saltos de FP16. El paso mediano tomó 75.8 s, contra 70.1 s en el turno 6: es la máquina, porque las muestras solo corren en las evaluaciones.
  - **Picos de pérdida:** se saltaron los de los pasos 3311, 3333 y 3347, con 1, 2 y 3 en la ventana. El tercero detuvo el turno con `stopped_spikes`, como se esperaba. `train.py` guardó en el 3348, y el relevo lo subió y lo respaldó en `ludwig2-respaldo-a2`.
  - **Contra el primer tronco, en los mismos lotes,** la CE fue más baja: −0.0090 de media en los pasos 3173–3249 y −0.0094 en los 3250–3347, en el 100% de los lotes.
  - **Val bpb:** 0.8840 en el paso 3173 y 0.8758 en el 3250.
  - **El balanceo:** el experto más cargado por paso tuvo media 1.48× y 1.46× en esos tramos (el primer tronco, en los mismos pasos: 7.81× y 7.83×).
  - **La capa MoE 1 se estabilizó:**
    - El sesgo más grande por paso se quedó plano todo el turno: 0.803, 0.800, 0.796 y 0.802 de media en tramos de 50 pasos. En el turno 6 había subido de 0.35 a 0.78. Queda por debajo del ~1.0 que se había puesto como umbral.
    - El rango del sesgo de la capa casi no se movió: 0.81 en el paso 3000, 0.84 en el 3173 y 0.86 en el 3250. El cociente con la brecha subió a 89× y 93× sobre todo porque la brecha bajó (0.0095 y 0.0093).
    - El experto más cargado de esa capa en la validación tuvo 1.57× y 1.50×.
  - **Las muestras (P38)** tardaron 22 s por evaluación; se habían estimado 0.5–1 min.
    - Paso 3173: escribe español e inglés con gramática y entiende los formatos de pregunta y respuesta, de código y de solución. Pero inventa datos (la capital de Colombia "tiene 1.100 habitantes"; el planeta más grande es "the Sun") y cae en bucles, lo esperable con decodificación greedy.
    - Paso 3250: Fibonacci pasa de `return [n]` a llamarse a sí misma, con los argumentos mal. El problema del tren se contesta en una línea y se detiene, pero con el número mal (120 km/h en vez de 60).
  - **El relevo:**
    - 2 subidas (3314 y 3348), cada una seguida de la purga del checkpoint que rotaba (3086 y 3173).
    - Después del aplastado, la entrega del candado falló con `Conflict: … moved from 4b39a76c`: la cabeza que el relevo lee justo después del aplastado llegó desactualizada, como en el turno 1 del primer tronco (entrada del 2026-11-19). El notebook soltó el candado a los 30 s, en su primer reintento.
    - Pasó también en los turnos 1, 2 y 3 del `tronco4`; en los 4, 5 y 6 se soltó al primer intento.
  - **Condiciones de la G0:** la 1 (≥6 h sin NaN) sale ❌ solo porque el turno duró 3.76 h; no hubo saltos de FP16.
- **Conclusión:** el turno hizo lo previsto: los picos del primer tronco lo detuvieron en el 3348, guardó y no se perdió nada. La tendencia de la capa MoE 1 se frenó. Las muestras cuestan ~1 min por turno.
- **Siguiente:** el turno 8, desde el 3348 y con el mismo código. El primer tronco no pasó de ese paso, así que desde aquí no hay picos de datos conocidos. Se sigue mirando la capa MoE 1 en las evaluaciones de los pasos 3500 y 3750.

## 2026-12-03 · tronco4: turno 8, pasos 3348–3875, más allá del primer tronco

- **Qué:** el octavo turno del `tronco4`, el primero más allá del último paso del primer tronco (el 3348).
- **Dónde:** Kaggle 2×T4, cuenta 1, código `3c22be6`. Siguió desde el 3348 del respaldo `ludwig2-respaldo-a2`, con el estado y el primer lote idénticos. Leerlo tardó 637 s.
- **Archivos:** `results/tronco/tronco4/turno08_cuenta-1.jsonl` y `.relevo.json`. Se restauraron de CRLF, y el usuario de Kaggle del dataset del respaldo queda como `<usuario>`.
- **Resultado:**
  - 527 pasos en 10.73 h, a 3,620 tokens/s, con pico de 13.33 GiB y 0 saltos de FP16. El paso mediano tomó 72.4 s.
  - **Picos de pérdida:** se saltaron los de los pasos 3845, 3873 y 3874. El tercero detuvo el turno con `stopped_spikes` a las 10.73 h, ~10 min antes de su fin por tiempo, y guardó en el 3875.
    - Son picos leves: la CE de esos lotes quedó +0.32, +0.40 y +0.36 sobre la media, apenas por encima del umbral de 4σ (σ ≈ 0.08, umbral ≈ +0.32).
    - Del mismo tamaño fueron dos de los tres que detuvieron el turno 7 (+0.38 en el paso 3311 y +0.37 en el 3347). Los grandes llegaron a +0.80 (paso 2928) y +1.05 (paso 3333).
  - **Val bpb:** 0.8739 en el paso 3348, 0.8680 en el 3500 y 0.8589 en el 3750.
  - **El balanceo:** el experto más cargado por paso tuvo media 1.48×, 1.48× y 1.47× (pasos 3348–3499, 3500–3749 y 3750–3874). 12 de los 527 pasos pasaron de 2×, el mayor con 2.56×.
  - **La capa MoE 1 sigue estable:** el sesgo más grande por paso promedió 0.807, 0.800 y 0.782 en esos tramos, y el rango del sesgo de la capa fue 0.88, 0.88 y 0.84. Su experto más cargado en la validación tuvo 1.65×, 1.44× y 1.53×.
  - **La capa MoE 15 aparece en el aviso por capa** en el paso 3750: su experto más cargado en la validación llegó a 2.10×. Desde el paso 2000 había estado entre 1.54× y 1.88×.
    - En el entrenamiento esa capa está balanceada: la carga de la ventana fue 1.009× en el paso 3500 y 1.006× en el 3750.
    - El sesgo casi no interviene en ella: decide el 34% de sus tokens, y su rango es 0.09, 4× la brecha.
    - La validación tiene otra mezcla que el entrenamiento: sus cinco dominios pesan lo mismo, así que el código es el 40% y la matemática el 20%. En la receta (`configs/data_v3.json`) son el 28% y el 10%. Un experto que se especializó en algo que abunda más en la validación recibe ahí más tokens. No es un balanceo roto.
  - **Las muestras** tardaron 34 s por evaluación (22 s en el turno 7, con otra máquina).
    - En el paso 3348, la capital de Colombia es "Bogotá" por primera vez, aunque "de la provincia de Santa Marta". En el 3500 la vuelve a decir y en el 3750 la pierde.
    - En el 3750, el problema del tren describe el método correcto, la distancia total entre el tiempo total, aunque empieza con un número equivocado.
    - Los bucles siguen, lo esperable con decodificación greedy.
  - **El relevo:** 4 subidas (3497, 3645, 3793 y 3875), cada una seguida de la purga del checkpoint que rotaba. El respaldo fue a `ludwig2-respaldo-b` (el 3875). La entrega del candado volvió a fallar después del aplastado, y el notebook lo soltó en su primer reintento.
- **Conclusión:** el `tronco4` sigue sano más allá del último paso del primer tronco. La capa MoE 1 está estable, y la 15 queda en observación.
- **Siguiente:** el turno 9, desde el paso 3875.
  - Si la capa 15 pasa de ~2.5× en la validación, o si sube su carga en el entrenamiento, se estudia.
  - Si los picos leves empiezan a cortar turnos temprano, se propone que solo los picos grandes cuenten para la parada.

## 2026-12-03 · tronco4: turno 9, pasos 3875–4194, cortado por picos a las 6.85 h

- **Qué:** el noveno turno del `tronco4`. Los picos de pérdida lo detuvieron a las 6.85 h, unas 4 h antes de su fin por tiempo.
- **Dónde:** Kaggle 2×T4, cuenta 1, código `3c22be6`. Siguió desde el 3875 del respaldo `ludwig2-respaldo-b`, con el estado y el primer lote idénticos. Leerlo tardó 170 s.
- **Archivos:** `results/tronco/tronco4/turno09_cuenta-1.jsonl` y `.relevo.json`. Se restauraron de CRLF, y el usuario de Kaggle del dataset del respaldo queda como `<usuario>`.
- **Resultado:**
  - 319 pasos en 6.85 h, a 3,440 tokens/s de media, con pico de 13.33 GiB y 0 saltos de FP16. La escala de pérdida subió a 524,288. El paso mediano tomó 76.2 s.
  - **Picos de pérdida:** se saltaron cinco.
    - Los de los pasos 3877 y 3882 (+0.34 y +0.52 sobre la media) quedaron en la misma ventana, pero salieron de ella antes del tercero.
    - Los de los pasos 4088, 4169 y 4193 (+0.57, +0.45 y +0.71) cayeron en 105 pasos, y el tercero detuvo el turno con `stopped_spikes`. Guardó en el 4194, y el relevo lo subió y lo respaldó en `ludwig2-respaldo-a2`.
    - Los últimos tres turnos se detuvieron por picos: el 7 a las 3.76 h, el 8 a las 10.73 h y este a las 6.85 h. La parada no cambia el entrenamiento, porque el turno siguiente reanuda en ese mismo paso con la ventana vacía, pero cuesta horas de turno.
  - **Val bpb:** 0.8558 en el paso 3875 y 0.8521 en el 4000.
  - **El balanceo:** el experto más cargado por paso tuvo media 1.52×; 17 de los 314 pasos entrenados pasaron de 2× (el mayor, 3.16×).
  - **La capa MoE 1, estable:** el sesgo más grande por paso promedió 0.773. El rango del sesgo de la capa fue 0.82 y 0.84 (71× y 76× la brecha), y su experto más cargado en la validación, 1.55× y 1.41×.
  - **La capa MoE 15:** su experto más cargado en la validación tuvo 1.58× y 1.94×; la carga de su ventana de entrenamiento, 1.01×.
  - **La capa MoE 3 aparece en el aviso por capa** en el paso 4000, porque el rango de su sesgo pasó de 20× la brecha (21.3×). Ese cociente venía en 8–11× hasta el paso 3173, y desde ahí entre 12× y 19×. El sesgo decide el 52% de sus tokens y su experto más cargado tiene 1.44×.
  - **Las muestras** tardaron 34 s por evaluación.
  - **El relevo:** 3 subidas (4015, 4157 y 4194), cada una seguida de la purga del checkpoint que rotaba. El respaldo fue a `ludwig2-respaldo-a2` (el 4194). La entrega del candado falló después del aplastado; el reintento del notebook queda en su log, que no se guardó.
- **Conclusión:** el modelo sigue sano. Lo que cuesta ahora son las paradas por picos de datos.
- **Pregunta abierta:** ¿cambiar la parada por picos? Subir `spike_stop` de 3 a 5 en `configs/tronco_v4.json` no cambiaría qué lotes se saltan, solo cuándo se corta un turno; los picos de una divergencia de verdad llegarían igual a 5 en pocos pasos. Lo decide Pipe.
- **Siguiente:** el turno 10, desde el 4194. Se siguen mirando las capas MoE 1, 3 y 15.

## 2026-12-03 · La segunda tanda de muestras, muestreada (P39)

- **Qué:** Pipe pidió ver cómo escribe el modelo sin los bucles de la decodificación greedy. Después de las 8 muestras greedy de cada evaluación, el tronco continúa los mismos textos otra vez, sorteando cada token con la cadena por defecto de llama.cpp: top-k 40, top-p 0.95, min-p 0.05 y temperatura 0.8. La revisión y la especificación vienen de otro chat.
- **Por qué:** en ese chat se corrieron los 8 textos, con 64 tokens, en dos modelos públicos ya terminados.
  - Con greedy repiten igual que Ludwig: la parte de las secuencias de 4 tokens que repiten una anterior es 0.61 en GPT-2 small y 0.47 en SmolLM2-360M. Muestreando baja a 0.23–0.25 y 0.16–0.22.
  - En el `tronco4`, con greedy, va de 0.45 a 0.73 entre los pasos 3173 y 4000.
  - Los bucles de greedy dicen poco del modelo.
- **Dónde:** en el PC, en CPU (las pruebas). El código es el commit `552f2cc`, y el notebook del tronco lo usa como `COMMIT` desde el primer turno que se importe después de este cambio.
- **Archivos:** `results/muestras_decodificacion/`, con los scripts y las salidas de ese chat. Además, `rep_tronco4_hasta_4000.txt`: su conteo, corrido otra vez aquí con el turno 9 guardado.
- **Cómo:**
  - `ludwig_lm/sampling.py` trae `sample_candidates` (la cadena de llama.cpp) y `rep4` (la parte de 4-gramas repetidos).
  - `train.py` hace una segunda pasada con las mismas formas y los mismos 64 forwards en las dos GPUs, y elige cada token en la CPU, en FP32, fila por fila.
  - Cada texto tiene su propio generador, con semilla `sample_seed × 1000 + j` (`j`, su índice en el archivo), creado de nuevo en cada evaluación. El generador global no se toca.
  - Un cambio respecto de la especificación: los candidatos se ordenan con un sort estable, así que entre logits iguales gana el id menor, como en `argmax`. Con eso, top-k 1 da exactamente la greedy aunque haya empates.
  - Escribe una segunda fila `samples`, con `decoding` "sampled" y sus parámetros. Las dos filas llevan el `rep4` de cada muestra y su media, `rep4_mean`. En el log, la tanda nueva va en líneas `[sampled]` con su propio encabezado.
  - La receta gana `sample_temperature` 0.8, `sample_top_k` 40, `sample_top_p` 0.95, `sample_min_p` 0.05 y `sample_seed` 0. Al reanudar, `changed_args` no los cuenta, porque los checkpoints anteriores no los tenían.
- **Pruebas:**
  - `scripts/test_train_cpu.py` da PASS. Las comprobaciones nuevas:
    - la cadena sobre p = [0.5, 0.3, 0.15, 0.05]: top-p 0.9 deja 3 tokens, min-p 0.4 deja 2 y top-k 1 deja 1;
    - el desempate por el id menor y el cálculo de `rep4`;
    - sin el argumento nuevo, una sola fila por evaluación;
    - con él, la corrida es idéntica a la de A bit a bit, y la fila greedy es la de M token por token;
    - reanudada a la mitad, escribe las mismas filas muestreadas;
    - con top-k 1, las muestreadas son las greedy.
  - `scripts/bench_afmoe.py --ckpt-test`, con 2 procesos en CPU: la restauración es exacta.
- **Costo:** cada evaluación suma otra pasada como la greedy, que tardó 22 s en el turno 7 y 34 s en el 8. Con ~3 evaluaciones por turno, son 1–2 min más por turno.
- **Siguiente:** el primer turno con el `COMMIT` nuevo. En su log, las líneas `[sampled]` son las que muestran cómo escribe el modelo.

## 2026-12-03 · La parada por picos se queda en 3

- **Qué:** Pipe decidió dejar `spike_stop` en 3 por ahora. Era la pregunta abierta del turno 9. La receta no cambia.
- **Conclusión:** un turno cortado por picos sigue costando horas de turno, pero no cambia el entrenamiento: el siguiente sigue desde el paso donde se detuvo.
- **Siguiente:** si las paradas por picos siguen cortando turnos, se vuelve a plantear.

## 2026-12-04 · tronco4: turno 10, pasos 4194–4708, el primero con la tanda muestreada

- **Qué:** el décimo turno del `tronco4`, el primero con las dos tandas de muestras (P39). Duró el turno entero: terminó por tiempo, no por picos.
- **Dónde:** Kaggle 2×T4, cuenta 1, código `552f2cc`. Siguió desde el 4194 del respaldo `ludwig2-respaldo-a2`, con el estado y el primer lote idénticos y sin argumentos cambiados. Leerlo tardó 663 s.
- **Archivos:** `results/tronco/tronco4/turno10_cuenta-1.jsonl` y `.relevo.json`. Se restauraron de CRLF, y el usuario de Kaggle del dataset del respaldo queda como `<usuario>`.
- **Resultado:**
  - 514 pasos en 10.79 h, a 3,523 tokens/s, con pico de 13.33 GiB. El paso mediano tomó 74.4 s.
  - **El primer salto de FP16 del `tronco4`:** el paso 4349 se saltó por un desborde, y la escala de pérdida bajó de 524,288 a 262,144. Es lo que hace la escala dinámica cuando prueba una escala más alta.
  - **Picos de pérdida:** se saltaron los de los pasos 4276 y 4321 (+0.73 y +0.63 sobre la media) y los de los pasos 4526 y 4661 (+0.43 y +0.43). Nunca hubo tres en la ventana.
  - **Val bpb:** 0.8479 en el paso 4194, 0.8504 en el 4250 y 0.8430 en el 4500. La subida del 4250 vino sobre todo del español (de 1.0372 a 1.0506), que en el 4500 ya estaba en 1.0312.
  - **El balanceo:** el experto más cargado por paso tuvo media 1.50×; 20 de los 510 pasos entrenados pasaron de 2×. El mayor fue 6.40× en el paso 4356, un paso suelto (sus vecinos van de 1.28× a 1.79×) con una CE de 1.64, un lote inusualmente fácil.
  - **La capa MoE 1, estable:** el sesgo más grande por paso promedió 0.722, por debajo de los turnos anteriores. El rango del sesgo de la capa fue 0.81, 0.86 y 0.77, y su experto más cargado en la validación, 1.57×, 1.66× y 1.54×.
  - **La capa MoE 3 se parece a la 1 de antes:**
    - El rango de su sesgo pasó de 0.24 y 0.19 a 0.41 en el paso 4500, 33× la brecha (8–11× hasta el paso 3173).
    - El puntaje medio más alto de la capa subió de 0.12 a 0.146: el router empieza a preferir un experto.
    - El sesgo decide el 48% de sus tokens y su experto más cargado tiene 1.52× en la validación.
  - **La capa MoE 15:** su experto más cargado en la validación tuvo 1.63×, 1.69× y 1.73×.
  - **Las muestras:**
    - La tanda greedy tardó 34 s por evaluación y la muestreada 35.5 s.
    - El `rep4` medio fue 0.586, 0.519 y 0.515 con greedy, y 0.161, 0.254 y 0.191 muestreando, como en GPT-2 y SmolLM2.
    - Muestreando, el modelo escribe con fluidez y sin bucles, pero inventa. En el paso 4500 continuó "La capital de Colombia es" con la plantilla de los artículos de Wikipedia sobre pueblos de Estados Unidos ("…una ciudad ubicada en el condado de Colca en el estado estadounidense de Texas. En el Censo de 2010 tenía una población de 5.576 habitantes…"). El palíndromo es JavaScript bien formado, sin la lógica.
  - **El relevo:** 4 subidas (4336, 4482, 4626 y 4708), cada una seguida de la purga del checkpoint que rotaba. El respaldo fue a `ludwig2-respaldo-b` (el 4708), y el candado se soltó al primer intento.
- **Conclusión:** el `tronco4` sigue sano, y la tanda muestreada muestra un modelo que ya escribe con soltura, aunque todavía sin datos correctos.
- **Siguiente:** el turno 11, desde el 4708. En las capas MoE 1, 3 y 15 se mira si el experto más cargado en la validación pasa de 2×. En la capa 3 se mira además si el rango del sesgo sigue creciendo.

## 2026-12-04 · tronco4: turno 11, pasos 4708–4918, el log de Kaggle perdió la salida de `train.py`

- **Qué:** el undécimo turno del `tronco4`. Los picos de pérdida lo detuvieron a las 4.45 h. Desde las muestras greedy del paso 4750, el log del notebook ya no mostró ninguna línea de `train.py`, aunque el entrenamiento siguió.
- **Dónde:** Kaggle 2×T4, cuenta 1, código `552f2cc`. Siguió desde el 4708 del respaldo `ludwig2-respaldo-b`, con el estado y el primer lote idénticos. Leerlo tardó 665 s.
- **Archivos:** `results/tronco/tronco4/turno11_cuenta-1.jsonl` y `.relevo.json`. Se restauraron de CRLF, y el usuario de Kaggle del dataset del respaldo queda como `<usuario>`.
- **Resultado:**
  - 210 pasos en 4.45 h, a 3,518 tokens/s, con pico de 13.33 GiB. El paso mediano tomó 74.6 s.
  - **Picos de pérdida:** se saltaron los de los pasos 4776 (+0.59 sobre la media), 4881 (+0.82) y 4917 (+0.48). Cayeron en 141 pasos, y el tercero detuvo el turno con `stopped_spikes`. Guardó en el 4918, y el relevo lo subió y lo respaldó en `ludwig2-respaldo-a2`.
  - **Val bpb:** 0.8354 en los pasos 4708 y 4750.
  - **El balanceo:** el experto más cargado por paso tuvo media 1.47×.
  - **Las capas en observación:**
    - en la MoE 1, el rango del sesgo fue 0.80 y 0.81, y el experto más cargado en la validación tuvo 1.58× y 1.47×;
    - en la MoE 3, el rango fue 0.30 y 0.26 (24× y 21× la brecha), con 1.58× y 1.43×;
    - en la MoE 15, 1.62× y 1.55×.
  - **Las muestras:**
    - La greedy tardó 33.6 s por evaluación y la muestreada 35.5 s. El `rep4` fue 0.40 y 0.45 con greedy, y 0.10 y 0.15 muestreando.
    - La tanda muestreada del paso 4750 escribió "Bogotá, capital de Colombia…". Su palíndromo es un bucle `while` que compara caracteres, todavía con la lógica mal.
  - **El log:**
    - Después de las 8 líneas `[sample]` del paso 4750 (a los 4,106 s), el log no mostró ninguna línea más de `train.py`: ni las `[sampled]` de ese paso, ni las `[train]`, ni los picos, ni los `[save]`, ni el `[end]`.
    - Las del relevo sí salieron (las subidas de los pasos 4850 y 4918, el respaldo, la entrega), y el `.jsonl` tiene todo lo que faltó. El entrenamiento no se enteró.
    - Lo que se cortó fue la copia de la salida de `train.py`, que es otro proceso, hacia el log del notebook. Es la primera vez en 11 turnos. Si se repite, el relevo puede leer él mismo esa salida e imprimirla línea por línea, por el camino que no falló.
  - **Condiciones de la G0:** la 1 sale ❌ porque el turno duró menos de 6 h, y porque cuenta el salto de FP16 del turno 10 (paso 4349). Ese contador viaja en el checkpoint, así que desde el turno 10 esa condición siempre lo va a mostrar. En este turno no hubo saltos nuevos.
  - **El relevo:** 2 subidas (4850 y 4918), cada una seguida de la purga del checkpoint que rotaba. El respaldo fue a `ludwig2-respaldo-a2` (el 4918), y el candado se soltó al primer intento.
- **Conclusión:** el turno entrenó bien; se perdió solo lo que mostraba el log, y el `.jsonl` lo guarda. Es el cuarto de los últimos cinco turnos que se detienen por picos (el 7 a las 3.76 h, el 9 a las 6.85 h y este a las 4.45 h; el 8, casi al final).
- **Siguiente:** el turno 12, desde el 4918. Pipe pidió subir la parada por picos a 5 (P40).

## 2026-12-04 · La parada por picos sube a 5 (P40)

- **Qué:** Pipe decidió subir la parada por picos del tronco de 3 a 5 lotes saltados en 200 pasos (`spike_stop` 5 en `configs/tronco_v4.json`). Cambia la decisión del 3 de diciembre, que la dejaba en 3.
- **Por qué:** cuatro de los últimos cinco turnos se cortaron por picos: el 7 a las 3.76 h, el 8 a las 10.73 h, el 9 a las 6.85 h y el 11 a las 4.45 h, contra ~10.8 h de un turno entero. Los picos vienen del dato. La parada no cambia la corrida, porque el turno siguiente reanuda desde su checkpoint; solo cuesta horas de turno.
- **Lo que no cambia:** los lotes que se saltan siguen siendo los que pasan de la media + 4σ de los últimos 200 pasos, así que la corrida es la misma. Una inestabilidad de verdad junta picos seguidos, y llegaría a 5 en pocos pasos igual que a 3.
- **Dónde:** solo cambia la receta, en el commit `d12c7f4`. El código de `train.py` es el de la P39. Se comprobó en el PC que `train.py` lee la receta con `spike_stop` 5. El notebook del tronco usa ese commit como `COMMIT` desde el primer turno que se importe después de este cambio. Al reanudar, `changed_args` va a mostrar `spike_stop` [3, 5].
- **Siguiente:** el primer turno con el `COMMIT` nuevo. Su `.jsonl` dirá si llega al final por tiempo.

## 2026-12-05 · tronco4: turno 12, pasos 4918–5426, entero gracias a la P40

- **Qué:** el duodécimo turno del `tronco4`, el primero con la parada por picos en 5 (P40). Terminó por tiempo. Otra vez el log del notebook perdió la salida de `train.py`.
- **Dónde:** Kaggle 2×T4, cuenta 1, código `d12c7f4`. Siguió desde el 4918 del respaldo `ludwig2-respaldo-a2`, con el estado y el primer lote idénticos. Entre los argumentos cambiados, `spike_stop` [3, 5]. Leerlo tardó 139 s.
- **Archivos:** `results/tronco/tronco4/turno12_cuenta-1.jsonl` y `.relevo.json`. Se restauraron de CRLF, y el usuario de Kaggle del dataset del respaldo queda como `<usuario>`.
- **Resultado:**
  - 508 pasos en 10.94 h, a 3,434 tokens/s, con pico de 13.33 GiB y sin saltos de FP16 nuevos. El paso mediano tomó 76.3 s.
  - **Picos de pérdida:** se saltaron seis.
    - El del paso 4918, el primer lote del turno, quedó +1.91 sobre la media: el más grande del `tronco4`.
    - Después, los de los pasos 5038, 5053 y 5062 (+0.58, +0.37 y +0.44). En el 5053 ya había 3 en la ventana y en el 5062, 4. Con la parada en 3, el turno se habría cortado en el paso 5054, a las ~3 h.
    - El del paso 5350 (+0.38).
  - **Val bpb:** 0.8318 en el paso 4918, 0.8319 en el 5000 y 0.8278 en el 5250.
  - **El balanceo:** el experto más cargado por paso tuvo media 1.48×; 9 de los 502 pasos entrenados pasaron de 2× (el mayor, 2.80×).
  - **Las capas en observación:**
    - en la MoE 1, el sesgo más grande por paso promedió 0.696, y el rango del sesgo de la capa bajó de 0.78 a 0.73; su experto más cargado en la validación tuvo 1.46×–1.59×;
    - en la MoE 3, el rango bajó a 0.14–0.25 (11×–20× la brecha, desde 0.41 en el paso 4500), con 1.40× y 1.41×, y ya no sale en el aviso por capa;
    - en la MoE 15, 1.61×–1.68×.
  - **Las muestras:** la greedy tardó 33.6 s por evaluación y la muestreada 35.3 s. El `rep4` fue 0.38–0.52 con greedy y 0.07–0.18 muestreando.
  - **El log:**
    - Volvió a perder la salida de `train.py`. Esta vez se cortó a la mitad de la tercera línea `[sampled]` del paso 4918, en "…en su punto más ba", unos 4 KB dentro de la ráfaga de muestras.
    - Ahí no hay ningún carácter raro (sigue "jo, y la luz…"). Lo que falla es la copia de la salida del otro proceso hacia el log, no el texto.
    - Las líneas del relevo siguieron saliendo, y el `.jsonl` tiene todo.
  - **El relevo:** 4 subidas (5057, 5199, 5339 y 5426), cada una seguida de la purga del checkpoint que rotaba. El respaldo fue a `ludwig2-respaldo-b` (el 5426). La entrega del candado falló después del aplastado, y el notebook lo soltó en su primer reintento.
- **Conclusión:** la P40 dejó al turno llegar al final. El corte del log ya pasó en dos turnos seguidos, así que se arregla en el relevo.
- **Siguiente:** que el relevo lea la salida de `train.py` y la imprima él mismo línea por línea (P41), y el turno 13 desde el 5426.

## 2026-12-05 · El relevo imprime él mismo la salida de `train.py` (P41)

- **Qué:** en los turnos 11 y 12, el log del notebook dejó de mostrar las líneas de `train.py` a mitad de una ráfaga de muestras, y ya no mostró ninguna en el resto del turno. Ahora el relevo lanza `train.py` con su salida en un tubo, y un hilo del propio notebook imprime cada línea con `print`, el mismo camino de las líneas `[relevo]`, que nunca se perdieron.
- **Por qué:** `train.py` es otro proceso, y sus líneas llegaban al log por la copia que hace Jupyter de la salida de los subprocesos; por eso cada una salía dos veces. Esa copia es la que se cortaba. El entrenamiento seguía.
- **Dónde:** en el PC, en CPU (las pruebas). El código es el commit `99951bf`, y el notebook del tronco lo usa como `COMMIT` desde el primer turno que se importe después de este cambio. `train.py` no cambia, así que el entrenamiento tampoco.
- **Cómo:**
  - `echo_lines` lee la salida línea por línea y le pasa cada una a `print`. Si imprimir falla, sigue leyendo igual, para que `train.py` nunca espere con el tubo lleno.
  - Cuando termina el entrenamiento, el relevo espera hasta 60 s a que salgan las últimas líneas antes de sus propios eventos.
  - Cada línea va a salir una sola vez en el log, no dos.
  - El lanzador de las pruebas en Windows imita `torchrun` sin tubo de salida; en ese caso el relevo no crea el hilo.
- **Pruebas:**
  - `scripts/test_relay_cpu.py` da PASS con 47 comprobaciones. La nueva: una sesión imprime las 6,000 líneas (~0.6 MB, unas diez veces el búfer de un tubo) de su proceso, en orden y antes de sus eventos de cierre. Las 46 de antes dan lo mismo que la última vez.
  - `scripts/test_train_cpu.py` da PASS con las mismas 82 comprobaciones y los mismos números que con la P39.
  - `scripts/bench_afmoe.py --ckpt-test` restaura exacto.
- **Siguiente:** el primer turno con el `COMMIT` nuevo. Sus líneas `[train]`, `[sample]` y `[sampled]` deben salir una sola vez y hasta el final.

## 2026-12-05 · Los datos del SFT general: consulta y respuesta

- **Qué:** el diseño no nombra datos para el SFT general ni para las "instrucciones generales" de las ramas. El SFT de Ludwig 1 (Smol-SmolTalk) no pasa las licencias de §4.8: su núcleo se generó con Llama-3.1-405B, y trae OpenHermes, hecho con GPT-4. Se propusieron 4 candidatos y un reparto, y se pidió opinión en otro chat.
- **Dónde:** en el PC, con fichas, metadatos y papers públicos. No se leyó ningún dataset con acceso restringido.
- **Archivos:** `results/sft_datos/`: la consulta, la respuesta y la verificación de sus números.
- **Resultado:**
  - **Nemotron v2 sirve para el inglés:** su `chat` tiene 627,720 ejemplos, generados con Qwen3. Pesan 9.5 KB de media, así que falta medir cuánto queda con el filtro. **Para el español, no:** su `multilingual_es` no es chat, sino problemas de código, ciencia y matemática traducidos, con el razonamiento en inglés.
  - **Multi-SFT** trae 86,426 pares en español, con maestros Apache 2.0, y el acceso se aprueba a mano.
    - 22,391 de esos pares vienen de textos de Qwen2.5-72B, cuya licencia pide "Built with Qwen" o "Improved using Qwen" en la documentación del modelo (🟡). Sin ellos quedan 64,035.
  - **SmolTalk2, fuera:** sus partes multilingües traducen prompts generados con Llama-3.1-405B y con Qwen2.5-72B.
  - **El español escrito por personas** (OASST2 y Aya) son ~1.5M tokens. Un 25% del SFT pide 37–62M por época.
  - **La identidad** hay que contarla en conversaciones distintas y pasadas, no en puntos: 5–10K conversaciones, vistas 2–4 veces.
  - **Tamaño:** 1 época de 150–250M tokens con evaluación a la mitad, y una segunda solo si sigue mejorando. Texto del preentrenamiento al 5%.
  - **Filtro:** inglés y español, los lenguajes de código del tronco, conversaciones de ≤2,048 tokens y respuestas de ≤~512, y de preferencia tareas cuya respuesta sale del prompt.
- **Pregunta abierta:** el tronco repite OpenAssistant ~11.7 veces: el 0.1% de 22.5B tokens sobre 7,199 árboles. Va contra el "ninguna fuente pasa de ~4 pasadas" de §4.4. No se cambia, porque es el 0.1% de un tronco congelado.
- **Conclusión:** nada decidido. El inglés alcanza. El español del SFT no alcanza, salvo con Multi-SFT más la fábrica (§9.3).
- **Siguiente:**
  - Pipe pide los accesos: Nemotron se aprueba solo y Multi-SFT, a mano.
  - Pipe decide si acepta la condición de Qwen2.5-72B y con qué cuota de español queda el SFT.
  - Con acceso, se mide con el tokenizador cuánto sobrevive al filtro.

## 2026-12-05 · Pendientes urgentes: los shards y los accesos del SFT

- **Qué:** lo que hay que hacer pronto para que no se frene ni el tronco ni el SFT. El tronco va en el paso ~5,500 (~1.44B tokens) y entrena ~268M tokens por día con 2 turnos.
- **1. Shards, lo más urgente:**
  - `ludwig2-shards-1` tiene 3.76B tokens y se acaba hacia el **13–14 de diciembre**, en el paso ~11,000. Si no hay más shards, el lector vuelve a empezar los mismos datos.
  - **La sesión 2 de la T1, antes del ~12 de diciembre.** Corre en CPU, ~11 h, con el mismo `COMMIT` (`75cd3a0`). Entra `ludwig2-shards-1` y sale `ludwig2-shards-2`, que se agrega como entrada a los turnos.
  - **La sesión 3, antes del ~26 de diciembre.** Cada sesión suma ~3.76B tokens, unos 14 días de tronco.
- **2. Accesos del SFT** (`results/sft_datos/`):
  - pedir ya el de Multi-SFT, que se aprueba a mano;
  - pedir el de Nemotron v2, que se aprueba solo y pide empresa y correo institucional.
- **3. Decisiones de Pipe para el SFT:**
  - si acepta la condición de Qwen2.5-72B: "Improved using Qwen" en la ficha del modelo, a cambio de 22,391 pares más en español;
  - la cuota de español del SFT: 25–30% con la fábrica de datos (§9.3), o menos.
- **Siguiente:** cada turno del tronco se registra como siempre. Cuando se haga cada punto, va su entrada aquí.

## 2026-12-05 · tronco4: turno 13, pasos 5426–5930, el primero con la P41

- **Qué:** el turno 13 del `tronco4`, el primero con el relevo imprimiendo la salida de `train.py` (P41). Terminó por tiempo.
- **Dónde:** Kaggle 2×T4, cuenta 1, código `99951bf`. Siguió desde el 5426 del respaldo `ludwig2-respaldo-b`, con el estado y el primer lote idénticos. Leerlo tardó 147 s.
- **Archivos:** `results/tronco/tronco4/turno13_cuenta-1.jsonl` y `.relevo.json`. Se restauraron de CRLF, y el usuario de Kaggle del dataset del respaldo queda como `<usuario>`.
- **Resultado:**
  - 504 pasos en 10.93 h, a 3,400 tokens/s, con pico de 13.33 GiB. El paso mediano tomó 77.1 s.
  - **El log:** en el tramo que pegó Pipe (hasta el paso 5460), cada línea salió una sola vez, y las `[train]` siguieron después de las muestras.
  - **Picos de pérdida:** se saltaron seis, en los pasos 5436, 5504, 5681, 5792, 5809 y 5904 (entre +0.41 y +0.62 sobre la media). En el 5809 y el 5904 había 3 en la ventana: con la parada en 3, el turno se habría cortado en el paso 5810, ~2.6 h antes del final.
  - **Un salto de FP16** en el paso 5903. La escala de pérdida bajó a 262,144, y el contador del checkpoint queda en 2.
  - **Val bpb:** 0.8240 en el paso 5426, 0.8274 en el 5500 y 0.8206 en el 5750. La subida del 5500 vino del español (de 1.0057 a 1.0183), como la del paso 4250; en el 5750 ya estaba en 1.0086.
  - **El balanceo:** el experto más cargado por paso tuvo media 1.49×; 22 de los 498 pasos entrenados pasaron de 2× (el mayor, 3.21×).
  - **Las capas en observación:**
    - **MoE 1:** el sesgo más grande por paso promedió 0.657, y el rango del sesgo de la capa bajó de 0.79 a 0.70.
    - **MoE 3:** rango de 0.18–0.25 y 1.40×–1.43× en la validación.
    - **MoE 15:** su experto más cargado en la validación llegó a 2.00× en el paso 5750 (1.64× y 1.73× antes), con la ventana de entrenamiento en 1.006× y el sesgo decidiendo el 32% de sus tokens. Sigue siendo especialización, no un balanceo roto. El umbral para estudiarla es ~2.5×.
    - **MoE 2:** aparece en el aviso del paso 5750 por un rango de 20.4× la brecha; venía en 9×–18×.
  - **Las muestras:** la greedy tardó 21.5 s por evaluación y la muestreada, 23 s. El `rep4` fue 0.43–0.58 con greedy y 0.075–0.11 muestreando.
  - **El relevo:** 4 subidas (5564, 5704, 5843 y 5930), cada una seguida de la purga del checkpoint que rotaba. El respaldo fue a `ludwig2-respaldo-a2` (el 5930), y el candado se soltó al primer intento.
- **Conclusión:** turno sano y entero. La P40 evitó otro corte.
- **Siguiente:** el turno 14, desde el 5930. Los shards alcanzan hasta el ~13 de diciembre, así que la sesión 2 de la T1 tiene que estar antes del ~12.

## 2026-12-06 · tronco4: turno 14, pasos 5930–6417

- **Qué:** el turno 14 del `tronco4`. Terminó por tiempo.
- **Dónde:** Kaggle 2×T4, cuenta 1, código `99951bf`. Siguió desde el 5930 del respaldo `ludwig2-respaldo-a2`, con el estado y el primer lote idénticos. Leerlo tardó 745 s.
- **Archivos:** `results/tronco/tronco4/turno14_cuenta-1.jsonl` y `.relevo.json`. Se restauraron de CRLF, y el usuario de Kaggle del dataset del respaldo queda como `<usuario>`.
- **Resultado:**
  - 487 pasos en 10.76 h, a 3,347 tokens/s, con pico de 13.33 GiB y sin saltos de FP16. El paso mediano tomó 78.3 s.
  - **Picos de pérdida:** se saltaron cuatro, en los pasos 6092, 6114, 6255 y 6366 (+0.48, +0.57, +0.30 y +1.05 sobre la media). En el 6255 había 3 en la ventana: con la parada en 3, el turno se habría cortado en el paso 6256, ~3.5 h antes del final.
  - **Val bpb:** 0.8209 en el paso 5930, 0.8163 en el 6000 y 0.8162 en el 6250.
  - **El balanceo:** el experto más cargado por paso tuvo media 1.46×; 11 de los 483 pasos entrenados pasaron de 2× (el mayor, 3.82×).
  - **Las capas en observación:**
    - **MoE 1:** el sesgo más grande por paso promedió 0.621, y el rango del sesgo de la capa quedó en 0.69–0.71.
    - **MoE 3:** rango de 0.24–0.32 (25×–28× la brecha) y 1.40×–1.44× en la validación.
    - **MoE 15:** 1.64×, 1.82× y 1.67× en la validación, con la ventana de entrenamiento en 1.006×–1.011×.
  - **Las muestras:**
    - La greedy tardó 34 s por evaluación y la muestreada, 36 s. El `rep4` fue 0.41–0.46 con greedy y 0.07–0.13 muestreando.
    - En el paso 5930, las dos tandas contestaron por primera vez que el planeta más grande es Júpiter.
    - Fibonacci tiene el caso `n == 0` y la recursión; solo le falta `n == 1`.
  - **El relevo:** 4 subidas (6066, 6204, 6341 y 6417), cada una seguida de la purga del checkpoint que rotaba. El respaldo fue a `ludwig2-respaldo-b` (el 6417), y el candado se soltó al primer intento.
- **Conclusión:** turno sano y entero. La P40 evitó otro corte.
- **Siguiente:**
  - El turno 15, desde el 6417.
  - Hacia el paso 7,630, en el turno 17, el tronco llega a 2B tokens y el lote se duplica: cada paso va a tardar ~2 veces más, con los mismos tokens por turno.
  - La sesión 2 de la T1, antes del ~12 de diciembre.

## 2026-12-06 · tronco4: turno 15, pasos 6417–6883

- **Qué:** el turno 15 del `tronco4`. Terminó por tiempo.
- **Dónde:** Kaggle 2×T4, cuenta 1, código `99951bf`. Siguió desde el 6417 del respaldo `ludwig2-respaldo-b`, con el estado y el primer lote idénticos. Leerlo tardó 626 s.
- **Archivos:** `results/tronco/tronco4/turno15_cuenta-1.jsonl` y `.relevo.json`. Se restauraron de CRLF, y el usuario de Kaggle del dataset del respaldo queda como `<usuario>`.
- **Resultado:**
  - 466 pasos en 10.79 h, a 3,194 tokens/s, con pico de 13.33 GiB. El paso mediano tomó 82.1 s.
  - **El turno con los pasos más lentos del `tronco4`:**
    - El paso mediano tomó 82.1 s; en los turnos 1–14 fue de 70.1 a 78.3 s.
    - Dentro del turno, el ritmo fue parejo: el 80% de los pasos tomó entre 81.7 y 82.4 s.
    - Es el quinto turno seguido en que sube: desde 74.4 s en el turno 10, fue 74.6, 76.3, 77.1, 78.3 y 82.1 s.
    - Con estos archivos no se puede saber si es la máquina que toca o algo más.
  - **Picos de pérdida:** se saltaron cinco, en los pasos 6423, 6480, 6522, 6748 y 6865 (+0.48, +0.36, +0.81, +0.35 y +0.43 sobre la media). En el 6522 había 3 en la ventana: con la parada en 3, el turno se habría cortado en el paso 6523, ~8.3 h antes del final.
  - **Un salto de FP16** en el paso 6420. La escala de pérdida bajó de 262,144 a 131,072, y el contador del checkpoint queda en 3.
  - **Val bpb:** 0.8120 en el paso 6417, 0.8106 en el 6500 y 0.8086 en el 6750. El español quedó por debajo de 1 en las tres (0.9921, 0.9918 y 0.9898); en el turno 14 había bajado de 1 solo en el paso 6000.
  - **El balanceo:** el experto más cargado por paso tuvo media 1.47×; 8 de los 460 pasos entrenados pasaron de 2× (el mayor, 3.55×).
  - **Las capas en observación:**
    - **MoE 1:** el rango del sesgo de la capa quedó en 0.67–0.70.
    - **MoE 3: su rango vuelve a crecer.**
      - Fue 0.42, 0.44 y 0.62, o sea 33×, 34× y 50× la brecha, que se mantuvo en ~0.0125. En el turno 14 era 0.24–0.32.
      - El sesgo decide el 43–48% de sus tokens, y su experto más cargado tiene 1.38×–1.48× en la validación.
      - La capa MoE 1 hizo lo mismo en los turnos 6–8 (hasta 0.88, 94× la brecha) y se estabilizó sola.
    - **MoE 15:** 1.64×, 1.97× y 1.75× en la validación, con la ventana de entrenamiento en 1.007×–1.008×.
  - **Las muestras:**
    - La greedy tardó 34 s por evaluación y la muestreada, 35.5 s. El `rep4` fue 0.32–0.50 con greedy y 0.06–0.25 muestreando.
    - En el paso 6417, la greedy escribió el primer Fibonacci correcto del `tronco4` (`if n < 2: return n` y la recursión). En el 6500 y el 6750 volvió a equivocarse.
    - El planeta más grande ya no fue Júpiter: fue Plutón, Saturno, el Sol (dos veces), Mercurio y "Titan".
  - **El relevo:** 4 subidas (6546, 6678, 6809 y 6883), cada una seguida de la purga del checkpoint que rotaba. El respaldo fue a `ludwig2-respaldo-a2` (el 6883), y el candado se soltó al primer intento.
- **Conclusión:** turno sano y entero. La P40 evitó un corte de ~8 h.
- **Siguiente:**
  - El turno 16, desde el 6883.
  - Se mira si el paso sigue por encima de los 78 s y si el rango de la MoE 3 sigue creciendo.
  - Hacia el paso 7,630, en el turno 17, el lote se duplica.
  - La sesión 2 de la T1, antes del ~12 de diciembre.

## 2026-12-07 · tronco4: turno 16, pasos 6883–7129, cortado por picos a las 5.38 h

- **Qué:** el turno 16 del `tronco4`. Lo cortó la parada por picos, la primera vez desde la P40.
- **Dónde:** Kaggle 2×T4, cuenta 1, código `99951bf`. Siguió desde el 6883 del respaldo `ludwig2-respaldo-a2`, con el estado y el primer lote idénticos. Leerlo tardó 690 s.
- **Archivos:** `results/tronco/tronco4/turno16_cuenta-1.jsonl` y `.relevo.json`. Se restauraron de CRLF, y el usuario de Kaggle del dataset del respaldo queda como `<usuario>`.
- **Resultado:**
  - 246 pasos en 5.38 h, a 3,392 tokens/s, con pico de 13.33 GiB y sin saltos de FP16. El paso mediano tomó 77.3 s: lo lento del turno 15 (82.1 s) parece haber sido la máquina.
  - **La parada:** se saltaron cinco picos en 112 pasos, en los pasos 7016, 7026, 7032, 7087 y 7128 (+0.35, +0.30, +0.38, +0.56 y +0.59 sobre la media, entre 4.2σ y 7.7σ). Con el quinto, el turno guardó el 7129 y paró, ~5.4 h antes de su límite.
  - **La CE de los pasos entrenados subió un poco hacia el final:** 2.375 de media en los pasos 6883–6999, 2.401 y 2.406 en los dos tramos siguientes de 40 pasos y 2.424 en los pasos 7080–7128. La norma del gradiente quedó en 0.12–0.22, salvo en el paso 7106 (0.438, con CE 2.50).
  - **Val bpb:** 0.8087 en el paso 6883 y 0.8068 en el 7000, la mejor del tronco. El español, 0.9923 y 0.9900.
  - **El balanceo:** el experto más cargado por paso tuvo media 1.49×; 5 de los 241 pasos entrenados pasaron de 2× (el mayor, 2.61×).
  - **Las capas en observación:**
    - **MoE 1:** el rango del sesgo de la capa, 0.68 y 0.65.
    - **MoE 3: su rango sigue creciendo.** Fue 0.79 y 0.83 (61× y 66× la brecha), cerca del máximo que tuvo la MoE 1 (0.88). El sesgo decide el 45–50% de sus tokens, y su experto más cargado tiene 1.50× y 1.43× en la validación.
    - **MoE 15:** 1.88× y 1.87× en la validación, con la ventana de entrenamiento en 1.01×.
  - **Las muestras:** la greedy tardó 34 s por evaluación y la muestreada, 35.5 s. El `rep4` fue 0.25 y 0.41 con greedy, y 0.16 y 0.20 muestreando. En el paso 6883, la greedy resolvió el problema del tren con la fórmula y el resultado correctos (120 km / 2 h = 60 km/h).
  - **El relevo:** 2 subidas (7020 y 7129), cada una seguida de la purga del checkpoint que rotaba. El respaldo fue a `ludwig2-respaldo-b` (el 7129), y el candado se soltó al primer intento.
- **Conclusión:**
  - Los cinco lotes se saltaron sin tocar los pesos, y la val bpb del paso 7000 fue la mejor del tronco.
  - La subida de la CE en los últimos pasos encaja con un tramo de datos más difícil, igual que los picos (P40). Sin una evaluación después del paso 7000 no se puede descartar otra cosa. Lo dirá la evaluación con que empieza el turno 17, en el paso 7129.
- **Pregunta abierta:** con la parada en 5, se cortó uno de los cinco turnos desde la P40 (12–16), y ninguna parada del `tronco4` vino de una inestabilidad. Si la evaluación del 7129 sale bien, se puede subir la parada, por ejemplo a 10. Decide Pipe.
- **Siguiente:**
  - El turno 17, desde el 7129 y con el mismo código. Su primera evaluación debería dar ~0.807 o menos; si pasa de ~0.81, se revisa antes de seguir.
  - El lote se duplica en el paso 7,630, al final del turno 17 o en el 18.
  - La sesión 2 de la T1, antes del ~12 de diciembre.

## 2026-12-07 · tronco4: turno 17, pasos 7129–7590; lo lento es la máquina

- **Qué:** el turno 17 del `tronco4`. Terminó por tiempo.
- **Dónde:** Kaggle 2×T4, cuenta 1, código `99951bf`. Siguió desde el 7129 del respaldo `ludwig2-respaldo-b`, con el estado y el primer lote idénticos. Leerlo tardó 295 s.
- **Archivos:** `results/tronco/tronco4/turno17_cuenta-1.jsonl` y `.relevo.json`. Se restauraron de CRLF, y el usuario de Kaggle del dataset del respaldo queda como `<usuario>`.
- **Resultado:**
  - 461 pasos en 10.88 h, a 3,133 tokens/s, con pico de 13.33 GiB y sin saltos de FP16. El paso mediano tomó 83.7 s, el más lento del `tronco4`. La escala de pérdida volvió a 262,144 en el paso 7434.
  - **La evaluación al reanudar descarta un problema del modelo:**
    - La val bpb del paso 7129 fue 0.8059, mejor que la del 7000 (0.8068).
    - La CE alta del final del turno 16 era del dato: en este turno la CE de los pasos entrenados siguió en 2.42–2.44 de media mientras la val bpb bajaba.
  - **Val bpb:** 0.8059 en el paso 7129, 0.8060 en el 7250 y 0.8037 en el 7500, la mejor del tronco. El español, 0.9892, 0.9926 y 0.9894.
  - **Picos de pérdida:** se saltaron cuatro, en los pasos 7145, 7248, 7276 y 7340 (+0.48, +0.41, +0.52 y +0.64 sobre la media). En el 7340 había 4 en la ventana: un pico más en los pasos 7341–7344 habría cortado el turno ~5.9 h antes del final. El `spikes_in_window` 4 de la fila `end` es ese mismo conteo, que solo se actualiza cuando llega otro pico.
  - **Lo lento es la máquina:**
    - La evaluación corre siempre sobre las mismas ventanas y sin optimizador, y en los 17 turnos tardó la misma fracción del paso, entre 0.60 y 0.62: 51.6 s contra 83.7 s en este turno, y 42.2 s contra 70.1 s en el 6.
    - El turno 16, entre el 15 (82.1 s) y este, fue a 77.3 s.
    - Lo que cambia de un turno a otro es la velocidad de las GPU de la sesión. No son los datos ni el optimizador, y tampoco parece el modelo.
  - **El balanceo:** el experto más cargado por paso tuvo media 1.50×; 17 de los 457 pasos entrenados pasaron de 2× (el mayor, 4.44× en el paso 7401).
  - **Las capas en observación:**
    - **MoE 1:** el rango del sesgo de la capa bajó a 0.56–0.61.
    - **MoE 3:** su rango llegó a 0.86 y 0.88 (65× y 61× la brecha), el máximo que tuvo la MoE 1, y en el paso 7500 bajó a 0.76 (54×). El sesgo decide el 51–54% de sus tokens, y su experto más cargado tiene 1.41×–1.48× en la validación.
    - **MoE 15:** 1.87×, 1.88× y 1.82× en la validación, con la ventana de entrenamiento en 1.005×–1.009×.
  - **Las muestras:**
    - La greedy tardó 34 s por evaluación y la muestreada, 35.5 s. El `rep4` fue 0.42–0.53 con greedy y 0.11–0.16 muestreando.
    - Júpiter volvió: lo dijeron las dos tandas en el paso 7129 y la muestreada en el 7250. En el 7500 fueron el Sol y Saturno.
    - En el paso 7250, la greedy resolvió el problema del tren (120 km / 2 h = 60 km/h) y cerró con el token de fin. En el 7500 contestó 240 km/h.
  - **El relevo:**
    - 4 subidas (7256, 7386, 7514 y 7590), cada una seguida de la purga del checkpoint que rotaba. El respaldo fue a `ludwig2-respaldo-a2` (el 7590).
    - **La entrega del candado falló después del aplastado** (`Conflict: … moved from 94d473c8`), como en el turno 9. El reintento del notebook queda en su log, que no se guardó. Si no lo soltó, el candado vence solo a las 2 h de su última renovación: a más tardar el 2026-12-08 a las 00:40 UTC.
- **Conclusión:** turno sano y entero. El corte del turno 16 fue una falsa alarma, y este estuvo a un pico de repetirlo.
- **Pregunta abierta, la del turno 16:** subir la parada por picos de 5 a 10. Decide Pipe.
- **Siguiente:**
  - El turno 18, desde el 7590. El tronco lleva 1,989,672,960 tokens, así que el lote se duplica en el paso 7630, a los 40 pasos de empezar. Desde ahí cada paso tarda ~2 veces más, con los mismos tokens por turno, y los 250 pasos entre evaluaciones son ~11 h.
  - La sesión 2 de la T1, antes del ~12 de diciembre.

## 2026-12-08 · tronco4: turno 18, pasos 7590–7881; el lote se duplicó en el paso 7630

- **Qué:** el turno 18 del `tronco4`, el del salto de lote de la receta: a los 2B tokens, cada paso pasa de 262,144 a 524,288 tokens. Terminó por tiempo.
- **Dónde:** Kaggle 2×T4, cuenta 1, código `99951bf`. Siguió desde el 7590 del respaldo `ludwig2-respaldo-a2`, con el estado y el primer lote idénticos. Leerlo tardó 238 s.
- **Archivos:** `results/tronco/tronco4/turno18_cuenta-1.jsonl` y `.relevo.json`. Se restauraron de CRLF, y el usuario de Kaggle del dataset del respaldo queda como `<usuario>`.
- **Resultado:**
  - 291 pasos en 10.91 h: 40 de 262,144 tokens y 251 de 524,288. Fueron 142M tokens a 3,658 tokens/s, y el tronco queda en 2.132B. No se saltó ningún paso: ni picos ni desbordes de FP16.
  - **El salto de lote:** desde el paso 7630, cada paso acumula 16 micro-pasos en vez de 8.
    - El paso mediano pasó de 72.6 s a 143.1 s, o sea de 3,609 a 3,663 tokens/s en la misma máquina.
    - La memoria reservada pasó de 13.33 a 13.35 GiB.
    - El ruido bajó como corresponde a un lote doble: la desviación de la CE por paso pasó de 0.081 a 0.055, la norma media del gradiente de 0.140 a 0.104, y el experto más cargado por paso de 1.47× a 1.36× de media.
  - **Val bpb: 0.8029 en el paso 7590 y 0.7877 en el 7750.**
    - Bajó 0.0153 en 160 pasos (73M tokens). Del paso 6000 al 7590 había bajado 0.0134 en 417M tokens.
    - Bajaron todos los dominios: inglés de 1.1048 a 1.0889, español de 0.9880 a 0.9708, Python de 0.5962 a 0.5831, JavaScript de 0.5047 a 0.4916 y matemática de 0.7542 a 0.7374.
    - **Lectura:** con el LR constante, duplicar el lote baja a la mitad el ruido del gradiente, y la pérdida baja un escalón, como cuando se baja el LR (Smith et al., 2018, "Don't Decay the Learning Rate, Increase the Batch Size"). Es una bajada de una vez: después el ritmo vuelve a ser lento.
  - **Picos:** ninguno en los 291 pasos; antes del salto venía ~1 por cada 100 pasos. Después del salto, la CE por paso más alta fue 2.590, con media 2.403.
  - **El balanceo:** 5 de los 291 pasos pasaron de 2× (el mayor, 3.30×).
  - **Las capas en observación:**
    - **MoE 1:** el rango del sesgo de la capa, 0.60 y 0.57.
    - **MoE 3:** rango de 0.84 y 0.88, 60× la brecha las dos veces. El sesgo decide el 54% de sus tokens, y su experto más cargado tiene 1.57× y 1.40× en la validación.
    - **MoE 15:** 1.82× y 1.93× en la validación, con la ventana de entrenamiento en 1.006×.
    - **MoE 2:** aparece en el aviso del paso 7750 por un rango de 20.7× la brecha.
  - **Las muestras:**
    - La greedy tardó 34 s por evaluación y la muestreada, 35.5 s. El `rep4` fue 0.45 y 0.51 con greedy, y 0.16 y 0.28 muestreando.
    - En el paso 7750, la greedy escribió el primer `isPalindrome` correcto del `tronco4`: `return text === text.split('').reverse().join('');`.
    - La greedy contestó Júpiter en las dos evaluaciones, y en el paso 7590 las dos tandas resolvieron el problema del tren (60 km/h).
  - **El relevo:**
    - 4 subidas (7685, 7760, 7836 y 7881), cada una seguida de la purga del checkpoint que rotaba. El respaldo fue a `ludwig2-respaldo-b` (el 7881).
    - **La entrega del candado volvió a fallar después del aplastado** (`Conflict: … moved from 4d36955b`), por segundo turno seguido.
    - El reintento del notebook funciona: este turno tomó el candado el 7 de diciembre a las 23:55 UTC, cuando el del turno 17 todavía no había vencido (vencía a las 00:36 UTC o después).
- **Conclusión:** el salto de lote salió como en la receta: el mismo ritmo en tokens, menos ruido y una bajada de 0.015 en la val bpb en un solo turno.
- **Pregunta abierta, la del turno 16 (parada por picos):** en el primer turno con el lote doble no hubo picos. Por ahora no hace falta subirla: se deja en 5 y se vuelve a mirar si otro turno se corta. Decide Pipe.
- **Siguiente:**
  - El turno 19, desde el 7881. Un turno son ahora ~250–270 pasos, y la próxima evaluación que no es de reanudación es la del paso 8000.
  - La sesión 2 de la T1, antes del ~12 de diciembre. A `ludwig2-shards-1` le quedan 1.63B tokens: unos 12 turnos, 6 días.

## 2026-12-08 · tronco4: turno 19, pasos 7881–8120, cortado por picos a las 9.71 h

- **Qué:** el turno 19 del `tronco4`, el primero con todos los pasos de 524,288 tokens. Lo cortó la parada por picos, ~1.2 h antes de su límite.
- **Dónde:** Kaggle 2×T4, cuenta 1, código `99951bf`. Siguió desde el 7881 del respaldo `ludwig2-respaldo-b`, con el estado y el primer lote idénticos. Leerlo tardó 737 s.
- **Archivos:** `results/tronco/tronco4/turno19_cuenta-1.jsonl` y `.relevo.json`. Se restauraron de CRLF, y el usuario de Kaggle del dataset del respaldo queda como `<usuario>`.
- **Resultado:**
  - 239 pasos en 9.71 h, a 3,633 tokens/s, con pico de 13.35 GiB y sin saltos de FP16. El paso mediano tomó 144.3 s. El tronco queda en 2.257B tokens.
  - **La parada:** se saltaron cinco picos, en los pasos 7967, 7979, 7995, 8019 y 8119 (+0.21, +0.21, +0.22, +0.30 y +0.26 sobre la media, entre 4.1σ y 6.0σ). Con el quinto, el turno guardó el 8120 y paró.
  - **Con el lote doble, la regla de los picos quedó más estricta de dos maneras:**
    - La desviación de la CE por paso bajó a ~0.05 (era ~0.08), así que la media + 4σ queda a +0.20 de la media en vez de a +0.32. Tres de los cinco picos pasaron el umbral por poco (4.1σ–4.3σ), con una CE de 2.60 contra una media de 2.39.
    - Los 200 pasos de la ventana son ahora 105M tokens y ~8 h, casi un turno entero. Antes eran 52M tokens y ~4.3 h.
    - Desde el salto de lote se saltaron 5 de 490 pasos (turnos 18 y 19): ~1 de cada 100, lo mismo que antes del salto.
  - **Val bpb:** 0.7840 en el paso 7881 y 0.7799 en el 8000; en el 7590, antes del salto de lote, era 0.8029. Por dominio en el paso 8000: inglés 1.0783, español 0.9591, Python 0.5780, JavaScript 0.4890 y matemática 0.7289.
  - **El balanceo:** el experto más cargado por paso tuvo media 1.36×; 2 de los 234 pasos entrenados pasaron de 2× (el mayor, 2.39×).
  - **Las capas en observación:**
    - **MoE 1:** el rango del sesgo de la capa bajó a 0.52 y 0.51.
    - **MoE 3:** rango de 0.855 y 0.854 (60× y 58× la brecha); lleva tres turnos entre 0.76 y 0.88. El sesgo decide el 56–57% de sus tokens, y su experto más cargado tiene 1.49× y 1.43× en la validación.
    - **MoE 15:** 1.68× en las dos evaluaciones, con la ventana de entrenamiento en 1.007×.
    - **MoE 0:** el nivel de su router (lse) fue 3.86 y 3.79; en el paso 4194 era 1.69. El z más alto del router es ahora el de esta capa: 11.76 en el paso 7000, y 15.17 y 14.69 en este turno. Su experto más cargado tiene 1.20× y 1.29× en la validación.
  - **Las muestras:**
    - La greedy tardó 34 s por evaluación y la muestreada, 35.5 s. El `rep4` fue 0.48 y 0.46 con greedy, y 0.13 y 0.05 muestreando.
    - En el paso 7881, la greedy volvió a escribir un `isPalindrome` correcto.
    - En el paso 8000, las dos tandas contestaron Júpiter, y la muestreada dijo Bogotá y escribió el Fibonacci con sus dos casos base (`n == 0` y `n == 1`) y la recursión.
  - **El relevo:** 4 subidas (7955, 8030, 8105 y 8120), cada una seguida de la purga del checkpoint que rotaba. El respaldo fue a `ludwig2-respaldo-a2` (el 8120), y el candado se soltó al primer intento.
- **Conclusión:** el modelo sigue sano y mejorando. La parada por picos volvió a cortar un turno sin que hubiera una inestabilidad.
- **Corrección de la entrada del turno 18:** ahí se propuso dejar la parada en 5 porque ese turno no tuvo picos. Un solo turno no alcanzaba para decirlo: el ritmo de picos por paso es el mismo de antes.
- **Preguntas abiertas:**
  - **La parada, que decide Pipe:** subirla de 5 a 10 picos en 200 pasos la deja igual que antes del salto de lote si se mide en tokens (5 por cada 52M). No cambia qué lotes se saltan.
  - **El umbral, para el chat de diseño:** con el lote doble se saltan lotes que están a solo +0.20 de la media, que antes se entrenaban. Son ~1% de los pasos.
- **Siguiente:**
  - El turno 20, desde el 8120.
  - La sesión 2 de la T1, antes del ~12 de diciembre. A `ludwig2-shards-1` le quedan 1.50B tokens: unos 11 turnos.

## 2026-12-09 · tronco4: turno 20, pasos 8120–8378

- **Qué:** el turno 20 del `tronco4`. Terminó por tiempo.
- **Dónde:** Kaggle 2×T4, cuenta 1, código `99951bf`. Siguió desde el 8120 del respaldo `ludwig2-respaldo-a2`, con el estado y el primer lote idénticos. Leerlo tardó 628 s.
- **Archivos:** `results/tronco/tronco4/turno20_cuenta-1.jsonl` y `.relevo.json`. Se restauraron de CRLF, y el usuario de Kaggle del dataset del respaldo queda como `<usuario>`.
- **Resultado:**
  - 258 pasos en 10.79 h, a 3,526 tokens/s, con pico de 13.35 GiB y sin saltos de FP16. El paso mediano tomó 148.7 s. El tronco queda en 2.392B tokens.
  - **Picos de pérdida:** se saltaron tres, en los pasos 8129, 8268 y 8335 (+0.38, +0.29 y +0.42 sobre la media). Nunca hubo más de 2 en la ventana.
  - **La norma del gradiente** promedió 0.104. En el paso 8237 llegó a 0.689, con una CE normal (2.486); es la más alta desde el salto de lote, y quedó por debajo del recorte (1.0).
  - **Val bpb:** 0.7770 en el paso 8120 y 0.7752 en el 8250. Por dominio en el 8250: inglés 1.0722, español 0.9535, Python 0.5751, JavaScript 0.4822 y matemática 0.7278.
  - **El balanceo:** el experto más cargado por paso tuvo media 1.34×; 2 de los 255 pasos entrenados pasaron de 2× (el mayor, 2.45×).
  - **Las capas en observación:**
    - **MoE 0: el nivel de su router sigue subiendo.** Su lse fue 4.05 y 4.14, y su z (la media de lse²) 16.77 y 17.43; en el paso 7000 eran 3.38 y 11.76. Su experto más cargado tiene 1.28× y 1.39× en la validación, y el sesgo decide el 84% de sus tokens, como en todo el `tronco4` (entre 77% y 93%). El riesgo que vigila el diseño es el contrario, un nivel bajo (P30), y para un nivel que sube no hay umbral.
    - **MoE 1:** el rango del sesgo de la capa bajó a 0.51 y 0.43.
    - **MoE 3:** rango de 0.83 y 0.81 (57× y 55× la brecha), bajando despacio. Su experto más cargado tiene 1.40× y 1.51× en la validación.
    - **MoE 15:** 1.57× y 1.86× en la validación, con la ventana de entrenamiento en 1.007×.
    - **MoE 2:** aparece en el aviso del paso 8120 por un rango de 23.8× la brecha.
  - **Las muestras:**
    - La greedy tardó 34 s por evaluación y la muestreada, 35.4 s. El `rep4` fue 0.47 y 0.56 con greedy, y 0.015 y 0.17 muestreando.
    - En el paso 8120, las dos tandas resolvieron el problema del tren ("120 km / 2 hours = 60 km/h.") y cerraron con el token de fin. El planeta y la capital salieron mal en las dos evaluaciones.
    - En el paso 8250, la muestreada escribió el Fibonacci con sus dos casos base y la recursión.
  - **El relevo:**
    - 4 subidas (8192, 8264, 8337 y 8378), cada una seguida de la purga del checkpoint que rotaba. El respaldo fue a `ludwig2-respaldo-b` (el 8378).
    - **La entrega del candado volvió a fallar después del aplastado** (`Conflict: … moved from b66eecfb`). Ya son 3 de los últimos 4 turnos (17, 18 y 20); el reintento del notebook se encarga.
- **Conclusión:** turno sano y entero.
- **Siguiente:**
  - El turno 21, desde el 8378.
  - Siguen abiertas la parada por picos (de 5 a 10, decide Pipe) y el umbral de los picos (chat de diseño).
  - Se mira si el nivel del router de la MoE 0 sigue subiendo.
  - La sesión 2 de la T1, antes del ~12 de diciembre. A `ludwig2-shards-1` le quedan 1.37B tokens: unos 10 turnos.

## 2026-12-10 · tronco4: turno 21, pasos 8378–8655

- **Qué:** el turno 21 del `tronco4`. Terminó por tiempo.
- **Dónde:** Kaggle 2×T4, cuenta 1, código `99951bf`. Siguió desde el 8378 del respaldo `ludwig2-respaldo-b`, con el estado y el primer lote idénticos. Leerlo tardó 311 s.
- **Archivos:** `results/tronco/tronco4/turno21_cuenta-1.jsonl` y `.relevo.json`. Se restauraron de CRLF, y el usuario de Kaggle del dataset del respaldo queda como `<usuario>`.
- **Resultado:**
  - 277 pasos en 10.86 h, a 3,756 tokens/s, con pico de 13.35 GiB y sin saltos de FP16. El tronco queda en 2.538B tokens.
  - **La máquina fue la más rápida desde el salto de lote:** el paso mediano tomó 139.6 s (143.1, 144.3 y 148.7 s en los turnos 18 a 20). Por eso es también el turno con más pasos desde entonces.
  - **Picos de pérdida:** ninguno, como en el turno 18.
  - **La norma del gradiente** promedió 0.104, con un máximo de 0.239 en el paso 8510.
  - **Val bpb:** 0.7725 en el paso 8378 (la evaluación al reanudar) y 0.7707 en el 8500. Por dominio en el 8500: inglés 1.0671, español 0.9502, Python 0.5695, JavaScript 0.4795 y matemática 0.7218. Los cinco bajaron frente al 8250.
  - **El balanceo:** el experto más cargado por paso tuvo media 1.37×; 3 de los 277 pasos pasaron de 2× (el mayor, 2.19×).
  - **Las capas en observación:** el aviso de las dos evaluaciones nombró a las MoE 0, 1 y 3.
    - **MoE 0: el nivel de su router sigue subiendo,** unos 0.15 de lse cada 250 pasos desde el paso 7000. Su lse fue 4.12 y 4.29, y su z 17.31 y 18.68; en el paso 7000 eran 3.38 y 11.76. Su experto más cargado tiene 1.23× y 1.26× en la validación, y el sesgo decide el 82% y el 84% de sus tokens.
    - **MoE 1:** el rango del sesgo de la capa volvió a 0.54 y 0.51 (fue 0.43 en el paso 8250). Es 26.3× y 25.5× la brecha; en el paso 6883 era 40.6×.
    - **MoE 3:** rango de 0.82 y 0.78 (53.5× y 50.1× la brecha), bajando despacio. Su experto más cargado tiene 1.47× y 1.49× en la validación.
    - **MoE 15:** 1.83× y 1.81× en la validación, con la ventana de entrenamiento en 1.006×.
  - **Las muestras:**
    - La greedy tardó 21.5 s por evaluación y la muestreada, 23.2 s (34 y 35.4 s en el turno 20). El `rep4` fue 0.40 y 0.50 con greedy, y 0.17 y 0.09 muestreando. Ninguna muestra cerró con el token de fin.
    - **La capital:** en el paso 8500, las dos tandas dijeron Bogotá. En el 8378, la greedy también empezó por Bogotá, pero la puso en Antioquia.
    - **El planeta:** Júpiter en la greedy del 8378 y en la muestreada del 8500; las otras dos dijeron la Tierra y Mercurio.
    - **El tren:** solo la muestreada del 8378 llegó a los 60 km/h.
    - **El Fibonacci:** en el 8500, la greedy escribió la recursión, pero con un caso base equivocado (`if n < 0`).
  - **El relevo:**
    - 4 subidas (8455, 8532, 8610 y 8655), cada una seguida de la purga del checkpoint que rotaba. El respaldo fue a `ludwig2-respaldo-a2` (el 8655).
    - **La entrega del candado volvió a fallar después del aplastado** (`Conflict: … moved from 234a6acc`). Ya son 4 de los últimos 5 turnos (17, 18, 20 y 21). El `.relevo.json` no dice si el reintento del notebook lo soltó; si no, el candado venció solo, 2 h después de su última renovación.
- **Conclusión:** turno sano y entero, sin picos y con la máquina más rápida desde el salto de lote.
- **Siguiente:**
  - El turno 22, desde el 8655 del respaldo `ludwig2-respaldo-a2`.
  - Siguen abiertas la parada por picos (de 5 a 10, decide Pipe) y el umbral de los picos (chat de diseño).
  - Se mira si el nivel del router de la MoE 0 sigue subiendo.
  - **La sesión 2 de la T1 ya es urgente.** A `ludwig2-shards-1` le quedan 1.22B tokens, unos 8 o 9 turnos: a dos turnos por día, se acaban el ~14 de diciembre. Si se acaban, el lector vuelve a empezar los mismos datos.

## 2026-12-11 · tronco4: turno 22, pasos 8655–8849, cortado por picos a las 7.76 h

- **Qué:** el turno 22 del `tronco4`. Lo cortó la parada por picos, ~3.1 h antes de su límite.
- **Dónde:** Kaggle 2×T4, cuenta 1, código `99951bf`. Siguió desde el 8655 del respaldo `ludwig2-respaldo-a2`, con el estado y el primer lote idénticos. Leerlo tardó 681 s.
- **Archivos:** `results/tronco/tronco4/turno22_cuenta-1.jsonl` y `.relevo.json`. Se restauraron de CRLF, y el usuario de Kaggle del dataset del respaldo queda como `<usuario>`.
- **Resultado:**
  - 194 pasos en 7.76 h, a 3,688 tokens/s, con pico de 13.35 GiB y sin saltos de FP16. El paso mediano tomó 141.3 s. El tronco queda en 2.639B tokens.
  - **La parada:** se saltaron cinco picos en 103 pasos, en los pasos 8746, 8749, 8795, 8835 y 8848. Quedaron a +0.36, +0.29, +0.26, +0.29 y +0.31 de la media, entre 4.7σ y 6.5σ; esta vez ninguno pasó el umbral por poco. Con el quinto, el turno guardó el 8849 y paró. Se perdieron ~79 pasos.
  - **El ritmo de picos no cambió:** desde el salto de lote se saltaron 13 de 1,219 pasos (turnos 18 a 22), ~1 de cada 100. La parada ya cortó tres turnos (16, 19 y 22), todos con el modelo sano.
  - **La norma del gradiente** promedió 0.104, con un máximo de 0.196 en el paso 8757.
  - **Val bpb:** 0.7700 en el paso 8655 (la evaluación al reanudar) y 0.7698 en el 8750. Por dominio en el 8750: inglés 1.0634, español 0.9552, Python 0.5666, JavaScript 0.4775 y matemática 0.7206.
    - **El español subió dos evaluaciones seguidas:** 0.9502 en el 8500, 0.9519 en el 8655 y 0.9552 en el 8750. Los otros cuatro dominios bajaron en el mismo tramo. Con tres puntos no alcanza para decir que es una tendencia; se mira en el turno 23.
  - **El balanceo:** el experto más cargado por paso tuvo media 1.38×; 5 de los 189 pasos entrenados pasaron de 2× (el mayor, 2.26×).
  - **Las capas en observación:** el aviso de las dos evaluaciones nombró a las MoE 0, 1 y 3.
    - **MoE 0:** su lse fue 4.28 y 4.35, y su z 18.70 y 19.22; sigue subiendo. Su experto más cargado tiene 1.22× y 1.19× en la validación, y el sesgo decide el 83% y el 84% de sus tokens.
    - **MoE 1:** rango de 0.52 en las dos evaluaciones (25.5× y 23.8× la brecha).
    - **MoE 3:** rango de 0.81 y 0.78 (53.9× y 49.0× la brecha). Su experto más cargado tiene 1.54× y 1.41× en la validación.
    - **MoE 15:** 1.90× y 1.75× en la validación, con la ventana de entrenamiento en 1.007×.
  - **Las muestras:**
    - La greedy tardó 21.6 s por evaluación y la muestreada, 23.3 s. El `rep4` fue 0.47 y 0.36 con greedy, y 0.17 y 0.12 muestreando.
    - **En el paso 8655:**
      - Las dos tandas dijeron Bogotá y Júpiter, y la muestreada cerró la del planeta con el token de fin.
      - El Fibonacci de la muestreada funciona, aunque empieza en 1; al de la greedy le falta el caso base del 1.
      - La muestreada le puso a un `isPalindrome` un comentario en chino, `// 测试代码` ("código de prueba"), justo antes de una función `test()`. En el tokenizador, 测试 y 代码 son un token cada uno.
    - **En el paso 8750:** la greedy dijo Júpiter y cerró con el token de fin; la muestreada dijo Neptuno. La capital solo salió en la muestreada (Bogotá).
  - **El relevo:** 3 subidas (8731, 8807 y 8849), cada una seguida de la purga del checkpoint que rotaba. El respaldo fue a `ludwig2-respaldo-b` (el 8849), y el candado se soltó al primer intento.
- **Conclusión:** el modelo sigue sano. La parada por picos volvió a cortar un turno sin que hubiera una inestabilidad.
- **Corrección de las entradas del 2026-12-05 (pendientes urgentes) y del turno 21:** decían que, si se acaban los shards, el lector vuelve a empezar los mismos datos. Es falso.
  - `train.py` para el turno en orden: guarda con el motivo `out_of_data`, registra la alarma `out_of_data` y avisa que hay que adjuntar los shards siguientes. El relevo sube y respalda ese checkpoint.
  - No se repite nada, pero el tronco queda parado hasta que se adjunte `ludwig2-shards-2`.
- **Preguntas abiertas:** siguen las del turno 19. La parada por picos, de 5 a 10, la decide Pipe; con 10, este turno habría seguido. El umbral de los picos es para el chat de diseño.
- **Siguiente:**
  - El turno 23, que ya corre desde el 8849 del respaldo `ludwig2-respaldo-b`.
  - La sesión 2 de la T1, que Pipe lanza hoy. A `ludwig2-shards-1` le quedan 1.12B tokens, unos 8 turnos enteros.
  - Se mira si el español sigue subiendo en la validación.

## 2026-12-12 · tronco4: turno 23, pasos 8849–9116

- **Qué:** el turno 23 del `tronco4`. Terminó por tiempo.
- **Dónde:** Kaggle 2×T4, cuenta 1, código `99951bf`. Siguió desde el 8849 del respaldo `ludwig2-respaldo-b`, con el estado y el primer lote idénticos. Leerlo tardó 196 s. Corrió al mismo tiempo que la sesión 2 de la T1, que es de CPU.
- **Archivos:** `results/tronco/tronco4/turno23_cuenta-1.jsonl` y `.relevo.json`. Se restauraron de CRLF, y el usuario de Kaggle del dataset del respaldo queda como `<usuario>`.
- **Resultado:**
  - 267 pasos en 10.92 h, a 3,604 tokens/s, con pico de 13.35 GiB y sin saltos de FP16. El paso mediano tomó 145.4 s. El tronco queda en 2.779B tokens.
  - **Picos de pérdida:** uno, en el paso 8887 (+0.40 sobre la media, 7.0σ).
  - **La norma del gradiente** promedió 0.104, con un máximo de 0.263 en el paso 8888, el siguiente al pico.
  - **Val bpb:** 0.7682 en el paso 8849 (la evaluación al reanudar) y 0.7657 en el 9000. Por dominio en el 9000: inglés 1.0610, español 0.9449, Python 0.5641, JavaScript 0.4748 y matemática 0.7184.
    - **El español volvió a bajar:** 0.9552 en el 8750, 0.9501 en el 8849 y 0.9449 en el 9000. La subida del turno 22 fue pasajera.
  - **El balanceo:** el experto más cargado por paso tuvo media 1.36×; 4 de los 266 pasos entrenados pasaron de 2×.
    - El mayor fue 3.15×, en el paso 9070, un paso aislado: sus vecinos quedaron entre 1.26× y 1.57×.
    - En el `tronco4` ya hubo pasos sueltos así, como 6.40× en el turno 10 y 4.44× en el 17. La parada por balanceo pide más de 3× en el 80% de 50 pasos.
  - **Las capas en observación:** el aviso de las dos evaluaciones nombró a las MoE 0, 1 y 3.
    - **MoE 0:** su lse fue 4.33 y 4.41, y su z 19.07 y 19.83; sigue subiendo. Su experto más cargado tiene 1.26× y 1.28× en la validación, y el sesgo decide el 84% de sus tokens.
    - **MoE 1:** rango de 0.47 y 0.51 (22.7× y 24.0× la brecha).
    - **MoE 3:** rango de 0.83 y 0.81 (53.5× y 51.6× la brecha). Su experto más cargado tiene 1.38× y 1.53× en la validación.
    - **MoE 15:** 1.77× y 1.85× en la validación, con la ventana de entrenamiento en 1.008×.
  - **Las muestras:**
    - La greedy tardó 34.1 s por evaluación y la muestreada, 35.7 s. El `rep4` fue 0.53 y 0.42 con greedy, y 0.13 y 0.10 muestreando.
    - **La capital:** en el paso 8849, las dos tandas dijeron Bogotá. En el 9000, la greedy empezó por Bogotá y después dijo que la capital era Medellín.
    - **El planeta** salió mal en las cuatro muestras: el Sol, un número, Mercurio y Plutón.
    - Los Fibonacci de la muestreada funcionan en las dos evaluaciones (`n < 2` y `n <= 1`, empezando en 1). A los de la greedy les falta el caso base del 1.
  - **El relevo:**
    - 4 subidas (8923, 8998, 9072 y 9116), cada una seguida de la purga del checkpoint que rotaba. El candado se soltó al primer intento.
    - El respaldo fue a `ludwig2-respaldo-a2` (el 9116) y tardó 646 s, más del triple que en los turnos 21 y 22 (155 y 204 s).
- **Conclusión:** turno sano y entero.
- **Siguiente:**
  - El turno 24, desde el 9116 del respaldo `ludwig2-respaldo-a2`, con `ludwig2-shards-1` y `ludwig2-shards-2` como entradas. Al arrancar tiene que tomar el manifiesto de 49 shards y dar el primer lote idéntico.
  - La sesión 2 de la T1 ya terminó; su entrada va cuando lleguen sus archivos.
  - A `ludwig2-shards-1` le quedan 0.98B tokens, unos 7 turnos; contando `ludwig2-shards-2`, 3.80B, unos 27.
  - Sigue abierta la parada por picos (de 5 a 10, decide Pipe).

## 2026-12-12 · T1, sesión 2: 21 shards más, 49 en total

- **Qué:** la sesión 2 de la T1 (`FASE = "construir"`), con el mismo `COMMIT` (`75cd3a0`) y `ludwig2-shards-1` como entrada. Su salida es el dataset `ludwig2-shards-2`.
- **Dónde:** Kaggle CPU (4 núcleos, 31 GB), con pyarrow 23.0.1. Duró 10.45 h y paró por el tope de horas (10.7 h), no por `SHARDS = 56`. Corrió al mismo tiempo que el turno 23 del tronco.
- **Archivos:**
  - `results/t1/sesion2_salida_kaggle.txt`: el log entero (216 líneas), del visor de Kaggle. Se enmascaró el usuario de Kaggle en la ruta de la línea 18.
  - `results/t1/build_386755d6/sesion2/`: `manifest.json`, `report_00049.json` y `muestras.txt`, en su propia carpeta para no pisar los de la sesión 1, que se llaman igual.
    - Llegaron copiados a mano, con CRLF y sin salto final, y se restauraron como los escribe el constructor. Cada JSON coincide byte a byte con lo que el constructor escribe para su contenido. Las muestras no se pueden comprobar así.
- **Resultado:**
  - **Siguió donde iba la sesión 1,** sin rehacer `prepare` ni la validación. El manifiesto es el de la sesión 1 con 21 shards más: los primeros 28 (nombre, tokens, sha256 y documentos) y los demás campos (build, receta, tokenizador, fuentes, validación y descontaminación) son idénticos.
  - 21 shards (00028–00048): 49 en total, 6,576,668,672 tokens (6.58B), y 6.8 GB de salida.
  - Las 29 fuentes quedaron en su peso, a 0.001 puntos o menos; la que más se aleja es DCLM. El reporte cuenta los 49 shards, no solo los de esta sesión.
  - **Más lenta que la sesión 1:** 29.79 min por shard, contra 22.25.
    - El primer shard tardó 65.0 min. Al seguir, cada una de las 29 fuentes vuelve a abrir el archivo por el que iba y avanza hasta su cursor. En los primeros 40 min el log muestra la bajada a 2.9–4.4 MB/s con la CPU en 13–17%: 8.0 GB bajados antes de que la CPU subiera.
    - Los otros 20 tardaron 26.5–33.1 min (mediana 27.8; 67–84K tokens/s), con la bajada en 1.1–2.2 MB/s y la CPU en 23–33%. La media de la sesión 1 (22.25 min) incluía además `prepare` y la validación.
    - El log no alcanza para saber si la diferencia fue la red o la CPU de esta máquina.
  - **TransWeb:** a las 7.8 h, dos timeouts seguidos al bajar `es_chunk26.jsonl` de `britllm/TransWeb-Edu-Spanish`. Los resolvió el reintento de `huggingface_hub` (a 1 s y a 2 s), y el shard 00043 tardó lo normal (27.9 min).
  - **Comparado con la sesión 1:**
    - OpenMathReasoning sigue descartando unas 20 trazas largas por cada una que entra: 714,555 contra 35,937 en esta sesión. Ya está anotado como pregunta abierta.
    - Sus documentos excluidos por estar en la validación pasan de 0 a 666. Es lo esperable: la validación son los primeros documentos del último archivo de cada fuente, el lector recorre los archivos en un orden barajado, y en esta sesión llegó a ese archivo.
  - **Las muestras:** 87, 3 por fuente, todas del shard 48, el más nuevo.
    - Las de StackExchange son de `dba.stackexchange.com`.
    - Las 3 de OpenMathReasoning traen `<think>`, y las 3 de OASST, `<|im_end|>`. La de Python que lleva FIM trae sus marcas.
    - Los encabezados (etiqueta MeCo, FIM, chat y URL) salen como en la sesión 1.
- **Conclusión:** la sesión sirve. El tronco tiene 49 de los 168 shards que necesita.
- **La cuenta de sesiones:** faltan 119 shards; a 21–28 por sesión, son 5 o 6 sesiones más.
- **Siguiente:**
  - La sesión 3 de la T1, con el mismo `COMMIT` y `ludwig2-shards-2` como entrada. Su salida va a un dataset nuevo, `ludwig2-shards-3`.
  - El turno 24 ya arrancó con este manifiesto (`shards: 49 en …ludwig2-shards-2/t1/manifest.json`). Su entrada va cuando lleguen sus archivos.

## 2026-12-12 · tronco4: turno 24, pasos 9116–9384, el primero con 49 shards

- **Qué:** el turno 24 del `tronco4`, el primero con `ludwig2-shards-2`. Terminó por tiempo.
- **Dónde:** Kaggle 2×T4, cuenta 1, código `99951bf`. Siguió desde el 9116 del respaldo `ludwig2-respaldo-a2`, con el estado y el primer lote idénticos. Leerlo tardó 681 s (196 s en el turno 23).
- **Archivos:** `results/tronco/tronco4/turno24_cuenta-1.jsonl` y `.relevo.json`. Se restauraron de CRLF, y el usuario de Kaggle del dataset del respaldo queda como `<usuario>`.
- **Los datos:** el turno tomó el manifiesto de 49 shards (build `386755d60af32507`, 6,576,668,672 tokens) y empezó en el token 2,779,250,688, donde terminó el turno 23. Que el primer lote saliera idéntico era lo esperado: ese lote está en el shard 20, y los primeros 28 shards son los mismos en los dos manifiestos.
- **Resultado:**
  - 268 pasos en 10.77 h, a 3,663 tokens/s, con pico de 13.35 GiB y sin saltos de FP16. El paso mediano tomó 144.4 s. El tronco queda en 2.920B tokens.
  - **Picos de pérdida:** cuatro, en los pasos 9171 (+0.28 sobre la media, 5.4σ), 9190 (+0.50, 9.4σ), 9216 (+0.26, 4.9σ) y 9377 (+0.22, 4.0σ).
    - Los tres primeros cayeron en 45 pasos. La parada pide 5 en 200 pasos, y llegaron a 3.
  - **La norma del gradiente** promedió 0.105. Su máximo fue 0.784 en el paso 9357, sin pico de pérdida (CE 2.363); el paso anterior tuvo 0.352 y el siguiente, 0.097. Es el máximo más alto desde el turno 15 (1.021).
  - **Val bpb:** 0.7640 en el paso 9116 (la evaluación al reanudar) y 0.7630 en el 9250. Por dominio en el 9250: inglés 1.0590, español 0.9400, Python 0.5624, JavaScript 0.4740 y matemática 0.7148. Los cinco bajaron desde el 9000.
    - **El español sigue bajando:** 0.9449 en el 9000, 0.9421 en el 9116 y 0.9400 en el 9250.
  - **El balanceo:** el experto más cargado por paso tuvo media 1.34×; ninguno de los 264 pasos entrenados pasó de 2× (el máximo fue 1.99×).
  - **Las capas en observación:** el aviso del 9116 nombró a las MoE 0, 1 y 3, y el del 9250, a las MoE 0, 2 y 3.
    - **MoE 0:** su lse fue 4.41 y 4.63, y su z 19.77 y 21.81; sigue subiendo. Su experto más cargado tiene 1.31× y 1.20× en la validación, y el sesgo decide el 81% y el 82% de sus tokens.
    - **MoE 1:** rango de 0.44 y 0.41 (20.9× y 19.9× la brecha). Bajó, y en el 9250 salió del aviso.
    - **MoE 2:** volvió al aviso en el 9250, como en los pasos 5750, 7750 y 8120. Su rango fue 0.34 y 0.45 (16.4× y 20.8× la brecha), su experto más cargado tiene 1.46× y 1.59× en la validación, y el sesgo decide el 57% y el 63% de sus tokens.
    - **MoE 3:** rango de 0.80 y 0.82 (48.8× y 50.1× la brecha). Su experto más cargado tiene 1.43× y 1.51× en la validación.
    - **MoE 15:** 1.91× en las dos validaciones (1.77× y 1.85× en el turno 23), con la ventana de entrenamiento en 1.005× en el 9250.
  - **Las muestras:**
    - La greedy tardó 21.4 y 21.8 s por evaluación, y la muestreada, 23.0 y 23.8 s (34.1 y 35.7 s en el turno 23). El `rep4` fue 0.22 y 0.39 con greedy, y 0.10 y 0.10 muestreando.
    - **La capital:** en el 9116, la greedy dijo Medellín y después Bogotá, y la muestreada, Bogotá. En el 9250 dijeron Medellín (greedy) y Manizales (muestreada).
    - **El planeta:** Júpiter en tres de las cuatro muestras, con datos inventados; la muestreada del 9250 dijo Venus. En el turno 23 había salido mal en las cuatro.
    - **Fibonacci:** solo funciona la greedy del 9250, con los casos base 0 y 1. A las otras tres les falta el caso base del 1, y la muestreada del 9116 suma `fibonacci(n - 1)` dos veces.
  - **El relevo:**
    - 4 subidas (9191, 9267, 9343 y 9384), cada una seguida de la purga del checkpoint que rotaba.
    - El respaldo fue a `ludwig2-respaldo-b` (el 9384) y tardó 182 s, de vuelta a lo normal (646 s en el turno 23).
    - **La entrega del candado volvió a fallar después del aplastado** (`Conflict: … moved from ccb7e385`). Ya son 5 de los últimos 8 turnos (17, 18, 20, 21 y 24). Si el reintento del notebook no lo soltó, el candado vence solo 2 h después de su última renovación: a más tardar el 2026-12-12 a las 18:28 UTC.
- **Conclusión:** turno sano y entero, el primero con los shards de la sesión 2 de la T1.
- **Siguiente:**
  - El turno 25, desde el 9384 del respaldo `ludwig2-respaldo-b`, con `ludwig2-shards-1` y `ludwig2-shards-2` como entradas.
  - A `ludwig2-shards-1` le quedan 0.84B tokens, unos 6 turnos; contando `ludwig2-shards-2`, 3.66B, unos 26.
  - La sesión 3 de la T1, con `ludwig2-shards-2` como entrada.
  - Sigue abierta la parada por picos (de 5 a 10, decide Pipe). Este turno llegó a 3 de 5.

## 2026-12-12 · tronco4: turno 25, pasos 9384–9651

- **Qué:** el turno 25 del `tronco4`. Terminó por tiempo.
- **Dónde:** Kaggle 2×T4, cuenta 1, código `99951bf`. Siguió desde el 9384 del respaldo `ludwig2-respaldo-b`, con el manifiesto de 49 shards y el estado y el primer lote idénticos. Leerlo tardó 631 s.
- **Archivos:** `results/tronco/tronco4/turno25_cuenta-1.jsonl` y `.relevo.json`. Se restauraron de CRLF, y el usuario de Kaggle del dataset del respaldo queda como `<usuario>`.
- **Resultado:**
  - 267 pasos en 10.79 h, a 3,642 tokens/s, con pico de 13.35 GiB. El paso mediano tomó 143.9 s. El tronco queda en 3.060B tokens.
  - **Un salto de FP16,** en el paso 9473: la escala había subido a 1,048,576 en el 9452 y volvió a 524,288. Es el ajuste normal de la escala.
  - **Picos de pérdida:** tres, en los pasos 9458 (+0.27 sobre la media, 5.2σ), 9575 (+0.25, 4.6σ) y 9631 (+0.27, 4.8σ).
    - Los tres cayeron en 173 pasos, dentro de la misma ventana: el turno terminó con 3 de los 5 que lo cortan.
  - **La norma del gradiente** promedió 0.102, con un máximo de 0.161 en el paso 9562.
  - **Val bpb:** 0.7617 en el paso 9384 (la evaluación al reanudar) y 0.7591 en el 9500. Por dominio en el 9500: inglés 1.0475, español 0.9398, Python 0.5602, JavaScript 0.4714 y matemática 0.7124.
    - **El español se quedó quieto:** 0.9400 en el 9250, 0.9398 en el 9384 y 0.9398 en el 9500. El inglés, en cambio, bajó de 1.0590 a 1.0475.
  - **El balanceo:** el experto más cargado por paso tuvo media 1.37×; 4 de los 264 pasos entrenados pasaron de 2×. El mayor fue 2.64×, en el paso 9562, el de la norma del gradiente más alta.
  - **Las capas en observación:** el aviso del 9384 nombró a las MoE 0 y 3, y el del 9500, a las MoE 0, 2 y 3.
    - **MoE 0 se frenó:** su lse fue 4.62 y 4.64 (4.63 en el 9250), y su z 21.67 y 21.94 (21.81 en el 9250). En el turno 24 había subido de 19.77 a 21.81. Su experto más cargado tiene 1.20× y 1.21× en la validación, y el sesgo decide el 83% y el 85% de sus tokens.
    - **MoE 1:** rango de 0.38 y 0.40 (17.5× y 18.9× la brecha). Ya no sale en el aviso.
    - **MoE 2:** rango de 0.38 y 0.50 (17.5× y 21.0× la brecha); entró al aviso en el 9500, como en el 9250. Su experto más cargado tiene 1.58× y 1.55× en la validación, y el sesgo decide el 60% y el 67% de sus tokens.
    - **MoE 3:** rango de 0.79 y 0.82 (48.1× y 49.3× la brecha). Su experto más cargado tiene 1.52× y 1.45× en la validación.
    - **MoE 15:** 1.91× y 1.80× en la validación, con la ventana de entrenamiento en 1.008× en el 9500.
  - **Las muestras:**
    - La greedy tardó 21.4 y 22.7 s por evaluación, y la muestreada, 23.0 y 24.5 s. El `rep4` fue 0.47 y 0.44 con greedy, y 0.21 y 0.09 muestreando.
    - **La capital:** ninguna dijo Bogotá. Tres no nombraron ciudad, y la muestreada del 9500 dijo Medellín.
    - **El planeta:** Júpiter en las cuatro, aunque las greedy repiten la frase y la muestreada del 9500 se contradice (lo pone después de Saturno).
    - **Fibonacci:** ninguna funciona. Las greedy solo tienen el caso base del 0; la muestreada del 9384 multiplica (`n * fibonacci(n - 1)`) y la del 9500 devuelve 0 para `n <= 1`.
  - **El relevo:**
    - 4 subidas (9459, 9534, 9609 y 9651), cada una seguida de la purga del checkpoint que rotaba.
    - El respaldo fue a `ludwig2-respaldo-a2` (el 9651) y tardó 216 s. El candado se soltó al primer intento.
    - Este turno tomó el candado a las 16:52 UTC, 24 min después de que el turno 24 no pudiera soltarlo y antes de que venciera. Lo soltó el reintento del notebook.
- **Conclusión:** turno sano y entero.
- **Siguiente:**
  - El turno 26, desde el 9651 del respaldo `ludwig2-respaldo-a2`, con `ludwig2-shards-1` y `ludwig2-shards-2` como entradas.
  - A `ludwig2-shards-1` le quedan 0.70B tokens, unos 5 turnos; contando `ludwig2-shards-2`, 3.52B, unos 25.
  - La sesión 3 de la T1, con `ludwig2-shards-2` como entrada.
  - Sigue abierta la parada por picos (de 5 a 10, decide Pipe). Este turno también llegó a 3 de 5.

## 2026-12-13 · tronco4: turno 26, pasos 9651–9907

- **Qué:** el turno 26 del `tronco4`. Terminó por tiempo.
- **Dónde:** Kaggle 2×T4, cuenta 1, código `99951bf`. Siguió desde el 9651 del respaldo `ludwig2-respaldo-a2`, con el estado y el primer lote idénticos. Leerlo tardó 701 s.
- **Archivos:** `results/tronco/tronco4/turno26_cuenta-1.jsonl` y `.relevo.json`. Se restauraron de CRLF, y el usuario de Kaggle del dataset del respaldo queda como `<usuario>`.
- **Resultado:**
  - 256 pasos en 10.76 h, a 3,505 tokens/s, con pico de 13.35 GiB y sin saltos de FP16. El tronco queda en 3.194B tokens.
    - El paso mediano tomó 149.6 s, contra 144.4 y 143.9 s en los turnos 24 y 25: la máquina fue más lenta.
  - **Picos de pérdida:** uno, en el 9651, el primer paso del turno (+0.43 sobre la media, 7.4σ).
  - **La norma del gradiente** promedió 0.106, con un máximo de 0.234 en el paso 9759.
  - **Val bpb:** 0.7584 en el paso 9651 (la evaluación al reanudar) y 0.7583 en el 9750: casi no se movió. Por dominio en el 9750: inglés 1.0461, español 0.9418, Python 0.5591, JavaScript 0.4698 y matemática 0.7101.
    - **El español no baja desde el 9250:** 0.9400, 0.9398, 0.9398, 0.9402 y 0.9418. En ese mismo tramo, el inglés bajó de 1.0590 a 1.0461.
    - En el turno 22 pasó algo parecido (0.9502 en el 8500 y 0.9552 en el 8750) y fue pasajero. Se vigila.
  - **El balanceo:** el experto más cargado por paso tuvo media 1.38×; 5 de los 255 pasos entrenados pasaron de 2×. El mayor fue 2.81×, en el paso 9755.
  - **Las capas en observación:** los dos avisos nombraron a las MoE 0 y 3.
    - **MoE 0:** su lse fue 4.87 y 4.75, y su z 24.11 y 23.02. El sesgo decide el 85% y el 86% de sus tokens, y su experto más cargado tiene 1.38× y 1.26× en la validación.
      - **Corrección:** la entrada del turno 25 dijo que la MoE 0 se había frenado. No era así. Entre el 9500 y el 9651, al final de ese turno, su z subió de 21.94 a 24.11 y su lse, de 4.64 a 4.87. En el 9750 bajaron un poco.
    - **MoE 1:** rango de 0.23 y 0.31 (12.6× y 14.7× la brecha); sigue bajando (17.5× y 18.9× en el turno 25).
    - **MoE 2:** rango de 0.35 y 0.37 (17.0× y 17.4× la brecha); no salió en el aviso. Su experto más cargado tiene 1.62× y 1.54× en la validación.
    - **MoE 3:** rango de 0.74 y 0.84 (44.4× y 51.1× la brecha). Su experto más cargado tiene 1.50× y 1.47× en la validación.
    - **MoE 15:** 1.90× y 1.75× en la validación, con la ventana de entrenamiento en 1.007× en el 9750.
  - **Las muestras:**
    - La greedy tardó 21.4 s en las dos evaluaciones, y la muestreada, 23.1 y 23.2 s. El `rep4` fue 0.37 y 0.38 con greedy, y 0.16 y 0.15 muestreando.
    - **La capital:** Bogotá en dos de las cuatro, la muestreada del 9651 y la greedy del 9750. La muestreada del 9750 dijo Medellín, y la greedy del 9651 no nombró ciudad.
    - **El planeta:** Júpiter en las dos greedy. Las muestreadas dijeron Urano (y después Plutón, Tritón y Eris) y Neptuno.
    - **Fibonacci:** funcionan las dos muestreadas, la del 9651 empezando en 1. La greedy del 9651 enumera casos (`n == 2: return 2`, `n == 3: return 3`…), y la del 9750 devuelve 0 para `n <= 1`.
  - **El relevo:**
    - 4 subidas (9723, 9795, 9868 y 9907), cada una seguida de la purga del checkpoint que rotaba.
    - El respaldo fue a `ludwig2-respaldo-b` (el 9907) y tardó 229 s.
    - **La entrega del candado volvió a fallar después del aplastado** (`Conflict: … moved from e2e2e7a4`). Ya son 6 de los últimos 10 turnos (17, 18, 20, 21, 24 y 26). Si el reintento del notebook no lo soltó, el candado vence solo 2 h después de su última renovación: a más tardar el 2026-12-13 a las 20:03 UTC.
- **Conclusión:** turno sano y entero. Queda por vigilar el español, que lleva cinco evaluaciones sin bajar, y la MoE 0.
- **Siguiente:**
  - El turno 27, desde el 9907 del respaldo `ludwig2-respaldo-b`, con `ludwig2-shards-1` y `ludwig2-shards-2` como entradas.
  - A `ludwig2-shards-1` le quedan 0.56B tokens, unos 4 turnos; contando `ludwig2-shards-2`, 3.38B, unos 25.
  - La sesión 3 de la T1, con `ludwig2-shards-2` como entrada.
  - Sigue abierta la parada por picos (de 5 a 10, decide Pipe).

## 2026-12-14 · tronco4: turno 27, pasos 9907–10175

- **Qué:** el turno 27 del `tronco4`. Terminó por tiempo, y el tronco pasó el paso 10,000.
- **Dónde:** Kaggle 2×T4, cuenta 1, código `99951bf`. Siguió desde el 9907 del respaldo `ludwig2-respaldo-b`, con el estado y el primer lote idénticos. Leerlo tardó 1,084 s, contra 196–737 s en los nueve turnos anteriores.
- **Archivos:** `results/tronco/tronco4/turno27_cuenta-1.jsonl` y `.relevo.json`. Se restauraron de CRLF, y el usuario de Kaggle del dataset del respaldo queda como `<usuario>`.
- **Resultado:**
  - 268 pasos en 10.67 h, a 3,697 tokens/s, con pico de 13.35 GiB y sin saltos de FP16. El paso mediano tomó 141.8 s. El tronco queda en 3.334B tokens.
  - **Picos de pérdida:** tres, en los pasos 10003 (+0.43 sobre la media, 6.4σ), 10039 (+0.33, 4.7σ) y 10088 (+0.30, 4.6σ). Cayeron en 85 pasos: otra vez 3 de los 5 que cortan un turno.
  - **La norma del gradiente** promedió 0.103, con un máximo de 0.246 en el paso 10030.
  - **Val bpb:** 0.7560 en el paso 9907 (la evaluación al reanudar) y 0.7565 en el 10000. Por dominio en el 10000: inglés 1.0452, español 0.9379, Python 0.5562, JavaScript 0.4689 y matemática 0.7102.
    - **El español volvió a bajar:** 0.9418 en el 9750, 0.9328 en el 9907 y 0.9379 en el 10000. Las cinco evaluaciones sin bajar fueron pasajeras, como en el turno 22.
  - **El balanceo:** el experto más cargado por paso tuvo media 1.36×; 3 de los 265 pasos entrenados pasaron de 2×. El mayor fue 2.32×, en el paso 9971.
  - **Las capas en observación:** los dos avisos nombraron a las MoE 0 y 3.
    - **MoE 0: el nivel de su router sigue subiendo.** Su lse fue 4.91 y 5.02, y su z 24.59 y 25.70, los más altos del `tronco4`. Sube sin pausa desde el paso ~4700, cuando eran 1.97 y 4.22. El sesgo decide el 82% y el 83% de sus tokens, y su experto más cargado tiene 1.19× y 1.37× en la validación.
    - **MoE 1:** rango de 0.31 y 0.27 (14.0× y 12.9× la brecha).
    - **MoE 2:** rango de 0.42 y 0.44 (19.3× y 18.5× la brecha); no salió en el aviso. Su experto más cargado tiene 1.47× y 1.50× en la validación.
    - **MoE 3:** rango de 0.79 y 0.80 (48.8× y 49.5× la brecha). Su experto más cargado tiene 1.49× y 1.47× en la validación.
    - **MoE 15:** 1.88× y 1.79× en la validación, con la ventana de entrenamiento en 1.007× en el 10000.
  - **Las muestras:**
    - La greedy tardó 21.3 s en las dos evaluaciones, y la muestreada, 22.8 s. El `rep4` fue 0.38 y 0.28 con greedy, y 0.16 y 0.05 muestreando.
    - **La capital:** Bogotá en tres de las cuatro, aunque con datos inventados (la greedy del 10000 le da playas). La muestreada del 10000 dijo Cartagena.
    - **El planeta:** Júpiter en las dos del 9907, que después se contradicen (la greedy lo pone detrás de Saturno y de Neptuno). En el 10000 dijeron la Tierra (greedy) y Próxima b (muestreada).
    - **Fibonacci:** funcionan tres de las cuatro, la muestreada del 9907 con `n < 2: return n` y las dos greedy empezando en 1. La muestreada del 10000 lanza un error para `n < 2` y enumera casos.
  - **El relevo:**
    - 4 subidas (9983, 10059, 10136 y 10175), cada una seguida de la purga del checkpoint que rotaba.
    - El respaldo fue a `ludwig2-respaldo-a2` (el 10175) y tardó 228 s. El candado se soltó al primer intento.
    - Este turno tomó el candado el 13 a las 18:18 UTC, 15 min después de que el turno 26 no pudiera soltarlo y antes de que venciera. Otra vez lo soltó el reintento del notebook.
- **Pregunta abierta para el chat de diseño:** el nivel del router de la MoE 0 sube sin pausa desde el paso ~4700 (lse de 1.97 a 5.02, z de 4.22 a 25.70), mientras el sesgo decide el 81–86% de sus tokens. El piso de la P33/P34 actúa sobre un nivel que baja, no sobre uno que sube. ¿Es inofensivo mientras la pérdida y el balanceo sigan bien, o hay que hacer algo? Decide Pipe con el chat de diseño.
- **Conclusión:** turno sano y entero.
- **Siguiente:**
  - El turno 28, desde el 10175 del respaldo `ludwig2-respaldo-a2`, con `ludwig2-shards-1` y `ludwig2-shards-2` como entradas.
  - A `ludwig2-shards-1` le quedan 0.42B tokens, unos 3 turnos; contando `ludwig2-shards-2`, 3.24B, unos 23.
  - La sesión 3 de la T1, con `ludwig2-shards-2` como entrada.
  - Siguen abiertas la parada por picos (de 5 a 10) y la pregunta de la MoE 0.

## 2026-12-14 · La parada por picos sube a 10 (P42), y la MoE 0 queda vigilada

- **Qué:** Pipe le llevó al chat de diseño el estado del `tronco4` en el turno 27, con dos preguntas: subir la parada por picos de 5 a 10, y el nivel del router de la MoE 0. Con la respuesta, Pipe decidió subir la parada a 10 lotes saltados en 200 pasos (P42, `spike_stop` 10 en `configs/tronco_v4.json`). La MoE 0 no cambia: queda vigilada, con umbrales para avisar.
- **Dónde:** en el PC, sin GPU. El chat de diseño midió sobre los `.jsonl` y `.relevo.json` de `results/tronco/tronco4/` con tres scripts, que quedan con su salida en `results/tronco/tronco4/analisis_paso10175/`. `t4_picos.py` y `t4_moe0.py` se volvieron a correr en el PC, y su salida salió idéntica byte a byte. `moe0_nivel.py` es un modelo de una capa del router, no una medición, y no se volvió a correr.
- **La parada por picos (P42):**
  - **Por qué:** con 5, otros tres turnos sanos se cortaron por picos después de la P40: el 16 a las 5.38 h, el 19 a las 9.71 h y el 22 a las 7.76 h. De los turnos 12 al 27 (pasos 4918 a 10174) se saltaron 54 pasos, 1.03 por cada 100, y nunca dos seguidos: como mucho 2 en 10 pasos, 4 en 100 y 6 en 200. A ese ritmo, el azar junta 5 o más en un turno de 268 pasos el 14.5% de las veces, y 10 o más, el 0.058% (`t4_picos.txt`).
  - **Lo que no cambia:** se saltan los mismos lotes, los que pasan de la media + 4σ de los últimos 200 pasos, así que la corrida es la misma. Si el modelo se rompe de verdad, se saltan todos los pasos siguientes, y la parada llega 10 pasos después en vez de 5: unos 24 min en vez de 12.
  - **Lo que se descartó:** 5 en 100 pasos. `--spike-window` es también la historia que da la media y la σ, así que con 100 se saltarían otros lotes.
  - **Lo que cambia en la práctica:** un `stopped_spikes` ya no se espera por azar. Si aparece, se lee el log antes de lanzar el turno siguiente. Si los saltos van seguidos, se rompió el modelo o los datos. Si van sueltos, subió el ritmo de picos, y la regla se revisa si pasa de ~3 por cada 100 pasos.
  - **Dónde:** el commit `d7043ab` cambia la receta, `DECISIONS.md` (la fila P42 y los avisos de las filas P7 y P40) y `DISENO.md`. El código de `train.py` es el de la P41. Se comprobó en el PC que `train.py` lee la receta con `spike_stop` 10 y la ventana de 200. El notebook del tronco usa `d7043ab` como `COMMIT` desde el primer turno que se importe después de este cambio, y al reanudar, `changed_args` va a mostrar `spike_stop` [5, 10].
- **La MoE 0 (la pregunta abierta del turno 27):**
  - **Lo que sube** es el nivel común de los logits de la capa, no las diferencias entre expertos. El sesgo solo compara expertos, así que no lo frena, y a quién elige el router no cambia con el nivel. Lo que cambia son los gates: la MoE 0 ya casi promedia a sus 4 expertos en vez de ponderarlos (`moe0_nivel.txt`).
  - **Nada lo frena:** el piso de la P33/P34 actúa por debajo de 1.5, `router_z` vale 0, la P35 deja libre el nivel a propósito, y las filas del router van por AdamW, con un lr constante de 0.0005. El lse subió 0.63 por cada 1,000 pasos entre el 6000 y el 8000, y 0.51 entre el 8000 y el 10000 (`t4_moe0.txt`).
  - **El límite es numérico:** justo debajo de 1.0, dos números FP32 vecinos distan 6e-8. En el modelo de la capa, el top-k empieza a elegir entre scores idénticos desde lse ~13 (0.5% de los tokens), y el balanceo se rompe entre 18 y 20 (el más cargado, 2.69× en 20). Si la subida sigue a 0.5–0.6 por cada 1,000 pasos, el lse llegaría a 8 hacia el paso ~15,000–16,000 y a 13 hacia el ~23,300–26,000. El tronco termina en el 46,800.
  - **Hoy no se cambia nada:** la pérdida baja y el balanceo de la capa está bien.
  - **En cada entrada de turno:** el lse de la MoE 0, su brecha (`router_margin[0]`) y cuánto subió el lse en los últimos 2,000 pasos. Desde el paso 4708, entre dos evaluaciones seguidas, el lse llegó a saltar 0.43, así que la subida se mide en tramos largos.
  - **Se le avisa al chat de diseño con lo primero que pase de esto:**
    1. `router_lse[0]` llega a 8, o `router_margin[0]` baja de 0.001. En el paso 10000 valían 5.02 y 0.0118.
    2. El experto más cargado de la MoE 0 pasa de 2.0× en la validación.
    3. Otra capa pasa de lse 3.0. En el paso 10000, la más alta era la MoE 22, con 2.39.
    4. El lse de la MoE 0 sube más de 2.5 en 2,000 pasos. Del 8000 al 10000 subió 1.2, y lo más que había subido en ~2,000 pasos era 1.6, del 5500 al 7590.
  - **Si sube menos de 0.4 en 2,000 pasos,** se está frenando sola: se anota y se sigue mirando.
  - **La línea dura:** el freno tiene que estar en la corrida antes de que `router_margin[0]` baje de 1e-4 (lse ~10).
  - **El freno sería la P43,** si hace falta: un techo espejo del piso de la P33, `router_ceiling × relu(lse.mean() − router_ceiling_lse)²` por capa, por ejemplo con el techo en 8 y el peso del piso (0.01). Vale cero mientras la capa esté debajo. Antes de entrar al tronco necesita el laboratorio de CPU y las pruebas de siempre, y conviene tenerlo probado antes del paso ~14,000. Todavía no está decidido.
  - **Un efecto lateral:** `z_router` es la media de la z de las 23 capas. Cuando la z de la MoE 0 pase de 34.5 (lse ~5.9, en unos 1,500 pasos), ella sola mantendrá la media sobre 1.5, y `z_router_below_alarm` ya no podrá saltar. No se cambia nada: la línea `[eval] router: … lowest in MoE layer` sigue mostrando si alguna capa se hunde.
- **El candado:** no se toca. `release_failed` salió en 13 de los 27 turnos, siempre con el mismo `Conflict … moved from` justo después del aplastado, y el reintento del notebook ya lo resuelve. Si un día se cambia, sería un reintento dentro de `Session.run`, con la misma guarda que el notebook.
- **Conclusión:** la parada por picos sube a 10 desde el próximo turno que se importe. La MoE 0 sube sin dañar nada todavía, y queda vigilada con umbrales.
- **Siguiente:**
  - El primer turno con `d7043ab`: su fila `resume` tiene que traer `spike_stop` [5, 10] en `changed_args`, y nada más.
  - En cada turno, la MoE 0 contra los umbrales.
  - La prueba del techo (P43) en el laboratorio de CPU, cuando Pipe se la pida al chat de diseño.

## 2026-12-14 · tronco4: turno 28, pasos 10175–10450

- **Qué:** el turno 28 del `tronco4`. Terminó por tiempo.
- **Dónde:** Kaggle 2×T4, cuenta 1, código `99951bf`. Arrancó antes de la P42, así que todavía paraba con 5 picos. Siguió desde el 10175 del respaldo `ludwig2-respaldo-a2`, con el estado y el primer lote idénticos y sin `changed_args`. Leerlo tardó 1,124 s, la segunda lectura más lenta del `tronco4` después de la del turno 4 (1,279 s); la del turno 27 tardó 1,084 s.
- **Archivos:** `results/tronco/tronco4/turno28_cuenta-1.jsonl` y `.relevo.json`. Se restauraron de CRLF, y el usuario de Kaggle del dataset del respaldo queda como `<usuario>`.
- **Resultado:**
  - 275 pasos en 10.67 h, a 3,796 tokens/s, con pico de 13.35 GiB y sin saltos de FP16. El paso mediano tomó 138.1 s. El tronco queda en 3.479B tokens.
  - **Picos de pérdida:** uno, en el paso 10308 (+0.29 sobre la media, 5.7σ).
  - **La norma del gradiente** promedió 0.101, con un máximo de 0.238 en el paso 10304.
  - **Val bpb:** 0.7540 en el paso 10175 (la evaluación al reanudar) y 0.7531 en el 10250. Por dominio en el 10250: inglés 1.0424, español 0.9292, Python 0.5557, JavaScript 0.4679 y matemática 0.7066.
    - **El español sigue bajando:** 0.9379 en el 10000, 0.9323 en el 10175 y 0.9292 en el 10250.
  - **El balanceo:** el experto más cargado por paso tuvo media 1.35×; 1 de los 274 pasos entrenados pasó de 2× (2.16×, en el paso 10424).
  - **Las capas en observación:** el aviso del 10175 nombró a la MoE 3, y el del 10250, a las MoE 0 y 3.
    - **MoE 0, contra los umbrales del 14 de diciembre:** su lse fue 4.92 y 5.09, su brecha (`router_margin[0]`) 0.0124 y 0.0102, y su z 24.71 y 26.42. Del paso 8250 al 10250, el lse subió 0.95. Su experto más cargado tiene 1.16× y 1.29× en la validación, y la capa de lse más alto después de ella es la MoE 22, con 2.37 y 2.38. No cruza ningún umbral, y tampoco se está frenando sola (eso sería subir menos de 0.4).
    - **MoE 1:** rango de 0.36 y 0.26 (18.0× y 12.4× la brecha).
    - **MoE 2:** rango de 0.46 y 0.40 (19.7× y 17.7× la brecha). Su experto más cargado tiene 1.55× y 1.49× en la validación.
    - **MoE 3:** rango de 0.79 y 0.81 (45.5× y 47.3× la brecha). Su experto más cargado tiene 1.50× y 1.38× en la validación.
    - **MoE 15:** 1.71× y 1.79× en la validación, con la ventana de entrenamiento en 1.008× en el 10250.
  - **Las muestras:**
    - La greedy tardó 21.4 y 21.3 s, y la muestreada, 23.2 y 23.0 s. El `rep4` fue 0.36 en las dos greedy, y 0.12 y 0.10 muestreando.
    - **La capital:** Bogotá en tres de las cuatro, aunque dos le inventan datos (la greedy del 10175 la hace capital de Antioquia). La muestreada del 10175 dijo Cali.
    - **El planeta:** Júpiter en las dos greedy. La muestreada del 10175 dice primero Saturno y después Júpiter; la del 10250, Marte.
    - **Fibonacci:** funcionan dos de las cuatro, la muestreada del 10250 con `n < 2: return n` y la greedy del 10250 empezando en 1. La muestreada del 10175 devuelve 2 para `n = 2`, y la greedy del 10175 enumera casos.
    - **El tren:** las dos del 10250 dan 60 km/h y terminan ahí. No es nuevo (las dos del 9250 también lo resolvieron), y va y viene.
  - **El relevo:**
    - 4 subidas (10252, 10331, 10410 y 10450), cada una seguida de la purga del checkpoint que rotaba.
    - El respaldo fue a `ludwig2-respaldo-b` (el 10450) y tardó 225 s. El candado se soltó al primer intento.
- **Conclusión:** turno sano y entero. La MoE 0 sigue subiendo, lejos de los umbrales.
- **Siguiente:**
  - El turno 29, desde el 10450 del respaldo `ludwig2-respaldo-b`, con `ludwig2-shards-1` y `ludwig2-shards-2` como entradas. Es el primero con el código `d7043ab` (P42): al reanudar, `changed_args` tiene que mostrar `spike_stop` [5, 10].
  - A `ludwig2-shards-1` le quedan 0.28B tokens, unos 2 turnos; contando `ludwig2-shards-2`, 3.10B, unos 21.
  - La sesión 3 de la T1, con `ludwig2-shards-2` como entrada.

## 2026-12-15 · tronco4: turno 29, pasos 10450–10705, el primero con la P42

- **Qué:** el turno 29 del `tronco4`, el primero con la parada por picos en 10. Terminó por tiempo.
- **Dónde:** Kaggle 2×T4, cuenta 1, código `d7043ab`. Siguió desde el 10450 del respaldo `ludwig2-respaldo-b`, con el estado y el primer lote idénticos. `changed_args` trae solo `spike_stop` [5, 10], como se esperaba. Leer el checkpoint tardó 219 s.
- **Archivos:** `results/tronco/tronco4/turno29_cuenta-1.jsonl` y `.relevo.json`. Se restauraron de CRLF, y el usuario de Kaggle del dataset del respaldo queda como `<usuario>`.
- **Resultado:**
  - 255 pasos en 10.90 h, a 3,444 tokens/s, con pico de 13.35 GiB y sin saltos de FP16. El paso mediano tomó 152.2 s. Es el turno más lento desde el lote doble (los turnos 18 a 28 fueron a 3,505–3,796 tokens/s). El tronco queda en 3.612B tokens.
  - **La escala de FP16** se duplicó a 1,048,576 en el paso 10480. La vez anterior fue en el 9452: a los 21 pasos hubo un salto de FP16 y volvió a la mitad. Esta vez lleva 225 pasos sin saltos.
  - **Picos de pérdida:** dos, en los pasos 10509 (+0.26 sobre la media, 4.4σ) y 10529 (+0.34, 5.6σ).
  - **La norma del gradiente** promedió 0.102, con un máximo de 0.213 en el paso 10663.
  - **Val bpb:** 0.7522 en el paso 10450 (la evaluación al reanudar) y 0.7520 en el 10500. Por dominio en el 10500: inglés 1.0413, español 0.9263, Python 0.5563, JavaScript 0.4659 y matemática 0.7068.
  - **La CE de entrenamiento subió después de la última evaluación:** la media de los pasos 10400–10449 fue 2.28, y la de los 10650–10699, 2.34. Es una ola como otras del tronco: del 9400 al 9700 subió de 2.32 a 2.38 y después bajó, mientras la validación pasaba de 0.7617 (9384) a 0.7583 (9750). Las evaluaciones del turno 30 dicen si esta vez es igual.
  - **El balanceo:** el experto más cargado por paso tuvo media 1.36×; 4 de los 253 pasos entrenados pasaron de 2×. El mayor fue 2.31×, en el paso 10459.
  - **Las capas en observación:** los dos avisos nombraron a las MoE 0 y 3.
    - **MoE 0, contra los umbrales del 14 de diciembre:** su lse fue 5.08 y 5.16, su brecha (`router_margin[0]`) 0.0102 y 0.0099, y su z 26.35 y 27.22. El sesgo decide el 83% y el 81% de sus tokens. Del paso 8500 al 10500, el lse subió 0.88; las dos medidas anteriores fueron 1.23 (del 8000 al 10000) y 0.95 (del 8250 al 10250). Su experto más cargado tiene 1.28× y 1.25× en la validación, y la capa de lse más alto después de ella es la MoE 22, con 2.37 en las dos. No cruza ningún umbral. La subida va a menos, pero todavía no baja del 0.4 que diría que se frena sola.
    - **MoE 1:** rango de 0.26 y 0.19 (13.1× y 9.2× la brecha).
    - **MoE 2:** rango de 0.39 en las dos (17.2× y 18.9× la brecha). Su experto más cargado tiene 1.45× y 1.65× en la validación.
    - **MoE 3:** rango de 0.82 y 0.83 (48.7× y 45.8× la brecha). Su experto más cargado tiene 1.37× y 1.44× en la validación.
    - **MoE 15:** 1.91× y 1.95× en la validación, con la ventana de entrenamiento en 1.010× en el 10500. Es su valor más alto desde el paso 6500 (1.97×); el más alto del tronco es 2.10×, en el 3750. El umbral para estudiarla es ~2.5× (turno 13).
  - **Las muestras:**
    - La greedy tardó 21.4 y 21.3 s, y la muestreada, 23.1 y 22.9 s. El `rep4` fue 0.42 y 0.45 con greedy, y 0.15 y 0.07 muestreando.
    - **La capital:** Bogotá en tres de las cuatro, con datos inventados en las dos muestreadas. La greedy del 10500 dijo Medellín, como la del 9250.
    - **El planeta:** Júpiter en tres de las cuatro, aunque después se contradicen. La muestreada del 10450 dijo Mercurio.
    - **Fibonacci:** funcionan las cuatro, la muestreada del 10450 empezando en 1.
    - **El tren:** tres de las cuatro dan 60 km/h y terminan ahí; la muestreada del 10500 se corta en «60».
  - **El relevo:**
    - 4 subidas (10520, 10591, 10662 y 10705), cada una seguida de la purga del checkpoint que rotaba.
    - El respaldo fue a `ludwig2-respaldo-a2` (el 10705) y tardó 231 s. El candado se soltó al primer intento.
- **Conclusión:** turno sano y entero, y la P42 entró como se esperaba. Con dos picos, ninguna de las dos reglas lo habría cortado.
- **Siguiente:**
  - El turno 30, desde el 10705 del respaldo `ludwig2-respaldo-a2`, con `ludwig2-shards-1` y `ludwig2-shards-2` como entradas.
  - **El tronco está por terminar `ludwig2-shards-1`:** le quedan 0.146B tokens, 278 pasos. El shard 28, el primero de `ludwig2-shards-2`, empieza en el paso 10983, al final del turno 30 o al comienzo del 31. El lector abre cada shard cuando lo necesita, y ahí comprueba su tamaño y su sha256. Según el manifiesto, su mezcla de fuentes es la del shard 27: la que más cambia es `notebooks-scripts`, un 2.7%.
  - Contando `ludwig2-shards-2`, quedan 2.96B tokens, entre 20 y 22 turnos.
  - La sesión 3 de la T1, con `ludwig2-shards-2` como entrada.

## 2026-12-15 · tronco4: turno 30, pasos 10705–10952

- **Qué:** el turno 30 del `tronco4`. Terminó por tiempo.
- **Dónde:** Kaggle 2×T4, cuenta 1, código `d7043ab`. Siguió desde el 10705 del respaldo `ludwig2-respaldo-a2`, con el estado y el primer lote idénticos y sin `changed_args`. Leer el checkpoint tardó 166 s.
- **Archivos:** `results/tronco/tronco4/turno30_cuenta-1.jsonl` y `.relevo.json`. Se restauraron de CRLF, y el usuario de Kaggle del dataset del respaldo queda como `<usuario>`.
- **Resultado:**
  - 247 pasos en 10.91 h, a 3,338 tokens/s, con pico de 13.35 GiB y sin saltos de FP16. El paso mediano tomó 157.0 s. El tronco queda en 3.742B tokens.
    - **Es el segundo turno lento seguido:** el 29 fue a 3,444 tokens/s, y los turnos 18 a 28, a 3,505–3,796. Los dos son los primeros con `d7043ab`, pero `ludwig_lm/` y `scripts/train.py` son idénticos a los de `99951bf`; de la corrida solo cambió `spike_stop`. También tardaron más las evaluaciones (48 s, contra 42–43 s en el turno 28) y las muestras (34 s la greedy, contra 21 s). Todo apunta a la máquina.
  - **La escala de FP16** siguió en 1,048,576 todo el turno: van 472 pasos sin saltos.
  - **Picos de pérdida:** uno, en el paso 10875 (+0.23 sobre la media, 4.2σ).
  - **La norma del gradiente** promedió 0.102, con un máximo de 0.293 en el paso 10834.
  - **Val bpb:** 0.7506 en el paso 10705 (la evaluación al reanudar) y 0.7495 en el 10750. Por dominio en el 10750: inglés 1.0410, español 0.9221, Python 0.5537, JavaScript 0.4645 y matemática 0.7026.
    - **La ola de la CE del turno 29 fue pasajera:** la validación siguió bajando desde el 0.7520 del paso 10500, y la CE de entrenamiento pasó de 2.33 en los primeros 50 pasos entrenados a 2.31 en los últimos 50.
  - **El balanceo:** el experto más cargado por paso tuvo media 1.37×; 5 de los 246 pasos entrenados pasaron de 2×. El mayor fue 2.75×, en el paso 10865, con 1.32× en el anterior y 1.43× en el siguiente: un paso aislado. Los turnos 23 y 26 llegaron a 3.15× y 2.81×.
  - **Las capas en observación:** los dos avisos nombraron a las MoE 0 y 3.
    - **MoE 0, contra los umbrales del 14 de diciembre:** su lse fue 5.16 y 5.17, su brecha (`router_margin[0]`) 0.0104 y 0.0099, y su z 27.20 y 27.23. El sesgo decide el 83% y el 81% de sus tokens. Del paso 8750 al 10750, el lse subió 0.82. Las cuatro últimas medidas de esa subida en 2,000 pasos fueron 1.23, 0.95, 0.88 y 0.82: va a menos, pero todavía no baja del 0.4 que diría que se frena sola. Su experto más cargado tiene 1.34× y 1.19× en la validación, y la capa de lse más alto después de ella es la MoE 22, con 2.37 y 2.40. No cruza ningún umbral.
    - **MoE 1:** rango de 0.34 y 0.32 (14.3× y 14.1× la brecha).
    - **MoE 2:** rango de 0.36 y 0.39 (15.9× y 17.9× la brecha). Su experto más cargado tiene 1.52× y 1.39× en la validación.
    - **MoE 3:** rango de 0.79 en las dos (46.9× y 48.3× la brecha). Su experto más cargado tiene 1.41× y 1.53× en la validación.
    - **MoE 15:** 1.99× y 1.74× en la validación, con la ventana de entrenamiento en 1.011× en el 10750.
  - **Las muestras:**
    - La greedy tardó 33.7 s en las dos evaluaciones, y la muestreada, 35.4 y 35.6 s. El `rep4` fue 0.38 y 0.42 con greedy, y 0.07 y 0.12 muestreando.
    - **La capital:** Bogotá en las cuatro, con datos inventados (la muestreada del 10750 le pone 23 departamentos).
    - **El planeta:** Júpiter en tres de las cuatro. La muestreada del 10750 dijo Neptuno y después Plutón.
    - **Fibonacci:** funcionan tres de las cuatro, la muestreada del 10750 empezando en 1. La greedy del 10750 devuelve siempre 0 (`n <= 1: return 0`).
    - **El tren:** tres de las cuatro llegan a 60 km/h; la muestreada del 10705 se corta antes.
  - **El relevo:**
    - 4 subidas (10773, 10842, 10911 y 10952), cada una seguida de la purga del checkpoint que rotaba.
    - El respaldo fue a `ludwig2-respaldo-b` (el 10952) y tardó 213 s.
    - **El candado no se soltó al primer intento:** `release_failed`, con `Conflict … moved from 0373a618`, justo después del aplastado. Va en 14 de los 30 turnos. El resultado del reintento del notebook no queda en el `.relevo.json`; si también falló, el candado vence a más tardar a las 02:48 UTC del 16.
- **Conclusión:** turno sano y entero, en una máquina lenta.
- **Siguiente:**
  - El turno 31, desde el 10952 del respaldo `ludwig2-respaldo-b`, con `ludwig2-shards-1` y `ludwig2-shards-2` como entradas.
  - **Es el que pasa a los datos de la sesión 2 de la T1.** A `ludwig2-shards-1` le quedan 31 pasos, y el shard 28 empieza en el paso 10983. Si el archivo no coincide con el manifiesto, el lector lanza un error y el turno se corta ahí, así que conviene mirar el log cuando pase ese paso.
  - Quedan 2.84B tokens, entre 20 y 22 turnos.
  - La sesión 3 de la T1, con `ludwig2-shards-2` como entrada.

## 2026-12-16 · tronco4: turno 31, pasos 10952–11215, el primero con los datos de la sesión 2 de la T1

- **Qué:** el turno 31 del `tronco4`. Terminó por tiempo. En el paso 10983 empezó a leer `ludwig2-shards-2`, sin errores.
- **Dónde:** Kaggle 2×T4, cuenta 1, código `d7043ab`. Siguió desde el 10952 del respaldo `ludwig2-respaldo-b`, con el estado y el primer lote idénticos y sin `changed_args`. Leer el checkpoint tardó 293 s.
- **Archivos:** `results/tronco/tronco4/turno31_cuenta-1.jsonl` y `.relevo.json`. Se restauraron de CRLF, y el usuario de Kaggle del dataset del respaldo queda como `<usuario>`.
- **Resultado:**
  - 263 pasos en 10.87 h, a 3,567 tokens/s, con pico de 13.35 GiB. El paso mediano tomó 147.0 s. Con el mismo código volvió al ritmo de los turnos 18 a 28, así que la lentitud del 29 y el 30 era de la máquina. El tronco queda en 3.880B tokens.
  - **El cambio de datos:** el primer paso del shard 28 (el 10983) es como los de antes, con CE 2.29, norma del gradiente 0.10 y el experto más cargado en 1.33×.
  - **Val bpb:** 0.7491 en el paso 10952 (la evaluación al reanudar) y 0.7486 en el 11000. Por dominio en el 11000: inglés 1.0413, español 0.9217, Python 0.5522, JavaScript 0.4631 y matemática 0.7008.
  - **El final del turno, en observación:**
    - **Tres saltos de FP16 en 50 pasos:** 11128, 11156 y 11177. La escala bajó de 1,048,576 a 131,072. En los 10,952 pasos anteriores hubo 4 (4349, 5903, 6420 y 9473). Un salto descarta el lote y no toca los pesos. La alarma del diseño (`non_finite_gradients`) pide más de 10 en 1,000 pasos.
    - **Picos de gradiente:** la norma llegó a 0.42 en el paso 11146, 0.38 en el 11183 y 0.48 en el 11213. Desde el lote doble (paso 7630), solo otros tres pasos habían pasado de 0.35: 8237, 9356 y 9357. El recorte (`clip` 1.0) no actuó.
    - **`z_out` cambió de rumbo.** Es la media del logsumexp al cuadrado de los logits de salida. Venía bajando desde el paso ~1600, de ~193 a 11.1 (pasos 11150–11159), y subió a 14.1 en los pasos 11205–11214.
    - **Lo que sigue normal:** la CE de entrenamiento (2.27–2.31 por bloques de 50 pasos), la mediana de la norma del gradiente (~0.10) y el balanceo. Todavía no hay una evaluación posterior al paso 11000.
    - **Ya hubo episodios parecidos,** con el lote a la mitad, alrededor de los saltos de los pasos 4349, 5903 y 6420: la norma llegó a 0.92, 1.26 y 1.02, y `z_out` dejó de bajar entre 100 y 250 pasos. Se calmaron solos, y la validación siguió bajando. Lo nuevo es que sean tres saltos tan juntos y el tamaño de la subida de `z_out`.
  - **Picos de pérdida:** uno, en el paso 11202 (+0.26 sobre la media, 5.0σ).
  - **El balanceo:** el experto más cargado por paso tuvo media 1.37×; 4 de los 259 pasos entrenados pasaron de 2×. El mayor fue 2.98×, en el paso 11085.
  - **Las capas en observación:** los dos avisos nombraron a las MoE 0 y 3.
    - **MoE 0, contra los umbrales del 14 de diciembre:** su lse fue 5.31 y 5.36, su brecha (`router_margin[0]`) 0.0087 y 0.0085, y su z 28.84 y 29.39. El sesgo decide el 79% y el 82% de sus tokens. Del paso 9000 al 11000, el lse subió 0.95. Las últimas cinco medidas de esa subida fueron 1.23, 0.95, 0.88, 0.82 y 0.95: **la desaceleración que anotaron los turnos 29 y 30 no se sostuvo.** Su experto más cargado tiene 1.17× y 1.19× en la validación, y la capa de lse más alto después de ella es la MoE 22, con 2.39 en las dos. No cruza ningún umbral.
    - **MoE 1:** rango de 0.22 y 0.25 (11.6× y 11.8× la brecha).
    - **MoE 2:** rango de 0.36 y 0.33 (17.2× y 15.4× la brecha). Su experto más cargado tiene 1.43× y 1.58× en la validación.
    - **MoE 3:** rango de 0.77 y 0.80 (45.6× y 47.3× la brecha). Su experto más cargado tiene 1.54× y 1.53× en la validación.
    - **MoE 15:** 1.94× y 1.89× en la validación, con la ventana de entrenamiento en 1.010× en el 11000.
  - **Las muestras** (de los pasos 10952 y 11000, antes de los saltos):
    - La greedy tardó 33.9 s en las dos evaluaciones, y la muestreada, 35.5 y 35.6 s. El `rep4` fue 0.52 y 0.33 con greedy, y 0.07 y 0.19 muestreando.
    - **La capital:** Bogotá en tres de las cuatro. La muestreada del 11000 dijo Medellín.
    - **El planeta:** ninguna dijo Júpiter (la Tierra, el Planeta Nueve, Venus y Neptuno).
    - **Fibonacci:** funcionan las cuatro, la muestreada del 11000 empezando en 1.
    - **El tren:** solo la greedy del 11000 da 60 km/h.
  - **El relevo:**
    - 4 subidas (11024, 11098, 11172 y 11215), cada una seguida de la purga del checkpoint que rotaba.
    - El respaldo fue a `ludwig2-respaldo-a2` (el 11215) y tardó 205 s.
    - **El candado no se soltó al primer intento:** `release_failed`, con `Conflict … moved from 98314bb7`. Va en 15 de los 31 turnos. El del turno 30 lo soltó el reintento del notebook: este turno tomó el candado a las 01:31 UTC, 44 min después de ese fallo y antes de que venciera. Si el reintento de este turno también falló, el candado vence a más tardar a las 14:34 UTC.
- **Pregunta abierta para el chat de diseño:** ¿los saltos de FP16, los picos de gradiente y la subida de `z_out` de los pasos 11128–11214 vienen del texto del shard 28 o del modelo? Los logs no lo distinguen, porque no dicen qué parámetro desborda ni qué documentos trae cada lote. Se le lleva si el turno 32 sigue igual.
- **Conclusión:** turno entero, y el cambio de datos salió bien. El final del turno queda en observación.
- **Siguiente:**
  - **Guardar una copia del checkpoint 10952,** el último anterior a los saltos. Está en `ludwig2-respaldo-b`, y el respaldo del turno 32 lo reemplaza, porque sube la versión nueva con `-d` (borra las viejas). La copia se hace en un notebook de CPU, como `checkpoint.tar` y `checkpoint.json`, que es lo que el relevo sabe leer. La celda se probó en el PC con un respaldo simulado: `KaggleBackup` la reconoce y la restaura idéntica.
  - El turno 32, desde el 11215 del respaldo `ludwig2-respaldo-a2`, con `ludwig2-shards-1` y `ludwig2-shards-2` como entradas. Su primera evaluación, la de reanudar, mide el final de este turno. Desde el paso 3000, la validación nunca subió más de 0.0034 entre dos evaluaciones seguidas: si esa da más de 0.755, se para el turno.
  - En el turno 32, mirar los saltos de FP16, la norma del gradiente y `z_out`.
  - Quedan 2.70B tokens, entre 19 y 21 turnos.
  - La sesión 3 de la T1, con `ludwig2-shards-2` como entrada.

## 2026-12-16 · tronco4: turno 32, pasos 11215–11483

- **Qué:** el turno 32 del `tronco4`, entero: terminó por tiempo. Es el que muestra si siguió el episodio del final del turno 31 (tres saltos de FP16, picos de gradiente y subida de `z_out`).
- **Dónde:** Kaggle 2×T4, cuenta 1, código `d7043ab`. Siguió desde el 11215 del respaldo `ludwig2-respaldo-a2`, con el estado y el primer lote idénticos y sin `changed_args`. Leer el checkpoint tardó 1,106 s.
- **Archivos:** `results/tronco/tronco4/turno32_cuenta-1.jsonl` y `.relevo.json`. Se restauraron de CRLF, y el usuario de Kaggle del dataset del respaldo queda como `<usuario>`.
- **Resultado:**
  - 268 pasos en 10.67 h, a 3,704 tokens/s, con pico de 13.35 GiB. El paso mediano tomó 141.6 s. El tronco queda en 4.020B tokens.
  - **Val bpb:** 0.7481 en el paso 11215 (la evaluación al reanudar, que mide el final del turno 31) y 0.7482 en el 11250. La primera pasa el límite de 0.755 que puso el turno 31. Por dominio en el 11250: inglés 1.0404, español 0.9230, Python 0.5511, JavaScript 0.4622 y matemática 0.7000.
    - **Del 11000 al 11250 bajó 0.0004,** poco para 250 pasos: los cuatro tramos anteriores bajaron 0.0034, 0.0011, 0.0025 y 0.0009. Ya hubo tramos así de cortos: 0.0004 hasta el paso 5500 y 0.0001 hasta el 6250. La evaluación del 11500 dirá si sigue bajando.
  - **El episodio del turno 31 se calmó, pero `z_out` no volvió a bajar:**
    - **FP16:** ningún salto; van 7 en el tronco. La escala siguió en 131,072, 8 veces menor que antes del episodio. Con una escala menor es más difícil desbordar, así que esto solo no prueba que ya pasó. Se duplica después de 1,000 pasos buenos, hacia el paso 12,190.
    - **Picos de gradiente:** la norma pasó de 0.35 en uno de los 264 pasos entrenados (0.655, en el 11425). En los pasos 11128–11214 había pasado en 3 de 83, y en los 7630–11127, en 3 de 3,468. El otro paso sobre 0.2 es el 11391 (0.27).
    - **`z_out`:** la subida rápida paró hacia el paso 11220, cerca de 15. Desde ahí sube despacio: 15.0 en los pasos 11250–11299 y 15.7 en los 11450–11482. Entre los pasos 10500 y 10949 bajaba 0.21 cada 100 pasos; ahora sube 0.31. En la pérdida pesa poco: con `output_z` en 1e-4 son 0.0016.
    - **Esa subida está en el modelo, no solo en el texto que leía.** El shard 29 empieza en el paso 11239 con la misma mezcla por fuente que el 28 (`results/t1/build_386755d6/sesion2/manifest.json`), y el nivel se quedó arriba. Qué la causó sigue sin saberse.
  - **Picos de pérdida:** cuatro: 11322 (+0.24 sobre la media, 4.3σ), 11377 (+1.54, 29.9σ), 11393 (+0.29, 5.0σ) y 11409 (+0.29, 5.0σ). La ventana llegó a 4, contra un límite de 10.
    - **El del 11377 es el mayor del tronco en σ** (el anterior, de 20.4σ, fue el 4918) y el cuarto en tamaño. Es cosa de ese lote: su CE fue 3.85, con 2.39 en el paso anterior y 2.16 en el siguiente.
  - **La norma del gradiente** promedió 0.107. La CE de entrenamiento fue 2.31 en los primeros 50 pasos entrenados y 2.33 en los últimos 50.
  - **El balanceo:** el experto más cargado por paso tuvo media 1.38×; 3 de los 264 pasos entrenados pasaron de 2×. El mayor fue 2.40×, en el paso 11383.
  - **Las capas en observación:** los dos avisos nombraron a las MoE 0 y 3.
    - **MoE 0, contra los umbrales del 14 de diciembre:** su lse fue 5.52 y 5.62, su brecha (`router_margin[0]`) 0.0082 y 0.0074, y su z 31.11 y 32.25. El sesgo decide el 82% y el 83% de sus tokens. Del paso 9250 al 11250, el lse subió 0.99; las tres medidas anteriores fueron 0.88, 0.82 y 0.95, así que no se frena. Su experto más cargado tiene 1.205× y 1.152× en la validación, y la capa de lse más alto después de ella es la MoE 22, con 2.42 y 2.40. No cruza ningún umbral.
      - **El plazo:** al ritmo de los últimos 2,000 pasos llega a lse 8 hacia el paso 16,100; al de los últimos 500 (+0.45), hacia el 13,900.
      - **Su z pasará de 34.5 probablemente en el turno 33.** Desde ahí `z_router_below_alarm` ya no puede saltar. Sin la MoE 0, la media de la z es 4.82 y la capa más baja es la MoE 15, con 3.47, lejos del 1.5 de la alarma. Se sigue anotando en cada turno.
    - **MoE 1:** rango de 0.27 y 0.25 (11.9× y 12.0× la brecha).
    - **MoE 2:** rango de 0.45 y 0.38 (20.0× y 16.8× la brecha). Su experto más cargado tiene 1.56× y 1.69× en la validación.
    - **MoE 3:** rango de 0.77 en las dos (46.1× y 43.3× la brecha). Su experto más cargado tiene 1.58× y 1.46× en la validación.
    - **MoE 15:** 1.905× y 1.917× en la validación, con la ventana de entrenamiento en 1.015× en el 11250.
  - **Las muestras:**
    - La greedy tardó 34.1 y 33.7 s, y la muestreada, 35.7 y 35.6 s. El `rep4` fue 0.20 y 0.27 con greedy, y 0.12 y 0.14 muestreando.
    - **La capital:** Bogotá en las cuatro.
    - **El planeta:** ninguna dijo Júpiter (Mercurio, la Tierra dos veces y Neptuno). Van ocho muestras seguidas sin él, desde el paso 10952, antes del episodio. En los turnos 26 a 30, la greedy lo dijo en 9 de 10 evaluaciones.
    - **Fibonacci:** solo funciona la muestreada del 11215. Las otras tres no tienen el caso de n = 1. En el turno 31 funcionaron las cuatro.
    - **El tren:** solo la greedy del 11215 da 60 km/h.
    - Son ocho preguntas sueltas, y la validación de inglés y de Python no empeoró. Se mira otra vez en el turno 33.
  - **El relevo:**
    - 4 subidas (11290, 11367, 11444 y 11483), cada una seguida de la purga del checkpoint que rotaba.
    - El respaldo fue a `ludwig2-respaldo-b` (el 11483) y tardó 198 s. Reemplazó al 10952: el último punto anterior al episodio ya solo existe si se hizo la copia que pidió el turno 31.
    - El candado se soltó al primer intento. Los `release_failed` siguen en 15, ahora de 32 turnos.
- **Pregunta abierta para el chat de diseño:** ¿qué subió `z_out` de 11.2 a 15.7 entre los pasos 11150 y 11482, e importa si no vuelve a bajar? Es lo que queda de la pregunta del turno 31, y no frena los turnos.
  - **Una pista sin comprobar:** los picos de pérdida del 11377, el 11393 y el 11409 y el de gradiente del 11425 van cada 16 pasos exactos. Puede ser casualidad, o documentos largos de una misma fuente. El `.idx.parquet` del shard 29 dice qué documentos trae cada lote, y se puede leer en un notebook de CPU.
- **Conclusión:** turno sano y entero. Los saltos pararon, los picos de gradiente volvieron a ser raros y la validación aguantó. `z_out` sigue en observación.
- **Siguiente:**
  - El turno 33, desde el 11483 del respaldo `ludwig2-respaldo-b`, con `ludwig2-shards-1` y `ludwig2-shards-2` como entradas. Si su primera evaluación da más de 0.755, se para.
  - Mirar `z_out`: a este ritmo, los últimos 50 pasos del turno 33 darían ~16.4. Si dan más, o si la validación del 11500 no baja de 0.748, se le lleva al chat de diseño.
  - **La prueba en CPU del techo del router (P43),** que el chat de diseño quería antes del paso ~14,000: faltan ~2,500 pasos, unos 9 turnos.
  - Quedan 2.56B tokens, entre 18 y 20 turnos.
  - La sesión 3 de la T1, con `ludwig2-shards-2` como entrada.

## 2026-12-17 · tronco4: turno 33, pasos 11483–11749

- **Qué:** el turno 33 del `tronco4`, entero: terminó por tiempo. Sin picos de pérdida ni saltos de FP16.
- **Dónde:** Kaggle 2×T4, cuenta 1, código `d7043ab`. Siguió desde el 11483 del respaldo `ludwig2-respaldo-b`, con el estado y el primer lote idénticos y sin `changed_args`. Leer el checkpoint tardó 1,144 s.
- **Archivos:** `results/tronco/tronco4/turno33_cuenta-1.jsonl` y `.relevo.json`. Se restauraron de CRLF, y el usuario de Kaggle del dataset del respaldo queda como `<usuario>`.
- **Resultado:**
  - 266 pasos en 10.66 h, a 3,673 tokens/s, con pico de 13.35 GiB. El paso mediano tomó 142.7 s. El tronco queda en 4.160B tokens, el 18.5% de los 22.54B.
  - **`z_out` dejó de subir:** 15.9 en los últimos 50 pasos, por debajo del 16.4 que puso el turno 32. En el turno subió 0.02 cada 100 pasos (±0.04), contra 0.31 en el anterior. Se quedó en el nivel nuevo: antes del episodio estaba en 11.2.
  - **Val bpb:** 0.7483 en el paso 11483 (la evaluación al reanudar) y 0.7480 en el 11500. Por dominio en el 11500: inglés 1.0398, español 0.9263, Python 0.5501, JavaScript 0.4614 y matemática 0.6973.
    - **La validación casi se frenó.** Del 11000 al 11500 bajó 0.0007, la menor bajada en 500 pasos desde el paso 3000. Las anteriores fueron 0.0036 (hasta el 10750), 0.0034 (11000) y 0.0013 (11250). Pasa el límite de 0.748 del turno 32 por 0.00004.
    - **Tres cuartos del freno son del español:** subió de 0.9217 a 0.9263 en esos 500 pasos, y los otros cuatro siguieron bajando. Los otros cuatro bajaron la media 0.0017, contra 0.0020–0.0023 en los tres tramos de 500 pasos del 9500 al 11000.
    - **Ya tuvo rachas así,** y pasaron solas: subió 0.0050 del 8500 al 8750, y no mejoró del 9500 al 9907. Esta ya dura 500 pasos, tanto como la más larga desde el paso 3000 (504, del 5426 al 5930).
  - **Otra medida que cambió de ritmo:** `qk_gain_max` (el mayor producto de las ganancias de las normas de Q y K, que acota los logits de la atención) subió 0.20 del 11000 al 11500, de 4.07 a 4.27. No subía tan rápido desde el paso ~3000; en los 500 pasos anteriores subió 0.03.
  - **La norma del gradiente** promedió 0.102. Un solo paso pasó de 0.35: 0.461, en el 11549. La CE de entrenamiento bajó de 2.32 en los primeros 50 pasos a 2.28 en los últimos 50. La escala de FP16 siguió en 131,072.
  - **El balanceo:** el experto más cargado por paso tuvo media 1.38×; 3 de los 266 pasos pasaron de 2×. El mayor fue 3.66×, en el paso 11686, con 1.21× en el anterior y 1.40× en el siguiente: un paso aislado. Es el mayor desde el lote doble del paso 7630.
  - **Las capas en observación:** los dos avisos nombraron a las MoE 0 y 3.
    - **MoE 0, contra los umbrales del 14 de diciembre:** su lse fue 5.56 y 5.72, su brecha (`router_margin[0]`) 0.0071 y 0.0063, y su z 31.57 y 33.44. La brecha del 11500 es la más baja del tronco. El sesgo decide el 82% de sus tokens en las dos. Del paso 9500 al 11500, el lse subió 1.08; las tres medidas anteriores fueron 0.82, 0.95 y 0.99, así que va un poco más rápido. Su experto más cargado tiene 1.148× y 1.211× en la validación, y la capa de lse más alto después de ella es la MoE 22, con 2.42 en las dos. No cruza ningún umbral.
      - **El plazo:** al ritmo de los últimos 2,000 pasos llega a lse 8 hacia el paso 15,700; al de los últimos 500, hacia el 14,700.
      - Su z todavía no pasa de 34.5. La capa de z más baja es la MoE 15, con 3.51, lejos del 1.5 de la alarma.
    - **MoE 1:** rango de 0.27 y 0.34 (12.5× y 15.4× la brecha).
    - **MoE 2:** rango de 0.44 y 0.40 (19.0× y 17.8× la brecha). Su experto más cargado tiene 1.52× y 1.55× en la validación.
    - **MoE 3:** rango de 0.78 y 0.81 (44.0× y 45.6× la brecha). Su experto más cargado tiene 1.39× y 1.51× en la validación.
    - **MoE 15:** 1.861× y 1.839× en la validación, con la ventana de entrenamiento en 1.039× en el 11500.
  - **Las muestras:**
    - La greedy tardó 21.4 s en las dos evaluaciones, y la muestreada, 23.2 s. El `rep4` fue 0.40 y 0.46 con greedy, y 0.13 y 0.18 muestreando.
    - **La capital:** Bogotá en las cuatro.
    - **El planeta:** ninguna respondió Júpiter (Neptuno dos veces, la Tierra y Urano). Van doce seguidas, desde el paso 10952.
    - **Fibonacci:** no funciona ninguna, porque falta o falla un caso base. Con el turno 32 son 1 de 8; en los turnos 29 a 31 fueron 11 de 12. La validación de Python sí sigue bajando (0.5522 en el 11000, 0.5501 en el 11500).
    - **El tren:** las cuatro llegan a 60 km/h.
  - **El relevo:**
    - 4 subidas (11558, 11634, 11710 y 11749), cada una seguida de la purga del checkpoint que rotaba.
    - El respaldo fue a `ludwig2-respaldo-a2` (el 11749) y tardó 196 s. El candado se soltó al primer intento: 15 `release_failed` en 33 turnos.
- **Pregunta abierta para el chat de diseño:** desde el episodio de los pasos 11128–11213 cambiaron casi a la vez el nivel de `z_out`, el ritmo de `qk_gain_max`, la validación de español y las respuestas de Fibonacci. ¿Es una racha más o el modelo quedó distinto? La pérdida y el balanceo siguen bien, y los otros cuatro dominios siguen bajando.
- **Conclusión:** turno sano y entero. `z_out` se estabilizó. Lo que queda en observación es la validación de español.
- **Siguiente:**
  - El turno 34, desde el 11749 del respaldo `ludwig2-respaldo-a2`, con `ludwig2-shards-1` y `ludwig2-shards-2` como entradas. Si su primera evaluación da más de 0.755, se para.
  - Sus evaluaciones del 11750 y el 12000 dicen si el freno pasa. Si en el 12000 el español no ha bajado de 0.9217, serán 1,000 pasos sin un mínimo nuevo, el doble de la racha más larga desde el 3000, y se le lleva al chat de diseño.
  - **La prueba en CPU del techo del router (P43):** faltan ~2,250 pasos para el 14,000, unos 8 turnos.
  - Quedan 2.42B tokens, entre 17 y 19 turnos.
  - La sesión 3 de la T1, con `ludwig2-shards-2` como entrada.

## 2026-12-17 · tronco4: turno 34, pasos 11749–11903, un turno corto

- **Qué:** el turno 34 del `tronco4`, corto: a la cuenta le quedaban menos de 8 h de cuota de GPU, así que Pipe bajó el tope del turno a 7 h. Terminó por ese tope.
- **Dónde:** Kaggle 2×T4, cuenta 1, código `d7043ab`. Siguió desde el 11749 del respaldo `ludwig2-respaldo-a2`, con el estado y el primer lote idénticos y sin `changed_args`. Leer el checkpoint tardó 1,120 s.
  - **Cómo se acorta un turno:** en la copia del notebook de ese turno se cambia el `11.0` de `horas = round(11.0 - …)` por las horas disponibles menos media hora. `max_hours` no cuenta en `changed_args`, así que la corrida es la misma: solo para antes, y guarda, sube, respalda y suelta el candado como siempre.
- **Archivos:** `results/tronco/tronco4/turno34_cuenta-1.jsonl` y `.relevo.json`. Se restauraron de CRLF, y el usuario de Kaggle del dataset del respaldo queda como `<usuario>`.
- **Resultado:**
  - 154 pasos en 6.63 h, a 3,441 tokens/s, con pico de 13.35 GiB. El paso mediano tomó 152.4 s: una máquina lenta, como las de los turnos 29 y 30. El tronco queda en 4.240B tokens, el 18.8% de los 22.54B.
  - **Val bpb:** 0.7446 en el paso 11749 (la evaluación al reanudar) y en el 11750. Por dominio en el 11750: inglés 1.0374, español 0.9175, Python 0.5485, JavaScript 0.4599 y matemática 0.6955. Por corto, el turno no llegó a la evaluación del 12000.
    - **El freno de los turnos 32 y 33 pasó solo.** Del 11500 al 11750 la validación bajó 0.0033, la mayor bajada en 250 pasos desde el 10250. Bajaron los cinco dominios, y el español marcó un mínimo nuevo: 0.9174, contra 0.9217 en el 11000. Su racha sin mejorar duró 749 pasos, la más larga desde el paso 3000.
  - **`z_out`** siguió quieto, entre 15.3 y 16.0 por bloques de 50 pasos.
  - **`qk_gain_max`** fue 4.45 en las dos evaluaciones. Sigue subiendo rápido: 0.06, 0.14 y 0.18 en los últimos tres tramos de 250 pasos, contra 0.03 en los 500 pasos anteriores al 11000.
  - **Picos de pérdida:** uno, en el paso 11833 (+0.34 sobre la media, 5.0σ). Sin saltos de FP16: la escala sigue en 131,072.
  - **La norma del gradiente** promedió 0.100, con un máximo de 0.254 en el paso 11856. La CE de entrenamiento bajó de 2.26 en los primeros 50 pasos entrenados a 2.23 en los últimos 50.
  - **El balanceo:** el experto más cargado por paso tuvo media 1.36×; 2 de los 153 pasos entrenados pasaron de 2×. El mayor fue 2.46×, en el paso 11900.
  - **Las capas en observación:** los dos avisos nombraron a las MoE 0 y 3.
    - **MoE 0, contra los umbrales del 14 de diciembre:** su lse fue 5.58 y 5.59, su brecha (`router_margin[0]`) 0.0074 y 0.0073, y su z 31.89 y 31.98. El sesgo decide el 82% y el 83% de sus tokens. Del paso 9750 al 11750, el lse subió 0.84, contra 1.08 en la medida anterior. Desde el paso 9000, entre dos evaluaciones a 250 pasos, su lse se movió de −0.13 (justo del 11500 al 11750) a +0.27, con una media de +0.11. Así que la lectura no cambia: sigue subiendo ~0.5 por cada 1,000 pasos. Su experto más cargado tiene 1.36× en la validación en las dos, y la capa de lse más alto después de ella es la MoE 22, con 2.43 y 2.44. No cruza ningún umbral.
    - **MoE 1:** rango de 0.27 en las dos (12.5× y 12.7× la brecha).
    - **MoE 2:** rango de 0.46 en las dos (19.0× y 18.9× la brecha). Su experto más cargado tiene 1.60× y 1.59× en la validación.
    - **MoE 3:** rango de 0.81 en las dos (44.6× y 44.7× la brecha). Su experto más cargado tiene 1.46× y 1.47× en la validación.
    - **MoE 15:** 1.708× y 1.808× en la validación. Su ventana de entrenamiento del 11750 (1.119×) cubre un solo paso, porque es justo después de reanudar.
  - **Las muestras:**
    - La greedy tardó 33.9 y 33.7 s, y la muestreada, 35.6 y 35.3 s. El `rep4` fue 0.18 y 0.34 con greedy, y 0.14 y 0.11 muestreando.
    - **La capital:** Bogotá en las cuatro. **El planeta:** Júpiter en las cuatro, con datos inventados. **Fibonacci:** no funciona ninguna. **El tren:** ninguna llega a 60 km/h.
    - **En todo el tronco,** contando las cuatro preguntas que se pueden calificar (Bogotá o Júpiter en la primera frase, el código de Fibonacci da la serie para n = 1 a 8, y el tren llega a «60 km/h»), con greedy y muestreadas juntas:

      | Turnos | Aciertos |
      |---|---|
      | 1 a 20 | 23–25% |
      | 21 a 25 | 42% |
      | 26 a 28 | 52% |
      | 29 a 31 | 71% |
      | 32 a 34 | 46% |

    - **Bajaron desde los turnos 29 a 31, sobre todo Fibonacci** (11 de 12, y ahora 1 de 12), y quedaron como en los turnos 26 a 28. Valen menos de lo que parece, porque dos evaluaciones seguidas dan casi las mismas respuestas (las greedy del 11749 y el 11750 dan el mismo texto en tres de las cuatro preguntas). La validación de Python, con miles de documentos, siguió bajando: 0.5522 en el 11000 y 0.5485 en el 11750.
  - **El relevo:**
    - 3 subidas (11819, 11890 y 11903), cada una seguida de la purga del checkpoint que rotaba.
    - El respaldo fue a `ludwig2-respaldo-b` (el 11903) y tardó 228 s. El candado se soltó al primer intento: 15 `release_failed` en 34 turnos.
- **Conclusión:** turno corto y sano. La validación volvió a bajar en los cinco dominios. La pregunta abierta del turno 33 queda respondida: fue otra racha del español. Sigue en observación `qk_gain_max`.
- **Siguiente:**
  - El turno 35, desde el 11903 del respaldo `ludwig2-respaldo-b`, con `ludwig2-shards-1` y `ludwig2-shards-2` como entradas. Si su primera evaluación da más de 0.755, se para.
  - La escala de FP16 se duplica después de 1,000 pasos buenos desde el último salto, hacia el paso 12,185: en el turno 35 o el 36. Ahí se mira si vuelven los saltos.
  - **La prueba en CPU del techo del router (P43):** faltan ~2,100 pasos para el 14,000, unos 8 turnos enteros. El mensaje para el chat de diseño la pide.
  - Quedan 2.34B tokens, unos 17 turnos enteros.
  - La sesión 3 de la T1, con `ludwig2-shards-2` como entrada.

## 2026-12-18 · tronco4: turno 35, pasos 11903–12065, otro turno corto

- **Qué:** el turno 35 del `tronco4`, corto (6.76 h). Terminó por su tope de tiempo.
- **Dónde:** Kaggle 2×T4, cuenta 1, código `d7043ab`. Siguió desde el 11903 del respaldo `ludwig2-respaldo-b`, con el estado y el primer lote idénticos y sin `changed_args`. Leer el checkpoint tardó 710 s.
- **Archivos:** `results/tronco/tronco4/turno35_cuenta-1.jsonl` y `.relevo.json`. Se restauraron de CRLF, y el usuario de Kaggle del dataset del respaldo queda como `<usuario>`.
- **Resultado:**
  - 162 pasos a 3,553 tokens/s, con pico de 13.35 GiB. El paso mediano tomó 147.5 s. El tronco queda en 4.325B tokens, el 19.2% de los 22.54B.
  - **Val bpb:** 0.7443 en el paso 11903 (la evaluación al reanudar) y 0.7420 en el 12000. Por dominio en el 12000: inglés 1.0349, español 0.9162, Python 0.5471, JavaScript 0.4568 y matemática 0.6902. Los cinco son mínimos nuevos. Del 11750 al 12000 bajó 0.0027.
  - **`z_out`** siguió quieto (15.8–15.9 por bloques de 50 pasos). **`qk_gain_max`** sigue subiendo: 4.55 y 4.62; del 11750 al 12000 subió 0.17.
  - **Picos de pérdida:** uno, en el paso 11926 (+0.34 sobre la media, 5.8σ). Sin saltos de FP16, con la escala en 131,072.
  - **La norma del gradiente** promedió 0.102; un solo paso pasó de 0.35 (0.460, en el 12037). La CE de entrenamiento fue 2.27 en los primeros 50 pasos entrenados y 2.25 en los últimos 50.
  - **El balanceo:** el experto más cargado por paso tuvo media 1.37×; 1 de los 161 pasos entrenados pasó de 2× (2.37×, en el 11953).
  - **Las capas en observación:** el aviso del 11903 nombró a las MoE 0 y 3, y el del 12000, a las MoE 0, 2, 3 y 15.
    - **MoE 0, contra los umbrales del 14 de diciembre:** su lse fue 5.48 y 5.58, su brecha (`router_margin[0]`) 0.0077 y 0.0078, y su z 30.76 y 31.92. El sesgo decide el 83% y el 84% de sus tokens. Del paso 10000 al 12000, el lse subió 0.56, la menor de las últimas nueve medidas; las dos anteriores fueron 1.08 y 0.84. Desde el máximo del 11500 (5.72) no ha vuelto a subir. Puede estar frenándose, pero todavía no baja del 0.4 que lo diría. Su experto más cargado tiene 1.19× y 1.26× en la validación, y la capa que le sigue en lse es la MoE 22, con 2.39 y 2.41. No cruza ningún umbral.
    - **MoE 1:** rango de 0.27 y 0.21 (12.3× y 9.6× la brecha).
    - **MoE 2:** rango de 0.31 y 0.49 (14.4× y 20.2× la brecha, apenas sobre el 20 del aviso). Su experto más cargado tiene 1.46× y 1.54× en la validación.
    - **MoE 3:** rango de 0.82 y 0.79 (49.5× y 45.9× la brecha). Su experto más cargado tiene 1.37× y 1.48× en la validación.
    - **MoE 15:** 1.654× y 2.054× en la validación. Por pasar de 2× salió en el aviso. Su ventana de entrenamiento está en 1.006×, así que en el entrenamiento sigue pareja. El máximo del tronco es 2.10× (paso 3750), y el umbral para estudiarla, ~2.5×.
  - **Las muestras:**
    - La greedy tardó 33.7 y 33.9 s, y la muestreada, 35.4 y 35.3 s. El `rep4` fue 0.27 y 0.48 con greedy, y 0.10 en las dos muestreadas.
    - **La capital:** Bogotá en las cuatro. **El planeta:** Júpiter en las dos greedy; las muestreadas dijeron Saturno y la Tierra. **Fibonacci:** funcionan tres de las cuatro. **El tren:** solo la muestreada del 12000 da 60 km/h. Son 10 aciertos de 16, contra el 46% de los turnos 32 a 34.
  - **El relevo:**
    - 3 subidas (11976, 12049 y 12065), cada una seguida de la purga del checkpoint que rotaba.
    - El respaldo fue a `ludwig2-respaldo-a2` (el 12065) y tardó 217 s.
    - **El candado no se soltó al primer intento:** `release_failed`, con `Conflict … moved from 4e5ae57f`. Va en 16 de los 35 turnos. Si el reintento del notebook también falló, venció a más tardar a las 13:58 UTC del 18.
- **Conclusión:** turno sano. La validación sigue bajando en los cinco dominios, y Fibonacci volvió.
- **Siguiente:**
  - El turno 36, desde el 12065 del respaldo `ludwig2-respaldo-a2`, con `ludwig2-shards-1` y `ludwig2-shards-2` como entradas. Si su primera evaluación da más de 0.755, se para.
  - **En el turno 36 se duplica la escala de FP16,** hacia el paso 12,185 (van 880 pasos buenos de 1,000). Un salto suelto ahí es normal; se mira si vienen varios juntos, como en el turno 31.
  - La prueba en CPU del techo del router (P43): faltan ~1,900 pasos para el 14,000, unos 7 turnos enteros.
  - Quedan 2.25B tokens, unos 16 turnos enteros.
  - La sesión 3 de la T1, con `ludwig2-shards-2` como entrada.

## 2026-12-22 · tronco4: turno 36, pasos 12065–12241, otro turno corto

- **Qué:** el turno 36 del `tronco4`, corto (6.91 h). Terminó por su tope de tiempo.
- **Dónde:** Kaggle 2×T4, cuenta 1, código `d7043ab`. Siguió desde el 12065 del respaldo `ludwig2-respaldo-a2`, con el estado y el primer lote idénticos y sin `changed_args`. Leer el checkpoint tardó 145 s.
- **Archivos:** `results/tronco/tronco4/turno36_cuenta-1.jsonl` y `.relevo.json`. Se restauraron de CRLF, y el usuario de Kaggle del dataset del respaldo queda como `<usuario>`.
- **Resultado:**
  - 176 pasos a 3,755 tokens/s, con pico de 13.35 GiB. El paso mediano tomó 139.6 s. El tronco queda en 4.418B tokens, el 19.6% de los 22.54B.
  - **Val bpb:** 0.7422 en el paso 12065, la evaluación al reanudar y la única del turno. Por dominio: inglés 1.0364, español 0.9160, Python 0.5464, JavaScript 0.4565 y matemática 0.6908. Español, Python y JavaScript marcan mínimos nuevos. El inglés subió 0.0015 desde el 12000, su mayor subida entre dos evaluaciones desde el paso 8000.
  - **`z_out`** estuvo entre 15.6 y 16.0 por bloques de 50 pasos, y bajó a 14.0 en los últimos 41 (del 12200 al 12240). **`qk_gain_max`:** 4.66.
  - **FP16:** la escala se duplicó de 131,072 a 262,144 en el paso 12184, como se esperaba, y no hubo saltos.
  - **Picos de pérdida:** dos, en los pasos 12193 (+0.47 sobre la media, 8.0σ) y 12206 (+0.26, 4.4σ).
  - **La norma del gradiente** promedió 0.101, con un máximo de 0.305 en el paso 12094. La CE de entrenamiento fue 2.24 en los primeros 50 pasos entrenados y 2.29 en los últimos 50, dentro de las olas de siempre: desde el paso 9000, las medias de 50 pasos van de 2.21 a 2.39.
  - **El balanceo:** el experto más cargado por paso tuvo media 1.39×; 4 de los 174 pasos entrenados pasaron de 2×. En el paso 12094 llegó a 4.35×, el tercer valor más alto del tronco (6.40× en el 4356 y 4.44× en el 7401). Fue un solo paso: los vecinos dieron 1.46× y 1.71×, y su CE (2.04) fue la más baja del turno.
  - **Las capas en observación:** el aviso del 12065 nombró a las MoE 0 y 3.
    - **MoE 0:** lse 5.68, brecha (`router_margin[0]`) 0.0066 y z 33.05. El sesgo decide el 79% de sus tokens, y su experto más cargado tiene 1.29× en la validación. La capa de lse más alto después de ella es la MoE 22, con 2.38. Como la única evaluación fue la de reanudar, no hay subida nueva en 2,000 pasos. No cruza ningún umbral.
    - **MoE 1:** rango de 0.22 (11.0× la brecha). **MoE 2:** 0.49 (19.2×), con 1.52× en la validación. **MoE 3:** 0.75 (43.1×), con 1.49×. **MoE 15:** 1.62× en la validación.
  - **Las muestras:** la greedy tardó 33.8 s y la muestreada 35.4 s; el `rep4` fue 0.39 y 0.25. Bogotá en las dos. El planeta, mal en las dos (Neptuno y Marte). Fibonacci funciona en las dos. El tren llega a 60 km/h solo con greedy. Son 5 aciertos de 8.
  - **El relevo:** 3 subidas (12142, 12220 y 12241), cada una seguida de la purga del checkpoint que rotaba. El respaldo fue a `ludwig2-respaldo-b` (el 12241) y tardó 362 s. El candado se soltó al primer intento.
- **Conclusión:** turno corto y sano. La escala de FP16 se duplicó sin saltos.
- **Siguiente:** el turno 37, desde el 12241 del respaldo `ludwig2-respaldo-b`. Ya corrió: es la entrada siguiente.

## 2026-12-22 · tronco4: turno 37, pasos 12241–12492

- **Qué:** el turno 37 del `tronco4`, entero (10.73 h). Terminó por su tope de tiempo.
- **Dónde:** Kaggle 2×T4, cuenta 1, código `d7043ab`. Siguió desde el 12241 del respaldo `ludwig2-respaldo-b`, con el estado y el primer lote idénticos y sin `changed_args`. Leer el checkpoint tardó 758 s.
- **Archivos:** `results/tronco/tronco4/turno37_cuenta-1.jsonl` y `.relevo.json`. Se restauraron de CRLF, y el usuario de Kaggle del dataset del respaldo queda como `<usuario>`.
- **Resultado:**
  - 251 pasos a 3,443 tokens/s, con pico de 13.35 GiB. El paso mediano tomó 152.4 s: una máquina lenta, como la del turno 34. El tronco queda en 4.549B tokens, el 20.2% de los 22.54B.
  - **Val bpb:** 0.7414 en el paso 12241 (la evaluación al reanudar) y 0.7412 en el 12250. Por dominio en el 12250: inglés 1.0325, español 0.9158, Python 0.5463, JavaScript 0.4571 y matemática 0.6901. Inglés, español y matemática marcan mínimos nuevos, y Python lo marcó en el 12241 (0.5463). El inglés ya borró la subida del 12065.
  - **`z_out`** siguió bajando: de 13.4 a 12.9 por bloques de 50 pasos. **`qk_gain_max`:** 4.78 y 4.79. Del 12000 al 12250 subió 0.17.
  - **Picos de pérdida:** cinco, la mayor cantidad en un turno desde el 22: 12331 (6.8σ), 12369 (4.0σ), 12375 (5.0σ), 12403 (+1.60 sobre la media, 28.0σ) y 12404 (+0.82, 14.3σ).
    - El del 12403 es el segundo más grande del tronco, después del 11377 (29.9σ). Con el 12404 forman el cuarto par de picos seguidos; los otros fueron 1158–1159, 3873–3874 y 4917–4918.
    - En un paso saltado no se actualiza nada, así que el modelo del 12405 es el mismo del 12403, y en el 12405 la CE ya estaba en 2.24. Lo raro eran esos dos lotes, no el modelo.
    - El turno terminó con 5 picos en la ventana de 200 pasos, la mitad del tope de `spike_stop`.
  - **FP16:** sin saltos, con la escala en 262,144.
  - **La norma del gradiente** promedió 0.099, con un máximo de 0.233 en el paso 12246. La CE de entrenamiento bajó de 2.30 en los primeros 50 pasos entrenados a 2.27 en los últimos 50.
  - **El balanceo:** el experto más cargado por paso tuvo media 1.38×; 3 de los 246 pasos entrenados pasaron de 2×. El mayor fue 2.94×, en el paso 12422.
  - **Las capas en observación:** los dos avisos nombraron a las MoE 0, 2 y 3.
    - **MoE 0:** lse 5.80 y 5.76, brecha 0.0058 y 0.0061, y z 34.47 y 34.04. El 5.80 y el 0.0058, de la evaluación al reanudar, son el lse más alto y la brecha más baja del tronco. El sesgo decide el 78% de sus tokens. Del paso 10250 al 12250, el lse subió 0.67. Su experto más cargado tiene 1.21× y 1.17× en la validación, y la capa que le sigue en lse es la MoE 22, con 2.41. No cruza ningún umbral. Su z quedó a 0.03 del 34.5 desde el que `z_router_below_alarm` ya no puede saltar.
    - **MoE 1:** rango de 0.23 y 0.26 (10.5× y 11.9× la brecha).
    - **MoE 2:** rango de 0.50 y 0.49 (20.6× y 21.5× la brecha, sobre el 20 del aviso). Su experto más cargado tiene 1.49× y 1.65× en la validación.
    - **MoE 3:** rango de 0.84 y 0.80 (47.1× y 46.4× la brecha). Su experto más cargado tiene 1.53× y 1.48× en la validación.
    - **MoE 15:** 1.82× y 1.76× en la validación, y 1.04× en su ventana de entrenamiento.
  - **Las muestras:**
    - La greedy tardó 21.6 y 21.5 s, y la muestreada, 23.3 y 23.4 s. El `rep4` fue 0.25 y 0.36 con greedy, y 0.20 y 0.21 muestreando.
    - **La capital:** Bogotá en las dos greedy. **El planeta:** Mercurio en las cuatro. **Fibonacci:** solo funciona la greedy del 12250. **El tren:** ninguna llega a 60 km/h. Son 3 aciertos de 16.
  - **El relevo:**
    - 4 subidas (12311, 12382, 12454 y 12492), cada una seguida de la purga del checkpoint que rotaba.
    - El respaldo fue a `ludwig2-respaldo-a2` (el 12492) y tardó 219 s.
    - **El candado no se soltó al primer intento:** `release_failed`, con `Conflict … moved from 0066d4d4`. Va en 17 de los 37 turnos. El turno 38 tomó el candado una hora después.
- **Conclusión:** turno sano. Se saltaron los dos picos seguidos del 12403, y la pérdida siguió como antes.
- **Siguiente:** el turno 38, desde el 12492 del respaldo `ludwig2-respaldo-a2`. Ya corrió: es la entrada siguiente.

## 2026-12-22 · tronco4: turno 38, pasos 12492–12749

- **Qué:** el turno 38 del `tronco4`, entero (10.79 h). Terminó por su tope de tiempo.
- **Dónde:** Kaggle 2×T4, cuenta 1, código `d7043ab`. Siguió desde el 12492 del respaldo `ludwig2-respaldo-a2`, con el estado y el primer lote idénticos y sin `changed_args`. Leer el checkpoint tardó 646 s.
- **Archivos:** `results/tronco/tronco4/turno38_cuenta-1.jsonl` y `.relevo.json`. Se restauraron de CRLF, y el usuario de Kaggle del dataset del respaldo queda como `<usuario>`.
- **Resultado:**
  - 257 pasos a 3,505 tokens/s, con pico de 13.35 GiB. El paso mediano tomó 149.6 s. El tronco queda en 4.684B tokens, el 20.8% de los 22.54B.
  - **Val bpb:** 0.7401 en el paso 12492 (la evaluación al reanudar) y en el 12500. El 0.74006 del 12500 es el mínimo del tronco. Por dominio en el 12500: inglés 1.0329, español 0.9130, Python 0.5449, JavaScript 0.4559 y matemática 0.6893. Español y Python marcan mínimos nuevos, y JavaScript y la matemática los marcaron en el 12492 (0.4556 y 0.6891). Del 12250 al 12500 bajó 0.0012.
  - **`z_out`** siguió bajando: de 12.8 a 12.3 por bloques de 50 pasos. **`qk_gain_max`:** 4.90 en las dos. Del 12250 al 12500 subió 0.12.
  - **Picos de pérdida:** dos, en los pasos 12520 (4.7σ) y 12743 (4.8σ). La ventana de `spike_stop` se vacía al reanudar, así que el 12520 contó como el primero. Con los cinco del turno 37 habrían sido 6 de 10.
  - **FP16:** sin saltos, con la escala en 262,144.
  - **La norma del gradiente** promedió 0.100, con un máximo de 0.206 en el paso 12693. La CE de entrenamiento fue 2.283 en los primeros 50 pasos entrenados y 2.275 en los últimos 50.
  - **El balanceo:** el experto más cargado por paso tuvo media 1.36×; 5 de los 255 pasos entrenados pasaron de 2×. El mayor fue 2.36×, en el paso 12653.
  - **Las capas en observación:** el aviso del 12492 nombró a las MoE 0 y 3, y el del 12500, a las MoE 0, 3 y 15.
    - **MoE 0:** lse 5.75 y 5.71, brecha 0.0064 y 0.0067, y z 33.96 y 33.45. El sesgo decide el 78% de sus tokens. Del paso 10500 al 12500, el lse subió 0.55. Su experto más cargado tiene 1.32× y 1.16× en la validación, y la capa que le sigue en lse es la MoE 22, con 2.40 y 2.39. No cruza ningún umbral.
    - **MoE 1:** rango de 0.20 y 0.19 (8.7× y 8.2× la brecha).
    - **MoE 2:** rango de 0.37 y 0.39 (16.0× y 17.5× la brecha). Su experto más cargado tiene 1.62× y 1.54× en la validación.
    - **MoE 3:** rango de 0.74 y 0.73 (39.9× y 39.8× la brecha). Su experto más cargado tiene 1.53× y 1.51× en la validación.
    - **MoE 15:** 1.67× y 2.128× en la validación. El 2.128× es su máximo del tronco, fuera del 3.01× del paso 0; el anterior era 2.104×, en el paso 3750. En su ventana de entrenamiento tiene 1.05×, y el umbral para estudiarla es ~2.5×.
  - **Las muestras:**
    - La greedy tardó 21.4 s en las dos, y la muestreada, 23.0 y 22.9 s. El `rep4` fue 0.47 y 0.35 con greedy, y 0.09 y 0.10 muestreando.
    - **La capital:** Bogotá en las cuatro. **El planeta:** Júpiter solo en la greedy del 12500; las otras dicen Mercurio o Neptuno. **Fibonacci** y **el tren:** ninguna. Son 5 aciertos de 16.
  - **El relevo:**
    - 4 subidas (12564, 12637, 12710 y 12749), cada una seguida de la purga del checkpoint que rotaba.
    - El respaldo fue a `ludwig2-respaldo-b` (el 12749) y tardó 224 s.
    - **El candado no se soltó al primer intento:** `release_failed`, con `Conflict … moved from c06ad3b4`. Va en 18 de los 38 turnos.
- **Conclusión:** turno sano, con el mínimo nuevo de la validación. La MoE 15 marcó su máximo en la validación, lejos del umbral.
- **Siguiente:** el turno 39, desde el 12749 del respaldo `ludwig2-respaldo-b`. Ya corrió: es la entrada siguiente.

## 2026-12-22 · tronco4: turno 39, pasos 12749–12912, otro turno corto

- **Qué:** el turno 39 del `tronco4`, corto (6.90 h). Terminó por su tope de tiempo.
- **Dónde:** Kaggle 2×T4, cuenta 1, código `d7043ab`. Siguió desde el 12749 del respaldo `ludwig2-respaldo-b`, con el estado y el primer lote idénticos y sin `changed_args`. Leer el checkpoint tardó 282 s.
- **Archivos:** `results/tronco/tronco4/turno39_cuenta-1.jsonl` y `.relevo.json`. Se restauraron de CRLF, y el usuario de Kaggle del dataset del respaldo queda como `<usuario>`.
- **Resultado:**
  - 163 pasos a 3,502 tokens/s, con pico de 13.35 GiB. El paso mediano tomó 149.8 s. El tronco queda en 4.769B tokens, el 21.2% de los 22.54B.
  - **Val bpb:** 0.7401 en el paso 12749 (la evaluación al reanudar) y 0.7403 en el 12750. Por dominio en el 12750: inglés 1.0326, español 0.9154, Python 0.5447, JavaScript 0.4550 y matemática 0.6894. Inglés, Python y JavaScript marcan mínimos nuevos: el inglés y JavaScript en el 12749 (1.0324 y 0.4550), y Python en el 12750 (0.5447).
    - Del 12500 al 12750 subió 0.0003, por el español: de 0.9130 a 0.9154, otra racha como las anteriores. Los otros cuatro dominios se movieron menos de 0.001. Del 12250 al 12750 bajó 0.0009.
  - **`z_out`** siguió bajando: de 12.4 a 12.1 por bloques de 50 pasos. Desde el turno 36 bajó de 15.8 a 12.1, y se acerca al 11.3 de antes del episodio del turno 31.
  - **`qk_gain_max`:** 5.03 en las dos. Sigue subiendo: 0.17, 0.12 y 0.13 en los tres tramos de 250 pasos del 12000 al 12750.
  - **Picos de pérdida:** dos, en los pasos 12807 (4.6σ) y 12890 (5.2σ).
  - **FP16:** sin saltos. Desde la duplicación del 12184 van 716 pasos buenos de los 1,000 que hacen falta para la siguiente.
  - **La norma del gradiente** promedió 0.099, con un máximo de 0.158 en el paso 12857. La CE de entrenamiento fue 2.281 en los primeros 50 pasos entrenados y 2.272 en los últimos 50.
  - **El balanceo:** el experto más cargado por paso tuvo media 1.36×; 1 de los 161 pasos entrenados pasó de 2× (2.54×, en el 12774). En los turnos 36 a 39 no hubo expertos muertos en ningún paso.
  - **Las capas en observación:** los dos avisos nombraron a las MoE 0 y 3.
    - **MoE 0:** lse 5.68 y 5.69, brecha 0.0071 en las dos, y z 33.17 y 33.29. El sesgo decide el 77% y el 78% de sus tokens. Del paso 10750 al 12750, el lse subió 0.53. Su experto más cargado tiene 1.28× y 1.29× en la validación, y la capa que le sigue en lse es la MoE 22, con 2.39 y 2.41. No cruza ningún umbral.
      - **Lectura:** desde el paso 11250, en las evaluaciones que no son al reanudar, su lse se mueve entre 5.58 y 5.76, sin tendencia clara. La subida en 2,000 pasos bajó de 1.08 (en el 11500) a 0.53, pero sigue sobre el 0.4 que diría que frena sola. Si en el 13000 su lse queda bajo 5.76, la subida contra el 11000 (5.36) bajaría de 0.4.
    - **MoE 1:** rango de 0.26 y 0.25 (11.5× y 11.3× la brecha).
    - **MoE 2:** rango de 0.38 en las dos (17.0× y 16.8× la brecha). Su experto más cargado tiene 1.52× y 1.62× en la validación.
    - **MoE 3:** rango de 0.75 y 0.74 (43.0× y 42.0× la brecha). Su experto más cargado tiene 1.49× y 1.51× en la validación.
    - **MoE 15:** 1.77× en la validación en las dos, y 1.26× en su ventana de entrenamiento. La más cargada en la validación del 12750 es la MoE 21, con 1.84×.
  - **Las muestras:**
    - La greedy tardó 34.1 y 33.9 s, y la muestreada, 35.7 y 35.6 s. El `rep4` fue 0.44 y 0.49 con greedy, y 0.08 y 0.05 muestreando.
    - **La capital:** Bogotá solo en las greedy. **El planeta:** Neptuno o Urano en las cuatro. **Fibonacci** y **el tren:** ninguna. Son 2 aciertos de 16.
    - **En los turnos 37 a 39:** 10 aciertos de 48 (21%), contra 10 de 16 en el turno 35 y 5 de 8 en el 36. Es como en los turnos 1 a 20 (23–25%). Las respuestas del planeta se revisaron a mano, porque la regla automática cuenta como acierto un «después de Júpiter» (la muestreada del 12241 dice Mercurio).
    - **La validación, en cambio, marcó mínimos en los cinco dominios en estos tres turnos.** El tronco va con LR constante, y cada versión publicada sale de un enfriamiento (LR a 0): la calidad de las respuestas se mide ahí.
  - **El relevo:**
    - 3 subidas (12820, 12893 y 12912), cada una seguida de la purga del checkpoint que rotaba.
    - El respaldo fue a `ludwig2-respaldo-a2` (el 12912) y tardó 175 s. El candado se soltó al primer intento: 18 `release_failed` en 39 turnos.
- **Conclusión:** turno corto y sano. Siguen en observación la MoE 0, `qk_gain_max` y las muestras. En el 13000 se ve si la MoE 0 frena sola.
- **Siguiente:**
  - El turno 40, desde el 12912 del respaldo `ludwig2-respaldo-a2`, con `ludwig2-shards-1` y `ludwig2-shards-2` como entradas. Si su primera evaluación da más de 0.755, se para. Sus evaluaciones son la del 12912 y la del 13000.
  - La escala de FP16 se duplica hacia el paso ~13,200: al final del turno 40 o en el 41.
  - **La prueba en CPU del techo del router (P43):** faltan 1,088 pasos para el 14,000, unos 4 turnos enteros.
  - Quedan 1.81B tokens, unos 13 turnos enteros. La sesión 3 de la T1 (`ludwig2-shards-3`) tiene que estar antes.

## 2026-12-23 · tronco4: turno 40, pasos 12912–13179: mínimos de la validación, y la MoE 0 vuelve a subir

- **Qué:** el turno 40 del `tronco4`, entero (10.75 h). Terminó por su tope de tiempo.
- **Dónde:** Kaggle 2×T4, cuenta 1, código `d7043ab`. Siguió desde el 12912 del respaldo `ludwig2-respaldo-a2`, con el estado y el primer lote idénticos y sin `changed_args`. Leer el checkpoint tardó 672 s.
- **Archivos:** `results/tronco/tronco4/turno40_cuenta-1.jsonl` y `.relevo.json`. Se restauraron de CRLF, y el usuario de Kaggle del dataset del respaldo queda como `<usuario>`.
- **Resultado:**
  - 267 pasos a 3,661 tokens/s, con pico de 13.35 GiB. El paso mediano tomó 143.2 s. El tronco queda en 4.909B tokens, el 21.8% de los 22.54B.
  - **Val bpb:** 0.7387 en el paso 12912 (la evaluación al reanudar) y 0.7386 en el 13000, los mínimos del tronco (el anterior era 0.7401, en el 12500). Por dominio en el 13000: inglés 1.0309, español 0.9130, Python 0.5434, JavaScript 0.4540 y matemática 0.6870. Los cinco marcan mínimos nuevos: el español en el 12912 (0.9108) y los otros cuatro en el 13000.
    - Del 12750 al 12912 bajó 0.0016, con el español de 0.9154 a 0.9108: la racha del turno 39 se deshizo. Del 12912 al 13000, el español volvió a 0.9130 y los otros cuatro bajaron.
  - **`z_out`** siguió bajando: de 12.05 a 11.80 por bloques de 50 pasos. Desde el turno 36 bajó de 15.8 a 11.8.
  - **`qk_gain_max`:** 5.10 y 5.15. Sigue subiendo: 0.12 del 12750 al 13000, como en los tres tramos anteriores (0.17, 0.12 y 0.13).
  - **Picos de pérdida:** cuatro. El 13010 (5.7σ) y el 13011 (4.7σ) van seguidos: es el quinto par seguido del tronco, después del 1158–1159, el 3873–3874, el 4917–4918 y el 12403–12404. Los otros dos, el 13019 (4.2σ) y el 13105 (4.8σ). El turno terminó con 4 en la ventana de 200 pasos; la parada es a los 10.
  - **FP16:** sin saltos. Desde la duplicación del 12184 van 979 pasos buenos: la siguiente llega ~21 pasos entrenados después del 13179, en el turno 41.
  - **La norma del gradiente** promedió 0.098, con un máximo de 0.247 en el paso 13037, dentro de los máximos de los turnos 34 a 39 (0.16–0.46). La CE de entrenamiento fue 2.257 en los primeros 50 pasos entrenados y 2.275 en los últimos 50.
  - **El balanceo:** el experto más cargado por paso tuvo media 1.36×; 1 de los 263 pasos entrenados pasó de 2× (2.03×, en el 13037). No hubo expertos muertos en ningún paso.
  - **Las capas en observación:** los dos avisos nombraron solo a la MoE 3.
    - **MoE 0:** lse 5.69 y 5.95, brecha 0.0067 y 0.0056, y z 33.26 y 36.34. El sesgo decide el 78% de sus tokens en las dos. Su experto más cargado tiene 1.22× y 1.24× en la validación, y la capa que le sigue en lse es la MoE 22, con 2.40 y 2.44. No cruza ningún umbral.
      - **Lectura: volvió a subir.** El 5.95 del 13000 es su lse más alto del tronco (antes, el 5.80 de la evaluación al reanudar del 12241), y su brecha, la más baja. Subió 0.26 del 12750 al 13000, tanto como del 11000 al 11250, y 0.59 del 11000 al 13000: más que el 0.4 que diría que frena sola. Por eso el techo de la P43 entra en el turno 41 (la entrada siguiente).
      - **Su dispersión por token,** √(z − lse²), fue 0.92 y 0.98, y su nivel más 3 dispersiones, 8.46 y 8.88. El aviso nuevo de la P43 salta en 13.
    - **MoE 1:** rango de 0.24 y 0.35 (10.3× y 14.6× la brecha).
    - **MoE 2:** rango de 0.37 y 0.43 (17.0× y 18.8× la brecha). Su experto más cargado tiene 1.48× y 1.52× en la validación.
    - **MoE 3:** rango de 0.81 y 0.73 (48.0× y 41.1× la brecha). Sale en el aviso en todas las evaluaciones desde el paso 6250. Su experto más cargado tiene 1.36× y 1.47× en la validación.
    - **MoE 15:** 1.91× y 1.73× en la validación, la más cargada en las dos, y 1.01× en su ventana de entrenamiento en el 13000.
  - **Las muestras:**
    - La greedy tardó 34.1 y 34.0 s, y la muestreada, 35.8 s en las dos. El `rep4` fue 0.46 y 0.44 con greedy, y 0.04 y 0.11 muestreando.
    - **La capital:** Bogotá en las dos greedy. **El planeta:** Mercurio una vez y la Tierra tres. **Fibonacci:** bien en la greedy del 13000. **El tren:** 60 km/h en la muestreada del 12912. Son 4 aciertos de 16, contados a mano y con `fib_hist.py`.
    - **En los turnos 37 a 40:** 14 aciertos de 64 (22%). La validación, en cambio, marcó mínimos en los cinco dominios.
  - **El relevo:**
    - 4 subidas (12987, 13062, 13138 y 13179), cada una seguida de la purga del checkpoint que rotaba.
    - El respaldo fue a `ludwig2-respaldo-b` (el 13179) y tardó 162 s.
    - **El candado no se soltó al primer intento:** `release_failed`, con `Conflict … moved from 9a5368dc`. Va en 19 de los 40 turnos.
- **Conclusión:** turno entero y sano, con la validación en mínimos en los cinco dominios. La MoE 0 volvió a subir y no frena sola: el techo de la P43 entra en el turno 41.
- **Siguiente:**
  - El turno 41, desde el 13179 del respaldo `ludwig2-respaldo-b`, con el código de la P43 (la entrada siguiente) y `ludwig2-shards-1` y `ludwig2-shards-2` como entradas. Si su primera evaluación da más de 0.755, se para. Sus evaluaciones son la del 13179 y la del 13250.
  - La escala de FP16 se duplica en el turno 41, hacia el paso ~13,200.
  - Quedan 1.667B tokens, unos 12 turnos enteros. La sesión 3 de la T1 (`ludwig2-shards-3`) tiene que estar antes.

## 2026-12-23 · El techo del nivel del router (P43) entra en el turno 41

- **Qué:** el techo del nivel del router (P43), el espejo del piso de la P33/P34, con peso 0.05 y τ = 7 (`router_ceiling` y `router_ceiling_lse` en `configs/tronco_v4.json`), y dos avisos nuevos en la vigilancia de cada evaluación. Lo decidió Pipe el 23 de diciembre de 2026, después del laboratorio de CPU y de una segunda opinión de Gemini. Entra en el turno 41.
  - Desde el 22 de diciembre ya no hay chat de diseño. Cada propuesta pasa antes por el laboratorio de CPU, con sus criterios escritos antes de correrla; las grandes llevan además una segunda opinión de otra familia de modelos, y decide Pipe.
- **Dónde:** en el PC, en CPU (torch 2.15.0, transformers 5.22.2). El laboratorio es el AFMoE de 7M de `results/diagnostico_moe/moe_lab.py`, con el router, el balanceador y el piso del repo. Las pruebas de `train.py` corrieron con los 2 procesos lanzados a mano, porque en Windows `torchrun` necesita libuv; el script y sus comprobaciones son los mismos.
- **Archivos:** en `results/diagnostico_moe/`:
  - `runs/P43_*`: las 5 corridas del laboratorio;
  - `p43_tabla.py` → `p43_tabla.txt`, `p43_cruce.py` → `p43_cruce.txt` y `p43_tronco.py` → `p43_tronco.txt`;
  - `p43_revision/`: el resumen que se le mandó a Gemini y su respuesta.

  Las dos rutas locales de las filas de config de las corridas quedan como `<repo con la P43>` y `<datos>`, y las de `p43_cruce.txt`, como `<old>` y `<new>`. En la respuesta de Gemini, un nombre queda como `<autor>`.
- **Por qué:** el lse de la MoE 0 pasó de 4.41 en el paso 9000 a 5.95 en el 13000. Subió 0.59 en 2,000 pasos, más que el 0.4 que diría que frena sola (la entrada anterior). Nada lo frena: `router_z` vale 0 (P30), y solo el weight decay del router tira hacia abajo. Las otras 22 capas MoE estaban en 1.59–2.44 en el 13000 (`p43_tronco.txt` y `turno40_cuenta-1.jsonl`).
- **El cambio:**
  - **El término:** `router_ceiling × relu(lse.mean() − router_ceiling_lse)²` por capa MoE, sumado y dividido entre las 23 capas, igual que el piso. Vale exactamente 0 mientras ninguna capa pase de τ.
  - **El código:** `moe_losses` devuelve también el término del techo, en una tupla de 9 en vez de 8; tiene una sola llamada, en `afmoe.py`. `train.py` tiene `--router-ceiling` (0 por defecto: apagado) y `--router-ceiling-lse` (8 por defecto).
  - **Los registros:**
    - cada paso escribe el término del techo con 3 cifras significativas (`router_ceiling`), así que solo vale 0 mientras no actúa;
    - al reanudar, la fila `resume` trae `new_args`, los argumentos que el código del checkpoint no tenía.
  - **La vigilancia de cada evaluación** (P30, P31) avisa también de dos cosas:
    - una capa a menos de 1 del techo (sobre 6);
    - una capa cuyo nivel más 3 dispersiones entre los tokens, √(z − lse²), pase de 13. En el `tronco4`, hasta el paso 13000, lo más alto fue 10.06 (la MoE 3, en el 6750), y lo de la MoE 0, 8.88 (en el 13000).

    La fila `router_layer_watch` trae ahora la dispersión de cada capa nombrada. Solo avisa: no detiene la corrida.
- **El laboratorio** (`p43_tabla.txt`):
  - **Cómo:** 600 pasos por corrida, 250 de calentamiento. La capa 0 recibe un empuje hacia arriba, `−0.003 × lse.mean()` en la pérdida, y el techo va en τ 4.5.
  - **Los criterios, escritos antes de correrlo:** (1) que frene una capa que sube, (2) que no toque las otras capas ni la pérdida y (3) que no cambie ni un bit mientras no actúa.
  - **Sin techo,** la capa empujada pasó de 3.92 de media en los pasos 0–49 a 26.03 en el paso 600.
    - Su brecha valió exactamente 0 por primera vez en el paso 348 (lse 12.18), y en todos los pasos desde el 370 (lse 12.97).
    - Su experto más cargado, en promedio de 50 pasos, pasó de 2× en lse 16.59 y de 5× en 19.12. El de las corridas base estuvo en 1.42–1.56.
  - **Criterio 1, cumplido:** con techo, la capa empujada se quedó un poco por debajo del exceso de equilibrio δ = empuje × n / (2w), sin rebotar.
    - Con el peso que equivale por capa a 0.046 en el tronco, quedó 0.66 sobre τ (predicho 0.75).
    - Con el que equivale a 0.01, quedó 3.24 sobre τ (predicho 3.45).
    - El weight decay también tira hacia abajo, así que la cuenta es una cota. Los dos techos actuaron por primera vez en el paso 108.
  - **Criterio 2, cumplido:** el nivel de las otras capas y la carga de todas quedaron como en las corridas sin empuje. La validación del paso 500 fue 3.1456 y 3.1461 con techo, 3.1366–3.1425 sin empuje y 3.1571 con el empuje solo.
  - **Criterio 3, cumplido,** con la suite (C, C0 y CR en `scripts/test_train_cpu.py`: PASS) y con `p43_cruce.txt`.
    - Un checkpoint escrito por el código de `d7043ab` se reanudó con el código nuevo y el techo prendido en 0.05 y τ 7, sobre el nivel.
    - El estado y el primer lote salieron idénticos, y los pasos 3–7 y las evaluaciones, iguales bit a bit a los de la corrida del código viejo.
    - `new_args` muestra los dos argumentos nuevos.
- **La segunda opinión de Gemini** (`p43_revision/`), sobre el resumen del 22 de diciembre, que proponía peso 0.01 y τ = 8:
  - **Se aceptó:**
    - **La estimación de un exceso de ~0.03 en el tronco no vale:** con AdamW, la velocidad de subida no mide la fuerza del empuje. Con un empuje como el del laboratorio, el peso 0.01 dejaría a la MoE 0 3.45 sobre τ, y 0.05, 0.69. El techo vale 0 mientras no actúa, así que un peso mayor no cuesta nada hasta que hace falta.
    - **τ = 7 en vez de 8:** con todos los logits en un mismo nivel, la pendiente de la sigmoide es ~3× menor en lse 7 que en 5.7, y ~8× menor en 8 (su tabla). 7 queda 1.05 sobre el lse más alto de la MoE 0.
    - **Registrar más:** los argumentos nuevos al reanudar (`new_args`) y el término del techo con más resolución. Con 6 decimales, un exceso de 0.003 o menos se registraba como 0.
    - **Mirar la cola de los tokens y no solo la media:** de ahí sale el aviso del nivel más 3 dispersiones.
    - **Dejar escrito que el techo no protege de una degradación lenta por debajo de τ.**
  - **No se aceptó:**
    - **Una prueba bit a bit en T4 con FP16:** en GPU, dos corridas iguales ya no salen iguales bit a bit (P28), así que no hay con qué comparar. El argumento sigue en pie allí: un término que vale exactamente 0 suma exactamente 0 a la pérdida y a cada gradiente.
    - **El cambio de la tupla de `moe_losses`:** tiene una sola llamada.
    - **`seq_aux` como causa principal de la subida.** El signo está bien: con puntajes normalizados, su derivada respecto al nivel común empuja hacia arriba. Pero en el laboratorio, con el mismo `seq_aux` (4.6 veces el del tronco por capa) y sin empuje, el nivel de las 5 capas bajó de 3.90–4.00 de media en los pasos 0–49 a 3.55–3.72 en los 550–599. Y en el tronco, las otras 22 capas, con el mismo `seq_aux`, están en 1.59–2.44.
    - **La vida media del weight decay del router (~13,860 pasos) como explicación de por qué la MoE 0 se quedó quieta desde el ~11,250:** el weight decay actúa igual desde el fin del calentamiento (paso 2000), y en el turno 40 la MoE 0 volvió a subir.
  - **Queda abierto:**
    - medir, sobre un checkpoint, el empuje de `seq_aux` sobre el nivel de la MoE 0 contra el de la CE;
    - su medida lse − (media de los logits + ln 44), que separa el nivel común de un experto que se dispara: con un experto disparado, el techo le cargaría casi todo el empuje a él. Hoy lo que sube es el nivel común (P42), y se mira si la vigilancia nombra a la MoE 0 por el techo.
- **Una corrección:** el resumen para Gemini y el mensaje a Pipe del 22 de diciembre decían que, sin techo, la brecha llegaba a cero exacto "desde lse ~15". Es ~13: por primera vez en 12.18, y en todos los pasos desde 12.97 (`p43_tabla.txt`), como había calculado el modelo de una capa de la P42. Los archivos de `p43_revision/` quedan como se mandaron.
- **Los commits:** `b00aaa9` tiene el código, la receta, `DECISIONS.md` (la fila P43 y el aviso en la P30), `DISENO.md` (la nota del 23 de diciembre y la fila de la vigilancia en la tabla de alarmas) y los archivos del laboratorio. El commit de esta entrada pone `b00aaa9` como `COMMIT` del notebook del tronco, y agrega los dos avisos nuevos a lo que el notebook dice que hay que mirar mientras corre.
- **Conclusión:** el techo entra en el turno 41. Mientras la MoE 0 siga bajo 7, el entrenamiento no cambia. Si pasa de 7, el techo la empuja de vuelta solo, a cualquier hora.
- **Siguiente, en el turno 41:**
  - la fila `resume`: `state_exact` true, `changed_args` vacío y `new_args` con `router_ceiling` 0.05 y `router_ceiling_lse` 7.0;
  - `router_ceiling` en 0.0 en todos los pasos, mientras la MoE 0 siga bajo 7;
  - si el lse de la MoE 0 pasa de 6.0, la vigilancia la nombra: es el aviso de que se acerca al techo, no una alarma;
  - la escala de FP16 se duplica hacia el paso ~13,200;
  - las evaluaciones del 13179 y del 13250.

## 2026-12-24 · tronco4: turno 41, pasos 13179–13451: el primero con el techo del router (P43)

- **Qué:** el turno 41 del `tronco4`, entero (10.77 h), el primero con el techo del nivel del router (P43). Terminó por su tope de tiempo.
- **Dónde:** Kaggle 2×T4, cuenta 1, código `b00aaa9`. Siguió desde el 13179 del respaldo `ludwig2-respaldo-b`, con el estado y el primer lote idénticos. Leer el checkpoint tardó 638 s.
- **Archivos:** `results/tronco/tronco4/turno41_cuenta-1.jsonl` y `.relevo.json`. Se restauraron de CRLF, y el usuario de Kaggle del dataset del respaldo queda como `<usuario>`.
- **El techo entró como se esperaba** (la entrada anterior):
  - la fila `resume` trae `changed_args` vacío y `new_args` con `router_ceiling` 0.05 y `router_ceiling_lse` 7.0;
  - el término del techo (`router_ceiling`) valió 0.0 en los 272 pasos: la MoE 0 nunca pasó de 7.
- **Resultado:**
  - 272 pasos a 3,720 tokens/s, con pico de 13.35 GiB. El paso mediano tomó 141.2 s. El tronco queda en 5.052B tokens, el 22.4% de los 22.54B.
  - **Val bpb:** 0.7383 en el paso 13179 (la evaluación al reanudar) y 0.7382 en el 13250, los mínimos del tronco (el anterior era 0.7386, en el 13000). Por dominio en el 13250: inglés 1.0297, español 0.9136, Python 0.5418, JavaScript 0.4548 y matemática 0.6865.
    - Cuatro de los cinco marcan mínimos nuevos: el inglés y Python en el 13250, y JavaScript (0.4533) y matemática (0.6844) en el 13179. El español queda sobre su mínimo (0.9108, en el 12912), con 0.9160 y 0.9136.
  - **`z_out`** siguió bajando: de 11.42 a 10.06 por bloques de 50 pasos.
  - **`qk_gain_max`:** 5.24 y 5.28. Sube 0.12 por cada 250 pasos: del 12500 al 12750, al 13000 y al 13250.
  - **Picos de pérdida:** uno, el 13195 (4.9σ). El turno terminó con 1 en la ventana de 200 pasos.
  - **FP16:** la escala se duplicó en el paso 13200, de 262,144 a 524,288, como se esperaba, y no hubo saltos.
  - **La norma del gradiente** promedió 0.098, con un máximo de 0.161 en el paso 13324. La CE de entrenamiento fue 2.301 en los primeros 50 pasos entrenados y 2.280 en los últimos 50.
  - **El balanceo:** el experto más cargado por paso tuvo media 1.36×. 4 de los 271 pasos entrenados pasaron de 2×, con un máximo de 2.41× en el 13306; en los turnos 28 a 39 fueron de 1 a 5 por turno, con máximos de 2.16× a 4.35×. No hubo expertos muertos en ningún paso.
  - **Las capas en observación:**
    - **MoE 0:** lse 5.93 y 5.86, brecha 0.0055 y 0.0059, y z 36.17 y 35.23. El sesgo decide el 79% y el 81% de sus tokens. Su experto más cargado tiene 1.20× en las dos validaciones, y la capa que le sigue en lse es la MoE 22, con 2.42 en las dos.
      - **El aviso la nombró en el 13250** por dos umbrales de la P31: el sesgo decide el 81% (> 80%) y su rango es 22.2× la brecha (> 20×). En los turnos 28 a 39 salía en casi todas las evaluaciones; en el turno 40, con el 78%, no salió. Los avisos de la P43 no la nombraron: su nivel está bajo 6, y su nivel más 3 dispersiones fue 8.85 y 8.71, bajo 13.
      - **Lectura:** la brecha del 13179, 0.0055, es la más baja del tronco, pero el lse bajó un poco. Subió 0.24 del 11250 al 13250, menos que el 0.4 que según la P42 dice que frena sola (en el turno 40 fueron 0.59). Es una sola medida: se anota y se sigue mirando, y el techo queda puesto igual.
    - **MoE 1:** rango de 0.19 y 0.23 (8.2× y 10.4× la brecha).
    - **MoE 2:** rango de 0.37 y 0.39 (16.5× y 17.5× la brecha). Su experto más cargado tiene 1.43× y 1.52× en la validación.
    - **MoE 3:** rango de 0.78 y 0.80 (42.8× y 44.8× la brecha). Sale en el aviso en todas las evaluaciones desde el paso 6250. Su experto más cargado tiene 1.39× y 1.41× en la validación.
    - **MoE 15:** 1.55× y 1.91× en la validación, y 1.01× en su ventana de entrenamiento en el 13250. En el 13179, la más cargada en la validación fue la MoE 17, con 1.68×.
    - **Las capas más bajas:** la MoE 2 (1.68) en el 13179 y la MoE 5 (1.67) en el 13250, sobre el piso de 1.5. El piso actuó en el 54% de los pasos, con una mediana de 7e-6.
  - **Las muestras:**
    - La greedy tardó 22.7 y 21.4 s, y la muestreada, 24.7 y 23.0 s; en el turno 40 tardaron 34–36 s. El `rep4` fue 0.31 y 0.30 con greedy, y 0.08 y 0.14 muestreando.
    - **La capital:** Bogotá en las cuatro. **El planeta:** Júpiter en la muestreada del 13179, y Mercurio en las dos greedy. **Fibonacci:** bien en las dos greedy. **El tren:** 60 km/h en la muestreada del 13250. Son 8 aciertos de 16, contados a mano.
    - `fib_hist.py` también da 8, con un error para cada lado. No cuenta la capital de la muestreada del 13179, que empieza con "la ciudad de Bogotá". Y cuenta como Júpiter la greedy del 13250, que dice Mercurio ("después de Júpiter y Saturno").
    - **Es el mejor turno desde el 36** (5 de 8). En los turnos 37 a 40 fueron 14 de 64.
  - **El relevo:**
    - 4 subidas (13255, 13332, 13409 y 13451), cada una seguida de la purga del checkpoint que rotaba.
    - El respaldo fue a `ludwig2-respaldo-a2` (el 13451) y tardó 261 s.
    - **El candado se soltó al primer intento.** `release_failed` sigue en 19 de los 41 turnos.
- **Conclusión:** turno entero y sano, el primero con el techo. El techo entró sin cambiar nada: su término valió 0 en todos los pasos. La validación volvió a marcar mínimos, y la MoE 0 bajó un poco.
- **Siguiente:**
  - El turno 42, desde el 13451 del respaldo `ludwig2-respaldo-a2`, con el mismo código (`b00aaa9`) y `ludwig2-shards-1` y `ludwig2-shards-2` como entradas. Su fila `resume` tiene que traer `changed_args` y `new_args` vacíos. Si su primera evaluación da más de 0.755, se para. Sus evaluaciones son la del 13451 y la del 13500.
  - Quedan 1.525B tokens, unos 10.7 turnos enteros. La sesión 3 de la T1 (`ludwig2-shards-3`) tiene que estar antes.

## 2026-12-24 · tronco4: turno 42, pasos 13451–13721: la MoE 0 pasa de 6 y salta el aviso del techo

- **Qué:** el turno 42 del `tronco4`, entero (10.89 h). Terminó por su tope de tiempo.
- **Dónde:** Kaggle 2×T4, cuenta 1, código `b00aaa9`. Siguió desde el 13451 del respaldo `ludwig2-respaldo-a2`, con el estado y el primer lote idénticos, y sin `changed_args` ni `new_args`. Leer el checkpoint tardó 300 s.
- **Archivos:** `results/tronco/tronco4/turno42_cuenta-1.jsonl` y `.relevo.json`. Se restauraron de CRLF, y el usuario de Kaggle del dataset del respaldo queda como `<usuario>`.
- **Resultado:**
  - 270 pasos a 3,656 tokens/s, con pico de 13.35 GiB. El paso mediano tomó 143.2 s. El tronco queda en 5.194B tokens, el 23.0% de los 22.54B.
  - **Val bpb:** 0.7366 en el paso 13451 (la evaluación al reanudar) y 0.7357 en el 13500, los mínimos del tronco (el anterior era 0.7382, en el 13250). Por dominio en el 13500: inglés 1.0264, español 0.9111, Python 0.5399, JavaScript 0.4524 y matemática 0.6839.
    - Cuatro de los cinco marcan mínimos nuevos en el 13500. El español queda a 0.0003 de su mínimo (0.9108, en el 12912).
  - **`z_out`:** casi plano, de 10.29 a 10.06 por bloques de 50 pasos, con un mínimo de 9.94.
  - **`qk_gain_max`:** 5.31 y 5.33. Del 13250 al 13500 subió 0.055, la mitad que en cada uno de los tres tramos anteriores (0.12).
  - **Picos de pérdida:** uno, el 13607 (4.1σ). El turno terminó con 1 en la ventana de 200 pasos.
  - **FP16:** sin saltos, con la escala en 524,288 todo el turno. La próxima duplicación llega 1,000 pasos buenos después de la del 13200, hacia el paso ~14,200.
  - **La norma del gradiente** promedió 0.098, con un máximo de 0.230 en el paso 13511. La CE de entrenamiento fue 2.276 en los primeros 50 pasos entrenados y 2.262 en los últimos 50.
  - **El balanceo:** el experto más cargado por paso tuvo media 1.36×. 3 de los 269 pasos entrenados pasaron de 2×, con un máximo de 2.54× en el 13680. No hubo expertos muertos en ningún paso.
  - **Las capas en observación:** el aviso nombró a las MoE 0, 3 y 15 en las dos evaluaciones.
    - **MoE 0:** lse 6.00 y 6.10, brecha 0.0059 y 0.0053, y z 36.97 y 38.27. El sesgo decide el 78% y el 81% de sus tokens. Su experto más cargado tiene 1.28× y 1.23× en la validación, y la capa que le sigue en lse es la MoE 22, con 2.44 y 2.45.
      - **El aviso de la P43 saltó por primera vez,** en el 13500: su lse, 6.10, pasó de 6, a menos de 1 del techo. La entrada de la P43 lo esperaba: solo dice que se acerca al techo. En el 13451 la nombró solo su rango (20.3× la brecha), con el lse en 5.9995. En el 13500 la nombraron además el sesgo (81%) y el rango (27.3×).
      - **Lectura:** el 6.10 es su lse más alto del tronco, y la brecha del 13500, la más baja. Subió 0.38 del 11500 al 13500, otra vez menos que el 0.4 de la P42, pero en los últimos 500 pasos subió 0.15 (de 5.95 a 6.10). El techo sigue sin actuar: su término valió 0.0 en los 270 pasos. Su nivel más 3 dispersiones fue 8.96 y 9.15, bajo 13.
    - **MoE 1:** rango de 0.28 y 0.25 (10.9× y 11.0× la brecha).
    - **MoE 2:** rango de 0.46 y 0.49 (19.5× y 19.9× la brecha), cerca de los 20× del aviso. Su experto más cargado tiene 1.57× y 1.61× en la validación.
    - **MoE 3:** rango de 0.80 y 0.72 (45.6× y 40.0× la brecha). Sale en el aviso en todas las evaluaciones desde el paso 6250. Su experto más cargado tiene 1.44× y 1.47× en la validación.
    - **MoE 15:** 2.05× y 2.06× en la validación, la más cargada en las dos, y 1.01× en su ventana de entrenamiento en el 13500. El aviso la nombró por eso. Ya había pasado de 2× en la validación en el 3750, el 12000 y el 12500 (2.13×); su umbral de estudio es ~2.5× (turno 13).
    - **Las capas más bajas:** la MoE 2 (1.67) en el 13451 y la MoE 3 (1.65) en el 13500, sobre el piso de 1.5. El piso actuó en el 49% de los pasos, con una mediana de 4e-6.
  - **Las muestras:**
    - La greedy tardó 33.8 y 33.7 s, y la muestreada, 35.6 y 35.3 s, como en el turno 40 (en el 41, 21–25 s). El `rep4` fue 0.26 y 0.20 con greedy, y 0.16 y 0.05 muestreando.
    - **La capital:** Bogotá en la greedy del 13451 y en la muestreada del 13500, y Medellín en las otras dos. **El planeta:** Júpiter en las dos greedy. **Fibonacci:** bien en las dos del 13451. **El tren:** 60 km/h en la greedy del 13500. Son 7 aciertos de 16, contados a mano.
    - `fib_hist.py` da 8: cuenta como Júpiter la muestreada del 13451, que dice que el más grande es Saturno.
    - **En los turnos 41 y 42:** 15 aciertos de 32.
  - **El relevo:**
    - 4 subidas (13525, 13601, 13677 y 13721), cada una seguida de la purga del checkpoint que rotaba.
    - El respaldo fue a `ludwig2-respaldo-b` (el 13721) y tardó 187 s.
    - **El candado no se soltó al primer intento:** `release_failed`, con `Conflict … moved from 9e9bba79`. Va en 20 de los 42 turnos.
- **Conclusión:** turno entero y sano, con la validación en mínimos. La MoE 0 pasó de 6 y saltó el aviso del techo, como se esperaba; el techo todavía no actúa.
- **Siguiente:**
  - El turno 43, desde el 13721 del respaldo `ludwig2-respaldo-b`, con el mismo código y `ludwig2-shards-1` y `ludwig2-shards-2` como entradas. Si su primera evaluación da más de 0.755, se para. Sus evaluaciones son la del 13721 y la del 13750.
  - En cada turno, la MoE 0. Si su lse pasa de 7, el término del techo deja de valer 0, y su efecto se mira en el lse, la brecha y la validación.
  - Quedan 1.383B tokens, unos 9.8 turnos enteros. La sesión 3 de la T1 (`ludwig2-shards-3`) tiene que estar antes.

## 2026-12-25 · tronco4: turno 43, pasos 13721–13985: el techo actúa por primera vez, en un paso

- **Qué:** el turno 43 del `tronco4`, entero (10.91 h). Terminó por su tope de tiempo.
- **Dónde:** Kaggle 2×T4, cuenta 1, código `b00aaa9`. Siguió desde el 13721 del respaldo `ludwig2-respaldo-b`, con el estado y el primer lote idénticos, y sin `changed_args` ni `new_args`. Leer el checkpoint tardó 215 s.
- **Archivos:** `results/tronco/tronco4/turno43_cuenta-1.jsonl` y `.relevo.json`. Se restauraron de CRLF, y el usuario de Kaggle del dataset del respaldo queda como `<usuario>`.
- **Resultado:**
  - 264 pasos a 3,568 tokens/s, con pico de 13.35 GiB. El paso mediano tomó 146.9 s. El tronco queda en 5.332B tokens, el 23.7% de los 22.54B.
  - **Val bpb:** 0.7344 en el paso 13721 (la evaluación al reanudar) y 0.7344 en el 13750, los mínimos del tronco (el anterior era 0.7357, en el 13500). Por dominio en el 13750: inglés 1.0228, español 0.9081, Python 0.5395, JavaScript 0.4532 y matemática 0.6846.
    - El español marcó mínimo en el 13721, 0.9064: el primero desde el 12912 (0.9108). El inglés y Python también marcan mínimos. JavaScript y matemática quedan apenas sobre los suyos (0.4524 y 0.6839, en el 13500).
  - **`z_out`** subió de 9.96 a 11.20 por bloques de 50 pasos; en el turno 42 había quedado en ~10.
  - **`qk_gain_max`:** 5.38 y 5.39. Subió 0.063 del 13500 al 13750, al ritmo más lento del turno 42.
  - **Picos de pérdida:** dos, el 13745 (4.1σ) y el 13917 (6.1σ). El turno terminó con 2 en la ventana de 200 pasos.
  - **FP16:** un salto, en el paso 13754, el primero desde el 11177 (turno 31). La escala, que se había duplicado a 524,288 en el 13200, volvió a 262,144. Ese paso no tuvo nada raro (CE 2.265, el experto más cargado en 1.27×), ni los siguientes. La próxima duplicación llega 1,000 pasos buenos después, hacia el ~14,760.
  - **La norma del gradiente** promedió 0.097, con un máximo de 0.194 en el paso 13867. La CE de entrenamiento fue 2.249 en los primeros 50 pasos entrenados y 2.229 en los últimos 50.
  - **El balanceo:** el experto más cargado por paso tuvo media 1.36×. 4 de los 261 pasos entrenados pasaron de 2×, con un máximo de 3.21× en el 13938; en ese paso la CE fue 2.429, y en el siguiente, 2.022. En los turnos 28 a 42, el máximo de cada turno fue de 2.03× a 4.35×. No hubo expertos muertos en ningún paso.
  - **El techo actuó por primera vez, en un solo paso:** en el 13867 su término valió 1.08e-05, y 0.0 en los otros 263.
    - El término es la media de los 32 micro-lotes del paso (16 por GPU). Si solo la MoE 0 pasó de 7, pasó por entre 0.016 (en los 32) y 0.09 (en uno solo).
    - En ese paso, `z_router` saltó de 6.42 a 6.81 y volvió a 6.30 en el siguiente. La norma del gradiente fue la más alta del turno (0.194), el experto más cargado llegó a 2.47× y el piso valió 0.00042.
    - El paso viene justo después de un guardado periódico, pero en los turnos 38 a 43 los pasos que siguen a un guardado son normales: fue el lote. Saltos de `z_router` de ese tamaño ya habían salido en otros turnos: 0.42 en el 42 y 0.40 en el 39, entre dos pasos seguidos.
  - **Las capas en observación:** el aviso nombró a las MoE 0 y 3 en el 13721, y a las MoE 0, 2 y 3 en el 13750.
    - **MoE 0:** lse 6.49 y 6.31, brecha 0.0036 y 0.0042, y z 43.17 y 40.86. El sesgo decide el 78% y el 77% de sus tokens. Su experto más cargado tiene 1.24× y 1.18× en la validación, y la capa que le sigue en lse es la MoE 22, con 2.43 y 2.45.
      - **Lectura:** el 6.49 es su lse más alto del tronco, y la brecha del 13721, la más baja (0.0053 en el 13500). Subió 0.72 del 11750 al 13750, más que el 0.4 de la P42.
      - `z_router`, la media de las 23 capas, sigue sobre todo a la MoE 0. Por bloques de 50 pasos, subió de 6.21 a 6.50 en el turno 42 y bajó de 6.38 a 6.07 en este: el nivel sube y baja.
      - Su nivel más 3 dispersiones fue 9.62 y 9.33, bajo 13. La brecha sigue sobre el 0.001 de la P42.
    - **MoE 1:** rango de 0.30 y 0.25 (12.4× y 10.7× la brecha).
    - **MoE 2:** rango de 0.42 y 0.47 (17.7× y 20.1× la brecha). En el 13750 pasó los 20× del aviso, que la nombró. Su experto más cargado tiene 1.60× y 1.45× en la validación.
    - **MoE 3:** rango de 0.78 y 0.79 (45.8× y 44.2× la brecha). Sale en el aviso en todas las evaluaciones desde el paso 6250. Su experto más cargado tiene 1.44× y 1.47× en la validación.
    - **MoE 15:** 1.91× y 1.87× en la validación, de nuevo bajo 2×; es la más cargada en las dos. En su ventana de entrenamiento del 13750 tiene 1.01×.
    - **Las capas más bajas:** la MoE 5 (1.63) en el 13721 y la MoE 3 (1.68) en el 13750, sobre el piso de 1.5. El piso actuó en el 46% de los pasos, con una mediana de 5e-6.
  - **Las muestras:**
    - La greedy tardó 33.6 y 33.7 s, y la muestreada, 35.4 y 35.3 s. El `rep4` fue 0.29 y 0.35 con greedy, y 0.12 y 0.08 muestreando.
    - **La capital:** Bogotá en las dos greedy ("la ciudad de Bogotá, capital del país") y Medellín en la muestreada del 13750; la muestreada del 13721 no responde. **El planeta:** Júpiter en la muestreada del 13750, y Saturno en las dos greedy. **Fibonacci:** bien en las dos del 13721. **El tren:** 60 km/h en las dos del 13750. Son 7 aciertos de 16, contados a mano.
    - `fib_hist.py` da 5: no cuenta las dos capitales greedy, que empiezan con "la ciudad de Bogotá".
    - **En los turnos 41 a 43:** 22 aciertos de 48.
  - **El relevo:**
    - 4 subidas (13793, 13867, 13941 y 13985), cada una seguida de la purga del checkpoint que rotaba.
    - El respaldo fue a `ludwig2-respaldo-a2` (el 13985) y tardó 359 s.
    - **El candado se soltó al primer intento.** `release_failed` sigue en 20 de los 43 turnos.
- **Conclusión:** turno entero y sano, con la validación en mínimos y el español bajando otra vez. El techo actuó por primera vez, en un solo paso y con un término mínimo. El FP16 tuvo un salto aislado, sin nada raro alrededor.
- **Siguiente:**
  - El turno 44, desde el 13985 del respaldo `ludwig2-respaldo-a2`, con el mismo código y `ludwig2-shards-1` y `ludwig2-shards-2` como entradas. Si su primera evaluación da más de 0.755, se para. Sus evaluaciones son la del 13985, la del 14000 y, si llega a 265 pasos, la del 14250.
  - Si `z_out` sigue subiendo, se compara con el episodio del turno 31 (de 11.2 a ~15.9).
  - Quedan 1.245B tokens, unos 9.0 turnos enteros. La sesión 3 de la T1 (`ludwig2-shards-3`) tiene que estar antes.

## 2026-12-25 · tronco4: turno 44, pasos 13985–14250: la validación baja a 0.7318 y `qk_gain_max` da su mayor salto

- **Qué:** el turno 44 del `tronco4`, entero (10.88 h). Terminó por su tope de tiempo, justo en el paso 14250.
- **Dónde:** Kaggle 2×T4, cuenta 1, código `b00aaa9`. Siguió desde el 13985 del respaldo `ludwig2-respaldo-a2`, con el estado y el primer lote idénticos, y sin `changed_args` ni `new_args`. Leer el checkpoint tardó 331 s.
- **Archivos:** `results/tronco/tronco4/turno44_cuenta-1.jsonl` y `.relevo.json`. Se restauraron de CRLF, y el usuario de Kaggle del dataset del respaldo queda como `<usuario>`.
- **Resultado:**
  - 265 pasos a 3,590 tokens/s, con pico de 13.35 GiB. El paso mediano tomó 146.0 s. El tronco queda en 5.471B tokens, el 24.3% de los 22.54B.
  - **Val bpb:** 0.7318 en el paso 13985 (la evaluación al reanudar) y 0.7318 en el 14000, los mínimos del tronco (el anterior era 0.7344, en el 13750). Por dominio en el 14000: inglés 1.0156, español 0.9051, Python 0.5396, JavaScript 0.4509 y matemática 0.6849.
    - Inglés, español y JavaScript marcan mínimos en las dos evaluaciones. Python queda a 0.0001 del suyo (0.5395, en el 13721), y matemática da 0.6845 y 0.6849, sobre su 0.6839 del 13500.
    - **La evaluación del 14250 no corrió en este turno:** el tope de tiempo llegó justo en ese paso, y el bucle revisa el tiempo antes de evaluar (`scripts/train.py`, la línea 863 va antes que la 882). La hace el turno 45 al reanudar. En la entrada del turno 43 escribí que la haría este turno.
  - **`qk_gain_max`:** 5.62 y 5.63. Subió 0.237 del 13750 al 14000, el tramo de 250 pasos que más subió en el tronco (el anterior, 0.174, del 11500 al 11750).
    - Casi todo pasó en la segunda mitad del turno 43: +0.223 del 13750 al 13985, donde también subió `z_out` y hubo un salto del FP16.
    - Es el producto de los pesos más grandes de `q_norm` y `k_norm` en una misma capa, que con QK-norm acota los logits de la atención. No tiene alarma.
  - **`z_out`** se quedó quieto: entre 10.78 y 10.94 por bloques de 50 pasos, con un máximo de 12.27 en el paso 14111. La subida del turno 43 no siguió.
  - **Picos de pérdida:** dos, el 14212 (8.5σ) y el 14249 (5.2σ), el último paso del turno. El turno terminó con 2 en la ventana de 200 pasos.
  - **FP16:** ningún salto; la escala quedó en 262,144 todo el turno. La próxima duplicación sigue hacia el ~14,760.
  - **La norma del gradiente** promedió 0.096, con un máximo de 0.139 en el paso 14182: el máximo más bajo de los turnos 36 a 44. La CE de entrenamiento fue 2.212 en los primeros 50 pasos entrenados y 2.243 en los últimos 50.
  - **El balanceo:** el experto más cargado por paso tuvo media 1.35× y un máximo de 1.82×, en el 14243. Es el primer turno sin pasos sobre 2× desde el 24 (1.99×). No hubo expertos muertos en ningún paso.
  - **El techo** valió 0.0 en los 265 pasos: la MoE 0 no pasó de 7.
  - **Las capas en observación:** el aviso nombró a las MoE 0 y 3 en las dos evaluaciones, las dos porque el rango del sesgo pasa de 20× la brecha.
    - **MoE 0:** lse 5.77 y 5.90, brecha 0.0068 y 0.0062, y z 34.19 y 35.84. El sesgo decide el 76% y el 75% de sus tokens, con un rango de 21.7× y 21.2× la brecha. Su experto más cargado tiene 1.28× y 1.21× en la validación, y la capa que le sigue en lse es la MoE 22, con 2.44 y 2.45.
      - **Lectura:** volvió bajo 6, después del 6.49 y el 6.31 del turno 43, así que el aviso de cercanía al techo no saltó. Subió 0.32 del 12000 al 14000, bajo el 0.4 de la P42; pero la misma medida dio 0.24 en el 13250 y 0.72 en el 13750: salta mucho entre evaluaciones.
      - `z_router` estuvo entre 6.16 y 6.31 por bloques de 50 pasos, más alto al final del turno.
      - Su nivel más 3 dispersiones fue 8.69 y 8.90, bajo 13. La brecha sigue sobre el 0.001 de la P42.
    - **MoE 1:** rango de 0.23 (10.2× y 10.0× la brecha).
    - **MoE 2:** rango de 0.32 y 0.36 (13.7× y 15.5× la brecha), de nuevo bajo los 20× del aviso.
    - **MoE 3:** rango de 0.82 (46.6× y 46.5× la brecha). Sale en el aviso en todas las evaluaciones desde el paso 6250; su máximo fue 65.6×, en el 7000. Su experto más cargado tiene 1.52× y 1.43× en la validación.
    - **MoE 15:** 1.940× y 1.735× en la validación; es la más cargada en las dos. En su ventana de entrenamiento del 14000 tiene 1.03×.
    - **La capa más baja:** la MoE 5, con lse 1.63 y 1.67, sobre el piso de 1.5. El piso actuó en el 51% de los pasos, con una mediana de 4e-6.
  - **Las muestras:**
    - La greedy tardó 34.2 y 34.1 s, y la muestreada, 35.7 s las dos veces. El `rep4` fue 0.45 y 0.39 con greedy, y 0.13 y 0.29 muestreando.
    - **La capital:** Bogotá en las cuatro. **El planeta:** Júpiter en tres; la greedy del 14000 dijo Mercurio. **Fibonacci:** bien solo en la greedy del 13985; la greedy del 14000 da 1 para n = 3. **El tren:** 60 km/h en tres; la muestreada del 13985 no llega a la respuesta. Son 11 aciertos de 16, contados a mano: la mejor cuenta de los turnos 35 a 44.
    - `fib_hist.py` da 12: cuenta la greedy del 14000, que nombra a Júpiter ("Mercury … after Jupiter").
    - **En los turnos 41 a 44:** 33 aciertos de 64.
  - **El relevo:**
    - 4 subidas (14058, 14133, 14207 y 14250), cada una seguida de la purga del checkpoint que rotaba.
    - El respaldo fue a `ludwig2-respaldo-b` (el 14250) y tardó 160 s.
    - **El candado no se soltó al primer intento:** `release_failed`, con `Conflict … moved from 1607ea4d`. Va en 21 de los 44 turnos.
- **Conclusión:** turno entero y sano. La validación bajó a 0.7318, con mínimos en inglés, español y JavaScript, sin saltos del FP16 y sin pasos con un experto sobre 2×. La MoE 0 volvió bajo 6 y el techo no actuó. Lo nuevo es `qk_gain_max`: la mayor subida del tronco, casi toda en la segunda mitad del turno 43.
- **Siguiente:**
  - El turno 45, desde el 14250 del respaldo `ludwig2-respaldo-b`, con el mismo código y `ludwig2-shards-1` y `ludwig2-shards-2` como entradas. Si su primera evaluación da más de 0.755, se para. Sus evaluaciones son la del 14250, al reanudar, y la del 14500, si llega a 250 pasos.
  - `qk_gain_max`: si del 14000 al 14250 sube otra vez más de 0.17 (lo que subieron los tramos más rápidos antes de este), se mira en un checkpoint qué capa y qué pesos crecen.
  - Quedan 1.106B tokens, unos 8.0 turnos enteros. La sesión 3 de la T1 (`ludwig2-shards-3`) tiene que estar antes.

## 2026-12-26 · tronco4: turno 45, pasos 14250–14517: la validación baja a 0.7312 y `qk_gain_max` sigue subiendo rápido

- **Qué:** el turno 45 del `tronco4`, entero (10.76 h). Terminó por su tope de tiempo.
- **Dónde:** Kaggle 2×T4, cuenta 1, código `b00aaa9`. Siguió desde el 14250 del respaldo `ludwig2-respaldo-b`, con el estado y el primer lote idénticos, y sin `changed_args` ni `new_args`. Leer el checkpoint tardó 721 s, lo más lento desde el turno 37 (el máximo del tronco sigue siendo el del turno 4, 1,279 s).
- **Archivos:** `results/tronco/tronco4/turno45_cuenta-1.jsonl` y `.relevo.json`. Se restauraron de CRLF, y el usuario de Kaggle del dataset del respaldo queda como `<usuario>`.
- **Resultado:**
  - 267 pasos a 3,651 tokens/s, con pico de 13.35 GiB. El paso mediano tomó 143.8 s. El tronco queda en 5.611B tokens, el 24.9% de los 22.54B.
  - **Val bpb:** 0.7318 en el paso 14250 (la evaluación al reanudar, la que el turno 44 no alcanzó a hacer) y 0.7312 en el 14500, el mínimo del tronco. Por dominio en el 14500: inglés 1.0186, español 0.9056, Python 0.5373, JavaScript 0.4496 y matemática 0.6811.
    - Python marca mínimos en las dos evaluaciones, JavaScript en el 14500 y matemática en el 14250 (0.6807, contra el 0.6839 del 13500). El inglés y el español quedan sobre los suyos del 14000 (1.0156 y 0.9051).
  - **`qk_gain_max`:** 5.95 en el 14250 y 6.28 en el 14500. Subió 0.318 del 14000 al 14250 y 0.332 del 14250 al 14500. Con el 0.237 del tramo anterior, son los tres tramos de 250 pasos que más subieron en el tronco; antes, el mayor era 0.174.
    - Pasó el criterio que dejó el turno 44 (otra subida de más de 0.17 del 14000 al 14250): toca mirar en un checkpoint qué capa y qué canales de `q_norm` y `k_norm` crecen.
    - Esos pesos los entrena AdamW sin weight decay (`split_params`, en `ludwig_lm/muon.py`): nada los frena.
    - **Qué acota:** con QK-norm, cabezas de 64 y la escala 1/√64 de la atención, el logit de una cabeza no puede pasar de √64 × `qk_gain_max`: hoy, 8 × 6.28 ≈ 50. Es un tope; el logit real no se mide.
    - No hay síntomas: la validación baja, el FP16 no saltó, y la norma del gradiente y los picos están como en los turnos anteriores.
  - **`z_out`** bajó un poco: de 10.83 a 10.65 por bloques de 50 pasos, con un máximo de 11.88 en el 14363.
  - **Picos de pérdida:** dos, el 14280 (4.2σ) y el 14387 (6.2σ). El turno terminó con 2 en la ventana de 200 pasos.
  - **FP16:** ningún salto; la escala quedó en 262,144. Lleva 762 pasos sin desbordes desde el salto del 13754, así que se duplica en el turno 46, hacia el ~14,760.
  - **La norma del gradiente** promedió 0.097, con un máximo de 0.198 en el paso 14485. La CE de entrenamiento fue 2.233 en los primeros 50 pasos entrenados y 2.241 en los últimos 50.
  - **El balanceo:** el experto más cargado por paso tuvo media 1.35× y un máximo de 1.93×, en el 14458: es el segundo turno seguido sin pasos sobre 2×. No hubo expertos muertos en ningún paso.
  - **El techo** valió 0.0 en los 267 pasos.
  - **Las capas en observación:** el aviso nombró a las MoE 0 y 3 en el 14250, y solo a la MoE 3 en el 14500.
    - **MoE 0:** lse 6.02 y 5.80, brecha 0.0051 y 0.0067, y z 37.25 y 34.62. El sesgo decide el 74.1% y el 76.5% de sus tokens, con un rango de 23.5× y 18.0× la brecha. Su experto más cargado tiene 1.20× y 1.24× en la validación, y la capa que le sigue en lse es la MoE 22, con 2.43 en las dos.
      - **Lectura:** en el 14250 pasó de 6, y el aviso la nombró por quedar a menos de 1 del techo y por su rango; en el 14500 volvió a 5.80. Subió 0.09 del 12500 al 14500: bajo el 0.4 de la P42 por segunda evaluación seguida (0.32 en el 14000).
      - Su nivel más 3 dispersiones fue 9.08 en el 14250, bajo 13. La brecha sigue sobre el 0.001 de la P42.
      - `z_router` estuvo entre 6.27 y 6.33 por bloques de 50 pasos hasta el 14449; después bajó a 6.22, y a 6.08 en los últimos 17 pasos.
    - **MoE 1:** rango de 0.23 y 0.17 (9.5× y 7.2× la brecha).
    - **MoE 2:** rango de 0.42 y 0.30 (17.9× y 13.5× la brecha).
    - **MoE 3:** rango de 0.80 y 0.78 (44.9× y 45.1× la brecha). Su experto más cargado tiene 1.495× y 1.36× en la validación.
    - **MoE 15:** 1.679× y 1.683× en la validación. Por primera vez desde el 13179 no es la más cargada: lo son la MoE 12 (1.683×) en el 14250 y la MoE 21 (1.737×) en el 14500. En su ventana de entrenamiento del 14500 tiene 1.005×.
    - **La capa más baja:** la MoE 2, con lse 1.67 y 1.64, sobre el piso de 1.5. El piso actuó en el 53% de los pasos, con una mediana de 6e-6.
  - **Las muestras:**
    - Salieron más rápido que en los turnos anteriores: la greedy tardó 21.4 y 21.3 s, y la muestreada, 23.3 y 23.1 s (de 34.1 a 35.7 s en el turno 44). El `rep4` fue 0.36 y 0.38 con greedy, y 0.18 y 0.17 muestreando.
    - **La capital:** Bogotá en las dos greedy, aunque la del 14500 sigue con "la capital de Colombia es Medellín", Cali y Barranquilla. De las muestreadas, una no responde y la otra dice Quito. **El planeta:** Neptuno en las dos greedy y Saturno en las dos muestreadas. **Fibonacci:** bien en las dos del 14500 (la muestreada, con fib(0) = 1). **El tren:** ninguna. Tres empiezan a pasar las horas a minutos y los km a metros, y no llegan a la respuesta en 64 tokens; la muestreada del 14250 llega a 60 km/h y lo cambia por 36.
    - Son 4 aciertos de 16, contados a mano, con la capital de la greedy del 14500 como acierto. `fib_hist.py` da 6: cuenta el planeta y el tren de la muestreada del 14250 (dice Saturno y después nombra a Júpiter; da 60 km/h antes del 36).
    - **En los turnos 41 a 45:** 37 aciertos de 80. Las muestras cambian mucho de un turno a otro (11 de 16 en el 44); la medida es la validación.
  - **El relevo:**
    - 4 subidas (14325, 14401, 14477 y 14517), cada una seguida de la purga del checkpoint que rotaba.
    - El respaldo fue a `ludwig2-respaldo-a2` (el 14517) y tardó 228 s.
    - **El candado no se soltó al primer intento:** `release_failed`, con `Conflict … moved from 6924dbdf`. Va en 22 de los 45 turnos.
- **Conclusión:** turno entero y sano, con la validación en un mínimo nuevo y el balanceo tranquilo. Lo que cambia es `qk_gain_max`: sigue subiendo, a ~0.33 por tramo de 250 pasos, y pasó el criterio del turno 44. No hay ningún síntoma, pero toca medir qué lo mueve.
- **Siguiente:**
  - El turno 46, desde el 14517 del respaldo `ludwig2-respaldo-a2`, con el mismo código y `ludwig2-shards-1` y `ludwig2-shards-2` como entradas. Si su primera evaluación da más de 0.755, se para. Sus evaluaciones son la del 14517, al reanudar, y la del 14750. La escala del FP16 se duplica hacia el ~14,760: mirar si vuelven los saltos.
  - **`qk_gain_max`:** leer `q_norm` y `k_norm` de cada capa en dos respaldos seguidos, en un notebook de CPU. Hoy son el 14250 de `ludwig2-respaldo-b` (hasta que el turno 46 lo reemplace) y el 14517 de `ludwig2-respaldo-a2`. Dice qué capa y qué canales crecen. No frena el tronco.
  - Quedan 0.966B tokens, unos 6.9 turnos enteros. La sesión 3 de la T1 (`ludwig2-shards-3`) tiene que estar antes.

## 2026-12-31 · tronco4: turno 46, pasos 14517–14756: el respaldo en Kaggle falla con un 401

- **Qué:** el turno 46 del `tronco4`, entero (10.77 h). Terminó por su tope de tiempo.
- **Dónde:** Kaggle 2×T4, cuenta 1, código `b00aaa9`. Siguió desde el 14517 del respaldo `ludwig2-respaldo-a2`, con el estado y el primer lote idénticos, y sin `changed_args` ni `new_args`. Leer el checkpoint tardó 713 s.
- **Archivos:** `results/tronco/tronco4/turno46_cuenta-1.jsonl` y `.relevo.json`. Se restauraron de CRLF, y el usuario de Kaggle del dataset del respaldo queda como `<usuario>`.
- **Resultado:**
  - 239 pasos a 3,272 tokens/s, con pico de 13.35 GiB. El paso mediano tomó 160.4 s, contra 143.8 s en el turno 45: con el mismo código, la diferencia es la máquina. El tronco queda en 5.736B tokens, el 25.5% de los 22.54B.
  - **Val bpb:** 0.7311 en el 14517 (la evaluación al reanudar), el mínimo del tronco, con mínimos en español, Python y JavaScript. En el 14750 dio 0.7323, casi todo por el español (de 0.9048 a 0.9108); Python marcó otro mínimo (0.5366).
  - **`qk_gain_max`:** 6.31 y 6.65. Subió 0.370 del 14500 al 14750, el tramo de 250 pasos que más subió en el tronco.
  - **MoE 0:** lse 5.78 y 6.17, con brecha 0.0069 y 0.0049. El techo valió 0.0 en todos los pasos.
  - **Lo demás:** un pico de pérdida (14563, 5.1σ) y ningún salto del FP16. La norma del gradiente promedió 0.098, con un máximo de 0.172. El experto más cargado por paso tuvo media 1.36× y pasó de 2× en 3 pasos (máximo 2.34×). `z_out` fue de 10.74 a 10.53 (máximo 11.47). No hubo expertos muertos.
  - **Muestras:** 9 de 16 según `fib_hist.py`. No se revisaron a mano.
  - **El relevo:**
    - 4 subidas a Hugging Face (14584, 14652, 14720 y 14756), cada una seguida de la purga del checkpoint que rotaba.
    - **El respaldo a `ludwig2-respaldo-b` falló:** `kaggle datasets version` devolvió `401 Client Error: Unauthorized` al empezar a subir, o sea que Kaggle rechazó la clave de la API de la cuenta. El 14756 quedó solo en Hugging Face.
    - `release_failed`, con `Conflict … moved from b73effcf`: va en 23 de los 46 turnos.
- **Conclusión:** el entrenamiento salió sano; el respaldo falló por la clave de Kaggle. No se pierde nada, porque el relevo sigue desde el checkpoint más nuevo entre Hugging Face y los dos respaldos.
- **Siguiente:** el turno 47, que tiene que seguir desde Hugging Face en el 14756. Revisar si su respaldo vuelve a fallar.

## 2026-12-31 · tronco4: turno 47, pasos 14756–15019: sigue desde Hugging Face y el respaldo vuelve a funcionar

- **Qué:** el turno 47 del `tronco4`, entero (10.94 h). Terminó por su tope de tiempo.
- **Dónde:** Kaggle 2×T4, cuenta 1, código `b00aaa9`. **Siguió desde Hugging Face**, en el 14756, porque el respaldo del turno 46 había fallado: bajarlo tardó 45 s y leerlo, 26 s. El estado y el primer lote salieron idénticos, sin `changed_args` ni `new_args`.
- **Archivos:** `results/tronco/tronco4/turno47_cuenta-1.jsonl` y `.relevo.json`. Se restauraron de CRLF, y el usuario de Kaggle del dataset del respaldo queda como `<usuario>`.
- **Resultado:**
  - 263 pasos a 3,540 tokens/s; el paso mediano tomó 148.2 s. El tronco queda en 5.874B tokens, el 26.1%.
  - **Val bpb:** 0.7322 en el 14756 y 0.7301 en el 15000, el mínimo del tronco, con mínimos en español (0.9040), JavaScript y matemática.
  - **FP16:** la escala se duplicó en el 14760, de 262,144 a 524,288, y no hubo saltos.
  - **`qk_gain_max`:** 6.66 y 6.92; subió 0.273 del 14750 al 15000.
  - **MoE 0:** lse 6.12 y 6.18, con brecha 0.0051 y 0.0048. El techo valió 0.0 en todos los pasos.
  - **Lo demás:** ningún pico de pérdida. La norma del gradiente promedió 0.098, con un máximo de 0.194. El experto más cargado pasó de 2× en 3 pasos (máximo 2.23×). `z_out` bajó de 10.03 a 9.17.
  - **Muestras:** 11 de 16 según `fib_hist.py`. No se revisaron a mano.
  - **El relevo:** 4 subidas, cada una con su purga. **El respaldo a `ludwig2-respaldo-b` funcionó** (el 15019, en 224 s): el 401 del turno 46 no se repitió. `release_failed`, con `Conflict … moved from dbf61ace`: 24 de los 47 turnos.
- **Conclusión:** turno sano. La reanudación desde Hugging Face salió exacta, y el respaldo volvió a funcionar sin cambiar nada.
- **Siguiente:** el turno 48, desde el 15019 de `ludwig2-respaldo-b`.

## 2026-12-31 · tronco4: turno 48, pasos 15019–15277: dos picos seguidos, y el candado se suelta

- **Qué:** el turno 48 del `tronco4`, entero (10.91 h). Terminó por su tope de tiempo.
- **Dónde:** Kaggle 2×T4, cuenta 1, código `b00aaa9`. Siguió desde el 15019 del respaldo `ludwig2-respaldo-b`, con el estado y el primer lote idénticos, y sin `changed_args` ni `new_args`. Leer el checkpoint tardó 141 s.
- **Archivos:** `results/tronco/tronco4/turno48_cuenta-1.jsonl` y `.relevo.json`. Se restauraron de CRLF, y el usuario de Kaggle del dataset del respaldo queda como `<usuario>`.
- **Resultado:**
  - 258 pasos a 3,484 tokens/s; el paso mediano tomó 150.3 s. El tronco queda en 6.009B tokens, el 26.7%.
  - **Val bpb:** 0.7299 en el 15019 (al reanudar), el mínimo del tronco, con mínimos en JavaScript y matemática; 0.7303 en el 15250, con mínimos en Python y JavaScript.
  - **Picos de pérdida:** tres, el 15021 (4.4σ) y dos en pasos seguidos, el 15058 (6.4σ) y el 15059 (6.0σ). En el 15059 la ventana de 200 pasos llevaba 3; la parada pide 10.
  - **La norma del gradiente** promedió 0.100, con un máximo de 0.288 en el 15052. El experto más cargado pasó de 2× en 8 pasos, con un máximo de 2.77× en el 15173.
  - **`qk_gain_max`:** 6.95 y 7.19; subió 0.267 del 15000 al 15250.
  - **MoE 0:** lse 6.24 y 6.35, con brecha 0.0046 y 0.0043. El techo valió 0.0 en todos los pasos.
  - **Lo demás:** ningún salto del FP16 (escala 524,288). `z_out` fue de 9.17 a 9.01.
  - **Muestras:** 9 de 16 según `fib_hist.py`. No se revisaron a mano.
  - **El relevo:** 4 subidas, cada una con su purga. El respaldo fue a `ludwig2-respaldo-a2` (el 15277) y tardó 582 s. **El candado se soltó al primer intento:** `release_failed` sigue en 24 de los 48 turnos.
- **Conclusión:** turno sano. Los dos picos seguidos no dejaron rastro: la CE volvió a lo normal en el paso siguiente.
- **Siguiente:** el turno 49, desde el 15277 de `ludwig2-respaldo-a2`.

## 2026-12-31 · tronco4: turno 49, pasos 15277–15551: la validación baja a 0.7293

- **Qué:** el turno 49 del `tronco4`, entero (10.80 h). Terminó por su tope de tiempo.
- **Dónde:** Kaggle 2×T4, cuenta 1, código `b00aaa9`. Siguió desde el 15277 del respaldo `ludwig2-respaldo-a2`, con el estado y el primer lote idénticos, y sin `changed_args` ni `new_args`. Leer el checkpoint tardó 626 s.
- **Archivos:** `results/tronco/tronco4/turno49_cuenta-1.jsonl` y `.relevo.json`. Se restauraron de CRLF, y el usuario de Kaggle del dataset del respaldo queda como `<usuario>`.
- **Resultado:**
  - 274 pasos a 3,741 tokens/s; el paso mediano tomó 140.0 s. El tronco queda en 6.153B tokens, el 27.3%.
  - **Val bpb:** 0.7299 en el 15277 (al reanudar), con el mínimo del español (0.9031), y 0.7293 en el 15500, el mínimo del tronco, con mínimos en Python, JavaScript y matemática.
  - **Picos de pérdida:** tres, el 15281 (4.6σ), el 15387 (4.8σ) y el 15450 (6.6σ).
  - **`qk_gain_max`:** 7.23 y 7.51; subió 0.315 del 15250 al 15500.
  - **MoE 0:** lse 6.25 y 6.45, con brecha 0.0047 y 0.0036, como el mínimo del tronco (en el 13721). El techo valió 0.0 en todos los pasos.
  - **Lo demás:** ningún salto del FP16. La norma del gradiente promedió 0.096, con un máximo de 0.144. El experto más cargado pasó de 2× en 2 pasos (máximo 2.10×). `z_out` fue de 9.03 a 8.80.
  - **Muestras:** 11 de 16 según `fib_hist.py`. No se revisaron a mano.
  - **El relevo:** 4 subidas, cada una con su purga. El respaldo fue a `ludwig2-respaldo-b` (el 15551) y tardó 194 s. `release_failed`, con `Conflict … moved from 322b7821`: 25 de los 49 turnos.
  - **Los datos:** los turnos 47 a 49 corrieron con el manifiesto de 49 shards, el de `ludwig2-shards-2`. Con él quedan 0.424B tokens, unos 2.9 turnos.
- **Conclusión:** turno sano, con la validación en mínimo.
- **Siguiente:** el turno 50, desde el 15551 de `ludwig2-respaldo-b`, con `ludwig2-shards-3` como entrada.

## 2026-12-31 · tronco4: turno 50, pasos 15551–15814: la validación baja a 0.7286, todavía con 49 shards

- **Qué:** el turno 50 del `tronco4`, entero (10.86 h). Terminó por su tope de tiempo.
  - Un primer intento, en una cuenta con unas 4 h de cuota, se paró a los pocos minutos y antes de entrenar, porque no se había bajado el tope de horas del notebook. Ese intento ya usaba los 84 shards de `ludwig2-shards-3`. Alcanzó a tomar el candado, con plazo hasta las 00:47 UTC del 31 de diciembre, y el turno se relanzó a las 00:50 UTC, cuando el plazo venció.
- **Dónde:** Kaggle 2×T4, cuenta 1, código `b00aaa9`. Siguió desde el 15551 del respaldo `ludwig2-respaldo-b`, con el estado y el primer lote idénticos, y sin `changed_args` ni `new_args`. Leer el checkpoint tardó 329 s.
- **Archivos:** `results/tronco/tronco4/turno50_cuenta-1.jsonl` y `.relevo.json`. Se restauraron de CRLF, y el usuario de Kaggle del dataset del respaldo queda como `<usuario>`.
- **Resultado:**
  - 263 pasos a 3,571 tokens/s; el paso mediano tomó 146.8 s. El tronco queda en 6.291B tokens, el 27.9%.
  - **Los datos:** el relanzamiento no llevaba `ludwig2-shards-3` como entrada, así que siguió con el manifiesto de 49 shards. Con él quedan 0.286B tokens, unos 2.1 turnos.
  - **Val bpb:** 0.7293 en el 15551 (al reanudar), con mínimos en Python y JavaScript, y 0.7286 en el 15750, el mínimo del tronco, con el de matemática (0.6753).
  - **FP16:** la escala se duplicó en el 15768, de 524,288 a 1,048,576, y no hubo saltos.
  - **`qk_gain_max`:** 7.57 y 7.84; subió 0.331 del 15500 al 15750. Del 13750 al 15750 subió 2.44, entre 0.24 y 0.37 por tramo de 250 pasos.
  - **MoE 0:** lse 6.25 y 6.21, con brecha 0.0043 y 0.0046. Del 13750 al 15750 su lse bajó 0.11: es la primera vez que la medida de 2,000 pasos da negativa desde el 3500. El techo valió 0.0 en todos los pasos.
  - **Lo demás:** dos picos de pérdida (15681, 4.6σ, y 15738, 5.6σ). La norma del gradiente promedió 0.097, con un máximo de 0.154. Ningún paso pasó de 2× en el experto más cargado (máximo 1.96×). `z_out` fue de 8.74 a 8.35.
  - **Muestras, contadas a mano:** 11 de 16. Fibonacci y el tren salieron bien en las cuatro (60 km/h, con la fórmula escrita). Bogotá salió en tres; la muestreada del 15750 no responde. El planeta salió mal en las cuatro: Mercurio en las del 15551 y Neptuno en las del 15750. `fib_hist.py` da 12, porque cuenta la greedy del 15750, que nombra a Júpiter después de Neptuno.
  - **El relevo:** 4 subidas, cada una con su purga. El respaldo fue a `ludwig2-respaldo-a2` (el 15814) y tardó 145 s. `release_failed`, con `Conflict … moved from 8da35f7a`: 26 de los 50 turnos.
- **Conclusión:** turno sano, con la validación en mínimo. Falta que el turno siguiente use los 84 shards.
- **Siguiente:**
  - El turno 51, desde el 15814 de `ludwig2-respaldo-a2`, **con `ludwig2-shards-3` como entrada**: su log tiene que decir `shards: 84`.
  - `qk_gain_max` sigue subiendo ~0.3 cada 250 pasos: falta leer `q_norm` y `k_norm` de cada capa en dos respaldos seguidos.
  - La sesión 3 de la T1 (35 shards, 84 en total) se guarda con su log, su manifiesto, su reporte y sus muestras, cuando lleguen como archivos.

## 2026-12-31 · el diagnóstico de `qk_gain_max`: medir los logits reales de la atención

- **Qué:** un script y un notebook de CPU que miden qué tan cerca están los logits de la atención de su techo, en los dos respaldos del tronco. No cambian la corrida: no tocan `train.py`, el modelo ni la receta.
  - **Por qué:** en las evaluaciones del `tronco4` (`results/tronco/tronco4/`), `qk_gain_max` subió de 5.39 en el 13750 a 7.84 en el 15750: 2.44 en 2,000 pasos, entre 0.24 y 0.37 por cada tramo de 250. Antes del 13750, ningún tramo de 250 pasos había subido más de 0.174 (el del 11750). El criterio del turno 44 (más de 0.17 otra vez) se disparó en el turno 45.
  - Con QK-norm, ningún logit de una capa puede pasar de √64 × la ganancia más grande de `q_norm` × la de `k_norm`, así que en el 15750 el techo es 8 × 7.84 ≈ 63. Es un techo: los logits reales nunca se midieron. Las ganancias se entrenan con AdamW sin weight decay (`split_params`, en `ludwig_lm/muon.py`), y nada las jala de vuelta.
- **Dónde:** el PC de Pipe, CPU (torch 2.15.0, transformers 5.22.2). La medición del tronco corre después, en Kaggle (CPU).
- **Archivos:**
  - `scripts/diag_qk.py` y `notebooks/diagnostico_qk_cpu.ipynb` (generado por `scripts/make_notebooks.py`), en el commit `d92591a`. Este commit pone ese hash en el `COMMIT` del notebook.
  - `results/diag_qk/prueba_cpu_tiny.json` y `.txt`, y `prueba_cpu_tiny64k.json` y `.txt`: la prueba en CPU.
- **Cómo mide:**
  - **Los pesos:** del checkpoint lee solo `q_norm` y `k_norm` de las 26 capas. Por capa da la ganancia más grande de cada uno y su canal, el techo, y un techo ajustado:
    - en las capas globales, que no usan RoPE, el canal i de q solo se multiplica con el canal i de k, así que basta el mayor `|w_q,i × w_k,i|`;
    - en las locales, RoPE gira el canal i junto con el i + 32, así que se empareja el mayor de cada par.
  - **Los logits reales:** corre el modelo de cada respaldo en FP32, con las mismas ventanas de validación en los dos (por defecto, 2 por dominio, de 2,048 tokens). En cada capa, cada cabeza anota su logit más grande y dónde salió. Desde la fila 128 anota también la entropía media de sus filas, la parte de las filas donde una clave pasa del 99%, y la atención en la primera clave.
  - La salida del modelo sigue siendo la de SDPA. En la primera ventana, la atención se recalcula desde los logits anotados y se compara con la de SDPA.
- **Resultado de la prueba en CPU:**
  - **Las ganancias** leídas de los pesos redondean a las que registraron las corridas: 1.002501 → 1.003 en el paso 3 de la corrida A de `test_train_cpu.py` (un checkpoint escrito por 2 procesos con FSDP2), y 1.004874 → 1.005 y 1.007322 → 1.007 en los pasos 6 y 12 del modelo diminuto de 64K de `test_relay_cpu.py`.
  - **La CE** sobre las 8 ventanas de la evaluación de A da 6.56691 en el paso 3 y 6.22649 en el 5. Las registradas, con autocast bf16, son 6.56675 y 6.22685.
  - **La atención recalculada** difiere de la de SDPA en 3.3e-7 como máximo, también en las capas con ventana deslizante (16 tokens sobre 64).
  - El camino del tronco (la validación de los shards, con `val_sets`) y la celda del veredicto corrieron sobre los checkpoints de `test_relay_cpu.py`.
- **Los criterios, escritos antes de medir** (los aplica la última celda del notebook):
  - **La medición vale** si se cumplen las tres:
    - la atención recalculada difiere en menos de 1e-3;
    - la ganancia del 15551 coincide (±0.001) con la que registró el turno 50 al reanudar (7.567);
    - el bpb de cada dominio queda a menos de 0.15 de la evaluación más cercana del tronco. Esta prueba es gruesa, porque usa 2 ventanas por dominio en vez de 64, pero un modelo mal cargado da más de 3.
  - **M** es el logit real más grande en el respaldo más nuevo. Como referencia, Gemma 2 recortaba los logits de la atención en 50 (*soft-capping*), y Kimi K2 achica las cabezas cuyo logit pasa de 100 (QK-Clip).
    - 🟢 M < 25: el tronco sigue igual, y el diagnóstico se repite cuando `qk_gain_max` pase de 10, o en ~10 turnos.
    - 🟡 25 ≤ M < 50: el tronco sigue, el diagnóstico se repite cada ~5 turnos, y se diseña un freno, con prueba de laboratorio y segunda opinión, sin apuro.
    - 🔴 M ≥ 50: el turno siguiente puede correr, pero el freno pasa a urgente y se decide en `DECISIONS.md` antes del otro turno.
  - Con los dos respaldos, el notebook da además cuánto subió M cada 250 pasos y en cuántos turnos llegaría a 50 y a 100 a ese ritmo.
- **Conclusión:** el diagnóstico está listo y probado. **El turno 51 no tiene que esperarlo:** si `qk_gain_max` sigue subiendo ~0.3 cada 250 pasos, al final del turno (~16077) valdrá ~8.2, y ningún logit podrá pasar de ~66, lejos del 100 de Kimi K2. Pipe decide cuándo lanzarlo.
- **Siguiente:**
  - Correr `diagnostico_qk_cpu` en Kaggle con los dos respaldos (15551 en `ludwig2-respaldo-b` y 15814 en `ludwig2-respaldo-a2`) y los tres datasets de shards, y guardar su informe en `results/diag_qk/`.
  - Pedir a Gemini una segunda opinión sobre los criterios y los frenos posibles.
  - El turno 51, desde el 15814 de `ludwig2-respaldo-a2`, con `ludwig2-shards-3` como entrada: su log tiene que decir `shards: 84`.

## 2026-12-31 · `qk_gain_max` en el tronco: dos capas, pocos canales, logits de hasta 48 sin colapso, y la segunda opinión

- **Qué:** la corrida de `diagnostico_qk_cpu` (`COMMIT` `d92591a`) sobre los dos respaldos del `tronco4`, el 15551 (`ludwig2-respaldo-b`) y el 15814 (`ludwig2-respaldo-a2`). Y la segunda opinión de Gemini (xhigh) sobre los criterios de la entrada anterior y los frenos posibles.
- **Dónde:** Kaggle, CPU (4 núcleos, 31 GB; torch 2.11.0+cpu, transformers 5.22.2), con los tres datasets de shards (el manifiesto más largo tiene 84). Tardó 48 min: leer el modelo tomó 1327 s en el 15551 y 259 s en el 15814, y cada ventana, entre 59 y 85 s.
- **Archivos:**
  - `results/diag_qk/diag_qk_15551_15814_salida_kaggle.txt`: la salida del notebook, tal como la pegó Pipe. De ahí salen los números de esta entrada que no citan otro archivo.
  - Los informes del script (`diag_qk_15551_15814.json` y `.txt`, con las 16 cabezas de cada capa) quedaron en el output del notebook. Todavía no están en el repo.
  - `results/diag_qk/revision/resumen.md`, lo que se le mandó a Gemini, y `respuesta.md`, su respuesta tal como la pegó Pipe.
- **Los pesos.** Esta parte solo lee `q_norm` y `k_norm` del checkpoint, y su criterio pasó: la ganancia del 15551 da 7.5673, y el turno 50 registró 7.567.
  - `qk_gain_max` pasa de 7.5673 en el 15551 a 7.8908 en el 15814; su techo, de 60.5 a 63.1.
  - **La subida está en dos capas, la 24 y la 25:** las dos últimas del modelo, y las dos locales (con RoPE). En los 263 pasos, su ganancia sube 0.3314 y 0.3235 (de 7.143 a 7.475 y de 7.567 a 7.891). Las otras 24 capas se mueven entre −0.0520 y +0.0385, y ninguna pasa de 3.848 (la 22).
  - **Y en pocos canales:**
    - en la 24, el 31 de q (2.666 → 2.727) y el 31 de k (2.680 → 2.741);
    - en la 25, el 60 de q (2.794 → 2.888) y el 54 de k (2.708 → 2.732).

    En esas dos capas, la media de |w| está entre 1.435 y 1.674.
  - RoPE usa `rotate_half` (`modeling_afmoe.py` de transformers 5.22.2), que gira el canal c junto con el c ± 32 a 10000^(−2(c mod 32)/64) radianes por token:
    - el 31 es el más lento de todos: 0.27 rad en 2,048 tokens;
    - el 60 también es lento: 0.65 rad;
    - el 54 es intermedio: 3.64 rad.
  - Encaja con Jin et al. (*Massive Values in Self-Attention Modules are the Key to Contextual Knowledge Understanding*, ICML 2025, arXiv 2502.01563): los valores enormes de q y k se juntan en las frecuencias bajas de RoPE, y lo que cargan es contenido, no posición.
  - **Suben casi a la velocidad máxima de AdamW.** Por paso:
    - el canal 60 de q en la capa 25 sube 0.094 / 263 = 3.6e-4, el 71% del lr de AdamW (5e-4);
    - los dos canales 31 de la capa 24 suben 2.3e-4 cada uno, el 46%.

    AdamW divide el gradiente por su escala, así que un empuje que no cambia de signo avanza a velocidad casi fija. Es un trinquete, y nada indica que vaya a frenar solo.
  - **El techo crece de forma cuadrática, no lineal:** cada peso sube por su lado, y la ganancia es su producto (lo señaló Gemini). Si cada canal sigue a su ritmo:
    - al final del turno 51 (~16077), el techo de la capa 25 queda en 65.7 y el de la 24 en 62.5;
    - llega a 80 (una ganancia de 10) hacia el paso ~17,450 en la capa 25 y ~17,660 en la 24, a unos 6–7 turnos;
    - llega a 100 (una ganancia de 12.5) hacia el ~19,230 y el ~19,270, a unos 13 turnos;
    - en el paso 46,800 serían ~620 y ~790.
- **Los logits reales** (en 10 ventanas de 2,048 tokens, 2 por dominio, en FP32):
  - **M, el logit real más grande, vale 45.13 en el 15551 y 48.34 en el 15814.** Los dos salen en la cabeza 9 de la capa 25, y el de 48.34 es el 77% del techo de su capa (63.1) y el 79% del ajustado (60.9).
  - El de la capa 24 va de 44.12 a 46.98 (la cabeza 4). En el 15814, el mayor de cada una de las otras 24 capas queda entre 7.81 (la 3) y 22.51 (la 15).
  - **No hay colapso:**
    - Las cabezas de los logits más grandes atienden ancho. La 9 de la capa 25 tiene una entropía media de 4.206 nats, y la 4 de la 24, de 4.099: es como repartir la atención entre ~60–67 claves.
    - En cada capa, la cabeza con más filas donde una clave se lleva más del 99% de la atención tiene 0%. La salida redondea a enteros, así que son menos del 0.5%.
    - Las cabezas más afiladas están en capas donde ningún logit pasa de ~16: las entropías más bajas son 1.066 (capa 4) y 1.069 (capa 10).
  - En la capa 25, la cabeza con la fila más alta en promedio llega a 22.94, y ninguna cabeza de esa capa baja de 2.753 nats de entropía media. Eso sugiere que buena parte de esos logits es un nivel común a muchas claves, que el softmax ignora. En la 24 ese promedio es 10.47, así que su 46.98 es un caso puntual.
  - Lo más parecido a un sumidero está en la capa 11, que es global: 17–19% de la atención va a la primera clave.
  - A ritmo lineal (+3.05 cada 250 pasos), M pasaría de 50 en ~136 pasos, dentro del turno 51, y llegaría a 100 en ~16 turnos.
  - Pero M es una cota por debajo: son 20,480 tokens de validación, y un turno entrena con ~138M (263 pasos de 524,288; el punto es de Gemini). La cota por arriba es el techo de los pesos (63.1), que vale para cualquier texto.
- **El FP16 sigue sano** (`results/tronco/tronco4/turno45_cuenta-1.jsonl` a `turno50_cuenta-1.jsonl`):
  - en los turnos 46 a 50, ninguna fila de paso tiene `skipped_inf`;
  - el contador `loss_scale_skips` del final vale 8 en los turnos 45 a 50, sin cambios;
  - la escala del GradScaler sube: 262,144 al final de los turnos 45 y 46, 524,288 en los 47 a 49, y 1,048,576 en el 50.
- **Por su propia regla, la medición no vale, y el error está en el criterio:**
  - La celda del veredicto dijo «la medición NO vale ❌». En los dos respaldos, el bpb de es y de math quedó a más de 0.15 de la evaluación del tronco. En el 15551: es 0.6327 contra 0.9039, y math 0.4621 contra 0.6779.
  - Los otros dos criterios pasaron: la atención recalculada difiere de la de SDPA en 7.2e-5 y 6.9e-5, y la ganancia coincide.
  - **El criterio 3 estaba mal calibrado:** con 2 ventanas por dominio, lo que cambia de una ventana a otra supera la tolerancia. Las dos ventanas de cada dominio difieren en CE entre 0.226 nats (python) y 0.673 (js).
  - Lo que indica que el modelo cargó bien, y que las ventanas de es y de math son fáciles:
    - las desviaciones van en los dos sentidos (en +0.076, js −0.012, python −0.115, math −0.216, es −0.271), y un modelo mal cargado sale peor que el tronco, no mejor;
    - la CE de cada ventana cambia 0.073 nats como mucho entre los dos respaldos, y está entre 0.93 y 3.53: la de un modelo entrenado;
    - la ganancia coincide con la del tronco, y en la prueba de CPU la misma carga dio la CE de las evaluaciones.
  - Esta lectura es posterior al dato, así que la regla no cambia: esta medición, sola, no decide nada. Lo que se concluye abajo sale de los pesos, que sí pasaron su criterio. M solo agrega que, en estas ventanas, logits de hasta 48 no colapsan la atención.
  - **Para la próxima corrida, el criterio 3 queda así** (escrito antes de correrla):
    - el bpb de cada dominio, por debajo de 1.5 (un modelo mal cargado da más de 3);
    - y en un dominio, el script evalúa sin la sonda las mismas 64 ventanas que el tronco: su bpb queda a menos de 0.01 del de la evaluación del tronco en ese paso.
- **La revisión de Gemini** (`results/diag_qk/revision/respuesta.md`):
  - **Corrige tres cosas de la entrada anterior y del resumen que se le mandó:**
    - el freno (c), achicar W_q y W_k por cabeza como el QK-Clip de Kimi K2, no hace nada con QK-norm, porque la norma borra su escala;
    - el (a), achicar el vector entero de `q_norm` o de `k_norm`, encoge también los 63 canales sanos;
    - el crecimiento es cuadrático, no lineal, como confirman los canales.
  - **Su regla para elegir el freno:**
    - Si la subida está en 1 o 2 capas y en pocos canales, basta su opción a'. En las capas globales, se recorta cada canal cuyo producto `|w_q,i × w_k,i|` pase de G. En las locales, cada par de RoPE cuyo producto (el mayor de q en el par por el mayor de k) pase de G. Los demás quedan intactos.
    - El weight decay de esos pesos hacia 1 (su opción b, lo que hizo Qwen3-Next) es para cuando suben muchas capas y canales a la vez.

    El diagnóstico dice que es el primer caso.
  - **Su valor:** G = 12.5 (techo 100, el τ de Kimi K2), que hoy no toca nada, o 8–10 si se quiere más margen para cuantizar o para extender el contexto. El recorte se aplica solo en los pasos que no se saltan.
  - **Lo que se pudo comprobar:**
    - El blog de Alibaba sobre Qwen3-Next dice que en Qwen3 algunos pesos de las normas crecían de forma anormal, y que por eso Qwen3-Next pasó a Zero-Centered RMSNorm, con weight decay en esos pesos.
    - El paper de Jin et al. existe y dice lo que cita.
    - `rotate_half` empareja el canal i con el i + 32, como supone el techo ajustado del script.
    - Con `seq` 2,048 (`configs/tronco_v4.json`) y una ventana de 2,048 (`configs/ludwig2_afmoe_d3_rs4.json`), en el entrenamiento las capas locales ven todo el contexto: solo se distinguen de las globales por usar RoPE.
    - Sobre su duda del backend: en CUDA, transformers 5.22.2 solo pide `enable_gqa` a SDPA cuando no hay máscara (`use_gqa_in_sdpa`, en `integrations/sdpa_attention.py`), para no caer en el kernel MATH. Qué kernel corre de verdad en la T4 sigue sin medirse.
  - **Lo que no se pudo comprobar:**
    - arXiv:2612.46356, que según Gemini atribuye el crecimiento tardío de los logits con Muon a errores de redondeo de FlashAttention en BF16: no aparece. Lo más parecido que existe es arXiv 2510.04212 (ICLR 2026), sobre errores de redondeo en FlashAttention con BF16. El tronco usa FP16 y, en la T4, no tiene FlashAttention.
    - Que MiniMax-M4 use la receta de Qwen3-Next: su informe técnico existe (arXiv 2612.11484), pero no se encontró dónde lo diga.
  - **Lo que propone medir y el script todavía no mide:**
    - la distancia entre la primera y la segunda clave de cada fila, y log p_max;
    - los demás pesos RMSNorm, que también van sin weight decay;
    - secuencias repetitivas, que dan logits más altos que la validación;
    - en la T4: qué kernel de SDPA corre (EFFICIENT o MATH), y qué tan exactos son su forward y su backward en FP16 con logits de 60 a 500.
- **Conclusión:**
  - **El turno 51 puede correr sin cambios.** Ya estaba decidido antes de medir, con el techo de los pesos (65.7 al final del turno), y nada de esta corrida lo contradice.
  - **M está en 🟡 (48.34), pero se trata como 🔴:** está a 1.66 de 50 y sube ~3 por turno, así que el 🔴 llegaría al final del turno 51. Por ese criterio, el 52 puede correr, y antes del 53 el freno tiene que estar decidido en `DECISIONS.md`.
  - **La propuesta (P44) es la opción a' de Gemini, con G = 12.5:**
    - garantiza que ningún logit pase de 100;
    - no toca nada hasta que una capa llegue a 12.5, en ~13 turnos;
    - y agrega a cada evaluación la ganancia de cada capa, para no depender del diagnóstico.

    Se escoge a' y no b porque la subida está en dos capas y pocos canales. Y se escoge 12.5 y no 8–10 porque los canales grandes cargan contenido (Jin et al.), y recortarlos antes de tiempo es apostar contra lo que el modelo está aprendiendo. G es un argumento de la receta: puede bajar con otra entrada en `DECISIONS.md` antes de que actúe. Pipe decide.
- **Siguiente:**
  - El turno 51, desde el 15814 de `ludwig2-respaldo-a2`, con `ludwig2-shards-3` como entrada. Su log tiene que decir `shards: 84`, y su evaluación al reanudar, `qk_gain_max` 7.891.
  - Guardar en `results/diag_qk/` los dos informes del script, que están en el output del notebook.
  - Si Pipe aprueba la P44:
    - el código;
    - sus pruebas en CPU: con G enorme, la corrida tiene que dar lo mismo, bit a bit, que sin ella; con G chico, ningún producto puede pasar de G; y al reanudar, todo tiene que dar lo mismo bit a bit;
    - y su entrada en `DECISIONS.md`.
  - El diagnóstico se repite cada ~5 turnos (🟡), con las medidas que propone Gemini y el criterio 3 nuevo.

## 2026-12-31 · `qk_gain_max`: los informes del script, la segunda ronda con Gemini y un freno que no toca nada hasta que hace falta

- **Qué:**
  - Pipe bajó del output del notebook los dos informes del script.
  - Con ellos, con la salida y con la propuesta de la entrada anterior, Gemini hizo una segunda ronda.
  - Aquí van lo que muestran, lo que corrigen de la entrada anterior y la propuesta que sale de ahí.
- **Dónde:** los informes son de la corrida de Kaggle de la entrada anterior. La simulación corrió en el PC de Pipe (Python 3.12, CPU).
- **Archivos,** en `results/diag_qk/`:
  - `diag_qk_15551_15814.json` y `.txt`: los informes del script. El JSON trae cada cabeza de cada capa. El `.txt` coincide, línea por línea, con la parte del script en la salida; sus fines de línea pasaron de CRLF a LF.
  - `revision/resumen_2.md`: lo que se le mandó a Gemini.
  - `revision/respuesta_2.md`: su respuesta, tal como la pegó Pipe, con el nombre del autor enmascarado como `<autor>`.
  - `p44_simulacion.py` → `p44_simulacion.txt`: qué pasa con un tope sobre el producto de q y k, y con un tope por peso. Los empujes son los medidos entre los dos checkpoints.
- **Correcciones a la entrada anterior,** todas verificadas en el JSON:
  - **La capa 25 no sube solo en pocos canales: sube en bloque.**
    - En los 263 pasos, la media de |w| de su `q_norm` sube 0.0146, y la de su `k_norm`, 0.0148.
    - En las capas 0 a 22 esa subida va de 0.0001 a 0.0035, con medianas de 0.0019 y 0.0018: la de la capa 25 es unas 8 veces más rápida (7.7 en q y 8.2 en k). La de la 24 es de 0.0051 y 0.0044.
    - Su canal más grande explica poco: el 60 de q aporta 0.094 / 64 = 0.0015 a la media, el 10% de la subida.
    - Las 16 cabezas de la capa 25 subieron su logit más grande, y 15 bajaron su entropía (la excepción es la 7, de 4.303 a 4.307). Es una bajada de temperatura de toda la capa.
  - **El 22.94 de la capa 25 es de la cabeza 5, no de la 9**, la de M: la 9 promedia −0.957. La inferencia de que buena parte de sus logits grandes era un nivel común se hizo sobre otra cabeza.
  - **Lo que muestra el JSON en su lugar:**
    - 10 cabezas tienen un máximo de fila negativo en promedio, y todas están en las capas 23 a 25: 2 en la 23, 4 en la 24 y 4 en la 25. En las capas 0 a 22, el promedio más bajo es +1.977 (capa 3, cabeza 12).
    - La cabeza 4 de la capa 24 promedia −18.175 de máximo de fila, y su logit más grande es +46.98. La 10 de la capa 25 promedia −17.214, y su más grande es +37.45.
    - En esas cabezas, la fila típica tiene todos sus logits negativos, y unas pocas suben a +37..+48. Lo que es común a una fila no cambia el softmax, pero el rango de logits que produce una cabeza ya pasa de 60.
  - **Filas donde una clave se lleva más del 99% de la atención:** a lo sumo, el 0.15% de las filas de una cabeza (capa 21, cabeza 11).
  - **Las dos fuentes de Gemini que no se encontraron existen.** Las búsquedas no las encontraron, pero las páginas de arXiv sí:
    - arXiv:2612.46356, *Demystifying Maximum Attention-Logit Dynamics in Muon Training* (Ruan et al.), enviado el 29 de diciembre de 2026. Su resumen dice que el crecimiento tardío de los logits con Muon solo aparece con FlashAttention en BF16, y que viene de errores numéricos. No aplica al tronco, que usa FP16 y, en la T4, no tiene FlashAttention.
    - El informe de MiniMax-M4 (arXiv 2612.11484) dice en su sección 4.2: "We use zero-centered RMSNorm and apply weight decay to the QK-Norm parameters."
  - **Para un tope sobre el producto de un par, lo que importa es el techo ajustado,** y en la capa 25 sube más rápido que el simple: de 57.01 a 60.86 en 263 pasos. A ritmo lineal, llega a 80 hacia el paso ~17,121 y a 100 hacia el ~18,488 (`p44_simulacion.txt`), no hacia el ~19,230 de la entrada anterior.
- **La segunda ronda de Gemini** (`revision/respuesta_2.md`):
  - **Encontró una falla en las opciones A y B,** y en cualquier tope sobre el producto. Cuando un par queda contra el tope, el producto se queda en G, pero la razón entre q y k queda libre: el peso que empuja más rápido sigue creciendo, y el otro se encoge.
    - La simulación lo confirma. Desde (4.10, 3.05), con q empujando como el canal 60 durante 27,000 pasos, q termina en 6.15 y k en 2.03 si k empuja como el canal 54, y en 8.92 y 1.40 si k no empuja.
    - Eso deja pesos de q de 6 a 9, malos para el FP16, para el GradScaler y para la cuantización.
  - **Su propuesta, la C:** recortar cada peso de `q_norm` y de `k_norm` a |w| ≤ √G = 3.5355.
    - Garantiza lo mismo que A y B: ningún logit pasa de 8G = 100, en las capas con RoPE y en las que no lo usan.
    - No deja que la razón se desvíe, y no toca ningún otro peso: ni el compañero del par, ni el otro lado.
    - Va elemento a elemento, así que con FSDP2 cada GPU recorta su mitad sin comunicarse.
    - Su costo es que frena antes al peso que crece más rápido. Por la simulación:
      - el canal 60 de q en la capa 25 llega a 3.5355 hacia el paso ~17,626;
      - los canales 31 de la capa 24, hacia el ~19,241–19,265;
      - el 54 de k en la 25, hacia el ~24,691.
  - **Empujar contra el tope durante más de 27,000 pasos no es un problema,** porque m y v de AdamW son medias móviles.
  - **No recomienda weight decay hacia 1 por ahora:** para bajar el canal 60 haría falta un wd de más de 0.28, que aplastaría las capas sanas. Si más adelante la media de la capa 25 sigue inflándose, propone wd = 0.10 hacia 1 solo en esa capa, que la equilibra en ~2.11.
  - **G = 12.5 y no 10.** Para que la cabeza 4 de la capa 24 llegue a 47.0 (el 79% de 59.8) con los demás canales en una media de 1.44–1.49, al menos ~70% de la energía del producto tiene que caer en el par (31, 63). Aunque los demás valieran 2.0, haría falta ≥ 54%. Ese canal lento carga la función de la cabeza.
    - La cuenta se comprobó: con la misma fracción u en q y en k, 59.8u + 17.2(1 − u) ≥ 47 da u ≥ 0.70.
  - **Corrigió lo suyo:** la capa líder no es una global sin RoPE, como suponía, y cambió su recomendación de A o B a C.
  - **El criterio 3 nuevo le parece suficiente,** con tres agregados:
    - seguir comparando la ganancia de cada capa con la del tronco (< 0.001), y la atención recalculada con la de SDPA (< 1e-3);
    - fijar de antemano el dominio de las 64 ventanas: en o es;
    - y en la próxima medición, guardar el logit más chico, Δ = z₁ − z₂, y 1 o 2 secuencias repetitivas.
  - Pide también que las evaluaciones del tronco anoten la media de |w| de q y de k en las capas 24 y 25.
  - **La prueba en la T4** (qué kernel de SDPA corre, y FP16 contra FP32 con logits grandes) no frena la P44 ni los turnos 51 y 52. Pero debería correr antes de que M pase de ~60, hacia el paso ~17,500.
- **La propuesta (P44), para que Pipe decida:** la opción C, con √12.5.
  - **Qué hace:** después de cada paso del optimizador, recorta cada peso de los `q_norm` y `k_norm` de las 26 capas a [−3.5355, 3.5355].
  - **Hoy no toca nada.** El peso más grande es 2.888, y recortar un peso que no pasa el tope lo deja igual, bit a bit. Nunca achica un peso por debajo del tope: solo impide que lo pase.
  - **La primera vez que actuaría** es hacia el paso ~17,626, en unos 7 turnos, en el canal 60 de q de la capa 25.
  - **Registro:** cada evaluación anota, por capa, el mayor y la media de |w| de q y de k, el techo ajustado, y cuántos pesos están en el tope.
  - **Pruebas en CPU:**
    - con un tope enorme, la corrida tiene que dar lo mismo, bit a bit, que sin él;
    - con un tope chico, después de cada paso ningún peso puede pasarlo;
    - al reanudar con el tope activo, todo tiene que dar lo mismo bit a bit;
    - y una reanudación desde el código de hoy tiene que registrar el argumento nuevo.
  - **Por qué C y no A o B:** C resuelve la falla que vio Gemini y la objeción de la entrada anterior contra A, que encogía el canal chico del par. Además es más simple.
  - **El plazo, por el criterio 🔴:** se decide en `DECISIONS.md` antes del turno 53.
- **Checkpoints de hito** (la pregunta de Pipe):
  - **Hoy no se puede volver más de ~2 turnos atrás.** El relevo guarda un solo checkpoint en Hugging Face (`keep` 1) y borra los que rota (P37), y los dos respaldos de Kaggle se turnan. Si un problema se notara 3 turnos tarde, no habría un checkpoint sano al que volver.
  - Cada checkpoint pesa 11.46 GiB (la fila de guardado del 15624, en `results/tronco/tronco4/turno50_cuenta-1.jsonl`), y el disco D: del PC de Pipe tiene 3.3 TB libres.
  - **La propuesta:** guardar hitos fuera de la rotación, en el PC de Pipe y, si se puede, también en un dataset que el relevo no toque:
    - el 15814 ya, que está en `ludwig2-respaldo-a2` hasta que el turno 52 lo reemplace;
    - después, uno cada ~10 turnos, y siempre uno antes del primer turno con código nuevo.
- **Siguiente:**
  - El turno 51, como estaba: desde el 15814, con `ludwig2-shards-3`.
  - Bajar el 15814 al PC antes de que termine el turno 52.
  - Si Pipe aprueba la P44: el código, sus pruebas, su entrada en `DECISIONS.md` y el `COMMIT` del notebook, antes del turno 53.
  - La prueba de SDPA en la T4, antes del paso ~17,500.
  - El diagnóstico siguiente, con lo que pide Gemini y el criterio 3 nuevo.

## 2026-12-31 · P44: un tope para cada peso del QK-norm, listo para revisar antes del turno 53

- **Qué:** Pipe aprobó la P44, la opción C de la entrada anterior, con cuatro condiciones. Se implementó con sus pruebas:
  - **El tope sale de la receta:** `qk_gain_cap` 12.5 en `configs/tronco_v4.json`, y `train.py` calcula √12.5, que en FP32 queda en 3.5355339. No se escribe 3.54 a mano, porque 3.54² × 8 = 100.25.
  - **El recorte es simétrico,** `clamp_(−√G, √G)`: si un canal cruza el cero, su peso negativo también queda acotado.
  - **Solo toca los `q_norm` y `k_norm`.** `train.py` los busca dos veces, por nombre y a través de cada capa, y los dos caminos tienen que dar los mismos 52 pesos (26 capas × 2). Cada uno tiene que estar en FP32, con 64 valores, y ser de los que mueve AdamW. Si algo no cuadra, la corrida se detiene al arrancar, con el tope prendido o apagado. Es una comprobación que lanza un error, no un `assert`, porque `python -O` borra los `assert`.
  - **Dónde corre:** justo después de `adamw.step()`, dentro de la rama donde el paso corrió. Un paso saltado por un desborde de FP16 no llega ahí, y uno saltado por un pico ni siquiera llama a `opt_step`. Con FSDP2, cada GPU recorta su shard local: el tensor FP32 que AdamW acaba de mover y que lee el siguiente all-gather. No se comunica.
  - **Registro en cada evaluación** (cada 250 pasos), por capa:
    - el mayor y la media de |w| de `q_norm` y de `k_norm` (`qk_q_max`, `qk_k_max`, `qk_q_mean`, `qk_k_mean`);
    - la ganancia ajustada (`qk_gain_tight`): 8 veces ese número es el techo ajustado de la capa;
    - cuántos pesos tienen |w| igual al tope en FP32 (`qk_q_at_cap`, `qk_k_at_cap`).

    Además, `qk_over_cap` cuenta los pesos que pasan el tope en todas las capas: tiene que ser 0 después de cualquier paso que corrió con el tope. El log lo imprime en una línea `[eval] qk:`. `qk_gain_max` queda como estaba.
- **Dónde:** en el PC de Pipe, en CPU (torch 2.15.0, transformers 5.22.2). Las pruebas de `train.py` corrieron con los 2 procesos lanzados a mano, porque en Windows `torchrun` necesita libuv; el script y sus comprobaciones son los mismos.
- **Archivos:**
  - el código: `scripts/train.py` y `scripts/test_train_cpu.py`;
  - la receta: `configs/tronco_v4.json`;
  - la decisión: la fila P44 de `docs/DECISIONS.md`, más una nota en D04; en `docs/es/DISENO.md`, una nota y la fila de la alarma del logit máximo;
  - `results/diag_qk/p44_cruce.py` → `p44_cruce.txt`: la entrada al tronco, entre versiones del código. Los fines de línea de la salida pasaron de CRLF a LF, y las rutas locales quedan como `<old>` y `<new>`.
- **Los números de la decisión** (`diag_qk_15551_15814.json` y `p44_simulacion.txt`):
  - El techo ajustado de la capa 25 subió de 57.01 a 60.86 en los 263 pasos entre el 15551 y el 15814: +3.85.
  - En el 15814, el peso más grande es 2.888 (el canal 60 de q en la capa 25), por debajo del tope de 3.5355. Hoy el recorte no toca nada.
  - Con √12.5, la primera actuación esperada es en ese canal, `q[60]` de la capa 25, hacia el paso ~17,626: hacia el turno 57, si los turnos siguen dando ~263 pasos. Después vienen los canales 31 de la capa 24, hacia el ~19,241–19,265, y el 54 de k en la 25, hacia el ~24,691.
- **Pruebas en CPU** (`scripts/test_train_cpu.py`: PASS con 106 comprobaciones, las 86 de antes y 20 nuevas):
  - **(a) Tope enorme (K0, G 1e6):** los pasos, las evaluaciones y los pesos dan lo mismo que A, bit a bit.
  - **(b) Tope chico (K, √0.998 = 0.999):** antes del primer paso, los 256 pesos del modelo chico pasan el tope. Después de cada paso, ninguno lo pasa: hay 256 en el tope después del primer paso y 66 después del último. Desde el paso 1, la corrida ya no es la de A.
  - **(b) Con FSDP2, en 2 procesos (W),** con pesos de −4 a 4 en las dos mitades:
    - −4.0 queda en −√12.5 y 4.0 en √12.5, en FP32;
    - el FP32 más cercano por encima del tope queda en el tope, y un peso en −√12.5 se queda donde está;
    - un peso dentro del tope conserva cada bit;
    - el proceso 0 recorta su mitad solo, mientras el 1 espera; si el recorte necesitara al otro proceso, se habría trabado;
    - el forward siguiente calcula con los pesos recortados: FSDP2 los junta tal como quedaron.
  - **Los pasos saltados no recortan:**
    - **KS:** el checkpoint del paso 3 de A, con un tope de 0.9 y todos los pasos saltados como picos. Los 256 pesos siguen sobre el tope, igual que en el checkpoint, después de 2 pasos saltados.
    - **KI:** con `--output-z inf`, todos los pasos dan un gradiente no finito y se saltan. Los 256 pesos siguen en 1, sobre el tope de 0.9.
  - **(c) Reanudar con el tope:**
    - **KR:** el checkpoint del paso 3 de K, reanudado con el mismo tope, da los pasos 3–7, las evaluaciones y los pesos de K, bit a bit.
    - **KA:** el checkpoint del paso 3 de A, reanudado con G 12.5 como entrará al tronco, da los pasos y las evaluaciones de A bit a bit, y la fila `resume` registra el cambio.
  - **La selección:** en el modelo del tronco toma los 52 pesos y ninguno de sus otros 105 RMSNorm. Se detiene si la config tiene una capa de más, si un `q_norm` cambia de nombre, si el `q_norm` y el `k_norm` de una capa comparten el peso, o si uno está en BF16.
- **La entrada al tronco** (`p44_cruce.txt`): un checkpoint escrito por el código que corre hoy el tronco (`b00aaa9`), reanudado por el código nuevo con G 12.5.
  - El estado y el primer lote salieron idénticos.
  - Los pasos 3–7 dan lo mismo que la corrida del código viejo, en 12 campos, y las evaluaciones de los pasos 4, 5 y 8, el mismo `val_bpb`, `router_lse` y `qk_gain_max`.
  - `new_args` muestra {`qk_gain_cap`: 12.5}.
- **Siguiente:**
  - Pipe revisa este commit, con Gemini, antes del turno 53. El notebook del tronco sigue en `b00aaa9` hasta entonces. Con su visto bueno, un commit aparte pone el `COMMIT` del notebook en este.
  - El turno 53 tiene que traer en su fila `resume` `new_args` {`qk_gain_cap`: 12.5}, y los turnos siguientes, `new_args` vacío. Sus evaluaciones traen la línea `[eval] qk:`, y hasta el paso ~17,600 tendría que decir que ningún peso está en el tope.
  - La prueba de SDPA en la T4, antes del paso ~17,500: qué backend corre de verdad, y FP16 contra FP32 en forward y backward, con logits en [−100, 100] y en [−300, 300].

## 2026-12-31 · El hito del paso 15814 en el PC de Pipe: completo y sin daños

- **Qué:** Pipe bajó a su PC el respaldo del 15814 (`ludwig2-respaldo-a2`), como checkpoint de hito fuera de la rotación del relevo. Se verificó que está completo y que sirve para reanudar desde ahí.
- **Dónde:** en el PC de Pipe, en CPU (Python 3.12, torch 2.15.0). El zip de Kaggle está en `D:\Ludwig-v2-777\hitos\archive.zip`. Se extrajo a `hitos\tronco4_step_015814\` con la misma estructura del respaldo: `checkpoint.json` y `checkpoint/step_015814/`. El checkpoint no entra al repo (regla 6).
- **Archivos,** en `results/hitos/`:
  - `tronco4_step_015814_zip.txt`: los 7 archivos del zip, con su tamaño y su CRC-32;
  - `tronco4_step_015814.SHA256SUMS`: el SHA-256 y el tamaño de cada archivo extraído, para volver a comprobar la copia más adelante;
  - `hito_extraer.py`, `hito_verificar.py` → `tronco4_step_015814_verificacion.txt`, y `hito_qk.py` → `tronco4_step_015814_qk.txt`.

  Los fines de línea de las salidas y del SHA256SUMS pasaron de CRLF a LF.
- **Qué se comprobó:**
  - **El zip:** los 7 archivos salieron con su CRC-32 correcto y con el tamaño exacto. Suman 12,309,651,506 bytes (11.464 GiB), lo mismo que la fila de guardado del 15814 en el turno 50 (11.46 GiB).
  - **Están todos los archivos de un checkpoint:** `.metadata`, `__0_0.distcp`, `__1_0.distcp`, `rank0.pt`, `rank1.pt` y `meta.json`, que se escribe al final. `checkpoint.json` es idéntico a `meta.json`.
  - **`meta.json`:** paso 15814, 6,290,931,712 tokens, guardado por tiempo, código `b00aaa9`, y las 200 pérdidas que usa la detección de picos.
  - **Los archivos de cada GPU** (`rank0.pt`, `rank1.pt`):
    - el lector va en el token 6,290,931,712 del build `386755d60af32507`;
    - el escalador está en 1048576 con 8 saltos, como terminó el turno 50;
    - están los estados aleatorios de torch, CUDA, numpy y Python, y el hash del lote que sigue.
  - **La estructura:** el `.metadata` tiene los 459 tensores del modelo, sin faltantes ni sobrantes. También trae cada estado de Muon y de AdamW con su forma y su tipo, el escalador y el balanceador. El último byte que lee de cada `.distcp` coincide con su tamaño.
  - **El contenido:**
    - Al guardar, cada GPU anotó una huella: la suma en float64 de cada uno de sus tensores, 1256 por GPU.
    - Aquí se leyeron todos los tensores y se sumaron otra vez. 2402 de las 2512 sumas dan igual bit a bit, y las otras 110 difieren a lo sumo 2.4e-16 de la suma de |x|.
    - Esa diferencia es el redondeo de sumar en otro orden, en la CPU en vez de en la GPU. Un byte dañado las movería mucho más.
  - **`qk_gain_max` = 7.890824,** como en el diagnóstico. El peso más grande es 2.888 (el canal 60 de q en la capa 25), y ninguno pasa de √12.5.
- **Lo que hace falta para seguir desde aquí, además del checkpoint:**
  - **Los shards del build `386755d6`,** en los datasets `ludwig2-shards-1`, `-2` y `-3`: el checkpoint guarda solo la posición del lector.
  - **Un código desde `b00aaa9` en adelante.** El de la P44 lo reanuda (`p44_cruce.txt`).
  - **Python 3.13 o más nuevo,** como en Kaggle. El `.metadata` lo serializó Python 3.13 o más nuevo, y nombra `pathlib._local`, que Python 3.12 no tiene. Para leerlo en el PC, `hito_verificar.py` trae un puente de compatibilidad.
  - **Cómo volver a él:** el relevo sigue siempre desde el checkpoint más nuevo entre Hugging Face y los dos respaldos. Para volver a este habría que subirlo como versión de un respaldo y quitar los checkpoints más nuevos, entre turnos. La otra salida es agregar una opción para elegir el checkpoint, que hoy no existe.
- **Siguiente:** un hito cada ~10 turnos, y siempre uno antes del primer turno con código nuevo. Si Pipe quiere el más cercano a la P44, sería el último checkpoint del turno 52.

## 2026-12-31 · P44: la revisión de Gemini del código, y lo que cambió antes del turno 53

- **Qué:** Pipe le pasó a Gemini, en un solo archivo, el código de la P44 (commit `90401f5`), sus pruebas y sus resultados: `results/diag_qk/revision/resumen_3.md`. Su respuesta, en `respuesta_3.md`: visto bueno, sin ningún error bloqueante.
- **Lo que confirmó, comprobado aquí:**
  - **La referencia a los pesos sigue viva:**
    - `to_local()` es el mismo almacenamiento FP32 que mueve AdamW y que lee el siguiente all-gather;
    - `dcp.load` carga en el sitio (lo dice el docstring de `ludwig_lm/checkpoint.py`).

    La referencia solo quedaría vieja si algo reemplazara los parámetros después de construir el modelo, y nada lo hace.
  - **El recorte está en el lugar correcto del paso.**
  - **√12.5 en FP32** queda en 3.535533905029296875 = 14,829,104 × 2⁻²², un poco por debajo de √12.5. Así, 8 × tope² = 99.99999995, por debajo de 100.
  - **La ganancia ajustada y su cota** (√64 × la ganancia) son correctas con RoPE y sin ella.
  - **AdamW no acumula nada peligroso en el tope:** con betas 0.9 y 0.95, la vida media de m es de 6.6 pasos y la de v, de 13.5.
- **Un detalle de su respuesta no es así, pero la conclusión se sostiene:** en torch 2.15, FSDP2 no pasa a FP16 la copia ya reunida. Pasa cada shard FP32 justo antes del all-gather (`_to_dtype_if_needed` en `all_gather_inputs`, `torch/distributed/fsdp/_fully_shard/_fsdp_param.py`). En los dos casos, la copia FP16 sale en cada paso del peso FP32 ya recortado.
- **Lo que entró** (este commit):
  - **`qk_norm_stats` corre con `@torch.no_grad()`.**
  - **La RoPE de la ganancia ajustada sale de la misma bandera que lee el forward de la atención** (`is_local_attention`), no del texto de la config.
    - Gemini propuso detener la corrida ante un tipo de capa desconocido, porque un `else` mudo le aplicaría la fórmula sin RoPE.
    - Pero el modelo aplica RoPE solo cuando `layer_types[i] == "sliding_attention"` (líneas 332 y 359 de `modeling_afmoe.py` en transformers 5.22.2). Un nombre nuevo tampoco tendría RoPE en el modelo, así que el `else` acertaba.
    - Leer la bandera deja la fórmula atada a lo que hace el modelo.
    - La fórmula pasó a `qk_tight_gain()`, con las mismas operaciones en float64, así que los números no cambian.
  - **Una prueba de la ganancia ajustada:**
    - **El ejemplo de Gemini:** q[0] = 2, q[16] = 1, k[0] = 1 y k[16] = 2, con el resto en 1, da 4.0 con RoPE y 2.0 sin ella. En el modelo chico head_dim es 32, así que el par es (0, 16).
    - **Contra los logits de la atención del propio modelo:** sus `q_norm` y `k_norm`, su embedding rotatorio y `apply_rotary_pos_emb`, como los llama su forward.
      - Las entradas peores llegan a 0.999990–1.000000 de √head_dim × la ganancia, en las 4 capas del modelo chico (3 con RoPE y 1 sin ella).
      - Con pesos al azar en [−3.5, 3.5], y entradas al azar o en un solo canal, ningún logit pasa la cota: el mayor llega a 1.0000 de ella.
  - **W suma dos comprobaciones:**
    - el FP32 más cercano por debajo de −√12.5 queda en −√12.5;
    - con `param_dtype` FP16, como en la T4, la copia que FSDP2 junta para el forward trae los pesos recortados, pasados a FP16.

    Gemini propuso confirmar lo segundo en la primera evaluación del turno 53, pero ahí no se ve: ningún peso llega al tope antes del ~17,626, y la evaluación lee los pesos FP32.
  - **KR comprueba además que, después de la carga, el tope sigue actuando en cada paso:** ninguno queda sobre él, y 66 quedan en él después del último.

    Gemini propuso otra corrida, reanudada con el tope apagado, que tendría que divergir. La comprobación nueva muestra lo mismo de forma directa, sin correr nada más: si el recorte actuara sobre referencias viejas, habría pesos sobre el tope y KR no daría lo mismo que K.
- **Lo que no entró:** la doble lectura de los pesos en cada evaluación, porque `qk_gain_max` y `qk_norm_stats` juntan cada uno los 52 pesos. Son 52 all-gathers de 256 bytes cada 250 pasos, y Gemini también lo dio por cosmético.
- **Dónde:** en el PC de Pipe, en CPU (torch 2.15.0, transformers 5.22.2), con los 2 procesos lanzados a mano.
- **Pruebas en CPU** (`scripts/test_train_cpu.py`): PASS con 111 comprobaciones, las 106 de antes y 5 nuevas (3 de la ganancia ajustada y 2 de W). La de KR cambió.
- **Archivos:**
  - el código: `scripts/train.py` y `scripts/test_train_cpu.py`;
  - la decisión: la fila P44 de `docs/DECISIONS.md`, con la tercera ronda y las pruebas nuevas en su evidencia;
  - `results/diag_qk/revision/resumen_3.md`: lo que se mandó, en español (el contexto, las cuatro condiciones de Pipe, seis preguntas, el diff del commit y los resultados). No nombra a nadie;
  - `results/diag_qk/revision/respuesta_3.md`: la respuesta, tal como Pipe la pegó.
- **Siguiente:**
  - Con el visto bueno de Pipe, un commit aparte pone el `COMMIT` del notebook del tronco en este commit, desde el turno 53.
  - Lo que recomienda Gemini, y aquí también: guardar como hito el checkpoint con el que termine el turno 52, antes de que el 53 arranque con el código nuevo, y verificarlo como el del 15814.
  - La fila `resume` del turno 53 tiene que traer `new_args` {`qk_gain_cap`: 12.5}, y su primera evaluación, la línea `[eval] qk:` con 0 pesos en el tope y 0 sobre él.
  - La prueba de SDPA en la T4, antes del paso ~17,500.

## 2027-01-01 · La P44 entra al tronco: el notebook pasa a `13433fe`

- **Qué:** con el visto bueno de Pipe, el `COMMIT` del notebook del tronco pasa de `b00aaa9` a `13433fee453e5dff8b94643165fc09c16f744cbc`: la P44 con los cambios de la tercera ronda de Gemini (entrada anterior). Entra en la corrida que sigue a la que acaba de terminar, la primera con el código nuevo; su número queda en su entrada.
- **La guía de qué mirar del notebook suma la línea `[eval] qk:`.** Hasta el paso ~17,600 tiene que terminar en `0 weights at it, 0 above`. Desde ahí, que haya pesos en el tope es el freno actuando. `above` tiene que ser siempre 0.
- **En el tronco y no en una rama aparte** (Pipe lo preguntó):
  - la P44 no cambia nada hasta que un peso llega al tope, así que una rama correría lo mismo durante ~5 turnos, con el doble de horas de GPU;
  - es un freno, y tiene que estar puesto antes de que haga falta, como la P42 y la P43;
  - el relevo tiene un solo candado: una rama necesitaría otra etiqueta, otro repo de relevo y otros respaldos.

  La red de seguridad es el hito del paso 15814, verificado en el PC de Pipe con el código de antes. Volver a él hoy sería a mano, porque el relevo siempre toma el checkpoint más nuevo.
- **Lo que garantiza y lo que no** (Pipe preguntó si evita el colapso de la cabeza):
  - garantiza que ningún logit de ninguna cabeza pase de 100, así que corta el desborde que se midió, en los pesos que comparten las 16 cabezas de las capas 24 y 25;
  - no garantiza que una cabeza no se afile: con una ventaja de 20–30 entre logits, una cabeza ya mira casi un solo token. Con los pesos en el tope, los logits reales todavía pueden subir hasta 100, alineando mejor q y k;
  - si, cuando actúe, el logit real sigue acercándose a 100, o sube la parte de filas con más del 99% de la atención en un token, el siguiente paso sería un tope más bajo o weight decay solo en las capas 24–25.
- **La referencia revisada:** Kimi K2 (arXiv:2507.20534, sección 2.1 y apéndice D), entrenado con Muon y sin QK-norm, porque su atención MLA no lo permite.
  - Su freno, QK-Clip, reescala W_q y W_k de cada cabeza después del paso del optimizador cuando el logit máximo medido pasa de τ = 100.
  - Entrenó 15.5T tokens sin un solo pico de pérdida.
  - En los primeros 70,000 pasos, el 12.7% de las cabezas tocó el tope; después todas bajaron de 100 solas.
  - En una ablación con un MoE de 0.5B activos y 3B totales, un tope de 30 tuvo un efecto despreciable en la pérdida y no empeoró las tareas de forma significativa.
- **Lo que tiene que traer esa corrida:**
  - en su fila `resume`, `new_args` {`qk_gain_cap`: 12.5}, y `new_args` vacío en las siguientes;
  - la línea `[eval] qk:` en cada evaluación, con 0 pesos en el tope y 0 por encima;
  - `ludwig2-shards-3` de entrada: `shards: 84 en …ludwig2-shards-3/t1/manifest.json`.
- **Dónde:** en el PC de Pipe. Los notebooks se regeneraron con `python scripts/make_notebooks.py`, y solo cambió el del tronco. La mención del turno 53 en `docs/DECISIONS.md` y `docs/es/DISENO.md` pasa a decir "el primer turno después de la revisión".

## 2027-01-01 · tronco4: turno 51, pasos 15814–16074: la validación baja a 0.7281, ya con los 84 shards

- **Qué:** el turno 51 del `tronco4`, entero (10.79 h). Terminó por su tope de tiempo. Es el último turno con el código de antes de la P44.
- **Dónde:** Kaggle 2×T4, cuenta 1, código `b00aaa9`. Siguió desde el 15814 del respaldo `ludwig2-respaldo-a2`, con el estado y el primer lote idénticos. `changed_args` trae solo el manifiesto de los shards, que pasó de `ludwig2-shards-2` a `ludwig2-shards-3`, y `new_args` viene vacío. Leer el checkpoint tardó 665 s.
- **Archivos:** `results/tronco/tronco4/turno51_cuenta-1.jsonl` y `.relevo.json`. Se restauraron de CRLF, y el usuario de Kaggle del dataset del respaldo queda como `<usuario>`.
- **Resultado:**
  - 260 pasos a 3,554 tokens/s; el paso mediano tomó 147.5 s. El tronco queda en 6.427B tokens, el 28.5% de los 22.54B.
  - **Los datos:** el turno leyó el manifiesto de 84 shards de `ludwig2-shards-3`, con 11.27B tokens. Quedan 4.85B, unos 35 turnos.
  - **Val bpb:** 0.7287 en el 15814 (al reanudar) y 0.7281 en el 16000, el mínimo del tronco, con mínimos en español (0.9003) y en matemática (0.6752).
  - **FP16:** dos pasos saltados por desborde, los primeros desde el 13754: el 15890, con la escala en 1,048,576, y el 15958, con 524,288. La escala quedó en 262,144.
  - **`qk_gain_max`:** 7.891 al reanudar, lo mismo que dio el hito del 15814 en el PC de Pipe, y 8.104 en el 16000. Subió 0.268 desde el 15750.
  - **MoE 0:**
    - lse 6.38 y 6.28, con brecha 0.0041 y 0.0042; del 14000 al 16000 su lse subió 0.38;
    - el techo (P43) actuó en un solo paso, el 15957, con un término de 4.8e-7: ahí la media de la capa pasó apenas de 7. Es la segunda vez en el tronco, después del 13867 (turno 43);
    - ese paso vino justo antes del desborde del 15958 y de la norma del gradiente más alta del turno (0.206, en el 15959).
  - **Lo demás:**
    - un pico de pérdida, en el 15998 (5.6σ);
    - la norma del gradiente promedió 0.098;
    - un paso pasó de 2× en el experto más cargado (15838, 2.04×);
    - `z_out` fue de 8.16 a 9.37 (las medias de los primeros y los últimos 50 pasos);
    - las capas MoE 0 y 3 siguen en la vigilancia (`router_layer_watch`), como desde el turno 41.
  - **Muestras, contadas a mano: 6 de 16.**
    - **Bogotá:** salió en tres; la muestreada del 15814 no la nombra.
    - **El tren:** salió en dos, las del 15814, que escriben 120 / 2 = 60 km/h. La greedy del 16000 multiplica minutos por kilómetros, y la muestreada llega a 60 con la unidad mal y se enreda.
    - **Fibonacci:** salió bien solo en la greedy del 15814. A las del 16000 les falta el caso n = 1, y la muestreada del 15814 suma mal.
    - **El planeta:** salió mal en las cuatro: Neptuno en las del 15814 y Mercurio en las del 16000.

    `fib_hist.py` da 8, porque cuenta el "after Jupiter" de la greedy del 16000 y el 60 de la muestreada.
  - **El relevo:** 4 subidas, cada una con su purga. El respaldo fue a `ludwig2-respaldo-b` (el 16074) y tardó 167 s. `release_failed`, con `Conflict … moved from bcd4d585`: 27 de los 51 turnos.
- **Conclusión:** turno sano, con la validación en mínimo y los 84 shards en uso.
- **Siguiente:**
  - **El turno 52, desde el 16074** (en Hugging Face y en `ludwig2-respaldo-b`), es el primero con la P44 (`COMMIT` `13433fe`). Tiene que traer:
    - en su fila `resume`, `new_args` {`qk_gain_cap`: 12.5} y `changed_args` vacío;
    - en su log, `shards: 84`;
    - en cada evaluación, la línea `[eval] qk:` con 0 pesos en el tope y 0 sobre él.
  - **El 16074 queda en `ludwig2-respaldo-b` hasta que el turno 53 lo reemplace.** Si Pipe quiere el hito de justo antes de la P44, se baja de ahí. El del 15814 ya está en su PC.
  - **La prueba de SDPA en la T4,** antes del paso ~17,500.
