# Respuesta a `consulta_sft.md`: datos para el SFT general de Ludwig 2

5 de diciembre de 2026. Los conteos salen de `sft_verificacion.txt` (en esta carpeta, con el script que lo produce), salvo donde cito otra fuente. No entré a ningún dataset con acceso restringido: de Nemotron y de Multi-SFT vi la ficha, los metadatos, el artículo de NVIDIA y el paper, no los datos.

## En corto

La dirección es buena: fuentes 🟢, el filtro de Pipe y el texto del preentrenamiento. Antes de decidir cambiaría tres cosas:

1. **`multilingual_es` de Nemotron no es chat.** Son problemas de código, ciencia y matemática traducidos a máquina. Nemotron no trae chat en español.
2. **El español escrito por personas es ~30 veces menos de lo que el reparto le pide,** y el tronco ya repite OpenAssistant unas 12 veces.
3. **La identidad está sobredimensionada:** con 1–2K conversaciones, 1 punto de la rama son decenas de pasadas.

Y Multi-SFT merece pasar de "complemento" a fuente principal del español.

## 1. Nemotron v2

**Licencia: no veo riesgo.**
- Los cinco maestros son MIT (DeepSeek-R1-0528) o Apache 2.0 (Qwen2.5-14B-Instruct, Qwen2.5-32B-Instruct-AWQ, Qwen3-30B-A3B y Qwen3-235B-A22B).
- El "Qwen License Agreement" y el "DeepSeek License Agreement" que cita la ficha enlazan a esos mismos archivos `LICENSE`: Apache 2.0 y MIT. No piden nombre ni mención.
- §4.8 nombra Qwen3 y QwQ, no Qwen2.5-14B/32B: conviene agregarlos a la lista 🟢. Qwen2.5-72B no es Apache (ver la sección 4).
- El acceso no pide aceptar términos: pide "Company" e "Institutional Email" y aprueba solo. Pipe decide si da esos datos; el token vive solo en la sesión que construye.
- Hay que guardar el campo `license` de cada muestra: los prompts de WildChat son ODC-BY y los de StackOverflow, CC-BY-SA.

**Como base del inglés: sí, después de medir.**
- Está hecho para un modelo de 9B con 128K de contexto: `chat` promedia 9.5 KB por ejemplo, unos 2,400 tokens.
- Falta saber cuánto queda con el razonamiento apagado y ≤2K, y si trae prompts vacíos como la v1, que mandaba a bajarlos de LMSYS-Chat-1M.
- Si `chat` trae prompts de WildChat en español, ahí habría chat nativo; hay que mirarlo.

**Como base del español: no.**
- Según el artículo de NVIDIA, `multilingual_es` son sus datos de razonamiento en inglés (categorías código, preguntas y matemática, respondidos por DeepSeek-R1), traducidos línea por línea con Qwen2.5-14B y con la cadena de razonamiento en inglés.
- Fue el idioma con más descartes al traducir: 26% del código, 5% de las preguntas y 6% de la matemática, contra 1–2.5% en alemán.
- Si se usa, va con la matemática en español de la rama, no con las "instrucciones generales".

## 2. El filtro de "solo lo que vio el tronco"

**Es correcto, y tiene mejor respaldo que LIMA.** Hugging Face hizo lo mismo para sus modelos de menos de 1B: la ficha de Smol-SmolTalk dice que acortó las conversaciones, quitó las llamadas a funciones y la matemática avanzada y redujo las tareas específicas, "since these smaller models have limited capacity".

**Lo que le falta.** El filtro mira dominios y formatos, pero el efecto de Gekhman es sobre hechos. Para un modelo con MMLU cerca del azar, casi cualquier respuesta enciclopédica de un maestro de 235B es conocimiento nuevo. Dos medidas:
- **Preferir tareas cuya respuesta sale del prompt:** resumir, reescribir, extraer, responder con un contexto dado, seguir restricciones y conversación cotidiana.
- **Opcional: que Ludwig puntúe los candidatos.** Se calcula su pérdida en cada respuesta y se botan las más sorprendentes de cada categoría. Es idea mía, no el método del paper, y cuesta unas horas de T4 porque no entrena.

**Agregar al filtro:**
- Respuestas donde el maestro se nombra ("I am Qwen", "DeepSeek", "Alibaba Cloud"). En Ludwig 1 salieron 20 conversaciones por identidad ajena.
- Solo filas con el razonamiento apagado, y sin `<think>` escrito como texto (§4.3.9).
- La descontaminación pesa: en el tronco botó el 29% de las soluciones cortas de OpenMathReasoning, casi todas por MATH.

**Largo en la v1.**
- Conversación completa ≤2,048 tokens: es el contexto del 90% del entrenamiento, y en Ludwig 1 ese tope solo sacó el 0.9% de Smol-SmolTalk.
- Además, un tope por respuesta del asistente, de ~512 tokens para empezar y ajustado con el histograma. Las respuestas largas y enciclopédicas son donde un modelo chico más inventa.
- El SFT de razonamiento sigue en ≤4K. Los 16K del final de la rama son para documentos largos, no para chats largos.

## 3. Los repartos y el tamaño

Los puntos, pasados a tokens (rama de 2.5B; SFT de 150–250M por época):

| Parte | Lo que pide | Lo que existe | Qué da |
|---|---|---|---|
| Identidad, 1 punto de la rama | 25M | 1–2K conversaciones ≈ 0.2–0.4M | 60–125 pasadas |
| Identidad, 5% del SFT | 7.5–12.5M por época | lo mismo | 20–60 pasadas por época |
| OASST2 y Aya, 1 punto de la rama | 25M | OASST2 en inglés y español ≈ 2.5M | ≥10 pasadas |
| OASST2 en inglés, 5% del SFT | 7.5–12.5M por época | 5,126 árboles ≈ 1.4M | 5–9 pasadas por época |
| Español, 25% del SFT | 37–62M por época | humano ≈ 1.5M | falta más del 95% |

- Los tokens de OpenAssistant usan los 268 por conversación que midió el constructor del tronco, con la mejor respuesta de cada árbol. Los ~200 por conversación de identidad son un supuesto mío.
- **El tronco ya repite OpenAssistant ~12 veces.** OASST1 tiene 7,199 árboles en inglés y español, y el 0.1% del tronco son 22.5M tokens: 11.7 pasadas. Contradice el "ninguna fuente pasa de ~4 pasadas" de §4.4. No lo cambiaría (es el 0.1% de un tronco congelado), pero va a la bitácora como pregunta abierta: OpenAssistant llega memorizado a la rama y al SFT.

**Lo que haría:**
- **Identidad:** contarla en conversaciones distintas y exposiciones, no en puntos.
  - En Ludwig 1 bastaron 1,000 conversaciones vistas 4 veces en total para 23/30 en preguntas nuevas. Lo que falló fueron los datos con solo 20–40 conversaciones.
  - Propongo 5–10K conversaciones distintas, con muchas más formas de preguntar los datos flojos, vistas 2–4 veces: menos del 1% de los tokens del SFT. En la rama, ~0.05 puntos o nada.
- **OpenAssistant y Aya:** una sola pasada en el SFT (1–2% de una época), con lo que el tronco no vio: los árboles que OASST2 agrega (unos 1,644 en inglés y 330 en español), las respuestas alternativas y Aya. En la rama, nada.
- **Español al 25–30%:** solo sale con Multi-SFT más la fábrica. §9.3 ya prevé generar español con un maestro 🟢: responder en español los prompts humanos de OASST2, Aya y WildChat. Sin eso, la cuota no se llena con datos buenos, y bajarla es decisión de Pipe.
- **Los ~1.9 puntos que sobran en la rama:** a trazas cortas o a matemática en español.
- **Rama y SFT con ejemplos distintos.** Los 5 puntos de Nemotron en la rama son 125M tokens, casi una época del SFT. Antes de fijar el 55% hay que medir cuánto queda de `chat` ya filtrado.
- **Tamaño: ni LIMA ni 2 épocas fijas.** LIMA ajustó un modelo de 65B. La evidencia cercana apunta a 1 época de 150–250M tokens, con evaluación a mitad, y una 2ª solo si la pérdida en chat nuevo y las pruebas de identidad siguen mejorando:
  - Ludwig 1: el 71% de la bajada pasó en los primeros 500 pasos de 6,001; la 2ª época bajó 0.034 y no movió la identidad.
  - Multi-SFT: una época de 503K pares compite con una mezcla de 1.6M en modelos de 1B a 32B.
  - Gekhman: lo desconocido se aprende más tarde, y es al aprenderlo cuando el modelo inventa más; parar antes ayuda.
- **Por ser MoE:** el SFT es una distribución estrecha. Hay que registrar `load max/mean` y `z_router` como en el tronco, con el balanceador encendido.

## 4. Multi-SFT y SmolTalk2

**Multi-SFT: adentro, como fuente principal del español.**
- Trae 86,426 pares en español (Tabla 2 del paper): 15,000 de seguir restricciones, 14,402 de resumen, 13,441 de tareas FLAN, 11,999 conversaciones cotidianas generadas en español, 10,508 de literatura científica, 7,989 de reescritura, 5,631 de preguntas con contexto, y el resto en partes chicas.
- Casi todo son tareas cuya respuesta sale del prompt, tiene revisión humana, y lo probaron en modelos desde 1B con una sola época.
- Sus tres maestros son Apache 2.0: Mistral-Small-3.1, Qwen3-VL-235B y Qwen3.5-122B.

Reservas:
- **Acceso manual.** Sus datasets en Hugging Face piden aprobación manual y la colección no se ve sin cuenta. Hay que pedirlo ya.
- **Dos partes son 🟡 con nuestra regla.** `multi-smol_rewrite` y `multi-smol_summarize` (22,391 pares en español) traducen textos que SmolTalk generó con Qwen2.5-72B, cuya licencia pide mostrar "Built with Qwen" o "Improved using Qwen" en la documentación. Sin ellas quedan 64,035. Pipe puede aceptar esa condición, que es una línea en la ficha del modelo; hoy la regla dice fuera.
- **Licencias por parte:** Dolly y RAG-Multilingual son CC-BY-SA, y RAG no declara licencia en su ficha de Hugging Face.
- **SciRIFF y TableGPT** probablemente caen con el filtro de Pipe.
- Es un preprint de octubre, de una empresa, y no vi los datos.

**SmolTalk2: afuera.**
- Su ficha no declara una licencia global: solo los subconjuntos nuevos son Apache 2.0.
- Los multilingües heredan el problema de SmolTalk: sus prompts son traducciones de Smol-Magpie-Ultra (generado con Llama-3.1-405B) y de Smol-Constraints (Qwen2.5-72B).
- Lo único limpio que vi es Aya respondido con Qwen3-32B: 15,222 filas, con razonamiento.

## 5. Texto del preentrenamiento dentro del SFT

**Sí, al 5%, pero no esperen que evite el olvido.**
- Ludwig 1 ya lo llevaba (7,585 ventanas de 2,048 tokens, el 5% de los tokens entrenables) y aun así la pérdida subió 0.08–0.15.
- Entre el 63% y el 81% de esa subida pasó en los primeros 1,000 pasos, con el LR en su pico y los optimizadores recién creados. Antes de subir a 10% probaría un arranque más suave en un piloto corto.
- Tomarlo de la mezcla de la rama, sin etiquetas de fuente y en ventanas largas. La ficha de SmolTalk reporta que ajustar solo con ejemplos cortos hace perder el contexto más allá de 2,048 tokens, y la rama de la v1 termina en 16K.
- En un MoE también ayuda a que el reparto entre expertos no se corra.

## Qué haría primero

1. Pedir acceso a Nemotron v2 (automático) y a los datasets de Multi-SFT (manual).
2. Con acceso, medir con el tokenizador de Ludwig cuántos ejemplos y tokens sobreviven al filtro, por split y por idioma.
3. Fijar el reparto en tokens y en pasadas, no en puntos.

## Fuentes

- Ficha y metadatos de `nvidia/Nemotron-Post-Training-Dataset-v2`; artículo "NVIDIA Releases 6 Million Multi-Lingual Reasoning Dataset" (huggingface.co/blog/nvidia/multilingual-reasoning-v1).
- Multi-SFT: arXiv 2610.22086v1.
- Fichas de `HuggingFaceTB/smoltalk`, `smol-smoltalk` y `smoltalk2`; paper de SmolLM2, arXiv 2502.02737.
- Gekhman et al., "Does Fine-Tuning LLMs on New Knowledge Encourage Hallucinations?" (2024); LIMA, arXiv 2305.11206.
- Reporte de Ludwig 1, sección 12; `results/t1/build_367d680a/report_00020.json`.
