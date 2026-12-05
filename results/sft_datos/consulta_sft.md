# Consulta: con qué datos hacer el SFT general (y las instrucciones de las ramas) de Ludwig 2

## El problema

- **El SFT general no tiene datos.** `docs/es/DISENO.md` §6 dice "instrucciones, chat e identidad, 2 épocas", con 25–30% de español (§4.9) y un presupuesto de 0.3–0.5B tokens en 2 épocas (~45–120 h en 2×T4), pero no nombra ningún dataset. Las ramas de enfriamiento (§4.5) tampoco: su 13% de "razonamiento e instrucción" incluye "instrucciones generales" sin decir de dónde salen.
- **El de Ludwig 1 no sirve aquí.** Smol-SmolTalk (~460K conversaciones + 1,000 de identidad, 2 épocas) no pasa las reglas de licencias de §4.8:
  - su núcleo, Smol-Magpie-Ultra (~400K), se generó con Llama-3.1-405B (🟡);
  - trae openhermes-50k, hecho con GPT-4 (🔴), y everyday-conversations, con Llama-3.1-70B (🟡);
  - además, es solo en inglés.
- **Dónde está el tronco:** paso ~5,500 (~1.44B tokens), sano. La rama de la v1 son 2.5B tokens.

## Los 4 candidatos

Lo que pude verificar el 5 de diciembre de 2026, en las fichas y los papers:

1. **`nvidia/Nemotron-Post-Training-Dataset-v2`.**
   - Tiene acceso restringido: hay que aceptar sus términos.
   - Licencia CC-BY-4.0, anotada muestra por muestra. Algunos prompts de WildChat son ODC-BY, y los de StackOverflow, CC-BY-SA.
   - Maestros: DeepSeek-R1-0528, Qwen2.5-14B/32B-Instruct, Qwen3-30B-A3B y Qwen3-235B-A22B.
   - Trae chat, matemática y código, y un split `multilingual_es` de ~935,704 ejemplos. Las trazas de razonamiento vienen solo en inglés.
2. **Multi-SFT** (VillanovaAI, arXiv 2610.22086, octubre de 2026). ~503K pares en en/it/fr/es/de, de 13 fuentes, todas permisivas según el paper; algunas partes son CC-BY-SA-4.0. No pude verificar cuánto es español.
3. **`HuggingFaceTB/smoltalk2`.** Apache 2.0 según un catálogo de terceros; no vi la ficha oficial. Mezcla ~24 fuentes: algunas sirven (las multilingües generadas con Qwen3-32B) y otras no (OpenHermes otra vez). Solo serviría subconjunto por subconjunto.
4. **OASST2 y Aya Dataset.** Apache 2.0 y escritos por personas, con español real. Son chicos.

## Lo que propongo

- **Tronco: nada.**
  - `configs/data_v3.json` está congelado y los shards se siguen construyendo con él.
  - Ya trae 2% de instrucción: OpenMathReasoning ≤2K y OpenAssistant.
  - Tiene ~4% de generación libre contra un tope de 5% (P16).
- **Ramas: el 13% de "razonamiento e instrucción" repartido así:**
  - 6 puntos de trazas cortas: OpenMathReasoning ≤2K, con cadena de pensamiento y con Python, como ya dice el diseño;
  - 5 puntos de instrucciones generales: Nemotron v2 en modo sin razonamiento, 3 en inglés y 2 de `multilingual_es`;
  - 1 punto de OASST2 y Aya, sobre todo en español;
  - 1 punto de identidad, en español e inglés.
  - El tope de texto generado en las ramas sigue en ≤35% (§4.10).
- **SFT general (por época):**
  - ~55% de Nemotron v2 en inglés (chat e instrucción, sin razonamiento);
  - ~25% de español: `multilingual_es` más OASST2 y Aya en español;
  - ~5% de OASST2 en inglés;
  - ~5% de identidad (~1–2K conversaciones, en los dos idiomas);
  - ~5–10% de texto del preentrenamiento, contra el olvido. En Ludwig 1, el SFT le subió entre 0.08 y 0.15 la pérdida en su texto de preentrenamiento.
  - Multi-SFT y los subconjuntos que sirvan de SmolTalk2 quedarían solo como complemento.
- **SFT de razonamiento:** como en el diseño. OpenMathReasoning (≤4K en la v1) y las soluciones cortas de GSM8K y MATH de la fábrica.

## La idea de Pipe: no enseñar lo que el tronco no vio

Pipe cree que no vale la pena enseñarle en el SFT algo demasiado complejo que el tronco no haya visto. Va en la línea de la "alineación superficial" de LIMA (el SFT enseña sobre todo el formato) y de Gekhman et al. (2024), donde ajustar con conocimiento nuevo hizo que el modelo inventara más. En concreto, eso sería:
- quedarse con inglés y español, y botar los splits fr/de/it/ja;
- en código, solo Python, JS/TS, HTML/CSS, SQL y Shell;
- matemática escolar;
- ningún ejemplo más largo que el contexto entrenado: 2K en el tronco, y 4K o 16K al final de la rama de la v1;
- sin trazas largas, sin llamadas a funciones ni agentes;
- sin duplicados, descontaminado con los mismos 13-gramas del tronco, y sin muletillas de maestros como "As an AI language model…".

## Lo que te pregunto

1. ¿Nemotron v2 como base del SFT general y de las "instrucciones generales" de las ramas? ¿Ves algún riesgo de licencia que se me pase, por ejemplo en los términos de Qwen y DeepSeek que cita su ficha?
2. ¿El filtro de "solo lo que vio el tronco" es correcto? ¿Qué largo máximo por ejemplo pondrías en la v1?
3. ¿Los repartos (6/5/1/1 en la rama y 55/25/5/5/5–10 en el SFT) tienen sentido para un MoE de 0.49B activos con ~25B tokens? ¿O convendría un SFT más chico, al estilo LIMA?
4. ¿Vale la pena meter Multi-SFT o SmolTalk2, o los dejamos fuera?
5. ¿Lo del 5–10% de texto del preentrenamiento dentro del SFT, sí o no?
