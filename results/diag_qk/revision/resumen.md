# Segunda opinión: las ganancias de QK-norm suben sin freno en un MoE a mitad de entrenamiento

Te pedimos que revises un problema antes de decidir si hace falta un cambio en un entrenamiento largo que no se puede reiniciar. Buscamos errores en nuestro razonamiento, riesgos y mejores alternativas. No queremos que confirmes lo que pensamos.

## 1. El contexto

- **El modelo:** un MoE estilo AFMoE (el bloque de los modelos Trinity de Arcee), con 1.94B parámetros totales y 0.49B activos.
  - 26 capas: 3 densas y 23 MoE, cada una con 44 expertos (4 elegidos por token) y 4 compartidos. hidden 1024.
  - Atención: 16 cabezas de consulta y 4 de clave/valor (GQA), head_dim 64. Tres de cada cuatro capas son locales (ventana deslizante de 2,048, con RoPE θ = 10,000), y una de cada cuatro es global y sin codificación de posición (NoPE). La salida de la atención pasa por una compuerta sigmoide (*gated attention*).
  - **QK-norm:** un RMSNorm sobre head_dim en q y en k, con pesos aprendidos que empiezan en 1 y que comparten las cabezas de una capa. Va antes de RoPE. Después, el producto se escala por head_dim^-0.5.
- **El entrenamiento:** 2×T4 con autocast FP16 y escalado de la pérdida, contexto 2,048, 524K tokens por paso, 46,800 pasos en total (22.5B tokens). Va en el paso ~15,800. Corre en turnos de ~11 h que se reanudan desde un checkpoint.
  - Muon (lr 1.5e-3, weight decay 0.1) para las matrices, incluidas W_q y W_k. AdamW (lr 5e-4) para los parámetros 1-D, **sin weight decay**: ahí están los pesos de QK-norm.
  - El LR es constante desde el paso 2,000 (WSD: el decaimiento va al final). Recorte del gradiente en 1.0.
  - Un paso cuya pérdida pasa 4σ de su historia reciente se salta (no actualiza nada); 10 saltos en 200 pasos detienen el turno.

## 2. La medida y los datos

`qk_gain_max` es, en la capa donde da más, `max|w_q| × max|w_k|` (los pesos de QK-norm). Con QK-norm, |q̂| = |k̂| = √64 antes de los pesos, y RoPE no cambia largos, así que ningún logit de una capa puede pasar de `√64 × max|w_q| × max|w_k|` = 8 × su ganancia. Es un techo, no el valor real.

| Paso | `qk_gain_max` | Techo de los logits (8 ×) |
|---|---|---|
| 0 | 1.00 | 8 |
| 4,000 | 2.58 | 21 |
| 8,000 | 3.50 | 28 |
| 12,000 | 4.62 | 37 |
| 13,750 | 5.39 | 43 |
| 14,250 | 5.95 | 48 |
| 14,750 | 6.65 | 53 |
| 15,250 | 7.19 | 58 |
| 15,750 | 7.84 | 63 |

- **El ritmo:** hasta el paso 13,750, ningún tramo de 250 pasos subió más de 0.174. Del 13,750 al 15,750 subió entre 0.24 y 0.37 por tramo (0.305 en promedio): unas tres veces más rápido. No cambió el LR ni la mezcla de datos. El único cambio de código fue en el paso 13,179: un término de pérdida para el router de los MoE, que valió exactamente 0 en todos los pasos salvo uno (el 13,867).
- **Lo demás está sano:** la validación sigue bajando (0.7286 bits por byte en el 15,750, su mínimo), no hay saltos por desborde del FP16, la norma del gradiente promedia ~0.1, y se saltan de 0 a 3 pasos por pico de pérdida en cada turno de ~260 pasos (una vez, dos seguidos). El z de la salida (la media de logsumexp² sobre el vocabulario, la del z-loss) bajó de 10.7 a 8.4 en los últimos cinco turnos.
- **Si sigue en línea recta:** el techo llega a 100 hacia el paso 19,600 (~15 turnos), y a ~370 al final del entrenamiento.

## 3. Lo que vamos a medir (el script ya está escrito y probado en CPU)

1. **Los pesos de QK-norm** de cada capa, en dos checkpoints seguidos (pasos 15,551 y 15,814): la ganancia más grande de q y de k y su canal, el techo, y un techo ajustado que empareja los canales como los usa el producto:
   - en las capas globales (sin RoPE), el canal i de q solo se multiplica con el canal i de k, así que el techo es √64 × max_i |w_q,i · w_k,i|;
   - en las locales, RoPE gira el canal i con el i + 32, así que el techo es √64 × max_par (máx. |w_q| del par) × (máx. |w_k| del par).
2. **Los logits reales:** cada checkpoint corre en FP32, en CPU, sobre las mismas 10 ventanas de validación de 2,048 tokens (2 por dominio: inglés, español, Python, JavaScript y matemática). Por cabeza anotamos:
   - el logit más grande y dónde salió;
   - desde la fila 128: el máximo medio de cada fila, la entropía media de las filas, la parte de las filas donde una clave pasa del 99%, y la atención en la primera clave (el sumidero).

   La atención recalculada desde esos logits coincide con la de SDPA hasta 3e-7 en la prueba en CPU.

**Los criterios, escritos antes de medir.** M es el logit real más grande en el checkpoint más nuevo. Como referencias tomamos el *soft-capping* de 50 de Gemma 2 y el umbral de 100 de QK-Clip en Kimi K2.
- **M < 25:** seguir igual, y volver a medir en ~10 turnos.
- **25 ≤ M < 50:** seguir, medir cada ~5 turnos, y diseñar un freno sin apuro.
- **M ≥ 50:** el freno pasa a urgente.

Con los dos checkpoints también vemos cuánto sube M cada 250 pasos.

## 4. Los frenos que se nos ocurren (no hay nada decidido)

- **(a) Recortar las ganancias de QK-norm, el equivalente de QK-Clip para un modelo con QK-norm:** después de cada paso del optimizador, en cada capa donde `max|w_q| · max|w_k|` pase de un G, multiplicar w_q y w_k por √(G / producto). Por debajo de G no hace nada; es determinista, barato, y sigue igual al reanudar. Una variante es recortar cada canal a |w| ≤ √G.
- **(b) Weight decay sobre los pesos de QK-norm, hacia 1 y no hacia 0.** Actúa siempre, no solo cuando hace falta.
- **(c) QK-Clip como en Kimi K2,** sobre los logits reales de cada cabeza. Habría que calcular el logit máximo de cada cabeza aparte de SDPA. Además, como QK-norm es compartido entre las cabezas de una capa, el reescalado por cabeza tendría que ir sobre W_q y W_k (que entrena Muon), no sobre QK-norm.
- **(d) *Soft-capping* de los logits, como Gemma 2:** no funciona con los kernels de SDPA que usamos en la T4.
- **(e) No hacer nada,** si el modelo solo está afilando la atención.

## 5. Las preguntas

1. ¿Es esperable que las ganancias de QK-norm suban así, en línea recta, con AdamW sin weight decay? ¿Se ha visto en otros entrenamientos (OLMo 2, Gemma 3, Qwen3, u otros con QK-norm)? ¿Es señal de un problema, o de que el modelo afila la atención (copiar, cabezas de inducción)?
2. ¿Qué puede explicar que el ritmo se triplicara hacia el paso 13,750 sin cambio de LR ni de datos?
3. ¿Los umbrales de M (25 y 50) tienen sentido con head_dim 64, contexto 2,048 y FP16? ¿Hay una medida mejor que el logit máximo, como la entropía, la probabilidad máxima o el logit menos el logsumexp de su fila?
4. Si hace falta un freno, ¿cuál de los de la sección 4, y con qué valor (G, o la tasa de decay)? ¿Por capa o global? ¿Cómo meterlo a mitad de corrida sin dar un salto en las capas que ya pasan del umbral?
5. ¿El FP16 de la T4 agrega algún riesgo con logits de 60 a 100? En la T4, SDPA usa el kernel *memory-efficient* o el *math*.
6. ¿Hay algo que no estemos viendo?

Responde en español, con una recomendación concreta, y di dónde no estás seguro.
