# Segunda ronda: un tope para las ganancias de QK-norm (P44)

Es la continuación de la consulta sobre `qk_gain_max` (si no la tienes a mano, va adjunto el resumen de la primera). Corrimos el diagnóstico en los checkpoints 15551 y 15814, y va adjunta su salida completa, con las tablas por capa.

Aquí van los números que pediste, lo que no pudimos verificar de tu respuesta y nuestra propuesta. Buscamos errores y desacuerdos, no que nos confirmes.

## 1. Lo que midió el diagnóstico

**Los pesos** (de los checkpoints; la ganancia del 15551 coincide con la que registró el entrenamiento, 7.567):

| Capa | Tipo | max\|w_q\| (canal) | max\|w_k\| (canal) | Ganancia 15551 → 15814 | Techo ajustado en 15814 |
|---|---|---|---|---|---|
| 24 | local, RoPE | 2.666 → 2.727 (31) | 2.680 → 2.741 (31) | 7.143 → 7.475 | 59.8 |
| 25 | local, RoPE | 2.794 → 2.888 (60) | 2.708 → 2.732 (54) | 7.567 → 7.891 | 60.9 |
| Las otras 24 (18 locales, 6 globales) | — | ≤ 1.933 | ≤ 1.991 | ≤ 3.848; cambio entre −0.052 y +0.039 | ≤ 30.8 |

- Son las dos últimas capas del modelo. En ellas, la media de |w| está entre 1.44 y 1.67, así que son canales sueltos, no el vector entero.
- RoPE es `rotate_half` (pares (i, i + 32)), con θ = 10,000:
  - el canal 31 es el más lento de todos: 0.27 rad en 2,048 tokens;
  - el 60 (par 28) también es lento: 0.65 rad;
  - el 54 (par 22) es intermedio: 3.64 rad.
- **Velocidad por paso:**
  - capa 25: q del canal 60 sube 3.6e-4 (el 71% del lr de AdamW, 5e-4), y k del 54, 0.9e-4;
  - capa 24: q y k del canal 31 suben 2.3e-4 cada uno (el 46%).
- Tenías razón en que el crecimiento es cuadrático. Si cada canal sigue a su ritmo, el techo llega a 80 hacia el paso ~17,450, a 100 hacia el ~19,230 (unos 13 turnos de 263 pasos), y a 620–790 en el 46,800.

**Los logits reales** (10 ventanas de validación, 2 por dominio, de 2,048 tokens, en FP32):

- **M, el logit más grande:** 45.13 → 48.34, en la cabeza 9 de la capa 25. Es el 79% de su techo ajustado.
  - En la capa 24, el mayor va de 44.12 a 46.98 (cabeza 4).
  - En el resto de las capas, el mayor queda entre 7.8 y 22.5.
- **La entropía media** de las dos cabezas de M es de 4.21 nats (capa 25, cabeza 9) y 4.10 (capa 24, cabeza 4).
- **Filas con p_max > 0.99:** en cada capa, la cabeza con más de esas filas tiene menos del 0.5%.
- **Las cabezas más afiladas** (entropía 1.07) están en las capas 4 y 10, cuyos logits no pasan de 16.
- **Las filas:** en la capa 25, la cabeza con el máximo de fila más alto en promedio llega a 22.9, y ninguna cabeza de esa capa baja de 2.75 nats de entropía media. En la 24, ese promedio es 10.5, así que su 47 es un caso puntual.
- **Sumidero:** en la capa 11 (global), 17–19% de la atención va a la clave 0. En las demás, 11% como mucho.
- Todavía no medimos Δ = z₁ − z₂ ni log p_max.
- **FP16:** en los últimos 1,297 pasos, ningún paso se saltó por inf, y la escala del GradScaler subió de 2^18 a 2^20.

## 2. Lo que no pudimos verificar de tu respuesta

- **arXiv:2612.46356:** no lo encontramos. Lo más cercano que existe es arXiv 2510.04212 (ICLR 2026), sobre el redondeo sesgado de FlashAttention en BF16. ¿Puedes dar su título y sus autores, o fue un error?
- **MiniMax-M4 con zero-centered RMSNorm y weight decay en QK-norm:** su informe técnico (arXiv 2612.11484) existe, pero no encontramos esa afirmación. ¿Dónde está?

## 3. La propuesta: tu opción a', con G = 12.5

- **Cuándo corre:** después de cada paso del optimizador que no se salta, en FP32 y sobre los parámetros reales.
- **En las capas globales (NoPE):** para cada canal i, p_i = |w_q,i · w_k,i|. Si p_i > G, se multiplican solo w_q,i y w_k,i por √(G / p_i).
- **En las locales (RoPE):** para cada par (j, j + 32), a = max(|w_q,j|, |w_q,j+32|), b = max(|w_k,j|, |w_k,j+32|) y p = a · b. Si p > G, hay dos maneras, y es la pregunta 1:
  - **A (la tuya):** multiplicar los 4 pesos del par por √(G / p).
  - **B:** poner un tope a cada lado, c_q = a · √(G / p) y c_k = b · √(G / p), y recortar solo los pesos que lo pasen, conservando el signo. El producto queda igual en G, y el canal chico del par no se toca si está por debajo de su tope.
- **Qué garantiza:** que ningún logit pase de 8G = 100.
- **Hoy no toca nada:** la ganancia más alta es 7.89, así que no hace falta rampa, y multiplicar por 1.0 exacto deja los bits iguales.
- **Es idempotente:** sobre pesos que ya cumplen no cambia nada. Igual, solo corre en pasos válidos.
- **FSDP2 parte cada vector de 64 en 32 y 32** entre las dos GPUs, así que cada par (j, j + 32) queda con un canal en cada una. El vector se junta antes de decidir: son 64 números por vector y 52 vectores.
- **Registro:** cada evaluación (cada 250 pasos) anota la ganancia ajustada de cada capa y cuántos canales o pares están contra el tope.
- **Pruebas en CPU** (2 procesos con FSDP2):
  - con G enorme, la corrida tiene que dar lo mismo, bit a bit, que sin la P44;
  - con G chico, después de cada paso ningún producto puede pasar de G;
  - al reanudar con el tope activo, todo tiene que dar lo mismo bit a bit.
- **Por qué a' y no b:** la subida está en 2 capas y en 4 canales, que es tu regla.
- **Por qué 12.5 y no 8–10:** según Jin et al. (ICML 2025, arXiv 2502.01563), los canales grandes cargan contenido, y en la validación limpia M ya es 48 sin colapso. Recortar antes es apostar contra lo que el modelo está aprendiendo. G es un argumento de la receta: se puede bajar antes de que empiece a actuar.

## 4. Preguntas

1. **En los pares de RoPE, ¿A o B?** Nos preocupa A cuando un par quede contra el tope durante miles de pasos: en cada paso encogería un poco el canal chico del par aunque no sea el culpable. Es el problema que señalaste para (a), en pequeño. ¿Ves algún costo de B que no estemos viendo?
2. **Si el tope actúa desde ~19,200 hasta el final** (más de 27,000 pasos, incluido el decaimiento WSD), AdamW seguirá empujando contra la pared, con m positivo y el peso clavado en el tope. ¿Conoces algún problema de un parámetro proyectado contra un límite durante tanto tiempo? ¿Conviene sumarle un weight decay pequeño hacia 1, solo en las capas que tocan el tope?
3. **¿12.5 o 10?** Con 10 empezaría a actuar hacia el ~17,450. ¿Qué te dice la relación M / techo ≈ 0.79 de la capa 25, y que buena parte de su logit parezca un nivel común a muchas claves (entropía alta)?
4. **¿Cambia algo de tu análisis con estos datos?** Por ejemplo, tu hipótesis de que la capa líder sería una global NoPE: son las dos últimas, locales y con RoPE.
5. **El criterio que usamos para validar la medición falló, y estaba mal calibrado:** pedía que el bpb de 2 ventanas por dominio quedara a menos de 0.15 de la evaluación del entrenamiento, que usa 64. Dos ventanas del mismo dominio difieren hasta 0.67 nats entre sí, y es y math salieron mejor que el entrenamiento, no peor.
   - Para la próxima corrida queda así: el bpb de cada dominio por debajo de 1.5, y en un dominio, las mismas 64 ventanas del entrenamiento, evaluadas sin la sonda, a menos de 0.01 de su bpb.
   - ¿Te parece suficiente?
6. **¿Hace falta tu prueba de 10 s en la T4** (qué kernel de SDPA corre, y FP16 contra FP32 con logits de 60 a 500) **antes de activar la P44, o puede esperar?** Mientras no actúa, la P44 no cambia el forward.
