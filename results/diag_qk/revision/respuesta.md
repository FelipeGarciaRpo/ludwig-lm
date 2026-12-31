Resumen de la recomendación concreta
No metan ningún freno a ciegas todavía: corran primero el script que ya tienen (está bien planteado), pero añadiendo 4 chequeos rápidos (detallados abajo) — especialmente si el salto ocurre en 1–2 canales vs. todos, si viene de capas NoPE o RoPE, y qué tan lejos está M en 10 ventanas limpias de un texto repetitivo.
Descarten (c) tal como está escrita y (a) sobre el vector entero:
(c) sobre W_q, W_k no controla los logits cuando hay QK-norm (invarianza de escala).
(a) multiplicando todo el vector w_q, w_k actúa como un weight decay accidental hacia 0 sobre los otros 63 canales si solo uno se disparó.
Si hace falta frenar (proyección real apuntando a M ≥ 50 en entrenamiento, o qk_gain_max camino a > 12–15 con crecimiento sostenido): usen recorte por canal / por par de RoPE (a') con techo en G = 12.5 (techo de logits = 100) si quieren intervenir lo mínimo posible, o G = 8–10 (techo = 64–80) si quieren margen extra para cuantización/contexto largo — con una rampa multiplicativa suave (no un salto brusco) solo si alguna capa ya se pasó. Como alternativa si el problema es multi-canal y en varias capas, weight decay desacoplado hacia 1 solo en los pesos de QK-norm (calculado abajo), idealmente combinado con a' como riel de seguridad.
1. ¿Es esperable este crecimiento y se ha visto en otros modelos?
Sí, en dos sentidos distintos — uno sano y uno patológico.
Por qué tiene que subir al principio (sano): con head_dim = 64 y contexto 2,048, ln(2048) = 7.62. Al inicio (gain = 1.0), el techo absoluto es 8.0: incluso una coincidencia perfecta (cos = 1.0) contra 2,047 distractores ortogonales solo logra e⁸ / (e⁸ + 2047) = 59.3% de masa. Con un cos = 0.5 más realista, apenas saca 2.6%. Para que el modelo recupere o copie con nitidez (> 91% a cos = 0.5), necesita gain ≈ 2.5–3.5 (techo 20–28). Así que subir de 1 a ~3.5–4.5 es completamente esperable con head_dim = 64.
Por qué no se detiene solo con AdamW sin weight decay (el problema): cuando una cabeza ya acierta casi siempre, 1 - p → 0 en las filas fáciles (no hay fuerza que la empuje hacia abajo), mientras que las filas ambiguas o difíciles siguen empujando w hacia arriba para separar la señal del ruido. Bajo SGD el gradiente se extinguiría; bajo AdamW, dividir m_t por √v_t + ε cancela la pequeñez del gradiente y convierte cualquier sesgo positivo consistente en una velocidad constante ~α · lr (un trinquete unidireccional). Como Muon tiene WD 0.1 sobre W_q, W_k pero QK-norm es invariante a la escala de W_q, W_k, el único parámetro que controla la temperatura son w_q, w_k, y están sin ningún freno.
Evidencia pública:
Qwen3 → Qwen3-Next (septiembre de 2025): el equipo de Qwen reportó explícitamente que en Qwen3 (con QK-norm aprendida) algunos pesos de normalización crecían de forma anormal; en Qwen3-Next cambiaron a Zero-Centered RMSNorm y añadieron weight decay a los pesos de las normas para evitar crecimiento sin cota. MiniMax-M4 (diciembre de 2026) adoptó la misma receta (zero-centered RMSNorm + WD en QK-norm).
Kimi K2 (QK-Clip, julio de 2025): usa Muon sin QK-norm (por MLA) y reportó explosión de logits > 1,000 en un MoE de 53B; frenó en τ = 100.
Un matiz reciente (arXiv:2612.46356, diciembre de 2026): analizó el crecimiento tardío de logits en Muon sin QK-norm y encontró que venía de errores de redondeo de FlashAttention en BF16 (sobre todo en O y P). No explica directamente el crecimiento de los pesos 1-D de QK-norm en AdamW + FP16, pero sí vale tenerlo en cuenta porque el mismo tipo de error de redondeo en O/P existe en atención de baja precisión.
Incertidumbre: no conozco gráficas públicas de las trayectorias exactas de las ganancias de QK-norm en OLMo 2 o Gemma 3 (ambos usan QK-norm, Gemma 3 reemplazando el soft-cap de Gemma 2). Tampoco puedo confirmar sin medir si en su caso esto se va a estabilizar en w ≈ 3–4 o va a seguir indefinidamente.
Ojo con la extrapolación lineal de la sección 2 (error #1):
AdamW no empuja w_q · w_k linealmente; empuja w_q y w_k por separado. Si w(t) ≈ 1 + c·t, entonces g(t) = w_q · w_k ≈ (1 + c·t)² es cuadrático, no lineal. Grafiquen √qk_gain_max contra el paso:
Paso	√qk_gain_max	Δ√g por cada 250 pasos
0	1.000	—
4,000	1.606	0.038 (incluye warmup)
8,000	1.871	0.017
12,000	2.149	0.017
13,750	2.322	0.025
14,250	2.439	0.059
14,750	2.579	0.070
15,250	2.681	0.051
15,750	2.800	0.059
Fíjense lo nítido que se ve:
Entre 13,750 y 15,750, √g crece a ritmo constante de ~0.060 cada 250 pasos = 2.4×10⁻⁴ / paso, es decir ~48% de la velocidad máxima posible de AdamW (lr = 5×10⁻⁴).
Si eso sigue igual (y es una misma capa donde w_q ≈ w_k), el techo llega a 100 (w = 3.54) hacia el paso ~18,800 (~12 turnos, antes de 19,600), a ~500 hacia el paso 37,000 (si ahí empieza el decaimiento WSD) y a ~835 si siguiera constante hasta el 46,800 — bastante más que 370.
Extra de chequeo rápido: en 2,000 pasos el máximo cambio posible de un solo peso con lr = 5e-4 es 1.0. Que g pase de 5.39 a 7.84 (+2.45) es imposible si w_k = 1 y solo crece w_q ((5.39 + 1) × 1 = 6.39 < 7.84). Así que o ambos pesos están bien por encima de 1 (y ambos creciendo), o una capa distinta tomó la delantera.
2. ¿Por qué se triplicó el ritmo hacia el paso 13,750?
Sin datos por capa no se puede asegurar la causa, pero las hipótesis más probables en orden de plausibilidad son:
Un cambio de capa líder (max envelope): qk_gain_max solo mira el máximo entre 26 capas. Basta con que una segunda capa (por ejemplo una capa global NoPE formando un sumidero o una cabeza de copia muy aguda) haya entrado en fase rápida y haya rebasado a la líder anterior. De hecho, Δ√g ya subió de 0.017 a 0.025 entre 12,000 y 13,750, lo cual cuadra con un relevo ocurrido entre ~13,200 y 13,750.
Transición de fase (cabeza de inducción/pointer + gated attention): con gated attention, una cabeza puede volverse ultra-afilada (casi 1-hot) y dejar que la compuerta sigmoide apague su salida cuando no aplica. Eso elimina parte del castigo por sobre-afilar, y en capas NoPE (sin RoPE que dé posición gratis) las cabezas suelen recurrir a canales muy marcados en q/k para sumideros o emparejamiento exacto. Además, como el w_q, w_k es compartido en GQA, una sola cabeza exigiendo separación (cos pequeño entre los 15–16 tokens competidores) arrastra los pesos compartidos mientras las demás compensan rotando W_q, W_k.
Verificación del cambio de código en 13,179: aunque el término del router dio 0 salvo en el 13,867, la aceleración empezó ~100 pasos antes del 13,867 (entre 13,500 y 13,750, y ya apuntaba alto en 12,000–13,750). Aun así, vale la pena revisar el diff de ese cambio solo para descartar efectos secundarios (e.g., grupos del optimizador, state de AdamW al reanudar, o pérdida escalada).
Correlación con z: que z baje de 10.7 a 8.4 al mismo tiempo que la validación toca mínimo (0.7286 bpb) descarta un colapso general; más bien apunta a que el modelo está en plena fase de especialización (aprendiendo representaciones más confiadas y limpias).
3. ¿Tienen sentido los umbrales de M (25 y 50) y hay una métrica mejor?
Sí como heurística de diseño, pero hay dos matices clave:
M = 25 vs M = 50:
M = 25 es totalmente normal y sano con head_dim = 64 y ctx = 2,048 (con cos = 0.5, apenas exige gain ≈ 6, aunque con cos = 0.7 ya se alcanza en gain ≈ 4.5).
M = 50 ya no te da ninguna ventaja práctica de nitidez sobre M = 25 en softmax (el margen frente a 2,047 distractores pasa de 17.4 a 42.4, ambos 1.0 exacto en FP32), aunque todavía no revienta FP16. Así que usarlo como señal de "hora de diseñar freno" sí tiene sentido — no por pánico de FP16 inmediato, sino como límite de higiene (cuantización futura, extensión de contexto y estabilidad de gradientes).
Dos métricas complementarias mucho mejores que M solo:
Margen Δ = z_(1) - z_(2) (top-1 menos top-2 de cada fila) y M - lse (= log p_max): separan el caso de "una cabeza atendiendo a 5 copias empatadas con logit 60" (M = 60, pero Δ = 0 y entropía 1.6 nats) del caso de colapso duro (Δ > 17, donde p_max redondea a 1.0 exacto incluso en FP32 y el gradiente de softmax desaparece). Nota de precisión: en FP16, 1 - e^{-Δ} redondea a 1.0 desde Δ ≈ 8.3, y p_2 / p_1 cae bajo el mínimo normal FP16 (6.1×10⁻⁵) desde Δ ≈ 9.7.
M absoluto sigue sirviendo para vigilar riesgo numérico/cuantización (incluso si Δ = 0, un M de cientos mete error de redondeo y mata el post-training quantization en FP8/INT8/GGUF).
Hueco de muestreo (importante): 10 ventanas limpias de validación son 20,480 tokens. Un solo paso de entrenamiento ve ~524K tokens (~25× más) y un turno de 260 pasos ve ~136M tokens (~6,600× más). La cola extrema (cadenas repetitivas, espacios, boilerplate de código, tokens raros) suele producir logits mucho mayores que 10 ventanas limpias. Traten M en validación como cota inferior, no como el máximo real de entrenamiento.
4. Análisis de los frenos (y dos errores clave en a y c)
Error #2 — Opción (c) (QK-Clip sobre W_q, W_k): no funciona con QK-norm
En Kimi K2 no hay QK-norm, así que escalar W_q, W_k encoge los logits. En su modelo, RMSNorm normaliza la magnitud de x W_q y x W_k (invariante a escala salvo por el eps mínimo). Reescalar W_q, W_k no cambia los logits en absoluto, y encima le distorsiona el tamaño angular del paso a Muon en esas matrices. Descarten (c) en esa forma. (La única forma de tener QK-Clip por cabeza aquí sería partir w_q de [64] a [16, 64] y w_k de [64] a [4, 64] copiando los pesos — preserva la función exacta, pero exige tocar el estado del optimizador/checkpoint y probablemente no haga falta).
Error #3 — Opción (a) (multiplicar todo el vector w_q, w_k): destruye los canales sanos
Imaginen que solo 1 canal (i = 17) se dispara empujando +5e-4/paso a w_0 = 3.0, mientras los otros 63 canales están sanos cerca de 1.0. Si cada paso reescalan todo el vector por 3.0 / 3.0005 ≈ 1 - 1.67×10⁻⁴:
en 15,000 pasos, los otros 63 canales quedan multiplicados por e^{-2.5} ≈ 0.08 (pierden > 90% de su amplitud).
en 30,000 pasos, prácticamente mueren.
Qué hacer en su lugar (en orden de preferencia)
Opción (a') — Recorte por canal (NoPE) / por par de RoPE (local), después de cada paso del optimizador (no saltado):
Capas globales (NoPE): para cada canal i, calcular p_i = |w_{q,i} · w_{k,i}|. Si p_i > G, multiplicar solo (w_{q,i}, w_{k,i}) por √(G / p_i) (preserva el signo de cada peso y deja intactos los otros 63 canales). Esto garantiza matemáticamente max logit ≤ 8·G.
Capas locales (RoPE): para cada par rotado (i, j) (verifiquen si su RoPE empareja (i, i+32) tipo rotate_half o (2i, 2i+1) intercalado!), calcular p = max(|w_{q,i}|, |w_{q,j}|) · max(|w_{k,i}|, |w_{k,j}|). Si p > G, multiplicar los 4 escalares (w_{q,i}, w_{q,j}, w_{k,i}, w_{k,j}) por √(G / p). (Más simple aún si no les importa un recorte asimétrico: clamp_(-√G, √G) por elemento, aunque escalar el par mantiene el balance entre w_q y w_k si venían desbalanceados).
Valor de G:
G = 12.5 (techo de logits = 100, √G = 3.54): hoy qk_gain_max = 7.84, así que no toca nada al activarse (cero salto, cero riesgo en las capas actuales) y deja un margen amplio de afilado antes de frenar al estilo de Kimi K2 (τ = 100).
G = 8.0–9.0 (techo = 64–72, √G = 2.83–3.0): si prefieren acotar cerca de donde ya están para proteger cuantización futura o porque el script muestra M cerca de 50.
Cómo introducirlo sin salto si alguna capa ya pasa de G: en lugar de saltar de p a G de golpe, apliquen una rampa suave por paso: scale = max(√(G / p), 1 - 5e-4) (como mucho baja 0.05% por peso / 0.1% por logit por paso — imperceptible para la pérdida y converge en pocos cientos de pasos).
Detalle de implementación: háganlo en FP32 sobre el parámetro real solo cuando el paso no se salta. Sigue siendo determinista, baratísimo y 100% compatible con sus checkpoints actuales.
Opción (b) — Weight decay desacoplado hacia 1 (solo en w_q, w_k):
Fórmula exacta tras cada paso válido (usando el lr actual del schedule, no fijo):
Python
w.mul_(1.0 - lr * wd).add_(lr * wd)  # w ← 1 + (1 - lr*wd) * (w - 1)
Cálculo del equilibrio (el lr se cancela): AdamW empuja +α · lr y el WD empuja -lr · wd · (w - 1), así que el punto fijo es w* = 1 + α / wd:
wd = 0.1 (típico) NO alcanza si α = 0.48: w* = 5.8 (techo 269); si α = 1.0, w* = 11 (techo 968).
wd = 0.25: para α = 0.48 da w* = 2.92 (techo 68); para α = 1.0 da w* = 5.0 (techo 200). Al activarlo en w = 2.8, el primer paso encoge w solo en 2.25×10⁻⁴ (menos de la mitad de un paso de AdamW: cero salto).
wd = 0.50: para α = 0.48 baja suavemente hacia w* = 1.96 (techo 31), y aun con α = 1.0 queda en w* = 3.0 (techo 72). Desventaja: puede achatar un poco las capas sanas que legítimamente quieren w ≈ 2.2 con α bajo.
Si en el diagnóstico ven que muchas capas y muchos canales suben juntos sin freno, wd = 0.15–0.25 + (a') con G = 12.5 como seguro me parece una combinación excelente. Si es 1–2 capas o unos pocos canales disparados, quédense solo con (a'): es más quirúrgico y no penaliza el resto del modelo.
5. Riesgos reales de FP16 en la T4 con logits de 60 a 100
No hay riesgo de desborde clásico de exp(logit) ni de QK^T a 60–100: max FP16 = 65,504; exp(11.1) desbordaría solo sin restar el máximo, pero tanto EFFICIENT_ATTENTION (CUTLASS FMHA) como MATH en PyTorch actual restan max en online-softmax y acumulan en FP32 (PyTorch math incluso sube entradas FP16 a FP32 por defecto desde versiones recientes).
Donde sí puede haber problemas:
Verifiquen qué backend real se dispara en la T4: en SM75 (Turing) no hay FlashAttention-2. Si usan is_causal=True (sin máscara flotante explícita; como window = 2,048 == seq_len, no necesitan máscara de ventana todavía!), probablemente corra EFFICIENT_ATTENTION. Pero ojo con enable_gqa=True o máscaras explícitas en ciertas versiones de PyTorch: a veces cae silenciosamente a MATH.
Precisión y error de redondeo a logits altos: en FP16 el espaciado entre representables en [64, 128] es 0.0625 (y [128, 256] es 0.125). No estoy 100% seguro de si la compilación exacta de PyTorch/CUTLASS FMHA que tienen instalada en SM75 mantiene S = QK^T y lse íntegramente en FP32 durante todo el forward y el backward (el acumulador del GEMM y el LSE suelen ser FP32, mientras P y O sí pasan a FP16). Pueden quitarse la duda en 10 segundos con un test sintético en la T4.
GradScaler + RMSNorm: si una cabeza muy aguda se equivoca en un token raro (pico de pérdida), dL/d(q_pre_norm) escala aproximadamente como qk_gain / rms(q_pre_norm). Multiplicado por la escala del GradScaler, valores altos de qk_gain (> 20–40) sí pueden empezar a provocar inf en FP16, haciendo que el GradScaler baje la escala o salte pasos. Hoy con gain = 7.84 no les ha pasado, pero es el riesgo más realista si se va a cientos.
Calidad de O y P en baja precisión: en FP16 (10 bits de mantisa, mejor que BF16 con 7), los pesos de atención < 6×10⁻⁵ hacen underflow a 0 (Δz > 9.7), lo cual es inocuo en cabezas duras, pero los errores de redondeo en O pueden alimentar el mismo sesgo de gradiente que documenta el paper de diciembre de 2026 en Muon.
Prueba de 10 segundos en la T4 antes de decidir:
Envolver un forward con sdpa_kernel / loguear torch._fused_sdp_choice (o SDPBackend) para confirmar que entra EFFICIENT_ATTENTION y no MATH.
Correr forward + backward con q, k sintéticos en FP16 (bajo autocast) escalados para producir logits reales de 60, 100, 250 y 500, y comparar out, dq, dk, dv contra FP32 en busca de NaN, inf o errores relativos grandes.
6. ¿Qué más podrían no estar viendo?
Los otros pesos RMSNorm 1-D (pre-attn, post-attn / sandwich norm, pre-MLP, norm final): también están en AdamW con wd = 0. Miden en los mismos dos checkpoints si también están creciendo sin freno o si es exclusivo de QK-norm.
Convención exacta de RoPE en el "techo ajustado": confirmen que su RoPE empareja (i, i + 32) (rotate_half estilo Llama/Qwen) y no (2i, 2i + 1) (intercalado estilo RoFormer). Si está intercalado, el techo ajustado de las capas locales en el script sería incorrecto.
Añadir 2–3 secuencias patológicas al script de validación (por ejemplo: repetición de un mismo token, código muy repetitivo o espacios/saltos de línea) y anotar:
qué tipo de capa domina (NoPE global vs RoPE local),
cuántos canales están altos (¿1 solo outlier en w_q, w_k o crecimiento parejo en los 64?),
la asimetría max|w_q| vs max|w_k| y si los vectores q̂, k̂ de esa cabeza realmente están concentrando energía en esos canales (kurtosis / max_i |q̂_i|),
Δ = z_(1) - z_(2) y en qué posición cae M (posición 0 = sumidero, token repetido = inducción, diagonal = auto-atención).
Impacto en cuantización y extensión de contexto: incluso si el entrenamiento termina sin NaN a gain = 50, los canales outliers enormes en q y k castigan durísimo la cuantización post-entrenamiento (FP8/INT8/Q4) y suelen comportarse mal si luego extienden el contexto más allá de 2,048 (donde, además, las capas locales SWA recién empezarán a truncar a 2,048 y verán menos tokens que el full-context actual).
Estado de w_q, w_k bajo el recorte de gradiente 1.0: su norma de gradiente promedia ~0.1, así que el clipping global no está protegiendo de nada a las capas de QK-norm (y como w_q, w_k son 64 escalares por capa, su aporte a la norma global del gradiente es diminuto; aunque las demás matrices dominen la norma, AdamW igual toma pasos de 5×10⁻⁴ en w_q, w_k).
Si reanudan desde el checkpoint 15,814 y meten (a') o (b): verifiquen que la lógica no se ejecute cuando un paso se salta por pico de pérdida (> 4σ), y registren qk_gain_max por capa (no solo el global) + el % de canales recortados en cada turno, para saber si el freno está trabajando suave o luchando contra una pared.
Dónde NO estoy seguro
Si el ritmo de 13,750–15,750 va a sostenerse o a aplanarse solo: con solo 2,000 pasos de pendiente nueva podría ser una cabeza recién nacida que frena en w ≈ 3.5 o un trinquete de AdamW que sigue hasta el final; comparar los checkpoints 15,551 y 15,814 (y los intermedios si los guardan) aclarará esto rapidísimo.
Comportamiento exacto del kernel SM75 CUTLASS FMHA en su versión de PyTorch/CUDA con logits > 100 en backward (de ahí la prueba de 10 segundos en la T4).
Si un freno agresivo (G = 8–9 o wd = 0.5) penaliza ligeramente la calidad final en las tareas de copia/código/matemática con head_dim = 64 y ctx = 2,048: en el papel no debería si M ya superó ~20–25, pero no hay ablación exacta para AFMoE 1.94B. Por eso mi apuesta por defecto, si el script confirma crecimiento acelerado real, es (a') por canal/par en G = 12.5 (techo 100, sin tocar nada aún) — o G = 10 (techo 80) si M en las secuencias repetitivas ya ronda 50+.
Trayectorias internas exactas de OLMo 2 / Gemma 3, que no publicaron curvas de sus pesos de QK-norm que yo tenga verificadas.
Cuando corras el script sobre 15,551 y 15,814, si me pasas los números por capa (global vs local, max|w_q|, max|w_k|, M, Δ y p_max), afinamos el valor exacto de G o de wd sin adivinar. ¡Mucho éxito con el resto del run, y feliz fin de año!
