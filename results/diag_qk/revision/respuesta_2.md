Aquí va la respuesta completa, lista para pasarle a <autor>. Revisar el JSON dejó dos hallazgos enormes que no salían en el resumen de texto (y uno que me obliga a corregir algo que yo mismo asumí mal antes) — y además encontré un bug matemático en la opción B (y en cualquier regla √(G/p)) cuando q y k crecen a distinta velocidad.
Respuesta a la segunda ronda (P44)
0. Hallazgos nuevos que salieron del JSON (y dos correcciones)
A. Corrección mía: row max = 22.9 en la capa 25 no es la cabeza de M = 48.3
En la ronda anterior asumí que el 22.94 venía de h09. El JSON lo desmiente:
L25 h09 (M = 48.34) tiene mean_row_max = -0.957, no +22.94.
L25 h05 (max = 35.65) es la del mean_row_max = +22.944 (y h04 tiene +21.187).
L24 h04 (max = 46.98) tiene mean_row_max = -18.175!!
B. Hay 10 cabezas con mean_row_max negativo, todas en las capas 23–25
En las capas 0–22, ni una sola cabeza tiene mean_row_max negativo (el mínimo absoluto es +1.977 en L3 h12). En las tres últimas capas cambia el régimen por completo:
L23 (global, NoPE): 2 negativas (h09: -1.756, h11: -4.970). (Al bajar la ganancia de L23 en -0.052, ambas se movieron hacia 0 desde -2.446 y -5.616.)
L24 (local, RoPE): 4 negativas (h04: -18.175, h07: -10.425, h08: -10.259, h11: -4.535).
L25 (local, RoPE): 4 negativas (h10: -17.214, h01: -9.701, h06: -5.927, h09: -0.957).
Lo que implica esto:
En L24 h04, el máximo de cada fila promedia -18.2, pero el máximo global llega a +47.0 (Δ de extremo a extremo > 65 — y seguramente los logits mínimos ya están en -25 a -60, aunque el script no guarda min_logit). En L25 h10 pasa algo parecido (-17.2 de media de máximo de fila, +37.4 de pico).
Es un patrón muy compatible con un offset negativo enorme en modo común (la gran mayoría de claves quedan fuertemente anti-alineadas en el canal lento, y las claves que disparan la cabeza saltan de golpe a +37..+48).
Si el agrupamiento GQA es estándar (h00–03, h04–07, h08–11, h12–15):
En L24, las anomalías viven solo en los grupos 1 (h04–07) y 2 (h08–11).
En L25, el grupo 2 (h08–11) concentra los picos (h08: 36.4, h09: 48.3, h10: 37.4, h11: 44.2), pero los 4 grupos están inflados.
C. Corrección al resumen de <autor>: la capa 25 sí está subiendo en bloque (no solo 2 canales)
El nivel de mean|w| (1.66–1.67) es normal comparado con L15 (1.74), pero miren la velocidad de cambio (Δq_mean, Δk_mean) en los 263 pasos:
Capas 0–22: entre +0.0001 y +0.0035 (mediana ~+0.0019).
L24: +0.0051 en q, +0.0044 en k (~2.5× la mediana; ch 31 explica solo +0.0010 de cada lado).
L25: +0.0146 en q y +0.0148 en k (~7.7× la mediana). El canal 60 explica solo +0.0015 (10% de +0.0146) y el canal 54 solo +0.0004 (2.5% de +0.0148).
El JSON de las 16 cabezas de L25 lo confirma de forma inequívoca:
16 de 16 cabezas subieron su max_logit (+4.7% a +7.3% en casi todas — p. ej. h09: +7.11%, h08: +7.29%, h05: +5.46%, h10: +5.58%).
15 de 16 cabezas bajaron su entropía (la única excepción es h07, que subió +0.0045).
Todas las cabezas positivas se volvieron más positivas (h05: +21.95 → +22.94, +4.5%) y todas las negativas se volvieron más negativas (h10: -16.08 → -17.21, +7.1%; h01: -8.95 → -9.70, +8.4%; h06: -5.23 → -5.93, +13.4%).
Es la firma exacta de una bajada uniforme de temperatura en toda la capa 25, siguiendo de cerca el tight_bound (57.01 → 60.86, +6.75%).
Ajuste a la proyección de 19,230: 19,230 es exacto para bound = max|q|·max|k| (+2.6 en 263 pasos). Pero usando el tight_bound de la capa 25 (+3.85 en 263 pasos, +0.01464/paso), el producto emparejado real cruza 80 (G = 10) hacia el paso ~17,120 y 100 (G = 12.5) hacia el paso ~18,490 (~10 turnos) — unos 740 pasos antes (y un poco antes aún si sigue siendo cuadrático).
1. Sobre las dos referencias que no encontraron
Ambas existen; fueron publicadas en diciembre de 2026 (por eso probablemente no salieron en su búsqueda):
arXiv:2612.46356: Demystifying Maximum Attention-Logit Dynamics in Muon Training — Tianyu Ruan, Fengzhuo Zhang, Shenggui Li, Shuche Wang, Tianwei Zhang, Shihua Zhang (enviado el 29 dic 2026). Cita a arXiv:2510.04212 (Qiu y Yao, ICLR 2026). Igual coincide su conclusión: no les aplica porque es sobre BF16 + FlashAttention.
MiniMax-M4 (arXiv:2612.11484, 7 dic 2026): en la Sección 4.2 (Training Strategy, pág. 27 del PDF) dice textual: "We use zero-centered RMSNorm and apply weight decay to the QK-Norm parameters."
2. Respuestas a las 6 preguntas de la P44
P1. En los pares de RoPE, ¿A o B? → Ni A ni B puras: mejor C (clamp por elemento |w| ≤ √G)
Encontré un costo serio en B (y también aplica a la regla NoPE √(G/p_i)):
En B, c_q = a·√(G/(a·b)) y c_k = b·√(G/(a·b)) mantienen el producto en G, pero dejan libre la razón a / b. En cada paso contra el tope (a·b = G):
d
(
ln

a
)
d
t
≈
+
1
2
(
d
a
a
−
d
b
b
)
,
d
(
ln

b
)
d
t
≈
−
1
2
(
d
a
a
−
d
b
b
)
dt
d(lna)

 ≈+ 
2
1

 ( 
a
d 
a

 

 − 
b
d 
b

 

 ), 
dt
d(lnb)

 ≈− 
2
1

 ( 
a
d 
a

 

 − 
b
d 
b

 

 )

Si a (w_q) empuja más rápido que b (w_k), a sigue creciendo y b es aplastado hacia abajo hasta a/b = d_a/d_b (o hasta b → 0 y a → ∞ si d_b ≤ 0).
Con los números de L25 (d_a = 3.6e-4, d_b ≈ 0.9e-4, suponiendo que el k del par crezca como ch 54), partiendo de (4.10, 3.05) al tocar 12.5:
El equilibrio teórico es a = √(4 × 12.5) = 7.07, b = 1.77.
Integrando 27,000 pasos, a subiría de 4.1 a ~6.5 y b caería de 3.05 a ~1.9. (Si d_b fuese aún menor, peor: dispara outliers en q', GradScaler y cuantización.)
A tiene ese mismo problema más el desgaste de los dos canales chicos del par. B salva los dos canales chicos del par, pero no evita el desbalance a / b → d_a / d_b.
Alternativa C (la que recomiendo): recorte simétrico por elemento |w_q,i| ≤ √G y |w_k,i| ≤ √G (√12.5 = 3.5355):
Garantiza matemáticamente max logit ≤ 8·G = 100 tanto en NoPE como en RoPE.
Cero deriva a / b, cero erosión de ningún otro canal (ni siquiera el compañero de RoPE ni el otro lado del par).
Bono enorme para FSDP2: es 100% elementwise, así que no requiere juntar el vector (all_gather) entre las dos GPUs. Una sola línea (clamp_(-s, s)) en cada shard local en FP32, bit-exacta al reanudar y sin comunicación.
Único costo: w_q,60 toca 3.536 hacia el paso ~17,630 (~7 turnos), antes de que w_k alcance 3.536 (en ese instante el techo del par queda cerca de ~82–85 hasta que w_k suba también si lo necesita).
(Si prefieren darle el presupuesto completo de 12.5 a w_q,60 desde el arranque, usen B + tope duro por elemento |w| ≤ 4.0–4.2 — pero C es más limpia, sin casos borde y sin all_gather.)
P2. ¿Problemas de AdamW empujando contra la pared por >27,000 pasos? ¿WD hacia 1?
No es problemático. m_t y v_t son medias exponenciales; no divergen, y solo hay un pequeño retardo de histéresis (~10 pasos con β1 = 0.9) si algún día el gradiente cambia de signo. Durante el decaimiento WSD (lr → 0) el parámetro queda clavado limpiamente.
No recomiendo añadir WD hacia 1 solo para "despegar" un canal de la pared: para bajar w_q,60 (α = 0.71) de 3.54, necesitarían wd > 0.71 / 2.54 = 0.28, que en el resto del modelo (e.g. L15, mean|w| = 1.74, α ≈ 0.024) empujaría 3–10× más fuerte hacia abajo que la deriva real y aplastaría capas sanas.
Cuándo sí considerarlo (después, no ahora): si el registro por capa muestra que gran parte de los 64 canales de L25 siguen inflándose hacia 3.0–3.5 (ya sabemos que su media sube 7.7× más rápido que L0–L22, α_mean ≈ 0.11). Con wd = 0.10 hacia 1 únicamente en L25, el equilibrio de su media quedaría en w* ≈ 1 + 0.11/0.10 = 2.11 sin tocar L0–L23. Hoy no hace falta; solo vigílenlo en las evaluaciones.
P3. ¿12.5 o 10? ¿Qué dice M / tight ≈ 0.79?
En L24 h04, llegar a 47.0 (79% de 59.8) cuando los otros 63 canales promedian 1.44–1.49 (techo ~17.2) exige matemáticamente que ≥ 70% de la energía del producto punto caiga en el par (31, 63) (incluso si todos los demás canales valieran 2.0, exigiría ≥ 54%). Es decir, ese canal lento de verdad carga la función de esa cabeza.
Combinado con entropía ~4.1–4.2 y que las 10 ventanas limpias ya están en 45–48 sin colapso, G = 12.5 (techo 100) me parece la elección correcta, no 10.
Matiz: con la opción C a √12.5 = 3.536, el canal 60 se clava hacia el ~17,630 — casi donde habría empezado G = 10 con A/B (~17,450), así que obtienen lo mejor de ambos mundos (acotar en ~100 sin dejar que w_q,60 se dispare a 6.5).
P4. ¿Cambia algo de mi análisis previo?
Sí, tres cosas concretas:
Me equivoqué con NoPE: pensé que lideraría una capa global NoPE; fueron las dos últimas locales con RoPE (24 y 25). Los sumideros sí viven en las NoPE (L11 con 17–19%, L15 con 10–11%), pero con logits moderados (19–22.5).
Corregí mi lectura de row max = 22.9 en L25 (es h05, no h09) y aparecieron las 10 cabezas negativas de L23–L25 hasta -18.2.
Al ver L25 subiendo en bloque y d_a / d_b ≈ 4, cambié mi recomendación de pair scaling (A/B) a clamp por elemento (C) para evitar tanto el desgaste de canales vecinos como la explosión de a / b.
P5. ¿Es suficiente el nuevo criterio de validación de la medición?
Sí, es muchísimo mejor. Tres retoques mínimos:
Mantener el chequeo exacto de qk_gain_max por capa contra el tronco (< 0.001) y el check_err de SDPA (< 1e-3).
Fijar de antemano el dominio de las 64 ventanas (idealmente en o es, que tienen más varianza y detectan antes errores sutiles) — 0.01 bpb entre FP32 y FP16 es una tolerancia razonable.
Si vuelven a correr el diagnóstico de logits, guarden también min_logit (con mean_row_max = -18.2, falta ver qué tan negativo llega), Δ = z_(1) - z_(2), y si cabe, 1–2 secuencias repetitivas para ver la cola fuera de validación limpia. Y en las evals cada 250 pasos del tronco, además de tight y canales en el tope, anoten mean|w_q| y mean|w_k| de L24 y L25 para vigilar la inflación en bloque de la 25.
P6. ¿Hace falta la prueba de 10 s en la T4 antes de activar la P44?
No bloquea la implementación ni la 51/52; puede esperar, pero sí córrala antes de que M pase de ~60 (hacia el ~17,500). Con mean_row_max = -18.2 y max_logit = +48.3, la amplitud total real probablemente ya ronda [-50, +48] (~100). Confirmar (1) que entra EFFICIENT_ATTENTION y no MATH, y (2) que forward+backward en FP16 vs FP32 con logits en [-100, +100] y [-300, +300] no da NaN/inf ni errores relativos grandes elimina la única duda que queda sobre el kernel SM75.
(Para las pruebas en CPU de la P44: si adoptan C, ya no necesitan all_gather y las 3 pruebas actuales bastan; si prefieren B + tope por elemento, añadan una 4.ª prueba con gradiente asimétrico —w_q rápido, w_k quieto— durante varios cientos de pasos para verificar que a / b no se dispara ni encoge b.)
