Resumen rápido
La P43 está bien diseñada como seguro contra colapso numérico y no tiene bugs graves en el forward/backward, pero hay tres puntos flacos en el análisis de <autor> que vale la pena corregir antes de prenderla:
La extrapolación de δ ≈ 0.03 no es válida con AdamW.
El techo en 8.0 evita empates FP32, pero no evita que el router quede muy saturado (la pendiente de sigmoid cae ~8× más respecto a hoy).
Hay una hipótesis muy fuerte sobre la causa real de la subida de la MoE 0 (seq_aux con puntajes normalizados) que se puede comprobar en 5 minutos sin tocar el entrenamiento.
1. ¿Errores en el código, las pruebas o el "bit a bit"?
En la lógica central (cl, relu(...).pow(2), división entre n, integración con Trainer) no veo errores, y hacerlo sin if (igual que el piso) es correcto porque evita sincronizaciones GPU↔CPU.
Sin embargo, hay cuatro detalles reales a revisar:
El argumento de +0.0 bit a bit: En IEEE 754 con tensores finitos y logits en FP32, sumar +0.0 a la pérdida y propagar 0.0 por relu y logsumexp efectivamente deja los bits iguales en CPU, que es donde se probó (self.amp_dtype = bfloat16 en CPU). No se probó en CUDA + FP16 + GradScaler, donde el grafo de autograd tiene un nodo extra sobre lse. Es muy probable que también salga idéntico (ya hacen lo mismo con router_floor), pero conviene decirlo como lo que es: probado en CPU+BF16, no en GPU+FP16.
Cambio de firma que rompe llamadas externas: moe_losses pasa de devolver una tupla de 8 elementos a una de 9. Hay que grepear todo el repo (scripts/, notebooks/, tests) para asegurar que nada desempaquete moe_losses(...) asumiendo 8 salidas.
Pérdida de trazabilidad al reanudar: Como ya notaron, el diff de argumentos al reanudar un checkpoint viejo no registra router_ceiling / router_ceiling_lse porque esas claves no existían. Si la promesa del repo es "open down to the last log line", conviene arreglar eso antes de activarlo (tratar claves ausentes como 0.0 al comparar argumentos).
Resolución del log: acc[6] guarda ceiling sin multiplicar por weight (el promedio de relu(...)² / 23). Con 6 decimales (round(..., 6)), un exceso de δ = 0.01 sí se ve (0.000004), pero δ ≤ 0.003 se redondea a 0.000000 aunque el techo esté actuando. Mirar router_lse_layers directo es más fiable.
2. ¿Techo en 8.0 y peso 0.01 (dividido entre 23)?
Aquí es donde más discrepo con el análisis.
A) La extrapolación del empuje real no se sostiene con AdamW
La fórmula exacta de equilibrio 
δ
=
F
⋅
N
2
w
δ= 
2w
F⋅N

 
 sí está bien deducida (por eso clavó el laboratorio: 5.25 vs 5.16 y 7.95 vs 7.74).
Lo que está mal es estimar el 
F
F
 real comparando velocidades de subida (52/1000 en lab vs 0.3–0.5/1000 en el tronco):
AdamW normaliza el gradiente (
m
/
v
m/ 
v

 
). Con un empuje limpio, AdamW sube casi a la misma velocidad sin importar si 
F
F
 vale 0.003 o 0.00003.
Que la MoE 0 real suba 100× más lento significa que la fuerza hacia arriba está enterrada en ruido de gradiente (bajo SNR), no necesariamente que su magnitud media sea 100× menor que 0.003.
Por eso δ ≈ 0.03 es una conjetura, no una cota superior. Si por alguna razón el empuje real llegara a ser comparable al del laboratorio (0.003), con w = 0.01 / 23 el equilibrio quedaría en 8.0 + 3.45 = 11.45 (picos aún más altos), incomodamente cerca de ~13.
B) Dividir entre 23 diluye una barrera de seguridad
Para una pérdida de regularización global tiene sentido promediar entre las 23 capas. Para una barrera contra que una capa se dispare, dividir entre n debilita la protección 4.6× respecto al laboratorio de 5 capas solo por tener más capas.
Como el techo vale exactamente cero mientras no actúe, endurecer el peso no tiene costo mientras esté apagado.
Con router_ceiling = 0.05 (manteniendo / 23, para no tocar la fórmula espejo del piso), incluso bajo el empuje bruto del laboratorio (0.003) el exceso baja de +3.45 a +0.69 (8.69 en vez de 11.45).
El gradiente sigue siendo muy suave cerca del umbral (2 × 0.05 / 23 × δ ≈ 0.00435 × δ). Solo validaría en el laboratorio (con el equivalente 0.05 × 5/23 ≈ 0.0109) que no meta rebote/oscilación con el momentum de AdamW.
C) Qué pasa realmente con sigmoid en lse = 8.0
Asumiendo nivel común (
c
≈
lse
−
ln

(
44
)
≈
lse
−
3.784
c≈lse−ln(44)≈lse−3.784
):
lse	Logit común 
c
c
σ
(
c
)
σ(c)
Pendiente 
σ
′
(
c
)
σ 
′
 (c)
vs. MoE 0 hoy (5.7)
2.2 (otras 22 capas)	-1.58	0.170	0.141	1.3× más sensibilidad
5.7 (MoE 0 hoy)	1.92	0.872	0.112	1× (brecha 0.0071)
7.0	3.22	0.961	0.037	~3× menos
8.0 (propuesto)	4.22	0.985	0.0143	~7.8× menos
10.0	6.22	0.998	0.0020	~56× menos
13.0 (empates FP32)	9.22	0.99990	9.9e-5	~1,100× menos
Ojo con lo que dice esa tabla:
8.0 protege contra colapso numérico, NO contra saturación funcional. Si la MoE 0 vuelve a subir de 5.7 a 8.0, su brecha 4.º–5.º cae de ~0.0071 a ~0.0009 (asumiendo dispersión constante de logits), el sesgo pasa de decidir el 78% a decidir casi todo, y los 4 gates quedan prácticamente en 0.25 / 0.25 / 0.25 / 0.25.
Dicho eso, como el modelo ya está corriendo bien con la MoE 0 en 5.7, 8.0 es aceptable si lo tratas explícitamente como airbag de emergencia. Si prefieres un poco menos de saturación sin molestar el plateau actual (5.6–5.8), 7.0 sigue teniendo +1.2 de margen y mantiene ~2.6× mejor pendiente que 8.0.
3. ¿Lo prendería ya o esperaría?
Lo prendería en el próximo cambio de turno, después de tres cosas rápidas:
Arreglar el registro de argumentos al reanudar un checkpoint viejo.
Confirmar que nadie en el repo rompe con la tupla de 9 elementos de moe_losses.
Hacer un smoke test corto en T4/FP16 (reanudando el checkpoint real) para validar que no haya sorpresas en GPU.
¿Por qué sí y no esperar? Porque al ritmo actual (0.5 / 2,000 pasos, y de hecho casi plana desde el paso 11,250) no hay emergencia inmediata, pero en turnos desatendidos de 11 h un seguro que cuesta 0.0 mientras no actúe te ahorra vigilancia y sustos. Eso sí, consideraría subir router_ceiling a 0.03–0.05 (y decidir entre 7.0 u 8.0).
4. ¿Veo otra causa de la subida de la MoE 0?
Sí — y vale mucho la pena medirla offline sobre un checkpoint (no toca el entrenamiento):
Posible empuje intrínseco de seq_aux: Si seq_aux (1e-3) calcula 
P
e
=
mean
t
(
s
t
,
e
/
∑
j
s
t
,
j
)
P 
e

 =mean 
t

 (s 
t,e

 /∑ 
j

 s 
t,j

 )
 con puntajes normalizados (como sugiere q = pt.detach() en el diff), al derivar respecto a un corrimiento común 
c
c
 sobre todos los logits de un token:
∂
p
e
∂
c
=
p
e
[
(
1
−
s
e
)
−
∑
j
p
j
(
1
−
s
j
)
]
∂c
∂p 
e

 

 =p 
e

 [(1−s 
e

 )− 
j
∑

 p 
j

 (1−s 
j

 )]

Para los expertos con mayor 
s
e
s 
e

 
 (los que más se eligen, mayor 
f
e
f 
e

 
), 
(
1
−
s
e
)
(1−s 
e

 )
 es menor que el promedio, así que 
∂
p
e
∂
c
<
0
∂c
∂p 
e

 

 <0
; para los bajos es 
>
0
>0
. Por tanto, 
∂
L
seq_aux
∂
c
<
0
∂c
∂L 
seq_aux

 

 <0
 siempre: la pérdida auxiliar normalizada premia empujar todos los logits hacia 
+
∞
+∞
 porque al saturar sigmoid → 1, 
P
e
→
1
/
44
P 
e

 →1/44
 perfectamente plano.
(Ojo: si seq_aux en el código usara s sin normalizar, el efecto sería el opuesto y esto no aplicaría — confírmenlo en moe_losses.)
En la MoE 0 (primera capa MoE, especialización más débil), la pérdida CE casi no pelea contra promediar los 4 expertos — o incluso lo prefiere — dejando a seq_aux libre para subir el nivel común.
Por qué se quedó quieta en 5.6–5.8 desde el paso ~11,250: Hay dos explicaciones naturales y compatibles:
La derivada de sigmoid cae como 
e
−
c
e 
−c
 
 al subir lse, así que cualquier empuje que pase por s se apaga solo exponencialmente.
Con lr = 5e-4 y weight_decay = 0.1, la vida media del decaimiento de los pesos del router es 
ln

(
2
)
/
(
5
×
10
−
5
)
≈
13
,
860
ln(2)/(5×10 
−5
 )≈13,860
 pasos — ¡justo el orden de magnitud del paso ~11,250–12,750 donde se frenó!
Qué no cambiaría ahora: A mitad de un tronco que no se puede reiniciar, no tocaría la fórmula del router ni seq_aux a ciegas (y además hay que mantener compatibilidad exacta con AfmoeForCausalLM / llama.cpp; una ventaja grande de P43 es que solo existe en entrenamiento). Qué sí haría offline sobre el checkpoint actual: medir 
∇
c
L
ce
∇ 
c

 L 
ce

 
 vs 
∇
c
L
seq_aux
∇ 
c

 L 
seq_aux

 
 sobre los logits de la MoE 0. Eso te dice en 5 minutos qué la está empujando y cuánto vale realmente el empuje.
5. Riesgos que no están viendo
Promediar por token (lse.mean()) oculta colas bimodales: Si en el futuro un 20% de tokens (por ejemplo sinks, código o puntuación) se dispara a lse = 16 mientras el 80% sigue en 3, lse.mean() dará 5.6 < 8.0 y el techo nunca se entera. En el diagnóstico offline revisaría p95, p99 y max de lse en la MoE 0, no solo la media.
Gradiente de logsumexp = softmax(logits): Mientras suba solo el nivel común, softmax es casi plano y empuja todo hacia abajo parejo (sano). Si algún día un solo experto se dispara por encima de los demás (margen legítimo, no nivel común), lse le pondrá ~100% del castigo a ese experto ganador y le aplanará la especialización. Conviene vigilar también lse - (mean(logits) + ln(44)): mientras esté cerca de 0, es nivel común puro; si crece mucho, ya hay picos.
El techo no protege contra degradación silenciosa de la MoE 0, solo contra empates FP32 y rotura del balanceo. (Igual vale la pena dejar eso escrito así de claro en DECISIONS.md.)
