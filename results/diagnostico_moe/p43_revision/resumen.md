# Segunda opinión: un techo para el nivel del router (P43) en un MoE a mitad de entrenamiento

Te pedimos que revises un cambio antes de meterlo en un entrenamiento largo que no se puede reiniciar. Buscamos errores, riesgos y mejores valores. No queremos que confirmes lo que hicimos.

## 1. El contexto

- **El modelo:** un MoE estilo AFMoE con 1.94B parámetros totales y 0.49B activos.
  - Tiene 3 capas densas y 23 capas MoE, cada una con 44 expertos (4 elegidos por token) y 4 compartidos.
  - Se entrena en 2×T4 con FP16, a 524K tokens por paso, en turnos de ~11 h que se reanudan desde un checkpoint. Va en el paso ~12,900 de 46,800.
- **El router:**
  - Usa puntajes sigmoide: `s = sigmoid(logits)`.
  - El top-4 se elige sobre `s + sesgo`. El sesgo es uno por experto, y lo ajusta una regla por cuantiles que balancea la carga. La pérdida auxiliar de balanceo es débil (1e-3).
  - Los gates de los 4 elegidos son sus `s`, normalizados entre ellos.
  - Los pesos del router se entrenan con AdamW (lr 5e-4 constante, weight decay 0.1).
- **El nivel de una capa:** el `lse = logsumexp(logits)` de cada token, promediado.
  - Ya existe un piso: `0.01 × relu(1.5 − lse.mean())²` por capa, promediado entre las capas MoE. Se puso porque, en una corrida anterior, los niveles se hundían y el balanceo se rompía.
  - No hay z-loss del router: con puntajes sigmoide hundía los logits.
- **El problema: el nivel de la primera capa MoE (la MoE 0) subió de forma sostenida durante el entrenamiento.**
  - Lo que sube es el nivel común de los logits, no las diferencias entre expertos. El sesgo solo compara expertos, así que no lo frena, y nada más lo frena.
  - Al subir, los puntajes se saturan cerca de 1. La brecha entre el 4.º y el 5.º puntaje se achica, el sesgo decide el ~78% de los tokens de esa capa, y los gates casi promedian a los 4 expertos.

| Paso | lse de la MoE 0 | Brecha 4.º–5.º (mediana) | Subida del lse en 2,000 pasos |
|---|---|---|---|
| 10000 | 5.02 | 0.0118 | 1.23 |
| 11000 | 5.36 | 0.0085 | 0.95 |
| 11500 | 5.72 | 0.0063 | 1.08 |
| 12000 | 5.58 | 0.0078 | 0.56 |
| 12500 | 5.71 | 0.0067 | 0.55 |
| 12750 | 5.69 | 0.0071 | 0.53 |

- **Hoy:** desde el paso ~11,250, la MoE 0 está quieta entre 5.6 y 5.8. Las otras 22 capas están entre ~1.9 y 2.4. La pérdida y la validación siguen bajando.
- **El límite es numérico:** cerca de 1.0, dos números FP32 vecinos distan 6e-8. Un modelo de una sola capa del router predijo dos umbrales:
  - desde lse ~13, el top-k empieza a elegir entre puntajes idénticos;
  - entre lse 18 y 20, el balanceo se rompe.

## 2. El cambio (P43)

Es el espejo del piso: `router_ceiling × relu(lse.mean() − router_ceiling_lse)²` por capa, sumado y dividido entre las capas MoE, igual que el piso.
- Los valores propuestos son techo 8 y peso 0.01.
- Vale exactamente cero mientras ninguna capa pase el techo.
- El código está al final.

## 3. Lo que probamos

**Criterios 1 y 2, en un laboratorio de CPU:**
- **El modelo de prueba:** un AFMoE de 7M parámetros (5 capas MoE, 44 expertos, top-4), con el mismo router, la misma regla de balanceo, el mismo piso y el mismo optimizador.
- **El empuje:** en el laboratorio ninguna capa sube sola, así que a la pérdida se le sumó `−0.003 × lse.mean()` de la capa 0. Es una fuerza constante hacia arriba sobre su nivel.
- **La duración:** 600 pasos, 250 de ellos de calentamiento.

Medias de los pasos 450–599:

| Corrida | lse de la capa 0 | Carga máx. de la capa 0 | Carga máx. de las capas 1–4 | CE de entrenamiento | CE de validación (paso 500) |
|---|---|---|---|---|---|
| Base | 3.69 | 1.45× | 1.49–1.51× | 3.141 | 3.143 |
| Base otra vez (el ruido entre corridas) | 3.68 | 1.45× | 1.48–1.51× | 3.139 | 3.137 |
| Empuje sin techo | 21.19 | 7.03× | 1.51–1.52× | 3.158 | 3.157 |
| Empuje y techo 4.5, peso 0.01 | 5.16 | 1.44× | 1.50–1.51× | 3.139 | 3.146 |
| Empuje y techo 4.5, peso 0.00217 | 7.74 | 1.45× | 1.50–1.51× | 3.144 | 3.146 |

- **Por qué 0.00217:** con 5 capas, ese peso empuja cada capa lo mismo que 0.01 con las 23 capas del modelo real.
- **Sin techo:** la capa empujada pasó de 3.9 a 26 en 600 pasos.
  - Su brecha llegó a cero exacto (empates en FP32) desde lse ~15.
  - Su balanceo se rompió entre lse 16.6 (carga sobre 2×) y 19 (sobre 5×), como había predicho el modelo de una capa.
- **Con techo:** la capa se queda donde lo predice el equilibrio entre el empuje y el techo, δ = empuje × capas / (2 × peso) sobre el techo.
  - Predicción: 5.25 y 7.95. Medida: 5.16 y 7.74; la segunda todavía subía apenas.
  - El máximo de un paso fue 5.32 y 8.16.
- **Lo demás:** el nivel de las otras capas, la carga y la pérdida quedan dentro del ruido entre las dos corridas base.

**Criterio 3, que la corrida salga idéntica mientras el techo no actúa,** con los tests del repo (2 procesos en CPU, deterministas):
- Con el techo prendido por encima del nivel, la corrida es idéntica bit a bit a la corrida sin techo: pérdida, norma del gradiente, balanceo y evaluaciones.
- **Como entraría al entrenamiento real:** un checkpoint escrito por el código sin la P43, reanudado por el código con la P43 y el techo prendido en 8.
  - El estado y el primer lote salen idénticos.
  - Los pasos y las evaluaciones siguientes son iguales bit a bit.
- **Un detalle:** al reanudar, el registro de argumentos cambiados no muestra el techo, porque el checkpoint viejo no tiene esas claves.

## 4. Nuestra lectura

- **El exceso esperado en el modelo real:** δ = empuje × 23 / (2 × 0.01) = 1,150 × empuje.
- **Una estimación gruesa del empuje real:**
  - El empuje del laboratorio hacía subir la capa unas 100 a 200 veces más rápido que la MoE 0 real: 52 por cada 1,000 pasos, contra 0.3–0.5, con el mismo lr del router.
  - Si el empuje real es ~100 veces menor, δ sería ~0.03. Con uno 10 veces menor, ~0.35. En los dos casos, la MoE 0 quedaría lejos de 13.
  - Es gruesa porque el optimizador normaliza los gradientes y los lotes del modelo real son 128 veces más grandes.
- **Las opciones:**
  1. **Prenderlo ya,** con techo 8 y peso 0.01. No cambia nada mientras ninguna capa pase 8, y si la MoE 0 vuelve a subir actúa solo, a cualquier hora. Exige cambiar el commit del código que corre el entrenamiento.
  2. **Dejarlo listo,** y prenderlo solo si la MoE 0 vuelve a subir.

## 5. Lo que te preguntamos

1. ¿Ves errores en el código o en las pruebas? Sobre todo en el argumento de que sumar un término que vale cero no cambia ni un bit: la pérdida suma `+0.0`, y el gradiente recibe ceros exactos.
2. ¿Te parecen bien el techo en 8 y el peso de 0.01, con la división entre 23 capas? ¿Cambiarías alguno?
3. ¿Lo prenderías ya, o esperarías?
4. ¿Ves alguna causa de la subida de la MoE 0 que pida otro arreglo en vez de un techo?
5. ¿Qué riesgo no estamos viendo?

## El código

El diff contra la versión que corre hoy. Los tests y el laboratorio cambian aparte.

```diff
diff --git a/ludwig_lm/afmoe.py b/ludwig_lm/afmoe.py
index d96d61b..39d649c 100644
--- a/ludwig_lm/afmoe.py
+++ b/ludwig_lm/afmoe.py
@@ -225,9 +225,11 @@ class LossWeights:
     router_z: float = 0.0        # P30: made for softmax routers; with sigmoid scores it broke the trunk's balance
     router_floor: float = 0.0    # P33: a floor for each MoE layer's level, off unless the level sinks
     router_floor_lse: float = 1.2
+    router_ceiling: float = 0.0  # P43: its mirror, a ceiling, off unless the level rises above it
+    router_ceiling_lse: float = 8.0
 
 
-def moe_losses(records, batch: int, seq: int, n_exp: int, k: int, floor_lse: float = 1.2):
+def moe_losses(records, batch: int, seq: int, n_exp: int, k: int, floor_lse: float = 1.2, ceiling_lse: float = 8.0):
     """Sequence-wise auxiliary loss and router z-loss, averaged over the MoE layers; the mean entropy of each
     token's normalized router scores (a log; at most ln E); and the router's health in each MoE layer (P29):
 
@@ -242,6 +244,7 @@ def moe_losses(records, batch: int, seq: int, n_exp: int, k: int, floor_lse: flo
     rz = torch.zeros((), device=records[0][0].device)
     ent = torch.zeros((), device=records[0][0].device)
     fl = torch.zeros((), device=records[0][0].device)
+    cl = torch.zeros((), device=records[0][0].device)
     margins, decides, zs, lses = [], [], [], []
     for logits, chosen, *_ in records:
         s = torch.sigmoid(logits)
@@ -253,6 +256,7 @@ def moe_losses(records, batch: int, seq: int, n_exp: int, k: int, floor_lse: flo
         lse = torch.logsumexp(logits, -1)
         rz = rz + lse.pow(2).mean()
         fl = fl + torch.relu(floor_lse - lse.mean()).pow(2)       # P33: zero while the layer's level is above
+        cl = cl + torch.relu(lse.mean() - ceiling_lse).pow(2)     # P43: zero while the layer's level is below
         with torch.no_grad():
             q = pt.detach()
             ent = ent + (-(q * torch.log(q.clamp_min(1e-20))).sum(-1).mean())
@@ -264,7 +268,7 @@ def moe_losses(records, batch: int, seq: int, n_exp: int, k: int, floor_lse: flo
             lses.append(lse.detach().float().mean())
     n = len(records)
     return (aux / n, rz / n, ent / n, torch.stack(margins), torch.stack(decides), torch.stack(zs),
-            torch.stack(lses), fl / n)
+            torch.stack(lses), fl / n, cl / n)
 
 
 # --------------------------------------------------------------------------- model
@@ -298,12 +302,13 @@ class LudwigAfmoe(nn.Module):
         if next_at is not None:
             return F.linear(h[torch.arange(batch, device=h.device), next_at], self.lm.lm_head.weight).float()
         ce, z = chunked_cross_entropy(h[:, :-1], self.lm.lm_head.weight, input_ids[:, 1:], ce_chunk, mask=loss_mask)
-        aux, rz, ent, margin, decides, z_layers, lse_layers, floor = moe_losses(
-            records, batch, seq, cfg.num_experts, cfg.num_experts_per_tok, weights.router_floor_lse)
+        aux, rz, ent, margin, decides, z_layers, lse_layers, floor, ceiling = moe_losses(
+            records, batch, seq, cfg.num_experts, cfg.num_experts_per_tok, weights.router_floor_lse,
+            weights.router_ceiling_lse)
         loss = (ce + weights.output_z * z + weights.seq_aux * aux + weights.router_z * rz
-                + weights.router_floor * floor)
+                + weights.router_floor * floor + weights.router_ceiling * ceiling)
         metrics = {"ce": ce.detach(), "z_out": z.detach(), "seq_aux": aux.detach(), "z_router": rz.detach(),
-                   "router_floor": floor.detach(),
+                   "router_floor": floor.detach(), "router_ceiling": ceiling.detach(),
                    "router_entropy": ent, "router_margin": margin, "bias_decides": decides,
                    "router_z_layers": z_layers, "router_lse_layers": lse_layers,
                    "chosen": [r[1] for r in records], "router_logits": [r[0].detach() for r in records],
diff --git a/scripts/train.py b/scripts/train.py
index d151d1d..d71cc5d 100644
--- a/scripts/train.py
+++ b/scripts/train.py
@@ -147,6 +147,11 @@ def parse(argv=None):
                    help="P33, plan B: weight of a floor for each MoE layer's level, (τ − mean lse)² below τ (0: off)")
     g.add_argument("--router-floor-lse", type=float, default=1.2,
                    help="τ of --router-floor, in signed lse: 1.2 ≈ the z_router alarm's 1.5 (1.2² ≈ 1.5)")
+    g.add_argument("--router-ceiling", type=float, default=0.0,
+                   help="P43: weight of a ceiling for each MoE layer's level, (mean lse − τ)² above τ (0: off)")
+    g.add_argument("--router-ceiling-lse", type=float, default=8.0,
+                   help="τ of --router-ceiling, in signed lse: 8, well below the ~13 where the top-k starts to "
+                        "choose between equal FP32 scores")
     g.add_argument("--output-z", type=float, default=1e-4)
     g = ap.add_argument_group("evaluation and alarms")
     g.add_argument("--eval-every", type=int, default=50, help="0: only at the start, before the decay and at the end")
@@ -367,7 +372,8 @@ class Trainer:
                                        sample=a.balance_sample, offsets=a.router_offsets,
                                        offsets_rate=a.router_offsets_rate)
         self.weights = LossWeights(output_z=a.output_z, seq_aux=a.seq_aux, router_z=a.router_z,
-                                   router_floor=a.router_floor, router_floor_lse=a.router_floor_lse)
+                                   router_floor=a.router_floor, router_floor_lse=a.router_floor_lse,
+                                   router_ceiling=a.router_ceiling, router_ceiling_lse=a.router_ceiling_lse)
         self.amp_dtype = torch.float16 if self.use_cuda else torch.bfloat16   # bf16 only exercises the CPU path
 
         if a.shards:
@@ -427,7 +433,7 @@ class Trainer:
         self.balancer.accumulate(mets["chosen"], mets["router_logits"], mets["router_xsum"])
         self.health += torch.stack([mets["router_margin"], mets["bias_decides"]])
         return torch.stack([mets["ce"], mets["z_out"], mets["seq_aux"], mets["z_router"], mets["router_entropy"],
-                            mets["router_floor"]])
+                            mets["router_floor"], mets["router_ceiling"]])
 
     def lam_at(self, step):
         a = self.args
@@ -867,7 +873,7 @@ class Trainer:
             tps_now, ga = self.tokens_per_step(tokens)
             mult = lr_factor(step, a.warmup, a.steps, a.decay_steps) * a.lr_mult
             t0 = time.time()
-            acc = torch.zeros(6, device=self.device)
+            acc = torch.zeros(7, device=self.device)
             self.health = torch.zeros(2, len(self.balancer.blocks), device=self.device)
             self.balancer.lam = self.lam_at(step)
             self.balancer.at_step = step                   # the quantile rule's sample follows the step, not chance
@@ -923,7 +929,7 @@ class Trainer:
             row = {"step": step, "tokens": tokens, "lr_mult": round(mult, 6), "lr_muon": a.lr * mult,
                    "ce": round(ce, 5), "z_out": round(float(acc[1]), 3), "seq_aux": round(float(acc[2]), 5),
                    "z_router": round(float(acc[3]), 3), "router_entropy": round(float(acc[4]), 4),
-                   "router_floor": round(float(acc[5]), 6),
+                   "router_floor": round(float(acc[5]), 6), "router_ceiling": round(float(acc[6]), 6),
                    "grad_norm": None if gnorm is None else round(gnorm, 4), "scale": self.scaler.scale,
                    "skipped_inf": found_inf, "skipped_spike": spike,
                    **{k: (round(v, 6 if k == "bias_step_max" else 4) if isinstance(v, float) else v)
```
