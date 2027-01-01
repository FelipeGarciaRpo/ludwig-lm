# Tercera ronda: la P44 ya implementada (revisión del código)

Aprobamos la opción C, con G = 12.5: después de cada paso del optimizador, cada peso de los `q_norm` y `k_norm` de las 26 capas queda en [−√12.5, √12.5]. Aquí van el código, las pruebas y sus resultados. **Buscamos errores, casos que las pruebas no cubran y desacuerdos, no que nos confirmes.** El notebook del tronco no cambia hasta que esto quede revisado. Entraría en el turno 53, hacia el paso 16,340, y el recorte no actuaría antes del paso ~17,626.

## 1. Contexto mínimo del entrenamiento

- **FSDP2:** `fully_shard` en cada capa y en la raíz, en 2 GPUs T4. Los parámetros están en FP32, y FSDP2 los parte en la dimensión 0: cada GPU tiene 32 de los 64 pesos de cada `q_norm` y `k_norm`.
- **Cálculo en FP16:** FSDP2 junta los pesos en FP16 para el forward y el backward (`MixedPrecisionPolicy`), y los pesos maestros quedan en FP32. Un escalador dinámico propio, `unscale_and_check`, devuelve `found_inf`; si es verdadero, el paso no se da.
- **Optimizadores:** Muon para las matrices, y AdamW para los embeddings, el router y todos los parámetros 1-D. Los 1-D, entre ellos los `q_norm` y `k_norm`, van sin weight decay (lr 5e-4, betas 0.9 y 0.95, eps 1e-8), y su m y su v están en FP32.
- **Picos:** un paso con pérdida > media + 4σ de las anteriores se salta entero: se borran los gradientes y nunca se llama a `opt_step`.
- **Reanudación:** cada una compara bit a bit una huella de todo el estado (sumas en float64 de cada tensor de cada GPU) y el primer lote contra su hash.
- **En el paso 15814,** el peso más grande es 2.888 (capa 25, canal 60 de q). Ningún peso está en el tope, así que hoy el recorte no cambia nada.

## 2. Las condiciones que pusimos al aprobarla

1. **El tope sale de la config:** `qk_gain_cap` 12.5, y el código calcula √G (no un 3.54 a mano: 3.54² × 8 = 100.25). El recorte es simétrico, `clamp_(−√G, √G)`.
2. **Solo toca los `q_norm` y `k_norm`:**
   - se buscan por nombre y a través de cada capa, y los dos caminos tienen que dar los mismos 52 (26 × 2), en FP32, con 64 valores y movidos por AdamW; si no, la corrida no arranca;
   - el recorte trabaja sobre el shard local en FP32, sin all-gather;
   - y solo en pasos que corren, nunca en uno saltado por pico o por overflow.
3. **Registro en cada evaluación, por capa:** el mayor y la media de |w| de q y de k, la ganancia ajustada, y cuántos pesos quedan en el tope.
4. **Pruebas en CPU, con FSDP2 en 2 procesos:**
   - con un tope enorme, todo tiene que salir bit a bit igual que sin la P44;
   - con un tope chico, ningún peso puede quedar sobre el tope, y un −4.0 tiene que quedar en −√12.5;
   - reanudar con el tope activo tiene que dar lo mismo bit a bit;
   - y un paso saltado no puede recortar.

## 3. Lo que más nos interesa que revises

1. **¿`clamp_` sobre `w.to_local()` toca el mismo almacenamiento que FSDP2 junta en el siguiente all-gather?**
   - Guardamos las referencias a los parámetros una sola vez, al construir el modelo, después de `fully_shard`.
   - ¿Hay algún caso en que FSDP2, o la carga del checkpoint, reemplace el objeto parámetro y el recorte quede actuando sobre uno viejo? La carga es `dcp.load` en el sitio.
   - La prueba KR lo cubre de forma indirecta: una reanudación con el tope actuando da lo mismo que la corrida sin cortes.
2. **¿El lugar es el correcto?** Va después de `clip_grad_norm_`, `muon.step()` y `adamw.step()`, dentro de la rama sin overflow. Va antes de `scaler.update`, de `zero_grad` y del balanceador (`equalise_offsets` y `balancer.step`). El balanceador toca el sesgo de los expertos y las filas del router, no estos pesos.
3. **El tope en FP32:** `clamp_(-cap, cap)` recibe √12.5 como un float de Python, y PyTorch lo redondea a FP32 (3.5355339). El conteo de pesos "en el tope" compara |w| == ese valor en FP32, y `qk_over_cap` cuenta los que lo pasan.
4. **La ganancia ajustada:**
   - con RoPE (`rotate_half`, pares (i, i + 32)): max sobre i < 32 de max(|q_i|, |q_{i+32}|) × max(|k_i|, |k_{i+32}|);
   - sin RoPE: max de |q_i| × |k_i|.

   8 veces ese número acota los logits de la capa. ¿Es la cota correcta?
5. **Con AdamW:** un peso en el tope sigue recibiendo su empuje, y m y v no se tocan. ¿Ves algún problema con que Adam proponga salirse del tope en cada paso, o con cómo se despega el peso cuando el gradiente cambia de signo?
6. **¿Qué falta en las pruebas?**

## 4. El código: el diff de `scripts/train.py`

```diff
diff --git a/scripts/train.py b/scripts/train.py
index db6b858..23a0a2a 100644
--- a/scripts/train.py
+++ b/scripts/train.py
@@ -22,6 +22,9 @@ the reserved memory under the G0 limit of 13.5 GiB. What a real run adds:
                each evaluation logs it per MoE layer, with the level as z and signed lse, and flags a layer near
                the first trunk's broken ones (P31). It also logs what the expert bias has to cancel (P35): the part
                of the router's input common to all tokens and the offset it gives each expert
+  attention    with --qk-gain-cap G (P44), every optimizer step that runs ends by clamping each weight of every
+               layer's q_norm and k_norm to [−√G, √G], so that no attention logit can pass √head_dim × G; each
+               evaluation logs those weights per layer, with the gain they allow and how many sit at the cap
   checkpoints  ludwig_lm.checkpoint: the full state; each resume checks the state bit for bit and the first
                batch against its saved hash
   time limit   --max-hours: save and stop cleanly, before Kaggle's 12 h
@@ -117,6 +120,11 @@ def parse(argv=None):
                    help="the LR Muon's weight decay follows. adamw (Ludwig 1): each step removes adamw_lr x wd "
                         "of every matrix; muon: lr x wd, 3x faster with these peaks")
     g.add_argument("--clip", type=float, default=1.0)
+    g.add_argument("--qk-gain-cap", type=float, default=0.0,
+                   help="P44: G. After every optimizer step that runs (none on an FP16 overflow or a skipped loss "
+                        "spike), each weight of every layer's q_norm and k_norm is clamped to [−√G, √G], in place on "
+                        "each process's shard. An attention logit is then within ±√head_dim × G (8 × 12.5 = 100 in "
+                        "the trunk). 0: off")
     g.add_argument("--balance", default="smebu", choices=["smebu", "sign", "quantile"],
                    help="how the expert bias follows the load. smebu and sign take steps of a fixed size (--lam, "
                         "--gamma); quantile (P35) moves the bias toward the value that would balance a sample of the "
@@ -210,6 +218,8 @@ def parse(argv=None):
         ap.error("--train and --val go together")
     if args.eval_only and not args.resume:
         ap.error("--eval-only evaluates a checkpoint: give --resume")
+    if not (args.qk_gain_cap >= 0 and math.isfinite(args.qk_gain_cap)):
+        ap.error("--qk-gain-cap is G, a finite number of at least 0 (0: off)")
     return args
 
 
@@ -222,6 +232,39 @@ def lr_factor(step: int, warmup: int, steps: int, decay: int) -> float:
     return 1.0
 
 
+QK_NORM_WEIGHTS = (".self_attn.q_norm.weight", ".self_attn.k_norm.weight")
+
+
+def qk_norm_weights(model, cfg) -> list:
+    """P44: the (q_norm, k_norm) weights of every layer, in layer order. They are found twice, by name among the
+    model's parameters and through each layer's attention module, and both must give the same 2 per layer: a
+    renamed module stops the run here instead of leaving the cap on nothing or on another RMSNorm. Each one is
+    the FP32 parameter the optimizer steps (with FSDP2, its sharded DTensor), with head_dim weights."""
+    named = [p for n, p in model.named_parameters() if n.endswith(QK_NORM_WEIGHTS)]
+    pairs = [(layer.self_attn.q_norm.weight, layer.self_attn.k_norm.weight) for layer in model.lm.model.layers]
+    found = [w for pair in pairs for w in pair]
+    want = 2 * cfg.num_hidden_layers
+    if not (len(named) == len(found) == len({id(w) for w in found}) == want
+            and {id(w) for w in named} == {id(w) for w in found}):
+        raise RuntimeError(f"P44: {cfg.num_hidden_layers} layers have {want} q_norm and k_norm weights; found "
+                           f"{len(named)} by name and {len(found)} through the layers")
+    bad = [i for i, w in enumerate(found) if w.dtype != torch.float32 or tuple(w.shape) != (cfg.head_dim,)]
+    if bad:
+        raise RuntimeError(f"P44: the q_norm and k_norm weights are FP32 with {cfg.head_dim} values; not "
+                           f"{', '.join(QK_NORM_WEIGHTS[i % 2][1:] + f' of layer {i // 2}' for i in bad)}")
+    return pairs
+
+
+@torch.no_grad()
+def cap_qk_norm_weights(pairs, cap: float) -> None:
+    """P44: clamp every q_norm and k_norm weight to [−cap, cap], in place. With FSDP2 it works on this process's
+    shard: the local FP32 tensor the optimizer has just stepped, which the next all-gather reads. Elementwise,
+    so nothing is gathered or reduced, and a weight within the range keeps every bit."""
+    for pair in pairs:
+        for w in pair:
+            (w.to_local() if hasattr(w, "to_local") else w).clamp_(-cap, cap)
+
+
 def git_commit():
     try:
         return subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"], capture_output=True,
@@ -371,6 +414,12 @@ class Trainer:
             cpu_mesh=cpu_mesh, muon_weight_decay=self.muon_wd)
         self.opts = [self.muon, self.adamw]
         self.params = [p for p in self.model.parameters() if p.requires_grad]
+        # P44: the weights the cap clamps, checked at every start with the cap on or off: AdamW steps them all
+        self.qk_pairs = qk_norm_weights(self.model, cfg)
+        stepped = {id(p) for group in self.adamw.param_groups for p in group["params"]}
+        if not all(id(w) in stepped for pair in self.qk_pairs for w in pair):
+            raise RuntimeError("P44: AdamW does not step every q_norm and k_norm weight")
+        self.qk_cap = math.sqrt(a.qk_gain_cap) if a.qk_gain_cap > 0 else math.inf
         self.scaler = DynamicLossScaler(init_scale=2.0 ** 15 if self.use_cuda else 1.0)
         self.balancer = ExpertBalancer(self.model, rule=a.balance, lam=a.lam, gamma=a.gamma, damp=a.balance_damp,
                                        sample=a.balance_sample, offsets=a.router_offsets,
@@ -473,6 +522,8 @@ class Trainer:
                     group["lr"] = base * mult
             self.muon.step()
             self.adamw.step()
+            if a.qk_gain_cap > 0:              # P44: only after a step that ran; an overflow or a spike never gets here
+                cap_qk_norm_weights(self.qk_pairs, self.qk_cap)
         self.scaler.update(found_inf)
         self.zero_grad()
         reset = step == a.bias_reset_step
@@ -551,9 +602,10 @@ class Trainer:
         lam = self.balancer.lam
         nats, n_tok, n_bytes = (float(x) for x in per.sum(0))
         ce = nats / n_tok
+        qk = self.qk_norm_stats()
         row = {"step": step, "tokens": tokens, "val_ce": round(ce, 5), "val_bpb": round(nats / LN2 / n_bytes, 5),
                "val_tokens": int(n_tok), "val_bytes": int(n_bytes), "router_entropy": round(ent_all / self.world, 4),
-               "qk_gain_max": round(self.qk_gain_max(), 3), "eval_s": round(time.time() - t, 1),
+               "qk_gain_max": round(self.qk_gain_max(), 3), **qk, "eval_s": round(time.time() - t, 1),
                **self.balancer.window_stats(),
                "router_margin": [round(float(x), 6) for x in health[0]],
                "bias_decides": [round(float(x), 4) for x in health[1]],
@@ -576,6 +628,14 @@ class Trainer:
         self.log.say(f"[eval] step {step}: val bpb {row['val_bpb']:.4f}{by}  ce {ce:.4f}  router entropy "
                      f"{row['router_entropy']:.3f}  qk gain {row['qk_gain_max']:.2f}  dead experts "
                      f"{row['dead_experts_window']}  ({row['eval_s']:.0f} s)")
+        tight = row["qk_gain_tight"]
+        top = max(range(len(tight)), key=tight.__getitem__)
+        at = sum(row["qk_q_at_cap"]) + sum(row["qk_k_at_cap"])
+        self.log.say(f"[eval] qk: tight gain up to {tight[top]:.3f} in layer {top} (its logits within "
+                     f"±{math.sqrt(self.cfg.head_dim) * tight[top]:.1f}); |w| up to {max(row['qk_q_max']):.4f} in q "
+                     f"and {max(row['qk_k_max']):.4f} in k" +
+                     (f"; cap ±{self.qk_cap:.4f} (P44): {at} weights at it, {row['qk_over_cap']} above"
+                      if a.qk_gain_cap > 0 else ""))
         if n_moe:
             lse, zl, dec, busy = row["router_lse"], row["router_z"], row["bias_decides"], row["val_load_max_over_mean"]
             over = [bias_range[i] / max(row["router_margin"][i], 1e-12) for i in range(n_moe)]
@@ -731,6 +791,33 @@ class Trainer:
             best = max(best, float(q.abs().max() * k.abs().max()))
         return best
 
+    def qk_norm_stats(self):
+        """P44, per layer: the largest and the mean |w| of q_norm and of k_norm; the tight gain, the largest
+        product of a q weight and a k weight that meet in a logit (the same channel without RoPE; with it, either
+        channel of a rotate_half pair, i and i + head_dim/2), so that √head_dim × it bounds the layer's logits;
+        and how many weights of each sit at the cap, as clamp_ rounds it to FP32. qk_over_cap counts the weights
+        above it in all the layers: none after a step that ran with the cap on."""
+        cfg, h = self.cfg, self.cfg.head_dim // 2
+        cap = torch.tensor(self.qk_cap, dtype=torch.float32)
+        out = {k: [] for k in ("qk_q_max", "qk_k_max", "qk_q_mean", "qk_k_mean", "qk_gain_tight", "qk_q_at_cap",
+                               "qk_k_at_cap")}
+        over = 0
+        for (wq, wk), kind in zip(self.qk_pairs, cfg.layer_types):
+            q = (wq.full_tensor() if hasattr(wq, "full_tensor") else wq).detach().abs().cpu()
+            k = (wk.full_tensor() if hasattr(wk, "full_tensor") else wk).detach().abs().cpu()
+            for name, x in (("q", q), ("k", k)):
+                out[f"qk_{name}_max"].append(round(float(x.max()), 6))
+                out[f"qk_{name}_mean"].append(round(float(x.double().mean()), 6))
+                out[f"qk_{name}_at_cap"].append(int((x == cap).sum()))
+                over += int((x > cap).sum())
+            qd, kd = q.double(), k.double()
+            if kind == "sliding_attention":            # RoPE turns channel i with i + head_dim/2 (rotate_half)
+                tight = torch.maximum(qd[:h], qd[h:]) * torch.maximum(kd[:h], kd[h:])
+            else:                                      # without RoPE, channel i of q only meets channel i of k
+                tight = qd * kd
+            out["qk_gain_tight"].append(round(float(tight.max()), 6))
+        return {**out, "qk_over_cap": over}
+
     # ------------------------------------------------------------------ checkpoints
     def save(self, step, tokens, reason, hist):
         a = self.args
```

## 5. La receta: el diff de `configs/tronco_v4.json`

```diff
diff --git a/configs/tronco_v4.json b/configs/tronco_v4.json
index bfc7fef..fd31497 100644
--- a/configs/tronco_v4.json
+++ b/configs/tronco_v4.json
@@ -1,5 +1,5 @@
 {
-  "_nota": "El tronco desde cero por cuarta vez (P35): el modelo y la receta del tronco3 (configs/tronco_v3.json: 3 capas densas, 44 expertos, 1.938B totales y 0.491B activos), con dos cambios desde el paso 0 (y, desde la P36, route_scale 4.0: configs/ludwig2_afmoe_d3_rs4.json). El sesgo de los expertos sigue la regla por cuantiles (balance quantile, balance_damp 0.5) en vez de SMEBU. Y los offsets del router se mantienen iguales (router_offsets equal): después de cada paso, sus filas pierden un décimo (router_offsets_rate 0.1) de las diferencias entre los offsets de los expertos. No hay calendario de λ: lam 0.01 solo cuenta si se vuelve a balance smebu, el último plan B de la P35. El piso del nivel del router (P34: router_floor 0.01, τ = 1.5), la alarma de z_router y la parada por balanceo siguen como en el tronco3. La etiqueta nueva separa sus checkpoints de los de las corridas anteriores. Desde la P38, después de cada evaluación el modelo continúa los textos de configs/muestras_v1.json, 64 tokens cada uno (samples, sample_tokens), y desde la P39 los continúa otra vez muestreando, con la cadena por defecto de llama.cpp (sample_temperature 0.8, sample_top_k 40, sample_top_p 0.95, sample_min_p 0.05) y un generador propio por texto (sample_seed): el entrenamiento no cambia en un solo bit. Desde la P40, la parada por picos pide 5 lotes saltados en 200 pasos en vez de 3 (spike_stop 5): se saltan los mismos lotes y solo cambia cuándo se corta un turno. Desde la P42 pide 10 en vez de 5 (spike_stop 10): los picos sueltos cortaban turnos sanos, y una rotura de verdad se sigue deteniendo, 10 pasos después en vez de 5. Desde la P43 hay también un techo del nivel del router, el espejo del piso (router_ceiling 0.05, τ = 7.0): empuja hacia abajo una capa MoE solo cuando su lse medio pasa de 7, y por debajo vale exactamente 0.",
+  "_nota": "El tronco desde cero por cuarta vez (P35): el modelo y la receta del tronco3 (configs/tronco_v3.json: 3 capas densas, 44 expertos, 1.938B totales y 0.491B activos), con dos cambios desde el paso 0 (y, desde la P36, route_scale 4.0: configs/ludwig2_afmoe_d3_rs4.json). El sesgo de los expertos sigue la regla por cuantiles (balance quantile, balance_damp 0.5) en vez de SMEBU. Y los offsets del router se mantienen iguales (router_offsets equal): después de cada paso, sus filas pierden un décimo (router_offsets_rate 0.1) de las diferencias entre los offsets de los expertos. No hay calendario de λ: lam 0.01 solo cuenta si se vuelve a balance smebu, el último plan B de la P35. El piso del nivel del router (P34: router_floor 0.01, τ = 1.5), la alarma de z_router y la parada por balanceo siguen como en el tronco3. La etiqueta nueva separa sus checkpoints de los de las corridas anteriores. Desde la P38, después de cada evaluación el modelo continúa los textos de configs/muestras_v1.json, 64 tokens cada uno (samples, sample_tokens), y desde la P39 los continúa otra vez muestreando, con la cadena por defecto de llama.cpp (sample_temperature 0.8, sample_top_k 40, sample_top_p 0.95, sample_min_p 0.05) y un generador propio por texto (sample_seed): el entrenamiento no cambia en un solo bit. Desde la P40, la parada por picos pide 5 lotes saltados en 200 pasos en vez de 3 (spike_stop 5): se saltan los mismos lotes y solo cambia cuándo se corta un turno. Desde la P42 pide 10 en vez de 5 (spike_stop 10): los picos sueltos cortaban turnos sanos, y una rotura de verdad se sigue deteniendo, 10 pasos después en vez de 5. Desde la P43 hay también un techo del nivel del router, el espejo del piso (router_ceiling 0.05, τ = 7.0): empuja hacia abajo una capa MoE solo cuando su lse medio pasa de 7, y por debajo vale exactamente 0. Desde la P44, cada paso del optimizador que corre termina recortando cada peso de los q_norm y k_norm de las 26 capas a [−√12.5, √12.5] (qk_gain_cap 12.5), así que ningún logit de la atención puede pasar de 8 × 12.5 = 100. Un peso dentro del tope queda igual, bit a bit: hasta que uno llega a 3.5355, la corrida no cambia.",
   "tag": "tronco4",
   "args": {
     "config": "configs/ludwig2_afmoe_d3_rs4.json",
@@ -44,6 +44,7 @@
     "sample_top_p": 0.95,
     "sample_min_p": 0.05,
     "sample_seed": 0,
-    "spike_stop": 10
+    "spike_stop": 10,
+    "qk_gain_cap": 12.5
   }
 }
```

## 6. Las pruebas: el diff de `scripts/test_train_cpu.py`

```diff
diff --git a/scripts/test_train_cpu.py b/scripts/test_train_cpu.py
index e56c564..2fdcbee 100644
--- a/scripts/test_train_cpu.py
+++ b/scripts/test_train_cpu.py
@@ -33,7 +33,16 @@
       it through the reset. XS skips that step as a loss spike: the offsets and the bias are still reset.
    T  does what the trunk notebook's test of the fix does on a trunk checkpoint: it resumes A's step-3 checkpoint
       (SMEBU, free offsets) with the quantile rule, equal offsets and the reset at that step, and saves nothing.
-   Before the training: the trunk's models build with their dense layers and parameter counts (P32).
+   K0 runs A with a cap far above the q_norm and k_norm weights (P44): A's steps and evaluations bit for bit.
+   K  runs it with a cap below them (√0.998): after every step none is above it and some sit at it. KR resumes
+      K's step-3 checkpoint with it: K's steps bit for bit. KA resumes A's with the trunk's G 12.5, as it enters
+      the trunk: A's steps, and the resume logs the change. KS skips every step as a loss spike and KI overflows
+      every one (--output-z inf): no step runs, so the weights stay above a cap of 0.9.
+   W  P44's clamp under FSDP2, in 2 processes, on weights from −4 to 4 in both shards: each process clamps its
+      shard alone, −4 becomes −√12.5 and 4 becomes √12.5 in FP32, a weight within the cap keeps every bit, and the
+      next forward computes with the clamped weights.
+   Before the training: the trunk's models build with their dense layers and parameter counts (P32), and P44
+   takes their 52 q_norm and k_norm weights and nothing else; a model or config that does not match stops it.
    Every step logs the router's health, and every evaluation logs it per MoE layer (P29), with the router's
    level as z and signed lse; L also sets the z_router alarm (P30) so that it must fire.
 """
@@ -195,6 +204,60 @@ def test_trunk_model():
               and round(n, 3) == total, f"{name}: {dense} dense layers, {cfg.num_hidden_layers - dense} MoE of {cfg.num_experts} experts, {n:.3f}B")
 
 
+def test_qk_norm_weights():
+    import torch
+
+    from ludwig_lm.afmoe import LudwigAfmoe, load_config
+    from train import qk_norm_weights
+
+    print("P44: the weights the cap clamps", flush=True)
+    cfg = load_config(ROOT / "configs" / "ludwig2_afmoe_d3_rs4.json")
+    with torch.device("meta"):
+        m = LudwigAfmoe(cfg)
+    pairs = qk_norm_weights(m, cfg)
+    picked = {id(w) for pair in pairs for w in pair}
+    others = [n for n, p in m.named_parameters() if n.endswith("norm.weight") and id(p) not in picked]
+    check(len(pairs) == 26 and len(picked) == 52
+          and all(q is layer.self_attn.q_norm.weight and k is layer.self_attn.k_norm.weight
+                  for (q, k), layer in zip(pairs, m.lm.model.layers))
+          and len(others) == 26 * 4 + 1,
+          f"the trunk's model: the cap takes its 52 q_norm and k_norm weights (26 layers × 2), the same by name and "
+          f"through each layer, and none of its other {len(others)} RMSNorm weights")
+
+    tiny = load_config(ROOT / "configs" / "tiny_afmoe.json")
+
+    def stops(break_it):
+        torch.manual_seed(0)
+        model, c = LudwigAfmoe(tiny), load_config(ROOT / "configs" / "tiny_afmoe.json")
+        break_it(model, c)
+        try:
+            qk_norm_weights(model, c)
+        except (RuntimeError, AttributeError) as e:
+            return type(e).__name__
+        return None
+
+    def more_layers(model, c):
+        c.num_hidden_layers += 1
+
+    def renamed(model, c):
+        att = model.lm.model.layers[1].self_attn
+        att.query_norm = att.q_norm
+        del att.q_norm
+
+    def tied(model, c):
+        att = model.lm.model.layers[2].self_attn
+        att.k_norm.weight = att.q_norm.weight
+
+    def bf16(model, c):
+        att = model.lm.model.layers[3].self_attn
+        att.k_norm.weight = torch.nn.Parameter(att.k_norm.weight.detach().to(torch.bfloat16))
+
+    got = {f.__name__: stops(f) for f in (more_layers, renamed, tied, bf16)}
+    check(stops(lambda model, c: None) is None and all(got.values()),
+          f"the tiny model gives its 8; the run stops instead when the config has one layer more, a q_norm is "
+          f"renamed, a layer's q_norm and k_norm share their weight, or one is in BF16: {got}")
+
+
 def test_samples_forward():
     import torch
 
@@ -345,6 +408,101 @@ def same(r1, r2, keys):
     return all(r1.get(k) == r2.get(k) for k in keys)
 
 
+def qk_cap_worker(out: Path):
+    """W: one of the 2 processes test_qk_cap_fsdp starts. The tiny model sharded as train.py shards it on CPU,
+    the same weights from −4 to 4 in every q_norm and k_norm, and P44's clamp with the trunk's cap."""
+    import math
+    from datetime import timedelta
+
+    import torch
+    import torch.distributed as dist
+    from torch.distributed.device_mesh import init_device_mesh
+    try:
+        from torch.distributed.fsdp import MixedPrecisionPolicy
+    except ImportError:  # torch < 2.6
+        from torch.distributed._composable.fsdp import MixedPrecisionPolicy
+
+    from ludwig_lm.afmoe import LossWeights, LudwigAfmoe, load_config, shard_model
+    from train import cap_qk_norm_weights, qk_norm_weights
+
+    dist.init_process_group("gloo", timeout=timedelta(seconds=60))
+    rank, world = dist.get_rank(), dist.get_world_size()
+    cfg = load_config(ROOT / "configs" / "tiny_afmoe.json")
+    torch.manual_seed(0)
+    model = LudwigAfmoe(cfg, fp32_residual=True)
+    shard_model(model, init_device_mesh("cpu", (world,)),
+                MixedPrecisionPolicy(param_dtype=torch.float32, reduce_dtype=torch.float32, cast_forward_inputs=False))
+    pairs = qk_norm_weights(model, cfg)
+    weights = [w for pair in pairs for w in pair]
+    mods = [m for layer in model.lm.model.layers for m in (layer.self_attn.q_norm, layer.self_attn.k_norm)]
+    d, cap = cfg.head_dim, math.sqrt(12.5)
+    cap32 = torch.tensor(cap, dtype=torch.float32)            # the cap as clamp_ applies it to FP32 weights
+    full = torch.linspace(-3.5, 3.5, d)                        # within the cap...
+    full[0], full[-1] = -4.0, 4.0                              # ...but these, in process 0's shard and in process 1's
+    full[1] = torch.nextafter(cap32, torch.tensor(math.inf))   # the nearest FP32 above the cap
+    full[-2] = -cap32                                          # at it
+    want = torch.where(full > cap32, cap32, torch.where(full < -cap32, -cap32, full))
+    per = -(-d // world)                                       # FSDP2 cuts dim 0 into chunks of ceil(d / world)
+    with torch.no_grad():
+        for w in weights:
+            w.to_local().copy_(full[rank * per:(rank + 1) * per])
+    local = [w.to_local() for w in weights]
+    ok = {"each process holds a shard of its own, FP32, half of each weight":
+          all(hasattr(w, "to_local") for w in weights)
+          and all(t.dtype == torch.float32 and t.numel() == per for t in local)}
+    ptrs = [t.data_ptr() for t in local]
+    dist.barrier()
+    if rank == 0:                  # alone: if the clamp needed the other process, it would wait for it here
+        cap_qk_norm_weights(pairs, cap)
+    dist.barrier()
+    if rank == 1:
+        cap_qk_norm_weights(pairs, cap)
+    dist.barrier()
+    ok["each clamps its shard alone (with any communication inside, process 0 would have waited for 1)"] = True
+    ok["in place: the same storage the optimizer steps"] = [w.to_local().data_ptr() for w in weights] == ptrs
+    got = [w.full_tensor() for w in weights]
+    ok["−4.0 becomes −√12.5 in FP32"] = all(bool(g[0] == -cap32) for g in got)
+    ok["4.0 becomes √12.5"] = all(bool(g[-1] == cap32) for g in got)
+    ok["the nearest FP32 above the cap becomes the cap"] = all(bool(g[1] == cap32) for g in got)
+    ok["a weight at −√12.5 stays"] = all(bool(g[-2] == -cap32) for g in got)
+    ok["a weight within the cap keeps every bit"] = all(torch.equal(g[2:-2], full[2:-2]) for g in got)
+    ok["every weight ends as the clamp wants"] = all(torch.equal(g, want) for g in got)
+    seen = {}
+    hooks = [m.register_forward_pre_hook(lambda mod, inp, i=i: seen.__setitem__(i, mod.weight.detach().clone()))
+             for i, m in enumerate(mods)]
+    ids = torch.randint(1, cfg.vocab_size, (2, 16), generator=torch.Generator().manual_seed(rank))
+    with torch.no_grad():
+        model(ids, LossWeights())
+    for h in hooks:
+        h.remove()
+    ok["the next forward computes with the clamped weights (FSDP2 gathers them)"] = (
+        sorted(seen) == list(range(len(mods))) and all(torch.equal(seen[i].float(), want) for i in seen))
+    flags = torch.tensor([float(v) for v in ok.values()])
+    dist.all_reduce(flags, op=dist.ReduceOp.MIN)
+    if rank == 0:
+        out.write_text(json.dumps({"weights": len(weights), "cap32": float(cap32),
+                                   "checks": {k: bool(f) for k, f in zip(ok, flags)}}), encoding="utf-8")
+    dist.destroy_process_group()
+
+
+def test_qk_cap_fsdp():
+    print("P44's clamp under FSDP2 (2 processes)", flush=True)
+    out = WORK / "w.json"
+    cmd = [sys.executable, "-m", "torch.distributed.run", "--standalone", "--nproc_per_node", "2",
+           str(ROOT / "scripts" / "test_train_cpu.py"), "--qk-cap-worker", str(out)]
+    env = dict(os.environ, OMP_NUM_THREADS="1")
+    if os.name == "nt":
+        env["USE_LIBUV"] = "0"           # torchrun's store on Windows
+    p = subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True, timeout=600)
+    if p.returncode != 0:
+        print(p.stdout[-3000:], p.stderr[-3000:], sep="\n")
+    res = json.loads(out.read_text(encoding="utf-8")) if out.exists() else {}
+    check(p.returncode == 0 and res.get("weights") == 8 and len(res.get("checks", {})) == 10,
+          f"W runs: the 8 q_norm and k_norm weights of the tiny model, cap ±{res.get('cap32', float('nan')):.7f}")
+    for what, good in res.get("checks", {}).items():
+        check(good, f"W: {what}")
+
+
 def test_training():
     print("training (2 processes on CPU)", flush=True)
     keys = ["step", "tokens", "ce", "grad_norm", "scale", "lr_mult", "batch_sha", "load_max_over_mean", "bias_abs_max",
@@ -512,6 +670,68 @@ def test_training():
           and rcr.get("changed_args", {}).get("router_ceiling") == [0.0, 0.01] and rcr.get("new_args") == {},
           "CR: A's step-3 checkpoint resumed with the ceiling on, as it would enter the trunk: steps 3–7 equal A's, "
           "and the resume logs the change (a checkpoint of the same code: no new arguments)")
+
+    # P44: the cap on the q_norm and k_norm weights. The tiny model has 4 layers with 32 + 32 of them each
+    qkw = ("qk_q_max", "qk_k_max", "qk_q_mean", "qk_k_mean", "qk_gain_tight")      # the weights
+    qkc = ("qk_q_at_cap", "qk_k_at_cap", "qk_over_cap")                           # against the cap
+    n_w = 4 * 2 * 32
+    at = lambda r: sum(r["qk_q_at_cap"]) + sum(r["qk_k_at_cap"])                 # noqa: E731
+    check(all(len(r[k]) == 4 for r in ea.values() for k in qkw + qkc[:2])
+          and all(r["qk_over_cap"] == 0 and at(r) == 0 for r in ea.values())
+          and all(ea[0][k] == [1.0] * 4 for k in qkw) and all(r["qk_gain_max"] > 0 for r in ea.values()),
+          "every evaluation logs the q_norm and k_norm weights per layer (P44): at step 0 all are 1, and so is the "
+          "tight gain; with the cap off, no weight is at it or above it")
+    code, k0 = torchrun("K0", WORK / "k0.jsonl", "--qk-gain-cap", "1e6")
+    sk0, ek0 = {r["step"]: r for r in by(k0, "step")}, {r["step"]: r for r in by(k0, "eval")}
+    check(code == 0 and sk0.keys() == sa.keys() and ek0.keys() == ea.keys()
+          and all(same(sk0[s], sa[s], keys) for s in sa)
+          and all(ek0[s]["val_bpb"] == ea[s]["val_bpb"] and same(ek0[s], ea[s], qkw + qkc) for s in ea),
+          "K0: a cap far above the weights (G 1e6) changes nothing: A's steps, evaluations and weights, bit for bit")
+    small = ("--qk-gain-cap", "0.998", "--eval-every", "1")
+    code, kk = torchrun("K", WORK / "k.jsonl", *small, "--save-dir", str(WORK / "ckpt_k"), "--save-at", "3")
+    sk, ek = {r["step"]: r for r in by(kk, "step")}, {r["step"]: r for r in by(kk, "eval")}
+    check(code == 0 and (by(kk, "end") or [{}])[-1].get("status") == "done" and sorted(ek) == list(range(9))
+          and ek[0]["qk_over_cap"] == n_w and at(ek[0]) == 0
+          and all(ek[s]["qk_over_cap"] == 0 and at(ek[s]) > 0 for s in range(1, 9))
+          and sk[0]["ce"] == sa[0]["ce"] and any(sk[s]["ce"] != sa[s]["ce"] for s in range(1, 8)),
+          f"K: a cap below the weights (√0.998 = 0.999) acts after every step: before the first one all {n_w} are "
+          f"above it; after each one none is, and {at(ek[1])} sit at it after the first and {at(ek[8])} after the "
+          f"last; from step 1 on the run is no longer A's")
+    code, kr = torchrun("KR", WORK / "kr.jsonl", *small, "--resume", str(WORK / "ckpt_k" / "step_000003"))
+    skr, ekr = {r["step"]: r for r in by(kr, "step")}, {r["step"]: r for r in by(kr, "eval")}
+    rkr = (by(kr, "resume") or [{}])[0]
+    check(code == 0 and sorted(skr) == [3, 4, 5, 6, 7] and all(same(sk[s], skr[s], keys) for s in skr)
+          and sorted(ekr) == list(range(3, 9))
+          and all(ekr[s]["val_bpb"] == ek[s]["val_bpb"] and same(ekr[s], ek[s], qkw + qkc) for s in ekr)
+          and rkr.get("state_exact") and "qk_gain_cap" not in rkr.get("changed_args", {"qk_gain_cap": 0})
+          and rkr.get("new_args") == {},
+          "KR: K's step-3 checkpoint resumed with the same cap: its steps 3–7, evaluations and weights, bit for bit")
+    code, ka = torchrun("KA", WORK / "ka.jsonl", "--qk-gain-cap", "12.5", "--resume",
+                        str(WORK / "ckpt_a" / "step_000003"))
+    ska, eka = {r["step"]: r for r in by(ka, "step")}, {r["step"]: r for r in by(ka, "eval")}
+    rka = (by(ka, "resume") or [{}])[0]
+    check(code == 0 and sorted(ska) == [3, 4, 5, 6, 7] and all(same(sa[s], ska[s], keys) for s in ska)
+          and all(eka[s]["val_bpb"] == ea[s]["val_bpb"] and same(eka[s], ea[s], qkw + qkc) for s in (4, 5, 8))
+          and rka.get("changed_args", {}).get("qk_gain_cap") == [0.0, 12.5] and rka.get("new_args") == {},
+          "KA: A's step-3 checkpoint resumed with the trunk's G 12.5 (cap ±3.5355), as it enters the trunk: weights "
+          "near 1 never reach it, so A's steps and evaluations bit for bit, and the resume logs the change")
+    code, ks = torchrun("KS", WORK / "ks.jsonl", "--qk-gain-cap", "0.81", "--resume",
+                        str(WORK / "ckpt_a" / "step_000003"), "--spike-min-history", "0", "--spike-sigma", "-100",
+                        "--eval-every", "1")
+    sks, eks = {r["step"]: r for r in by(ks, "step")}, {r["step"]: r for r in by(ks, "eval")}
+    check(code == 0 and (by(ks, "end") or [{}])[-1].get("status") == "stopped_spikes" and sorted(sks) == [3, 4, 5]
+          and all(r["skipped_spike"] and r["grad_norm"] is None for r in sks.values()) and sorted(eks) == [3, 4, 5]
+          and eks[3]["qk_over_cap"] > 0 and same(eks[3], eb[3], qkw)
+          and all(same(eks[s], eks[3], qkw + qkc) for s in (4, 5)),
+          f"KS: steps skipped as loss spikes do not clamp: under a cap of 0.9, {eks.get(3, {}).get('qk_over_cap')} "
+          f"weights of A's step 3 stay above it, as they were, through 2 skipped steps")
+    code, ki = torchrun("KI", WORK / "ki.jsonl", "--qk-gain-cap", "0.81", "--output-z", "inf")
+    ski, eki = {r["step"]: r for r in by(ki, "step")}, {r["step"]: r for r in by(ki, "eval")}
+    check(code == 0 and sorted(ski) == list(range(8))
+          and all(r["skipped_inf"] and r["grad_norm"] is None for r in ski.values()) and sorted(eki) == [0, 4, 5, 8]
+          and eki[0]["qk_over_cap"] == n_w and all(same(eki[s], eki[0], qkw + qkc) for s in eki),
+          f"KI: steps skipped for a non-finite gradient (--output-z inf: all of them) do not clamp: under a cap of "
+          f"0.9 the {n_w} weights stay at 1, above it")
     check(all(r["bias_ranks_equal"] and 0 < r["bias_step_max"] < 2 * r["lam"] for r in sa.values()),
           "A: both processes hold the same bias after every step, and SMEBU never moves it by 2λ or more (λ from "
           "its clamp, and as much again from the re-centring)")
@@ -632,14 +852,19 @@ def main():
     test_reader(WORK)
     test_optimizer()
     test_trunk_model()
+    test_qk_norm_weights()
     test_samples_forward()
     test_sampling()
     test_public_paths()
     test_balancer()
+    test_qk_cap_fsdp()
     test_training()
     print("PASS" if not FAILS else f"FAIL: {len(FAILS)} checks", flush=True)
     sys.exit(1 if FAILS else 0)
 
 
 if __name__ == "__main__":
-    main()
+    if sys.argv[1:2] == ["--qk-cap-worker"]:      # W, inside torchrun
+        qk_cap_worker(Path(sys.argv[2]))
+    else:
+        main()
```

## 7. Los resultados

**La suite completa da PASS con 106 comprobaciones,** las 86 de antes y 20 nuevas. Estas son las de la P44:

```
P44: the weights the cap clamps
  ok    the trunk's model: the cap takes its 52 q_norm and k_norm weights (26 layers × 2), the same by name and through each layer, and none of its other 105 RMSNorm weights
  ok    the tiny model gives its 8; the run stops instead when the config has one layer more, a q_norm is renamed, a layer's q_norm and k_norm share their weight, or one is in BF16: {'more_layers': 'RuntimeError', 'renamed': 'AttributeError', 'tied': 'RuntimeError', 'bf16': 'RuntimeError'}
P44's clamp under FSDP2 (2 processes)
  ok    W runs: the 8 q_norm and k_norm weights of the tiny model, cap ±3.5355339
  ok    W: each process holds a shard of its own, FP32, half of each weight
  ok    W: each clamps its shard alone (with any communication inside, process 0 would have waited for 1)
  ok    W: in place: the same storage the optimizer steps
  ok    W: −4.0 becomes −√12.5 in FP32
  ok    W: 4.0 becomes √12.5
  ok    W: the nearest FP32 above the cap becomes the cap
  ok    W: a weight at −√12.5 stays
  ok    W: a weight within the cap keeps every bit
  ok    W: every weight ends as the clamp wants
  ok    W: the next forward computes with the clamped weights (FSDP2 gathers them)
  ok    every evaluation logs the q_norm and k_norm weights per layer (P44): at step 0 all are 1, and so is the tight gain; with the cap off, no weight is at it or above it
  ok    K0: a cap far above the weights (G 1e6) changes nothing: A's steps, evaluations and weights, bit for bit
  ok    K: a cap below the weights (√0.998 = 0.999) acts after every step: before the first one all 256 are above it; after each one none is, and 256 sit at it after the first and 66 after the last; from step 1 on the run is no longer A's
  ok    KR: K's step-3 checkpoint resumed with the same cap: its steps 3–7, evaluations and weights, bit for bit
  ok    KA: A's step-3 checkpoint resumed with the trunk's G 12.5 (cap ±3.5355), as it enters the trunk: weights near 1 never reach it, so A's steps and evaluations bit for bit, and the resume logs the change
  ok    KS: steps skipped as loss spikes do not clamp: under a cap of 0.9, 256 weights of A's step 3 stay above it, as they were, through 2 skipped steps
  ok    KI: steps skipped for a non-finite gradient (--output-z inf: all of them) do not clamp: under a cap of 0.9 the 256 weights stay at 1, above it
```

**La entrada al tronco,** entre versiones: un checkpoint escrito por el código que corre hoy el tronco, sin la P44, se reanudó con el código nuevo y G 12.5 (`<old>` y `<new>` son las dos copias del repo):

```
exit codes [0, 0] [0, 0]
old code steps [0, 1, 2, 3, 4, 5, 6, 7] | new code steps [3, 4, 5, 6, 7]
resume: state_exact True | changed_args {'config': ['<old>\\configs\\tiny_afmoe.json', '<new>\\configs\\tiny_afmoe.json'], 'save_at': [[3], []]} | new_args {'qk_gain_cap': 12.5} | first batch identical True
steps 3-7 equal on 12 fields: True
evaluations equal (val_bpb, router_lse and qk_gain_max) at [4, 5, 8] : True
new code at step 8: |w| up to 1.002985 in q and 1.002985 in k; tight gain up to 1.00598 | at the cap: 0 | above it: 0
```
