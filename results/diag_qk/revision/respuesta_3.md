Visto bueno a la P44: no encontré ningún bug bloqueante en el diff ni en la receta. La estructura, las validaciones de arranque y las pruebas (sobre todo W) están muy sólidas.

Aquí van las respuestas a tus 6 puntos y 2 ajustes pequeños sugeridos antes de meterla en el turno 53:

1. to_local(), almacenamiento y dcp.load:
   - Sí: en FSDP2, `w.to_local()` devuelve una vista sobre el mismo almacenamiento FP32 del shard que AdamW actualiza en sitio y que `unshard()` (all_gather) lee en el siguiente forward. Y `dcp.load` copia en sitio sin reemplazar el objeto `Parameter`.
   - Los únicos casos en que `self.qk_pairs` quedaría viejo serían un `load_state_dict(..., assign=True)`, volver a llamar `fully_shard` o reemplazar `q_norm.weight = nn.Parameter(...)` después de `Trainer.__init__`. Nada de eso ocurre aquí.
   - Ojo de contexto GPU vs CPU: `W` corre con `MixedPrecisionPolicy(param_dtype=torch.float32)`, mientras que la T4 usa `param_dtype=torch.float16`. En FSDP2 el shard maestro igual permanece en FP32 (el cast a FP16 ocurre sobre la copia reunida), así que debería comportarse igual; basta confirmarlo en el primer `[eval]` del turno 53 en la T4. (Y si alguna vez se usara `reshard_after_forward=False`, FSDP2 igual libera/invalida la copia FP16 tras backward antes del siguiente forward.)

2. Ubicación en el paso:
   - Correcta: después de `clip_grad_norm_`, `muon.step()` y `adamw.step()`, dentro de la rama sin overflow ni pico de pérdida, y antes de `scaler.update`, `zero_grad` y el balanceador. Como corre en el mismo stream CUDA que `adamw.step()`, no hay condición de carrera.

3. Redondeo de √12.5 a FP32:
   - Exacto y a favor nuestro: `math.sqrt(12.5)` = 3.53553390593..., y en IEEE 754 FP32 redondea hacia abajo a 3.535533905029296875 (14,829,104 × 2⁻²²). Así que `8 × cap32²` es estrictamente `< 100.0` (~99.99999995).
   - `clamp_(-cap, cap)` redondea el `float` de Python al mismo valor FP32 que `torch.tensor(cap, dtype=torch.float32)`, como ya comprobó `W`.
   - Matiz menor (no es bug): si un peso llegara a `NaN`, `clamp_` lo deja en `NaN` (lo cual es deseable) y `x > cap` / `x == cap` devuelven False, pero igual saltaría en `qk_q_max` / `val_bpb`.

4. Exactitud de la ganancia ajustada (`qk_gain_tight`):
   - Correcta para ambos casos (con `q_norm`/`k_norm` antes de RoPE y `rotate_half` emparejando `(i, i + 32)`). La cota `8 × tight` es exacta por Cauchy-Schwarz (y ligeramente conservadora por el `eps` de RMSNorm).
   - **Ajuste defensivo sugerido (líneas ~794 y ~814 de `train.py`):**
     1. Añadir `@torch.no_grad()` a `qk_norm_stats` para que no construya grafo de `AllGather` si algún día se llama fuera del `no_grad()` de `evaluate()`.
     2. Cambiar el `else:` por `elif kind == "full_attention": ... else: raise ValueError(f"unknown layer type: {kind}")`. Si un config futuro añade otro nombre de capa con RoPE, el `else:` silencioso usaría la fórmula NoPE, que puede subestimar la cota real de RoPE.

5. AdamW contra el tope:
   - Sin problemas. Con `betas = (0.9, 0.95)`, `m` y `v` son medias exponenciales acotadas de vida media corta (~7 y ~14 pasos). No divergen, y si el gradiente llega a invertirse de forma sostenida, el peso se despega en ~10–15 pasos. En el decaimiento WSD (`lr → 0`), queda clavado limpiamente.

6. Qué falta en las pruebas (pequeños extras, ninguno bloqueante):
   - En `test_training`: añadir una comprobación directa de que `KR` diverge de reanudar `ckpt_k/step_000003` con `--qk-gain-cap 0` (confirma explícitamente que `dcp.load` mantuvo el enlace vivo y el tope siguió actuando en los pasos 3–7).
   - Un test unitario de `qk_norm_stats()` con un vector asimétrico (p. ej. `q[0]=2, q[32]=1, k[0]=1, k[32]=2`) verificando que `sliding_attention` da `4.0` y `full_attention` da `2.0`.
   - En `W` (opcional): incluir `nextafter(-cap32, -inf)` para cubrir también el borde negativo simétrico.
   - Cosmético (no hace falta tocarlo ahora): `evaluate()` llama tanto a `qk_norm_stats()` como a `qk_gain_max()`, haciendo 52 `full_tensor()` redundantes (256 bytes cada uno, coste despreciable; y mantener `qk_gain_max` con 3 decimales preserva compatibilidad con logs anteriores).

Para entrar en el turno 53:
- Si metes el `@torch.no_grad()` + `elif kind == "full_attention"` (y si quieres el test de `KR` vs `cap=0` y el unitario de `tight`), queda lista.
- Guardar como hito aparte el checkpoint con el que termina el turno 52 antes de arrancar la 53 con el código nuevo.
- En el primer `[eval]` del turno 53 en la T4, confirmar que aparece la línea `[eval] qk: ... cap ±3.5355 (P44): 0 weights at it, 0 above` y que `qk_gain_tight` coincide con la curva esperada.
- Dejar pendiente la prueba corta de SDPA en la T4 antes de llegar al paso ~17,500.
