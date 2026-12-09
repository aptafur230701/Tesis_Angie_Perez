# Estudio de exploración (20 nodos): plan de implementación

**Goal:** registrar cómo explora el agente y correr 3 configuraciones de entropía a 20 nodos, 2 a la vez y luego 1.

**Architecture:** las medidas nuevas se calculan después del rollout (no se toca el rollout normal ni el de CUDA
graphs). Un script aparte reparte las corridas entre las GPUs visibles, cada una como un `main.py` con su `BRAZO`.

**Spec:** [../specs/2026-12-09-estudio-exploracion-design.md](../specs/2026-12-09-estudio-exploracion-design.md)

## Global Constraints

- Sin las variables de entorno nuevas, el entrenamiento es el de siempre. Nada queda configurado para Kaggle.
- Toda corrida lleva `BRAZO` (sin él, `main.py` borra resultados).
- No commitear sin que se pida. No lanzar entrenamientos largos.

## Review Focus

- Medir no debe consumir números aleatorios ni mover pesos.
- Dos procesos en paralelo no deben escribir la tabla de B3 ni el caché de baselines: se calculan antes.
- Una corrida que falla no debe frenar a las otras ni producir figuras incompletas sin aviso.

## Tareas

- [ ] **1. Registro.** `registro_exploracion.py`: `medir_exploracion(agent, tr, amp=None) -> dict`,
  `guardar_registro(output_dir, training_log) -> str | None`. Enganche en `am_training.py` y `main.py`.
  `config.py`: `REGISTRO_EXPLORACION` y variables de entorno para los coeficientes de entropía (mismos defaults).
- [ ] **2. Lanzador.** `correr_exploracion.py`: `entorno_corrida(brazo, gpu, base) -> dict`,
  `correr_en_gpus(nombres, gpus, ejecutar) -> dict`. Primero `SOLO_BASELINES=1`, después las corridas.
- [ ] **3. Figuras.** `figuras_exploracion.py`: dos figuras y `tabla_margen.csv`. Corrección de la escala en
  `evaluation.plot_ppo_diagnostics`.

Tests: `tests/test_exploracion.py`, escritos antes de cada pieza. Correr: `python -m pytest tests/test_exploracion.py --todos`.
