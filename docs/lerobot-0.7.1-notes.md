# lerobot 0.7.1: lo que Mix necesita (verificado en el código)

- **Fuente:** wheel `lerobot-0.7.1-py3-none-any.whl` de PyPI, descargado el 2026-12-20 con `pip download lerobot==0.7.1 --no-deps` y leído con `grep`. Las rutas son relativas al paquete `lerobot/`.
- **Alcance:** §1–6, lectura del código. §7, ejecución real en local el 2026-12-20 (Actions está bloqueado por facturación; no se paga).

## 1. `lerobot-train` no entrena con varios datasets

- `datasets/factory.py:206`: si `cfg.dataset.repo_id` no es `str`, `raise NotImplementedError("The MultiLeRobotDataset isn't supported for now.")`. El código de `MultiLeRobotDataset` que sigue es inalcanzable.
- `configs/train.py:365-366`: `validate()` ya lo corta antes: `if isinstance(self.dataset.repo_id, list): raise NotImplementedError("LeRobotMultiDataset is not currently implemented.")`.
- `configs/default.py:33` dice en un comentario «You may provide a list of datasets here»; el tipo real es `repo_id: str` (`configs/default.py:37`). El comentario está desfasado.
- **Consecuencia:** Mix = fusionar en un único repo y entrenar con ese repo.

## 2. `rename_map` es un único mapa global

- `configs/train.py:220`: `rename_map: dict[str, str] = field(default_factory=dict)` en `TrainPipelineConfig`. Uno por corrida, no por dataset.
- Se usa en `datasets/factory.py:76` (`policy_key = (rename_map or {}).get(key, key)`) y en `factory.py:144` y `:269` para `resolve_delta_timestamps`.
- `configs/train.py:343`: `rename_map` sin checkpoint preentrenado → `ValueError`.
- **Consecuencia:** no sirve para armonizar datasets con claves distintas. Mix solo fusiona datasets con features idénticas.

## 3. `lerobot-edit-dataset` (console script → `scripts/lerobot_edit_dataset.py:main`)

Flags de primer nivel, `EditDatasetConfig` (`scripts/lerobot_edit_dataset.py:356-368`): `--repo_id`, `--root`, `--new_repo_id`, `--new_root`, `--push_to_hub` (por defecto `False`, `:368`), `--operation.type`.

### merge
- `MergeConfig` (`:292-299`): `--operation.repo_ids`, `--operation.roots`, `--operation.concatenate_videos`, `--operation.concatenate_data`.
- Ejemplo del propio docstring (`:78-81`): `--new_repo_id lerobot/pusht_merged --operation.type merge --operation.repo_ids "['lerobot/pusht_train', 'lerobot/pusht_val']"`.
- `handle_merge` (`:505-548`): `--new_repo_id` obligatorio (`:428-432`); `--repo_id`/`--root` se ignoran; carga cada fuente con `LeRobotDataset(repo_id)` (`:527`, **descarga completa**, vídeos incluidos); escribe en `$HF_LEROBOT_HOME/<new_repo_id>` (`:530`); sube solo con `--push_to_hub true` (`:546-548`).
- Compatibilidad exigida: `datasets/aggregate.py:123-157` (`validate_all_metadata`): mismo `fps`, mismo `robot_type` y `features_equal_for_merge` (`datasets/feature_utils.py:143`): mismo conjunto de claves y, por clave, mismo `dtype` y mismo dict normalizado (forma, `names`, `info` salvo parámetros de codificación de vídeo). Si no, `ValueError`.

### modify_tasks (reescritura de tareas): **existe**
- `ModifyTasksConfig` (`:308-314`): `--operation.new_task`, `--operation.episode_tasks` (dict), `--operation.task_replacements` (dict texto→texto).
- Ejemplo del docstring (`:131-134`): `--operation.type modify_tasks --operation.task_replacements '{"Pick up the red cube": "Lift the red cube"}'`.
- `handle_modify_tasks` (`:587-634`): **in situ**; ignora `--new_repo_id`/`--new_root` (`:600-602`); necesita `--repo_id`; con `--push_to_hub` sube a ese mismo `repo_id` (`:632-634`).
- **Consecuencia para el orden:** no se puede reescribir un dataset ajeno y subirlo. Se fusiona primero en `<user>/<mix>` sin subir, se reescriben las tareas del repo fusionado (local) y se sube entonces. `LeRobotDataset` usa la copia local si existe (`datasets/lerobot_dataset.py:367`, descarga solo si `try_load()` falla).

## 4. Formato del dataset

- `datasets/dataset_metadata.py:66`: `CODEBASE_VERSION = "v3.0"`.
- `datasets/dataset_metadata.py:230` → `datasets/utils.py:419-420`: versión mayor menor que la del código → `BackwardCompatibilityError`. Un dataset v2.1 no carga en 0.7.1.
- Mensaje (`datasets/utils.py:36-43`): convertir con `python -m lerobot.scripts.convert_dataset_v21_to_v30 --repo-id=<repo>` (el script está en el wheel: `scripts/convert_dataset_v21_to_v30.py`).

## 5. `lerobot-train` (console script → `scripts/lerobot_train.py:main`)

- `--dataset.repo_id`: `configs/default.py:37`.
- `--policy.path`: `configs/parser.py:45` (`PATH_KEY = "path"`), leído en `configs/train.py:245` y cargado en `:257-262`.
- `lerobot/smolvla_base` como `--policy.path` aparece en el docstring de `policies/smolvla/modeling_smolvla.py:32`. Que el repo exista en el Hub hoy: no comprobado aquí.
- `--policy.repo_id`: `configs/policies.py:76`. `push_to_hub` es `True` por defecto (`configs/policies.py:75`), y sin `repo_id` `validate()` lanza `ValueError("'repo_id' argument missing...")` (`configs/train.py:384-392`). Por eso la receta lo pasa siempre.
- `--output_dir` y `--job_name`: `configs/train.py:152-153`.

## 6. Carga de un dataset para el job de Actions

- `LeRobotDatasetMetadata(repo_id, root=None, revision=None, ...)`: `datasets/dataset_metadata.py:77-88`; exportado en `datasets/__init__.py:31`.
- `StreamingLeRobotDataset(repo_id, root, episodes, ..., shuffle, ..., prefetch_episodes, byte_budget_gb, ...)`: `datasets/streaming_dataset.py:212-237`; siempre en streaming (el parámetro `streaming` está obsoleto). Exportado en `datasets/__init__.py:90`.
- `LeRobotDataset(repo_id, root, episodes, ...)`: `datasets/lerobot_dataset.py:52-56`; con `episodes=[0]` descarga solo ese episodio.
- Extra necesario para leer datos: `lerobot[dataset]` (`datasets`, `pandas`, `pyarrow`, `av`, `torchcodec`; METADATA:49-57).

## 7. Ejecución real en local (2026-12-20)

- **Entorno.** Contenedor con 4 vCPU, 15 GB de RAM y sin GPU. Venv aparte con Python 3.12.3, `torch` 2.15.0+cpu, `torchcodec` 0.17.0 y `lerobot[dataset,training]==0.7.1`. Acceso anónimo al Hub, sin token. No se sube nada.
- **Carga** (`scripts/verify_loadable.py`, resultado en `data/loadable.json`): pasan 24 de 25 datasets, en 374 s en total.
  - 22 abren en streaming. En 2 el streaming falla con `IndexError: range object index out of range` y carga el plan B (`LeRobotDataset(episodes=[0])`).
  - Falla el único v2.1 (`gdut508/so100_test`): `BackwardCompatibilityError`, como predice §4.
- **Merge de 3** (RoboCensus los agrupa como compatibles): **rechazado** en 22 s con `ValueError: Same features is expected` (`aggregate.py:153`).
  - Coinciden en robot, fps, cámaras, dimensiones, nombres y dtypes.
  - La única diferencia: `observation.state` y `action` llevan una clave `"fps": 30` por feature en dos datasets y no en el tercero (`CursedRock17/so101_teleop_vials_rack_real`).
  - `features_equal_for_merge` compara el dict entero.
  - **Consecuencia:** la firma de RoboCensus es necesaria pero no suficiente. `mix.py` acepta ahora un `features_merge_key` opcional por registro (huella del dict de features normalizado) y agrupa por él si el harvest lo da.
- **Merge de 2** (los que tienen el mismo dict): **OK** en 7 s. Da 17 episodios y 3.092 fotogramas (7 + 10 y 1.072 + 2.020). Se reabre con `LeRobotDataset`.
- **`modify_tasks`** con `task_replacements` sobre el repo fusionado en local: **OK**.
- **`lerobot-train`** sobre el repo fusionado (`--policy.type=act`, 2 pasos, CPU):
  - Primer intento: `ImportError: 'accelerate' is required`, porque hace falta el extra `[training]`, no basta `[dataset]`.
  - Con el extra: **OK** en 24 s. Es una prueba de humo, no un resultado de entrenamiento.
- Comandos exactos y salidas: `data/mix-proof.json`.

## 8. Lo que `robocensus check` imprime (verificado el 2026-12-20; wheel de PyPI, sha256 `5ec1db64…f550`)

- **No hay operación de renombrado.** `lerobot-edit-dataset` registra solo `delete_episodes`, `split`, `merge`, `remove_feature`, `modify_tasks`, `convert_image_to_video`, `recompute_stats`, `reencode_videos` e `info` (`scripts/lerobot_edit_dataset.py:280-349`). `datasets/dataset_tools.py:330` (`modify_features`) añade o quita features; no renombra. `check` describe el renombrado y no imprime ningún comando.
- **Conversión v2.1 → v3.0.** `scripts/convert_dataset_v21_to_v30.py` es el único conversor del wheel. `--push-to-hub` vale `True` por defecto (`:578-583`); el docstring dice que sube a `main` y etiqueta `v3.0` (`:17-26`). Con `--push-to-hub=false` se queda en local. No hay conversor v2.0 → v2.1.
- **Tareas.** El arreglo es `modify_tasks` con `--operation.new_task` (`:308-314`, `:587-634`, docstring `:110-115`): in situ, y con `--push_to_hub true` sube al mismo `repo_id`. Necesita un dataset v3.
- **`lerobot-annotate` existe** (`lerobot-0.7.1.dist-info/entry_points.txt:2`, `scripts/lerobot_annotate.py:16-35`). Escribe las columnas `language_persistent` y `language_events` con un VLM; no cambia el texto de la tarea.
- **Stats.** `recompute_stats` (`:328-337`, `:696-757`) escribe `meta/stats.json` (`datasets/dataset_tools.py:1790`, `write_stats`). Copia o modifica una copia local del dataset: `check` lo nombra, sin comando completo.
- **Comparación del merge.** `features_equal_for_merge` (`datasets/feature_utils.py:143`) compara por clave el `dtype` y el dict normalizado; `validate_all_metadata` (`datasets/aggregate.py:123`) exige además el mismo `fps` y `robot_type`. `feature_hashes` del censo usa la misma normalización que `features_merge_key`, sin el nombre de la clave; por eso un renombrado de cámara se detecta exacto.

## 9. Lo que `robocensus fit` usa (lectura del código, 2026-12-20)

- **`--rename_map`** es un flag de primer nivel: `'{"<clave del dataset>": "<clave de la política>"}'` (`configs/train.py:220`; `configs/eval.py:43`; `rollout/configs.py:343`). Exige una política preentrenada (`configs/train.py:343-347`). Se aplica en `policies/factory.py:343-344` (docstring `:285-287`).
- **Entradas y salidas.** `make_policy` toma las features de salida del dataset (`policies/factory.py:346-347`) y conserva las de entrada del checkpoint (`:348-349`). Al afinar, las stats del dataset sustituyen a las del checkpoint (`scripts/lerobot_train.py:654-680`).
- **Cámara que falta.** smolvla la omite salvo con `--policy.empty_cameras=N`, que añade imágenes vacías enmascaradas (`policies/smolvla/modeling_smolvla.py:385-430`; `configuration_smolvla.py:49,127`). pi0, pi05 y pi0_fast rellenan siempre con una imagen enmascarada (`pi0/modeling_pi0.py:1009,1053`; `pi05/modeling_pi05.py:1370,1427`; `pi0_fast/modeling_pi0_fast.py:1006,1051`). groot no lo trata: `fit` lo da como bloqueo.
- **Relleno de dimensiones.** `max_state_dim` y `max_action_dim` valen 32 en smolvla, pi0, pi05 y pi0_fast (`configuration_*.py:41-58`) y 132 en groot (`configuration_groot.py:256,259`). Un dataset con dimensión ≤ ese tope se rellena al afinar.
- **Cuantiles.** pi05 normaliza estado y acción con `QUANTILES` (`pi05/configuration_pi05.py:92-96`). Sin `q01`/`q99` en las stats falla (`processor/normalize_processor.py:390-394`); el mensaje apunta a `augment_dataset_quantile_stats.py`. `fit` lo avisa y no lo comprueba.
- **ACT y diffusion** necesitan al menos una imagen o `environment_state` (`policies/act/configuration_act.py:164-166`).
- **Checkpoints base** (listado del Hub, 2026-12-20): `smolvla_base` trae ranuras `camera1..3` a 256x256 y ficheros de normalizador; `pi0_base` y `pi05_base` traen `base_0_rgb`, `left_wrist_0_rgb` y `right_wrist_0_rgb` a 224, estado y acción 32, sin ficheros de stats.
- **Ejemplos reales:** `data/fit-examples.json` (9 pares, lecturas anónimas del Hub). Rendimiento de la política: **not measured**.

## Lo que sigue sin verificar

- Que el harvest calcule `features_merge_key`. Mientras no lo haga, un grupo de RoboCensus puede fallar en `merge` (visto en §7).
- El job de Actions (`verify-mix.yml`) no ha corrido: Actions está bloqueado por facturación.
- La utilidad para entrenar de cualquier Mix: **not measured**.
- Que un checkpoint con veredicto `ready` de `robocensus fit` cargue y corra en lerobot: `fit` solo compara metadatos; no carga pesos ni ejecuta nada.
