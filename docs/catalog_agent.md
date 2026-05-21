# Catalog Agent (`catalog_agent.py`)

Genera catálogos de metadatos en formato JSON-LD (DCAT v3 + CBM + ODRL 2.2) a partir de ficheros tabulares en CSV. El proyecto se ha probado y evaluado exclusivamente sobre CSV; otros formatos no están en el alcance de esta versión.

## Modos de ejecución

### Individual con revisión interactiva

```bash
uv run python catalog_agent.py <ruta_fichero> [dataset_id]
```

Flujo completo con revisión HITL y definición de política ODRL:

```
START → load_and_inspect → generate_metadata → review (HITL)
                                   ↑                  │ feedback
                                   └──────────────────┘
                               review ok → collect_governance (HITL) → define_policy (HITL) → save_catalog → END
```

### Batch (headless)

```bash
uv run python catalog_agent.py --batch             # sin revisión
uv run python catalog_agent.py --batch --with-review  # con revisión por fichero
```

Flujo batch (sin `--with-review`):

```
START → load_and_inspect → generate_metadata → save_catalog → END
```

El modo batch usa caché SHA-256 en `schemas/.dataset_hash_cache.json`. Solo reprocesa ficheros nuevos o modificados.

## Nodos

### `load_and_inspect`
- Carga el fichero CSV con Pandas, con autodetección de separador (coma o punto y coma).
- Infiere el tipo de cada columna (`ColumnType`: numeric, text, date, boolean, etc.).
- Extrae estadísticas básicas: valores únicos, rango, ejemplos de muestra (máx. 3 por columna).
- Limita a `MAX_SAMPLE_ROWS = 100` filas para el análisis.

### `generate_metadata`
- Envía el esquema del fichero + estadísticas al LLM (llama3.1 vía Ollama).
- El LLM genera metadatos DCAT: título, descripción, tema, idioma, cobertura temporal.
- El LLM genera metadatos CBM por columna: descripción semántica, `measure_type`, `dimension_type`.
- El LLM responde con salida estructurada validada por Pydantic (`DataspaceCatalog`).
- Si el output del LLM no es parseable, reintenta automáticamente (hasta 3 veces).

### `review` (HITL — solo `--with-review`)
- Usa `interrupt()` para mostrar el catálogo generado al usuario.
- Acepta `ok` para continuar o texto libre como feedback.
- Si hay feedback, regresa a `generate_metadata` con las correcciones (bucle máx. 3 rondas).
- Al aprobar, enruta a `collect_governance`.

### `collect_governance` (HITL — solo interactivo)
- Recopila información de gobernanza en múltiples rondas conversacionales: sensibilidad, licencia, restricciones de uso, roles permitidos.
- Usa `interrupt()` en cada ronda hasta tener suficiente información.

### `define_policy` (HITL — solo interactivo)
- Presenta al usuario los patrones de política predefinidos de `POLICY_PATTERNS`:
  `open-data`, `confidential`, `research-only`, `academic`, `commercial`, `attribution`
- El usuario puede elegir un patrón base o definir reglas personalizadas.
- Usa `interrupt()` para recoger la selección.
- Construye la política ODRL final con `build_policy_from_spec()`.

### `save_catalog`
- Serializa el `DataspaceCatalog` con `to_dataspace_jsonld()`.
- Escribe el fichero JSON-LD en `schemas/catalogs/{dataset_id}_v1.json`.

## Modelos de datos clave

- `DataspaceCatalog` (`models/catalog.py`): modelo raíz del catálogo JSON-LD.
- `CbmField`: metadatos de una columna (nombre, descripción, tipo, ejemplos, `measure_type`, `dimension_type`).
- `DcatDistribution`: distribución del dataset (URL, formato, tamaño).
- `ODRLPolicy` (`utils/odrl/policy.py`): política de acceso con `Permission`, `Prohibition`, `Duty`.

## Salida

`schemas/catalogs/{dataset_id}_v1.json` — documento JSON-LD válido, compatible con DCAT v3, Dublin Core Terms, CBM y ODRL 2.2.
