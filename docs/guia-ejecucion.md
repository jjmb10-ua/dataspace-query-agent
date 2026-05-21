# Guía de ejecución de los agentes interactivos

Para los requisitos previos (Python, uv, Ollama, modelos a descargar y
variables de entorno) consultar [`installation.md`](installation.md).
Esta guía cubre solo el uso interactivo de los dos agentes desde la
terminal. Para reproducir los benchmarks del capítulo 8 ver
[`running-benchmarks.md`](running-benchmarks.md).

---

## Agente 1: `catalog_agent.py` — Generación de catálogos JSON-LD

Este agente toma un dataset crudo y genera un catálogo de metadatos complejo (DCAT / ODRL) usando el LLM.

### Modo fichero individual (con revision interactiva)

```bash
uv run python catalog_agent.py <ruta_fichero> [dataset_id]
```

**Argumentos:**

| Argumento | Requerido | Descripción |
|---|---|---|
| `<ruta_fichero>` | Sí | Ruta al CSV a catalogar |
| `[dataset_id]` | No | ID personalizado. Si se omite, genera `dataset-<uuid8>` |

**Ejemplo:**

```bash
uv run python catalog_agent.py datasets/raw-data/m3-registrados_facturados-tll_2024-solo-alicante.csv mi-dataset-2024
```

El agente muestra los metadatos generados y pide revisión:
- Escribir `ok` para aprobar.
- Escribir feedback para que el LLM regenere (máximo 3 iteraciones).

**Salida:** `schemas/catalogs/{dataset_id}_v1.json`

### Modo batch (todos los ficheros de un directorio)

```bash
# Sin revisión (auto-approve):
uv run python catalog_agent.py --batch

# Con revisión interactiva y definición ODRL:
uv run python catalog_agent.py --batch --with-review
```

**Argumentos:**

| Argumento | Descripción |
|---|---|
| `--batch` | Activa modo batch. Procesa todos los ficheros en `datasets/raw-data/`. |
| `--with-review` | Habilita revisión humana para cada fichero (solo con `--batch`). |

El modo batch usa una caché SHA-256 (`schemas/.dataset_hash_cache.json`).
Solo procesa ficheros nuevos o modificados desde la última ejecución.

**Salida:** `schemas/catalogs/{dataset_id}_v1.json`

---

## Agente 2: `extract_agent.py` — Extracción Modular ODRL

Este agente ha sido rediseñado como un grafo conversacional interactivo. Carga los catálogos, analiza la query, evalúa restricciones ODRL y extrae los datos pidiendo conformidades.

### Ejecución

```bash
uv run python extract_agent.py
```

No acepta argumentos por CLI. Los catálogos JSON-LD generados se cargan automáticamente desde `schemas/catalogs/*.json`.

**Requisito indispensable:** Haber ejecutado previamente `catalog_agent.py` para que existan catálogos válidos.

### Uso interactivo - Ejemplo de Negociación ODRL

```
=== Agente de Consultas Multi-Catálogo ===
Este agente refina consultas sobre MÚLTIPLES catálogos y ejecuta queries SQL complejas.

>>> Tú: Dame los nombres y promedios de consumo de 2024
>>> Agente: ⚠️ Tu consulta está sujeta a restricciones de acceso o reglas de formato:
    📊 Catálogo Consumo 2024:
      • Solo puedes acceder a promedios de los datos, no a datos individuales
      • Debes citar la fuente de los datos
    Opciones:
    1 Aceptar las restricciones (reformularé tu consulta automáticamente)
    2 Reformular tu consulta teniendo en cuenta estas restricciones
    
    ¿Qué prefieres?
>>> Tú: 1
>>> Agente: Entendido. Voy a realizar la siguiente consulta:
    🎯 Fenómeno: Consumo
    📊 Medidas: avg de consumo
    🔢 Agrupar por: Nombres (cat)
    🔍 Filtros: year = 2024
    📋 Tipo: aggregated

    ¿Procedo con la extracción? (sí/no)
>>> Tú: sí
>>> Agente: He extraído los datos solicitados...
```

**Flujo de la conversación:**

1. Introduces tu petición analítica en lenguaje natural.
2. El **Agente** la mapea semánticamente, valora si las columnas existen y extrae un modelo independiente (`ADaSIntent`).
3. Si los datos no están disponibles o hay ambigüedades, el flujo se detiene para **Clarificación**.
4. Se ejecutan las **Políticas ODRL**. Si debes agregar u omitir columnas, se inicia una **Negociación**.
5. Tras tu revisión, pasa al **Subgrafo de Table-QA** que genera la query SQL y simula la ejecución (la conexión a base de datos real está pendiente de implementar).
6. Recibes un "Dashboard" con métricas cruzadas y preview de datos.

---

## Orden de ejecución recomendado

```
1. Arrancar Ollama:          ollama serve
2. Generar catálogos:        uv run python catalog_agent.py --batch
3. Consultar datos:          uv run python extract_agent.py
```

## Logs

Todos los logs se guardan en `utils/logs/run_YYYYMMDD_HHMMSS.log` con nivel DEBUG.
