# Instalación

Guía de puesta en marcha del proyecto en un equipo nuevo.

## Requisitos

| Componente | Versión mínima | Notas |
|---|---|---|
| Python | 3.12 | Probado con 3.13. |
| [uv](https://docs.astral.sh/uv/) | 0.4 | Gestor de paquetes y entornos virtuales. |
| [Ollama](https://ollama.com) | 0.13 | Servidor local de modelos. |
| GPU NVIDIA | opcional | Acelera la inferencia. Los benchmarks se probaron en GTX 1650 (4 GB VRAM) con CPU offload parcial; basta con CPU para reproducir los resultados, aunque la latencia se multiplica. |

## Pasos

### 1. Clonar el repositorio

```bash
git clone <url-del-repo>
cd langgraph
```

### 2. Crear el entorno y descargar las dependencias

```bash
uv sync
```

Esto crea `.venv/` y resuelve `pyproject.toml` con la versión exacta de
`uv.lock`. La primera ejecución descarga `torch` y `transformers` (de
`bert-score`), unos 2 GB en total.

### 3. Arrancar Ollama y descargar los modelos del registro

El registro de modelos del proyecto vive en `eval/models.yaml`. Por
defecto declara cuatro modelos locales que cubren tres familias y dos
órdenes de magnitud en parámetros:

```bash
ollama pull llama3.1         # Meta, 8B densos (alias :latest)
ollama pull llama3.2:3b      # Meta, 3B densos
ollama pull gemma4:e2b       # Google, ~2.3B activos (Edge)
ollama pull qwen3:8b         # Alibaba, 8B densos
```

Comprobación rápida de que el factory los resuelve correctamente:

```bash
uv run python -c "from utils.llm_factory import build_llm; \
  [build_llm(m).invoke('hola').content for m in ['llama3.1','llama3.2','gemma4','qwen3']]"
```

Si responde con cuatro saludos en menos de un minuto, el sistema está
operativo.

### 4. Configurar variables de entorno (opcional)

Copiar `.env.example` a `.env` y ajustar lo necesario:

```bash
cp .env.example .env
```

Las variables que el sistema reconoce:

| Variable | Por defecto | Descripción |
|---|---|---|
| `OLLAMA_BASE_URL` | `http://127.0.0.1:11434` | URL del servidor Ollama. |
| `AGENT_MODEL` | `llama3.2` | Modelo por defecto cuando no se pasa `--model`. |
| `LANGCHAIN_TRACING_V2` | (vacío) | Si `true`, LangChain envía cada invocación al LLM a LangSmith. |
| `LANGSMITH_API_KEY` | (vacío) | Clave de API de LangSmith (necesaria si el tracing está activo). |
| `LANGSMITH_PROJECT` | (vacío) | Nombre del proyecto en LangSmith donde se agrupan las trazas. |

El fichero `.env` real está en `.gitignore` y nunca se sube al
repositorio. Solo `.env.example` (la plantilla sin valores reales) está
versionado.

### 5. Verificar la instalación

Lanzar los dos benches deterministas (no necesitan modelo):

```bash
uv run python -m eval.runner --benchmarks odrl types --run-id _verify
```

Debe terminar con `odrl 30/30` y `types 50/50`. Si ambos benches pasan
al 100 %, la pila de evaluación está montada correctamente. El
directorio temporal `eval/results/_verify` se puede borrar.

## Problemas comunes

**`ollama` se ha quedado colgado durante un bench.**
Las peticiones HTTP del cliente se cortan a los 180 segundos
(`utils/llm_factory.py`). Si el servidor Ollama se reinicia mientras un
bench está corriendo, el cliente Python recibe un timeout y el bench
salta al siguiente caso. Si quieres parar manualmente el bench:

```powershell
Get-Process python -ErrorAction SilentlyContinue | Stop-Process -Force
```

**Errores de codificación en consola (`UnicodeEncodeError` con
`charmap`).**
Es Windows con `cp1252` activo. Solución: ejecutar siempre con
`PYTHONIOENCODING=utf-8`:

```bash
PYTHONIOENCODING=utf-8 uv run python -m eval.runner --list
```

O activar UTF-8 global con `chcp 65001` antes de la sesión.

**El bench DCAT v2 descarga `xlm-roberta-large` la primera vez.**
La descarga ocupa ~1.7 GB y se guarda en la caché de Hugging Face
(`~/.cache/huggingface/`). Las corridas posteriores reutilizan el modelo
cacheado.
