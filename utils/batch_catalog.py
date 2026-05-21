"""Orquestador de catálogos en batch.

- Orquesta la ejecución del agente de generación de catálogos sobre varios
  datasets descubiertos en un directorio, usando una cache de hashes para
  saltarse los ficheros que no han cambiado.

Módulo de escaneo de datasets y de cache de hashes.

- Este módulo provee utilidades para descubrir datasets automáticamente en
  un directorio y emplea una cache SHA-256 para saltarse el procesamiento
  de ficheros que no han cambiado.
"""
from __future__ import annotations

import logging

from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command

import hashlib
import json
import logging
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# Se asegura que la raíz del proyecto esté en el path cuando este módulo vive en utils/
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from catalog_agent import build_graph, CatalogState
from utils.llm_factory import build_llm
from models.catalog import CatalogStatus

logger = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS = {".csv", ".xlsx", ".xls", ".json"}


def compute_file_hash(file_path: str, chunk_size: int = 65536) -> str:
    """Calcula el hash SHA-256 de un fichero leyendo por chunks.

    Args:
        file_path: ruta al fichero.
        chunk_size: tamaño de los chunks leídos a memoria (por defecto 64KB).

    Returns:
        Digest hexadecimal del hash SHA-256.
    """
    hasher = hashlib.sha256()
    with open(file_path, "rb") as f:
        while chunk := f.read(chunk_size):
            hasher.update(chunk)
    return hasher.hexdigest()


def scan_raw_data_dir(base_dir: str) -> List[str]:
    """Descubre recursivamente todos los ficheros de dataset soportados en el directorio base.

    Args:
        base_dir: directorio raíz desde el que se escanea.

    Returns:
        Lista de rutas absolutas a los datasets.
    """
    discovered_files = []
    base_path = Path(base_dir)

    if not base_path.exists() or not base_path.is_dir():
        logger.warning(f"Scan directory does not exist or is not a dir: {base_dir}")
        return discovered_files

    for root, dirs, files in os.walk(base_path):
        # Se saltan los directorios ocultos
        dirs[:] = [d for d in dirs if not d.startswith(".")]
        
        for file in files:
            if file.startswith("."):
                continue
                
            file_path = Path(root) / file
            if file_path.suffix.lower() in SUPPORTED_EXTENSIONS:
                discovered_files.append(str(file_path.absolute()))

    return discovered_files


class HashCache:
    """Gestiona una cache JSON persistente de hashes de ficheros de dataset."""

    def __init__(self, cache_file: str = "schemas/.dataset_hash_cache.json"):
        """Inicializa la cache de hashes."""
        self.cache_file = Path(cache_file)
        self.cache: Dict[str, Dict[str, str]] = {}
        self._load()

    def _load(self) -> None:
        """Carga la cache desde disco si existe."""
        if self.cache_file.exists():
            try:
                with open(self.cache_file, "r", encoding="utf-8") as f:
                    self.cache = json.load(f)
            except json.JSONDecodeError:
                logger.error(f"Failed to decode cache file at {self.cache_file}. Starting fresh.")
                self.cache = {}
        else:
            self.cache = {}

    def _save(self) -> None:
        """Guarda la cache en disco."""
        self.cache_file.parent.mkdir(parents=True, exist_ok=True)
        with open(self.cache_file, "w", encoding="utf-8") as f:
            json.dump(self.cache, f, indent=2, ensure_ascii=False)

    def is_changed(self, file_path: str, current_hash: str) -> bool:
        """Comprueba si un fichero ha cambiado comparando su hash.

        Args:
            file_path: ruta absoluta al fichero.
            current_hash: el SHA-256 recién calculado.

        Returns:
            True si el hash difiere o el fichero no está en cache (hay que procesar).
            False si el hash coincide con la cache (se salta el procesamiento).
        """
        # Se usa siempre forward slashes para que las claves sean cross-platform
        normalized_path = Path(file_path).as_posix()
        cached_entry = self.cache.get(normalized_path)

        if not cached_entry:
            return True

        return cached_entry.get("hash") != current_hash

    def update(self, file_path: str, file_hash: str, catalog_id: str) -> None:
        """Actualiza la cache tras una generación de catálogo exitosa.

        Args:
            file_path: ruta absoluta al fichero.
            file_hash: el SHA-256 calculado.
            catalog_id: ID del catálogo de dataset generado.
        """
        normalized_path = Path(file_path).as_posix()
        self.cache[normalized_path] = {
            "hash": file_hash,
            "catalog_id": catalog_id,
            "processed_at": datetime.now(timezone.utc).isoformat()
        }
        self._save()


def get_pending_datasets(base_dir: str, cache: HashCache) -> List[Tuple[str, str, str]]:
    """Determina qué datasets del directorio necesitan procesarse.

    Args:
        base_dir: directorio raíz a escanear.
        cache: instancia activa de HashCache.

    Returns:
        Lista de tuplas: (file_path_absoluta, file_hash, dataset_id_sugerido)
        para los ficheros nuevos o con hash cambiado.
    """
    pending = []
    all_files = scan_raw_data_dir(base_dir)

    for file_path in all_files:
        try:
            file_hash = compute_file_hash(file_path)
        except Exception as exc:
            logger.error(f"Failed to hash {file_path}: {exc}")
            continue

        if cache.is_changed(file_path, file_hash):
            normalized_path = Path(file_path).as_posix()
            
            # Se reutiliza el dataset ID existente si se trata de una actualización; si no, se genera uno
            existing_entry = cache.cache.get(normalized_path)
            if existing_entry and "catalog_id" in existing_entry:
                dataset_id = existing_entry["catalog_id"]
            else:
                # Se usa el nombre de fichero y un hash corto para un ID determinista predecible
                stem = Path(file_path).stem
                import re
                clean_name = re.sub(r'[^a-z0-9]', '-', stem.lower())
                clean_name = re.sub(r'-+', '-', clean_name).strip('-')
                dataset_id = f"{clean_name}-{file_hash[:8]}"

            pending.append((file_path, file_hash, dataset_id))

    return pending


def run_batch_catalog(
    base_dir: str,
    skip_review: bool = True,
    cache_file: str = "schemas/.dataset_hash_cache.json",
    model_id: Optional[str] = None,
) -> dict:
    """Ejecuta la generación de catálogos sobre todos los datasets pendientes de un directorio.

    Args:
        base_dir: directorio a escanear en busca de datasets (p.ej. 'datasets/raw-data/').
        skip_review: si es True, se salta el paso human-in-the-loop de revisión
                     (los grafos se autoaprueban y guardan inmediatamente).
        cache_file: ruta al fichero JSON de cache de hashes.
        model_id: identificador de eval/models.yaml (o tag Ollama directo) a
                  usar para los nodos basados en LLM. Con ``None`` se cae a
                  la variable AGENT_MODEL y después al baseline Llama 3.1.

    Returns:
        Un diccionario que resume los resultados del batch:
        {'total': int, 'processed': int, 'skipped': int, 'failed': int}
    """
    logger.info(f"Starting batch catalog over directory: {base_dir}")
    
    cache = HashCache(cache_file=cache_file)
    pending_datasets = get_pending_datasets(base_dir, cache)
    total_already_cached = len(cache.cache)  # snapshot antes del procesamiento

    if not pending_datasets:
        logger.info("No new or modified datasets found. Everything is up to date.")
        return {
            "total": len(cache.cache),
            "processed": 0,
            "skipped": len(cache.cache),
            "failed": 0,
        }

    logger.info(f"Found {len(pending_datasets)} datasets needing processing.")

    # ── Inicialización del LLM y del grafo ──
    # Se crea el grafo una sola vez
    graph = build_graph(skip_review=skip_review)

    # El checkpointer necesita llevar el estado
    memory = MemorySaver()
    compiled_graph = graph.compile(checkpointer=memory)

    llm = build_llm(model_id)

    processed_count = 0
    failed_count = 0

    # ── Bucle de procesamiento ──
    for idx, (file_path, file_hash, dataset_id) in enumerate(pending_datasets, start=1):
        logger.info(f"\n[{idx}/{len(pending_datasets)}] Processing '{file_path}' (ID: {dataset_id})")

        # Estado inicial
        initial_state: CatalogState = {
            "file_path": file_path,
            "dataset_id": dataset_id,
            "messages": [],
            "raw_columns": [],
            "row_count": 0,
            "sample_rows": [],
            "detected_format": "",
            "catalog": None,
            "catalog_status": "",
            "is_approved": False,
            "iterations": 0,
            "max_iterations": 3,
        }

        # Un thread por fichero
        thread_id = f"batch_{dataset_id}"
        config = {
            "configurable": {
                "thread_id": thread_id,
                "llm": llm,
            },
        }

        final_state = None
        try:
            # Se ejecuta el agente de forma síncrona sin streamear actualizaciones por consola
            logger.info("  Running LangGraph agent...")

            # Si skip_review es True, este bloque va de principio a fin de una vez.
            # Si skip_review es False, se ejecuta hasta el interrupt ('review').
            for chunk in compiled_graph.stream(initial_state, config=config, stream_mode="values"):
                final_state = chunk

            if not final_state:
                logger.error("  Agent returned empty state.")
                failed_count += 1
                continue

            # En modo interactivo, se comprueba si está en pausa
            if not skip_review:
                interrupts = compiled_graph.get_state(config).tasks
                if interrupts and any(t.interrupts for t in interrupts):
                    print(f"\n>>> [Interactive Mode] Requires review for {dataset_id}")
                    # En modo batch interactivo, se imprime el catálogo por consola
                    catalog = final_state.get("catalog", {})
                    print(f"Dataset: {file_path}")
                    print(f"Title: {catalog.get('dct:title', catalog.get('title', ''))}")
                    dist_count = len(catalog.get("dcat:distribution", []))
                    print(f"Distributions: {dist_count}")
                    user_input = input(">>> Approve? 'ok' to save, or type feedback: ")

                    # Se continúa la ejecución del grafo con el feedback del usuario
                    final_state = None
                    for chunk in compiled_graph.stream(Command(resume=user_input), config=config, stream_mode="values"):
                        final_state = chunk

            # ── Comprobación del resultado ──
            status = final_state.get("catalog_status", "")
            if status == CatalogStatus.COMPLETED or final_state.get("is_approved"):
                logger.info("  ✓ Successfully generated and saved catalog.")

                # Se recupera el ID guardado final del catálogo en el estado
                final_catalog = final_state.get("catalog", {})
                final_id = final_catalog.get("@id", dataset_id)

                # Se actualiza la cache de hashes
                cache.update(file_path, file_hash, final_id)
                processed_count += 1
            else:
                logger.warning(f"  ✗ Failed or rejected: {status}")
                failed_count += 1
                
        except Exception as exc:
            logger.error(f"  ✗ Unexpected error processing {dataset_id}: {exc}")
            failed_count += 1

    # ── Resumen ──
    return {
        "total": total_already_cached + len(pending_datasets),
        "processed": processed_count,
        "skipped": total_already_cached,
        "failed": failed_count,
    }
