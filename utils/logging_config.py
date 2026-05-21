# logging_config.py
# Configuración centralizada de logging para el espacio de datos.
#
# USO:
#   from logging_config import get_logger
#   logger = get_logger(__name__)
#   logger.info("Mensaje")
#
# SALIDA EN CONSOLA:
#   2026-01-27 10:30:45 [refine_nodes:150] INFO: Mensaje
#
# ARCHIVO DE LOG:
#   logs/run_20260127_103045.log

import logging
import os
from datetime import datetime
from pathlib import Path


# ==========================================
# CONFIGURACIÓN
# ==========================================

LOG_LEVEL = logging.INFO  # Cambiar a DEBUG para depuración
LOG_DIR = Path(__file__).parent / "logs"
LOG_TO_FILE = True  # Desactivar para solo consola
LOG_TO_CONSOLE = True

# Formato del log
# Campos disponibles: %(name)s, %(levelname)s, %(message)s, %(filename)s, 
#                     %(lineno)d, %(funcName)s, %(asctime)s, %(module)s
LOG_FORMAT = "%(asctime)s [%(name)s:%(lineno)d] %(levelname)s: %(message)s"
LOG_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"


# ==========================================
# INICIALIZACIÓN
# ==========================================

_initialized = False
_log_file = None


def _init_logging():
    """Inicializa el sistema de logging (se llama automáticamente)."""
    global _initialized, _log_file
    
    if _initialized:
        return
    
    handlers = []
    
    # Handler de consola
    if LOG_TO_CONSOLE:
        console_handler = logging.StreamHandler()
        console_handler.setLevel(LOG_LEVEL)
        console_handler.setFormatter(logging.Formatter(LOG_FORMAT, LOG_DATE_FORMAT))
        handlers.append(console_handler)
    
    # Handler de archivo
    if LOG_TO_FILE:
        LOG_DIR.mkdir(exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        _log_file = LOG_DIR / f"run_{timestamp}.log"
        
        file_handler = logging.FileHandler(_log_file, encoding='utf-8')
        file_handler.setLevel(LOG_LEVEL) # Comprobar si queremos DEBUG siempre
        file_handler.setFormatter(logging.Formatter(LOG_FORMAT, LOG_DATE_FORMAT))
        handlers.append(file_handler)
    
    # Configurar root logger
    logging.basicConfig(
        level=LOG_LEVEL,
        handlers=handlers,
        format=LOG_FORMAT,
        datefmt=LOG_DATE_FORMAT
    )
    
    # Silenciar librerías externas ruidosas
    # Estas librerías generan MUCHO debug innecesario
    noisy_loggers = [
        "httpcore",
        "httpcore.connection", 
        "httpcore.http11",
        "httpx",
        "urllib3",
        "requests",
        "asyncio",
        "ollama",
    ]
    for logger_name in noisy_loggers:
        logging.getLogger(logger_name).setLevel(logging.WARNING)
    
    _initialized = True
    
    if _log_file:
        logging.getLogger(__name__).info(f"Log iniciado: {_log_file}")


def get_logger(name: str) -> logging.Logger:
    """
    Obtiene un logger configurado para el módulo.
    
    Args:
        name: Normalmente __name__ del módulo
    
    Returns:
        Logger configurado
    
    Ejemplo:
        from utils.logging_config import get_logger
        logger = get_logger(__name__)
        logger.info("Mensaje")
    """
    _init_logging()
    return logging.getLogger(name)


def get_log_file() -> Path:
    """Devuelve la ruta del archivo de log actual."""
    _init_logging()
    return _log_file


def set_console_level(level: int) -> None:
    """Cambia el nivel de logging del handler de consola sin tocar el fichero.

    Pensado para los benches: por defecto los lanza con INFO en consola
    (silencioso, sin dumps de contexto ni trazas DEBUG) pero el fichero
    ``logs/run_<timestamp>.log`` mantiene DEBUG completo para diagnóstico
    posterior. Si quieres ver DEBUG también por pantalla pasa --debug al
    CLI del bench.
    """
    _init_logging()
    root = logging.getLogger()
    for handler in root.handlers:
        if isinstance(handler, logging.StreamHandler) and not isinstance(handler, logging.FileHandler):
            handler.setLevel(level)


# ==========================================
# HELPERS ADICIONALES
# ==========================================

def log_separator(logger: logging.Logger, title: str = ""):
    """Añade un separador visual al log."""
    if title:
        logger.info(f"{'='*20} {title} {'='*20}")
    else:
        logger.info("="*50)


def log_dict(logger: logging.Logger, data: dict, title: str = ""):
    """Loggea un diccionario de forma legible."""
    if title:
        logger.debug(f"{title}:")
    for key, value in data.items():
        logger.debug(f"  {key}: {value}")
