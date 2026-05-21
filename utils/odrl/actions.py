"""
ODRL Actions - Vocabulario cerrado de acciones.

Define las acciones que pueden aparecer en:
- permissions[].action: Qué está permitido hacer
- prohibitions[].action: Qué está prohibido hacer
- duties[].action: Qué debe hacer el consumidor (attribute, delete, notify)
- transformations[].action: Qué transformar antes de entregar (anonymize, aggregate)

Estas acciones aparecen en los catálogos JSON:
    "odrl_policy": {
        "permission": [{"action": "read", ...}],
        "prohibition": [{"action": "sell"}]
    }

El PolicyEvaluator usa estas acciones para tomar decisiones de acceso.
"""

from enum import Enum


class Action(str, Enum):
    """
    Acciones ODRL + extensiones para espacios de datos.
    
    Hereda de str para que Action.READ == "read" sea True (útil para JSON).
    
    Categorías:
    - Uso básico: read, use, query, visualize
    - Derivación: derive, aggregate, anonymize, transform
    - Distribución: distribute, sell, share
    - Obligaciones: attribute, delete, notify, compensate
    """
    
    # ─── Uso Básico ─────────────────────────────────────────────
    USE = "use"
    READ = "read"
    PRESENT = "present"
    PLAY = "play"
    DISPLAY = "display"
    EXECUTE = "execute"
    STREAM = "stream"
    
    # ─── Derivación ─────────────────────────────────────────────
    DERIVE = "derive"
    MODIFY = "modify"
    EXTRACT = "extract"
    AGGREGATE = "aggregate"
    ANONYMIZE = "anonymize"
    PSEUDONYMIZE = "pseudonymize"
    TRANSFORM = "transform"
    TRANSLATE = "translate"
    ANNOTATE = "annotate"
    
    # ─── Distribución ───────────────────────────────────────────
    DISTRIBUTE = "distribute"
    GIVE = "give"
    SELL = "sell"
    LEASE = "lease"
    LEND = "lend"
    SHARE = "share"
    SHARE_ALIKE = "shareAlike"
    
    # ─── Reproducción ───────────────────────────────────────────
    REPRODUCE = "reproduce"
    COPY = "copy"
    PRINT = "print"
    SYNCHRONIZE = "synchronize"
    
    # ─── Gestión ────────────────────────────────────────────────
    DELETE = "delete"
    ARCHIVE = "archive"
    MOVE = "move"
    INSTALL = "install"
    UNINSTALL = "uninstall"
    
    # ─── Atribución e Información ───────────────────────────────
    ATTRIBUTE = "attribute"
    INFORM = "inform"
    NOTIFY = "notify"
    REVIEW_POLICY = "reviewPolicy"
    OBTAIN_CONSENT = "obtainConsent"
    ENSURE_EXCLUSIVITY = "ensureExclusivity"
    INCLUDE = "include"
    
    # ─── Comercial ──────────────────────────────────────────────
    COMPENSATE = "compensate"
    COMMERCIALIZE = "commercialize"
    
    # ─── Extensiones INFERIA (Data Spaces) ──────────────────────
    QUERY = "query"                 # Consultar datos
    VISUALIZE = "visualize"         # Visualizar resultados
    TRAIN_MODEL = "trainModel"      # Entrenar modelo ML
    INFER = "infer"                 # Usar para inferencia
    JOIN = "join"                   # Combinar con otros datasets
    EXPORT = "export"               # Exportar fuera del espacio
    
    # ─── Prohibiciones específicas de datos sensibles ───────────
    RE_IDENTIFY = "re_identify"             # Intentar re-identificar datos anonimizados
    REVEAL_EXACT_LOCATION = "reveal_exact_location"  # Revelar ubicación exacta (biodiversidad)
    
    @classmethod
    def from_string(cls, value: str) -> "Action":
        """Convierte string a Action, case-insensitive."""
        value_lower = value.lower().replace("-", "_").replace(" ", "_")
        for action in cls:
            if action.value.lower() == value_lower:
                return action
        # Fallback a USE si no se reconoce
        return cls.USE
    
    def is_read_only(self) -> bool:
        """Indica si la acción es solo lectura (no modifica datos)."""
        return self in {
            Action.READ, Action.USE, Action.PRESENT, Action.PLAY,
            Action.DISPLAY, Action.STREAM, Action.QUERY, Action.VISUALIZE
        }
    
    def requires_attribution(self) -> bool:
        """Indica si la acción típicamente requiere atribución."""
        return self in {
            Action.DISTRIBUTE, Action.SHARE, Action.REPRODUCE,
            Action.DERIVE, Action.COMMERCIALIZE, Action.EXPORT
        }
    
    def is_destructive(self) -> bool:
        """Indica si la acción puede eliminar o modificar datos originales."""
        return self in {
            Action.DELETE, Action.MODIFY, Action.MOVE
        }

