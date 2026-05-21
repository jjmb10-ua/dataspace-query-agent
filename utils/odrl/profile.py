"""
ODRL Profile - Plantillas de políticas predefinidas.

Este archivo contiene POLICY_PATTERNS: un diccionario de plantillas
para casos comunes (open_access, research_only, health_data, etc.).

USO:
====
    from schemas.odrl import DataSpaceProfile
    
    # Crear política desde plantilla
    policy = DataSpaceProfile.create_policy_from_pattern(
        "research_only",
        asset_id="health_001",
        provider="did:web:ministry.es"
    )

Útil para governance/policy_engine.py cuando necesita generar políticas
para datasets que no tienen una definida.
"""

from typing import Dict, List, Optional, Any
from .actions import Action
from .constraints import Constraint, Operator
from .policy import (
    ODRLPolicy, Permission, Prohibition, Duty,
    Transformation, PolicyType, Party
)


# ============================================================================
# PATRONES DE POLÍTICAS PREDEFINIDOS
# ============================================================================

POLICY_PATTERNS: Dict[str, Dict[str, Any]] = {
    
    "open_access": {
        "description": "Datos abiertos con atribución obligatoria (CC-BY)",
        "permissions": [
            {"action": "read", "duties": ["attribute"]},
            {"action": "query", "duties": ["attribute"]},
            {"action": "aggregate", "duties": ["attribute"]},
            {"action": "use", "duties": ["attribute"]},
            {"action": "derive", "duties": ["attribute", "shareAlike"]},
            {"action": "distribute", "duties": ["attribute"]}
        ],
        "prohibitions": ["sell"]
    },
    
    "research_only": {
        "description": "Solo para investigación académica",
        "permissions": [
            {
                "action": "read",
                "constraints": {"purpose": ["research", "academic", "scientific"]},
                "duties": ["attribute"]
            },
            {
                "action": "derive",
                "constraints": {"purpose": ["research"]},
                "duties": ["attribute"]
            }
        ],
        "prohibitions": ["sell", "commercialize", "distribute"]
    },
    
    "health_data": {
        "description": "Datos de salud con restricciones estrictas",
        "permissions": [
            {
                "action": "read",
                "constraints": {
                    "purpose": ["research", "public_health"],
                    "role": ["researcher", "health_authority"]
                },
                "transformations": [
                    {"action": "anonymize", "target": "patient_id"},
                    {"action": "aggregate", "target": "age", "params": {"bucket": 10}}
                ],
                "duties": ["attribute", "delete:P2Y"]
            }
        ],
        "prohibitions": ["sell", "distribute", "export"]
    },
    
    "eu_only": {
        "description": "Acceso restringido a Unión Europea",
        "permissions": [
            {
                "action": "use",
                "constraints": {"spatial": ["ES", "FR", "DE", "IT", "PT", "NL", "BE", "AT"]},
                "duties": ["attribute"]
            }
        ],
        "prohibitions": []
    },
    
    "time_limited": {
        "description": "Acceso temporal con borrado obligatorio",
        "permissions": [
            {
                "action": "read",
                "duties": ["delete:P30D", "attribute"]
            }
        ],
        "prohibitions": ["distribute", "copy"]
    },
    
    "commercial_license": {
        "description": "Licencia comercial con compensación",
        "permissions": [
            {
                "action": "use",
                "constraints": {"purpose": ["commercial"]},
                "duties": ["compensate", "attribute"]
            },
            {
                "action": "commercialize",
                "duties": ["compensate", "notify"]
            }
        ],
        "prohibitions": []
    },
    
    "government_data": {
        "description": "Datos gubernamentales con transparencia",
        "permissions": [
            {
                "action": "read",
                "duties": ["attribute"]
            },
            {
                "action": "distribute",
                "duties": ["attribute", "notify"]
            }
        ],
        "prohibitions": ["sell", "modify"]
    },
    
    "environmental_open": {
        "description": "Datos ambientales abiertos (INSPIRE)",
        "permissions": [
            {"action": "use", "duties": ["attribute"]},
            {"action": "derive", "duties": ["attribute"]},
            {"action": "distribute", "duties": ["attribute"]}
        ],
        "prohibitions": ["sell"]
    },
    
    "statistics_only": {
        "description": "Solo agregaciones estadísticas, sin datos individuales",
        "permissions": [
            {
                "action": "aggregate",
                "transformations": [
                    # method: valores conocidos: "mean", "sum", "count", "k-anonymity", "bucket", "hash"
                    {"action": "aggregate", "method": "k-anonymity", "params": {"k": 5}}
                ],
                "duties": ["attribute"]
            }
        ],
        "prohibitions": ["read", "export", "copy"]
    },

    "aggregate_mean_only": {
        "description": "Solo media aritmética de columnas numéricas, sin acceso a datos individuales",
        "permissions": [
            {
                "action": "aggregate",
                "transformations": [
                    # target "*" indica que aplica a cualquier columna numérica solicitada
                    {"action": "aggregate", "target": "*", "method": "mean"}
                ],
                "duties": ["attribute"]
            }
        ],
        # read y export prohibidos: el consumidor nunca ve filas individuales
        "prohibitions": ["read", "export", "copy", "distribute"]
    },

    "ml_training": {
        "description": "Para entrenamiento de modelos ML",
        "permissions": [
            {
                "action": "trainModel",
                "constraints": {"purpose": ["research", "development"]},
                "duties": ["attribute", "notify"]
            }
        ],
        "prohibitions": ["export", "distribute", "sell"]
    }
}


class DataSpaceProfile:
    """
    Generador de políticas ODRL basado en patrones predefinidos.
    
    Uso:
        policy = DataSpaceProfile.create_policy_from_pattern(
            "research_only",
            asset_id="ds1",
            provider="did:web:ministry.es"
        )
    
    Los patrones sirven para:
    - Demos y tests
    - Políticas "por defecto" que el proveedor puede elegir
    - Si el proveedor quiere una política custom, la define en JSON directamente
    """
    
    @staticmethod
    def create_policy_from_pattern(
        pattern_name: str,
        asset_id: str,
        provider: Optional[str] = None,
        extra_constraints: Dict[str, Any] = None
    ) -> ODRLPolicy:
        """
        Crea una política ODRL a partir de un patrón predefinido.
        
        Args:
            pattern_name: Nombre del patrón (ej: "research_only")
            asset_id: ID del dataset
            provider: DID del proveedor (opcional)
            extra_constraints: Constraints adicionales a añadir
        
        Returns:
            ODRLPolicy configurada
        """
        if pattern_name not in POLICY_PATTERNS:
            raise ValueError(f"Patrón desconocido: {pattern_name}. Disponibles: {list(POLICY_PATTERNS.keys())}")
        
        pattern = POLICY_PATTERNS[pattern_name]
        permissions = []
        
        for perm_def in pattern.get("permissions", []):
            action = Action(perm_def["action"])
            
            # Construir constraints
            constraints = []
            if "constraints" in perm_def:
                for operand, values in perm_def["constraints"].items():
                    if isinstance(values, list):
                        constraints.append(Constraint(operand, Operator.IS_ANY_OF, values))
                    else:
                        constraints.append(Constraint(operand, Operator.EQ, values))
            
            # Añadir constraints extra
            if extra_constraints:
                for operand, values in extra_constraints.items():
                    if isinstance(values, list):
                        constraints.append(Constraint(operand, Operator.IS_ANY_OF, values))
                    else:
                        constraints.append(Constraint(operand, Operator.EQ, values))
            
            # Construir transformaciones
            transformations = []
            for trans_def in perm_def.get("transformations", []):
                transformations.append(Transformation(
                    action=Action(trans_def["action"]),
                    target=trans_def.get("target", ""),
                    method=trans_def.get("method"),
                    params=trans_def.get("params", {})
                ))
            
            # Construir duties
            duties = []
            for duty_def in perm_def.get("duties", []):
                if isinstance(duty_def, str):
                    # Formato simple: "attribute" o "delete:P30D"
                    if ":" in duty_def:
                        action_str, duration = duty_def.split(":", 1)
                        duties.append(Duty(
                            action=Action(action_str),
                            constraint=Constraint("elapsedTime", Operator.LTEQ, duration)
                        ))
                    else:
                        duties.append(Duty(action=Action(duty_def)))
                else:
                    # Formato dict completo
                    duties.append(Duty(
                        action=Action(duty_def.get("action", "attribute")),
                        target=duty_def.get("target"),
                        attributed_party=duty_def.get("attributedParty")
                    ))
            
            permissions.append(Permission(
                action=action,
                target=f"asset:{asset_id}",
                constraints=constraints,
                transformations=transformations,
                duties=duties
            ))
        
        # Construir prohibiciones
        prohibitions = []
        for action_str in pattern.get("prohibitions", []):
            prohibitions.append(Prohibition(
                action=Action(action_str),
                target=f"asset:{asset_id}"
            ))
        
        # Crear política
        policy = ODRLPolicy(
            uid=f"policy:{pattern_name}:{asset_id}",
            policy_type=PolicyType.SET,
            description=pattern.get("description", ""),
            permissions=permissions,
            prohibitions=prohibitions
        )
        
        if provider:
            policy.assigner = Party(uid=provider)
        
        return policy
    
    @staticmethod
    def list_patterns() -> Dict[str, str]:
        """
        Devuelve lista de patrones disponibles con descripción.
        
        Útil para mostrar un desplegable al proveedor con las opciones.
        """
        return {
            name: pattern["description"]
            for name, pattern in POLICY_PATTERNS.items()
        }
