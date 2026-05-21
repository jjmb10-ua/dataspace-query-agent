"""
ODRL (Open Digital Rights Language) - Motor de Políticas de Acceso

Este módulo implementa el estándar ODRL 2.2 para gestionar políticas de uso
de datos en espacios de datos soberanos, compatible con Gaia-X e IDS.

ARQUITECTURA:
=============
1. Los CATÁLOGOS (search/sources/*.json) contienen políticas ODRL como datos JSON
2. Este módulo EVALÚA esas políticas contra las claims del usuario
3. governance/ usa este módulo para tomar decisiones de acceso

COMPONENTES:
============
- actions.py: Vocabulario de acciones (read, derive, sell, etc.)
- constraints.py: Condiciones de acceso (purpose=research, spatial=ES)
- policy.py: Modelo de políticas (Permission, Prohibition, Duty, Transformation)
- evaluator.py: Motor de decisión (PolicyEvaluator → PERMIT/DENY)
- profile.py: Plantillas predefinidas para casos comunes
- serializer.py: reservado para serialización RDF/Turtle (no implementado)

USO TÍPICO:
===========
    from schemas.odrl import ODRLPolicy, PolicyEvaluator, Action, Decision
    
    # Cargar política desde catálogo
    policy = ODRLPolicy.from_dict(dataset["odrl_policy"])
    
    # Evaluar acceso
    evaluator = PolicyEvaluator(policy)
    result = evaluator.evaluate(Action.READ, {"purpose": "research", "role": "researcher"})
    
    if result.decision == Decision.PERMIT:
        # Aplicar transformaciones requeridas
        # Registrar duties pendientes
        pass
"""

from .actions import Action
from .constraints import Constraint, Operator, LogicalConstraint
from .policy import (
    ODRLPolicy,
    Permission,
    Prohibition,
    Duty,
    Transformation,
    Party,
    PolicyType
)
from .profile import DataSpaceProfile, POLICY_PATTERNS
from .evaluator import PolicyEvaluator, EvaluationResult, Decision

# builder.py se importa directamente desde catalog_agent.py
# (utils.odrl.builder), no aquí, para evitar imports circulares en __init__.

__all__ = [
    # Acciones (vocabulario cerrado)
    "Action",
    
    # Constraints (condiciones de acceso)
    "Constraint",
    "Operator", 
    "LogicalConstraint",
    
    # Modelo de políticas
    "ODRLPolicy",
    "Permission",
    "Prohibition",
    "Duty",
    "Transformation",
    "Party",
    "PolicyType",
    
    # Plantillas predefinidas
    "DataSpaceProfile",
    "POLICY_PATTERNS",
    
    # Motor de evaluación
    "PolicyEvaluator",
    "EvaluationResult",
    "Decision",
]
