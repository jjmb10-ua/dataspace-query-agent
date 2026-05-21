"""ODRL Builder — Construir ODRLPolicy desde especificaciones generadas por LLM.

Este módulo contiene:
- Los modelos Pydantic usados como ``structured_output`` del LLM para políticas custom.
- La función ``build_policy_from_spec()`` que convierte esas especificaciones
  a un ``ODRLPolicy`` construido formalmente con los tipos de policy.py.

FLUJO DE USO
============
    # 1. El LLM genera una especificación a partir de lenguaje natural del usuario
    spec: CustomPolicySpec = llm.with_structured_output(CustomPolicySpec).invoke(prompt)

    # 2. Python construye la ODRLPolicy formal
    policy = build_policy_from_spec(spec, asset_id="my-dataset")

    # 3. Se serializa al formato dataspace
    jsonld = to_dataspace_jsonld(policy, asset_id="my-dataset")

POR QUÉ AQUÍ Y NO EN catalog_agent.py
======================================
La lógica de construir ODRLPolicy es semántica de dominio ODRL, no lógica
del agente (que solo decide cuándo y con qué datos llamar a este builder).
Separarlo aquí permite reusar el builder desde otros agentes o tests.
"""

from __future__ import annotations

import uuid
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field

from .actions import Action
from .policy import (
    Duty,
    ODRLPolicy,
    Permission,
    PolicyType,
    Prohibition,
    Transformation,
)
from .constraints import Constraint, Operator


# ── Pydantic models (structured output del LLM) ─────────────────────────────

class GovernanceGroup(BaseModel):
    fields: List[str] = Field(description="Lista de campos en este grupo")
    question: str = Field(description="Pregunta amigable en español")

class GovernancePlan(BaseModel):
    groups: List[GovernanceGroup]


class GovernanceParsed(BaseModel):
    """Structured output: el LLM extrae valores de gobernanza desde una respuesta libre."""
    participant_id: Optional[str] = Field(default=None, description="URN o ID del participante, o nulo si no se menciona.")
    license: Optional[str] = Field(default=None, description="Licencia aplicable, o nulo si no se menciona.")
    access_rights: Optional[str] = Field(default=None, description="Derechos de acceso (public, restricted...), o nulo si no.")
    is_sample_of: Optional[str] = Field(default=None, description="De qué colección padre es muestra, o nulo si no.")


class TransformationSpec(BaseModel):
    """Transformación que el proveedor aplica ANTES de entregar los datos.

    Ejemplos:
    - anonymize sobre la columna 'nombre'
    - aggregate con método k-anonymity sobre 'edad'
    """
    action: str = Field(description="Acción de transformación: anonymize, aggregate, pseudonymize, redact")
    target: str = Field(description="Columna o atributo afectado")
    method: str = Field(default="", description="Método opcional (k-anonymity, hash, bucket...)")


class ConstraintSpec(BaseModel):
    """Restricción de acceso sobre un permiso.

    Ejemplos:
    - leftOperand='purpose', operator='isAnyOf', rightOperand=['research', 'academic']
    - leftOperand='spatial', operator='isAnyOf', rightOperand=['ES', 'FR']
    """
    left_operand: str = Field(description="Atributo a restringir (purpose, spatial, role...)")
    operator: str = Field(default="isAnyOf", description="Operador ODRL: eq, isAnyOf, gt, lt...")
    right_operand: List[str] = Field(description="Valores permitidos")


class PermissionSpec(BaseModel):
    """Un permiso ODRL para la política custom."""
    action: str = Field(description="Acción permitida (read, use, distribute, aggregate...)")
    duties: List[str] = Field(
        default_factory=list,
        description="Obligaciones del consumidor post-acceso (attribute, delete, notify, compensate)"
    )
    constraints: List[ConstraintSpec] = Field(
        default_factory=list,
        description="Restricciones de acceso (purpose, spatial, role...)"
    )
    transformations: List[TransformationSpec] = Field(
        default_factory=list,
        description="Transformaciones que el proveedor aplica antes de entregar (anonymize, aggregate...)"
    )


class CustomPolicySpec(BaseModel):
    """Especificación completa de una política ODRL custom.

    Generada por el LLM a partir de descripción en lenguaje natural del usuario.
    """
    permissions: List[PermissionSpec] = Field(default_factory=list)
    prohibitions: List[str] = Field(
        default_factory=list,
        description="Lista de acciones prohibidas (sell, export, distribute...)"
    )


# ── Builder ──────────────────────────────────────────────────────────────────

def build_policy_from_spec(
    spec: CustomPolicySpec,
    asset_id: str = "",
    policy_uid: Optional[str] = None,
) -> ODRLPolicy:
    """Construye una ODRLPolicy formal a partir de una CustomPolicySpec generada por el LLM.

    Convierte cada PermissionSpec → Permission (con objetos Duty, Constraint,
    Transformation) y cada cadena de prohibición → Prohibition, ignorando con
    elegancia las cadenas de acción no reconocidas.

    Args:
        spec:       la spec estructurada generada por el LLM.
        asset_id:   se usa para construir un UID determinista de política.
        policy_uid: override del UID generado (opcional).

    Returns:
        Una ODRLPolicy totalmente tipada lista para pasarse a ``to_dataspace_jsonld()``.
    """
    if policy_uid is None:
        uid_base = asset_id or str(uuid.uuid4())
        policy_uid = f"policy:{uid_base}:custom"

    permissions: List[Permission] = []
    for perm_spec in spec.permissions:
        action = _safe_action(perm_spec.action, fallback=Action.USE)

        # Deberes (obligaciones del consumidor)
        duties: List[Duty] = []
        for d_str in perm_spec.duties:
            duty_action = _safe_action(d_str)
            if duty_action:
                duties.append(Duty(action=duty_action))

        # Constraints (condiciones de acceso)
        constraints: List[Constraint] = []
        for c_spec in perm_spec.constraints:
            try:
                operator = Operator(c_spec.operator)
            except ValueError:
                operator = Operator.IS_ANY_OF
            constraints.append(
                Constraint(
                    left_operand=c_spec.left_operand,
                    operator=operator,
                    right_operand=c_spec.right_operand,
                )
            )

        # Transformaciones (el proveedor las aplica antes de entregar los datos)
        transformations: List[Transformation] = []
        for t_spec in perm_spec.transformations:
            t_action = _safe_action(t_spec.action, fallback=Action.ANONYMIZE)
            if t_action:
                transformations.append(
                    Transformation(
                        action=t_action,
                        target=t_spec.target,
                        method=t_spec.method or None,
                    )
                )

        permissions.append(
            Permission(
                action=action,
                duties=duties,
                constraints=constraints,
                transformations=transformations,
            )
        )

    prohibitions: List[Prohibition] = []
    for proh_str in spec.prohibitions:
        proh_action = _safe_action(proh_str)
        if proh_action:
            prohibitions.append(Prohibition(action=proh_action))

    return ODRLPolicy(
        uid=policy_uid,
        policy_type=PolicyType.OFFER,
        permissions=permissions,
        prohibitions=prohibitions,
    )


# ── Helpers internos ─────────────────────────────────────────────────────────

def _safe_action(
    value: str,
    fallback: Optional[Action] = None,
) -> Optional[Action]:
    """Convierte una cadena en una Action, devolviendo fallback (o None) si falla."""
    try:
        return Action.from_string(value)
    except (ValueError, KeyError):
        return fallback
