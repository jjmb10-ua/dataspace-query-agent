"""ODRL Serializer — Interoperabilidad con el formato del dataspace.

Convierte un ODRLPolicy interno al formato ODRL *embebido* que usa el
catálogo del dataspace federado bajo la clave ``odrl:hasPolicy``.

DIFERENCIA DE FORMATO
=====================
``ODRLPolicy.to_dict()`` genera ODRL estándar W3C con ``@context`` propio::

    {
        "@context": "http://www.w3.org/ns/odrl.jsonld",
        "@type": "Set",
        "uid": "policy:open_access:ds1",
        "permission": [{"action": "use", ...}]
    }

El catálogo del dataspace embebe la política *dentro* del documento JSON-LD
principal bajo prefijos ya declarados en el ``@context`` del documento::

    "odrl:hasPolicy": {
        "@id": "b3Blbi1j...",
        "@type": "odrl:Offer",
        "odrl:permission": {"odrl:action": {"@id": "odrl:use"}},
        "odrl:prohibition": [],
        "odrl:obligation": []
    }

Este módulo implementa ese mapping.
"""
from __future__ import annotations

import base64
import json
from typing import Any, Dict, List, Optional

from .actions import Action
from .policy import Duty, ODRLPolicy, Permission, Prohibition


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _encode_policy_id(asset_id: str, policy_uid: str) -> str:
    """Generate a Base64-encoded policy @id matching the EDC convention.

    EDC encodes policy IDs as ``base64(type):base64(asset_id):base64(uid)``.
    We approximate this with a simpler ``base64(asset_id):base64(uid)`` pair.
    """
    b64_asset = base64.b64encode(asset_id.encode()).decode()
    b64_uid = base64.b64encode(policy_uid.encode()).decode()
    return f"{b64_asset}:{b64_uid}"


def _action_to_odrl_ref(action: Action) -> Dict[str, str]:
    """Serializa una Action al formato de referencia odrl:action."""
    return {"@id": f"odrl:{action.value}"}


def _permission_to_embedded(perm: Permission) -> Dict[str, Any]:
    """Convierte un Permission al formato ODRL embebido del dataspace.

    Caso simple (sin constraints):
        {"odrl:action": {"@id": "odrl:use"}}

    Con constraints:
        {
            "odrl:action": {"@id": "odrl:read"},
            "odrl:constraint": [
                {
                    "odrl:leftOperand": "purpose",
                    "odrl:operator": {"@id": "odrl:isAnyOf"},
                    "odrl:rightOperand": ["research", "academic"]
                }
            ]
        }
    """
    block: Dict[str, Any] = {
        "odrl:action": _action_to_odrl_ref(perm.action),
    }

    if perm.constraints:
        block["odrl:constraint"] = [
            {
                "odrl:leftOperand": c.left_operand,
                "odrl:operator": {"@id": f"odrl:{c.operator.value}"},
                "odrl:rightOperand": c.right_operand,
            }
            for c in perm.constraints
        ]

    if perm.duties:
        block["odrl:duty"] = [
            {"odrl:action": _action_to_odrl_ref(d.action)}
            for d in perm.duties
        ]

    return block


def _prohibition_to_embedded(proh: Prohibition) -> Dict[str, Any]:
    """Convierte una Prohibition al formato ODRL embebido del dataspace."""
    block: Dict[str, Any] = {
        "odrl:action": _action_to_odrl_ref(proh.action),
    }
    if proh.constraints:
        block["odrl:constraint"] = [
            {
                "odrl:leftOperand": c.left_operand,
                "odrl:operator": {"@id": f"odrl:{c.operator.value}"},
                "odrl:rightOperand": c.right_operand,
            }
            for c in proh.constraints
        ]
    return block


# ---------------------------------------------------------------------------
# API pública
# ---------------------------------------------------------------------------

def to_dataspace_jsonld(
    policy: ODRLPolicy,
    asset_id: str = "",
) -> Dict[str, Any]:
    """Convierte una ODRLPolicy al bloque embebido ``odrl:hasPolicy``.

    Este es el formato usado dentro de un documento JSON-LD de catálogo
    del dataspace. El resultado se ajusta como valor de
    ``"odrl:hasPolicy"`` en el catálogo, NO como documento ODRL aislado.

    Args:
        policy: la instancia ODRLPolicy a serializar.
        asset_id: el asset ID (se usa para construir un @id determinista).

    Returns:
        Dict listo para embeberse como ``"odrl:hasPolicy"`` en el catálogo.
    """
    policy_id = _encode_policy_id(asset_id, policy.uid) if asset_id else policy.uid

    permissions = policy.permissions
    prohibitions = policy.prohibitions

    # Bloque de permisos: un solo permiso → dict plano, múltiples → lista
    if len(permissions) == 1:
        permission_block: Any = _permission_to_embedded(permissions[0])
    elif len(permissions) > 1:
        permission_block = [_permission_to_embedded(p) for p in permissions]
    else:
        permission_block = {}

    # Bloque de prohibiciones: lista de objetos prohibición embebidos
    prohibition_block: List[Dict[str, Any]] = [
        _prohibition_to_embedded(p) for p in prohibitions
    ]

    return {
        "@id": policy_id,
        "@type": "odrl:Offer",
        "odrl:permission": permission_block,
        "odrl:prohibition": prohibition_block,
        "odrl:obligation": [],
    }


def from_dataspace_jsonld(block: Dict[str, Any]) -> ODRLPolicy:
    """Reconstruye una ODRLPolicy desde un bloque embebido ``odrl:hasPolicy``.

    Es el inverso de ``to_dataspace_jsonld``. Útil al cargar un catálogo
    existente desde disco para inspeccionar o evaluar su política.

    Args:
        block: el dict ``odrl:hasPolicy`` de un documento JSON-LD de catálogo.

    Returns:
        Instancia del modelo ODRLPolicy.
    """
    from .constraints import Constraint, Operator

    uid = block.get("@id", "policy:unknown")

    # --- Parseo de permisos ---
    permissions: List[Permission] = []
    perm_raw = block.get("odrl:permission", {})
    if isinstance(perm_raw, dict) and perm_raw:
        perm_raw = [perm_raw]
    for p in (perm_raw if isinstance(perm_raw, list) else []):
        action_ref = p.get("odrl:action", {})
        action_val = action_ref.get("@id", "odrl:use").replace("odrl:", "")
        constraints = []
        for c in p.get("odrl:constraint", []):
            op_ref = c.get("odrl:operator", {})
            op_val = op_ref.get("@id", "odrl:eq").replace("odrl:", "")
            try:
                op = Operator(op_val)
            except ValueError:
                op = Operator.EQ
            constraints.append(
                Constraint(
                    left_operand=c.get("odrl:leftOperand", ""),
                    operator=op,
                    right_operand=c.get("odrl:rightOperand"),
                )
            )
        permissions.append(
            Permission(action=Action.from_string(action_val), constraints=constraints)
        )

    # --- Parseo de prohibiciones ---
    prohibitions: List[Prohibition] = []
    for p in block.get("odrl:prohibition", []):
        action_ref = p.get("odrl:action", {})
        action_val = action_ref.get("@id", "odrl:distribute").replace("odrl:", "")
        prohibitions.append(Prohibition(action=Action.from_string(action_val)))

    from .policy import PolicyType
    return ODRLPolicy(
        uid=uid,
        policy_type=PolicyType.OFFER,
        permissions=permissions,
        prohibitions=prohibitions,
    )
