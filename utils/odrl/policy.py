"""
ODRL Policy - Modelo de políticas de acceso.

Este archivo define las clases que representan una política ODRL:

ESTRUCTURA EN CATÁLOGOS JSON:
=============================
    "odrl_policy": {
        "permission": [{
            "action": "read",
            "constraint": [...],      ← Condiciones para acceder
            "transformation": [...],  ← Qué anonimizar antes de entregar
            "duty": [...]             ← Qué debe hacer el consumidor después
        }],
        "prohibition": [{"action": "sell"}]  ← Líneas rojas absolutas
    }

CLASES PRINCIPALES:
===================
- Permission: Qué está permitido y bajo qué condiciones
- Prohibition: Qué está absolutamente prohibido
- Transformation: Qué aplicar ANTES de entregar datos (proveedor)
- Duty: Qué debe hacer el consumidor DESPUÉS de recibir datos
- ODRLPolicy: Contenedor de todo lo anterior
"""

from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Dict, List, Optional
import hashlib
import json

from .actions import Action
from .constraints import Constraint, LogicalConstraint, Operator


def _strip_odrl_prefix(data: Any) -> Any:
    """Normaliza un subárbol JSON-LD despachando el prefijo ``odrl:``.

    Acepta cualquier estructura anidada (dict, list, str) y devuelve una
    copia con dos transformaciones aplicadas recursivamente:

    1. Las claves de los diccionarios que empiezan por ``odrl:`` pierden el
       prefijo (``"odrl:permission"`` → ``"permission"``).
    2. Los valores con la forma ``{"@id": "odrl:X"}`` se aplanan a la
       cadena ``"X"`` (sintaxis típica de actions/operators en JSON-LD).
    3. Las cadenas sueltas que empiezan por ``odrl:`` (caso ``@type``)
       pierden el prefijo.

    Cualquier prefijo distinto (``dct:``, ``dcat:``, ``cbm:`` ...) se
    preserva intacto, igual que las claves sin prefijo.
    """
    if isinstance(data, dict):
        if list(data.keys()) == ["@id"] and isinstance(data["@id"], str):
            val = data["@id"]
            return val[len("odrl:"):] if val.startswith("odrl:") else val
        out: Dict[str, Any] = {}
        for k, v in data.items():
            new_k = k[len("odrl:"):] if isinstance(k, str) and k.startswith("odrl:") else k
            out[new_k] = _strip_odrl_prefix(v)
        return out
    if isinstance(data, list):
        return [_strip_odrl_prefix(item) for item in data]
    if isinstance(data, str) and data.startswith("odrl:"):
        return data[len("odrl:"):]
    return data


class PolicyType(str, Enum):
    """Tipos de política ODRL."""
    SET = "Set"           # Política general (más común)
    OFFER = "Offer"       # Oferta del proveedor
    AGREEMENT = "Agreement"  # Acuerdo entre partes
    REQUEST = "Request"   # Solicitud del consumidor


@dataclass
class Party:
    """Parte involucrada en la política (proveedor, consumidor)."""
    uid: str                      # DID o identificador único
    name: Optional[str] = None
    
    def to_dict(self) -> Dict[str, Any]:
        result = {"uid": self.uid}
        if self.name:
            result["name"] = self.name
        return result


@dataclass
class Transformation:
    """
    Transformación aplicada por el PROVEEDOR antes de entregar datos.
    
    IMPORTANTE: Las transformaciones son enforcement, no confianza.
    El consumidor NUNCA ve los datos originales.
    
    Ejemplos:
    - anonymize: Anonimizar columnas sensibles
    - aggregate: Agregar datos (buckets de edad, etc.)
    - redact: Eliminar valores específicos
    - pseudonymize: Reemplazar con pseudónimos
    """
    action: Action
    target: str                   # Columna o atributo afectado
    # Valores conocidos de method (extensible por el proveedor):
    #   Estadísticos : "mean", "sum", "count", "min", "max", "median"
    #   Privacidad   : "k-anonymity", "l-diversity", "pseudonymize", "hash"
    #   Agrupación   : "bucket" (params: {"size": N}), "quantile"
    method: Optional[str] = None
    params: Dict[str, Any] = field(default_factory=dict)
    
    def to_dict(self) -> Dict[str, Any]:
        result = {
            "action": self.action.value,
            "target": self.target
        }
        if self.method:
            result["method"] = self.method
        if self.params:
            result["params"] = self.params
        return result


@dataclass
class Duty:
    """
    Duty (deber) que el CONSUMIDOR debe cumplir POST-acceso.
    
    Solo incluir duties que el consumidor controla y son verificables:
    - attribute: Citar la fuente
    - delete: Borrar datos tras X tiempo
    - notify: Notificar al proveedor
    - compensate: Pagar si es comercial
    """
    action: Action
    target: Optional[str] = None
    attributed_party: Optional[str] = None  # Para attribute
    constraint: Optional[Constraint] = None
    
    def to_dict(self) -> Dict[str, Any]:
        result = {"action": self.action.value}
        if self.target:
            result["target"] = self.target
        if self.attributed_party:
            result["attributedParty"] = self.attributed_party
        if self.constraint:
            result["constraint"] = self.constraint.to_dict()
        return result
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Duty":
        action = Action(data.get("action", "attribute"))
        constraint = None
        if "constraint" in data:
            raw_constraint = data["constraint"]
            # Soportar constraint como lista (AND implícito) o dict
            if isinstance(raw_constraint, list):
                if len(raw_constraint) == 1:
                    constraint = Constraint.from_dict(raw_constraint[0])
                elif len(raw_constraint) > 1:
                    # Múltiples constraints → AND implícito
                    from .constraints import LogicalConstraint
                    nested = [Constraint.from_dict(c) for c in raw_constraint]
                    constraint = LogicalConstraint(operand="and", constraints=nested)
            else:
                constraint = Constraint.from_dict(raw_constraint)
        return cls(
            action=action,
            target=data.get("target"),
            attributed_party=data.get("attributedParty"),
            constraint=constraint
        )


@dataclass
class Permission:
    """
    Permiso ODRL - Define qué acciones están permitidas bajo qué condiciones.
    """
    action: Action
    target: Optional[str] = None   # Asset UID
    assigner: Optional[str] = None # Proveedor
    assignee: Optional[str] = None # Consumidor (puede ser wildcard)
    
    # Constraints que deben cumplirse (claims del usuario)
    constraints: List[Constraint] = field(default_factory=list)
    
    # Transformaciones aplicadas por el proveedor (PRE-acceso)
    transformations: List[Transformation] = field(default_factory=list)
    
    # Duties del consumidor (POST-acceso)
    duties: List[Duty] = field(default_factory=list)
    
    def evaluate_constraints(self, claims: Dict[str, Any]) -> bool:
        """Evalúa si las claims cumplen todos los constraints."""
        if not self.constraints:
            return True
        return all(c.evaluate(claims) for c in self.constraints)
    
    def get_missing_claims(self, claims: Dict[str, Any]) -> List[str]:
        """Identifica qué claims faltan para cumplir los constraints."""
        missing = []
        for constraint in self.constraints:
            if constraint.left_operand not in claims:
                missing.append(constraint.left_operand)
            elif not constraint.evaluate(claims):
                missing.append(f"{constraint.left_operand}={claims.get(constraint.left_operand)} (requiere {constraint.operator.value} {constraint.right_operand})")
        return missing
    
    def to_dict(self) -> Dict[str, Any]:
        result = {"action": self.action.value}
        if self.target:
            result["target"] = self.target
        if self.assigner:
            result["assigner"] = self.assigner
        if self.assignee:
            result["assignee"] = self.assignee
        if self.constraints:
            result["constraint"] = [c.to_dict() for c in self.constraints]
        if self.transformations:
            result["transformation"] = [t.to_dict() for t in self.transformations]
        if self.duties:
            result["duty"] = [d.to_dict() for d in self.duties]
        return result


@dataclass
class Prohibition:
    """
    Prohibición ODRL - Define qué acciones están explícitamente prohibidas.
    """
    action: Action
    target: Optional[str] = None
    assigner: Optional[str] = None
    assignee: Optional[str] = None  # "party:third_parties", etc.
    
    # Constraints bajo los cuales aplica la prohibición
    constraints: List[Constraint] = field(default_factory=list)
    
    def applies(self, claims: Dict[str, Any]) -> bool:
        """Verifica si esta prohibición aplica dado el contexto."""
        if not self.constraints:
            return True  # Prohibición incondicional
        return all(c.evaluate(claims) for c in self.constraints)
    
    def to_dict(self) -> Dict[str, Any]:
        result = {"action": self.action.value}
        if self.target:
            result["target"] = self.target
        if self.assigner:
            result["assigner"] = self.assigner
        if self.assignee:
            result["assignee"] = self.assignee
        if self.constraints:
            result["constraint"] = [c.to_dict() for c in self.constraints]
        return result


@dataclass
class ODRLPolicy:
    """
    Política ODRL completa.
    
    Ejemplo de uso:
        policy = ODRLPolicy(
            uid="policy:health_data_v1",
            policy_type=PolicyType.SET,
            permissions=[
                Permission(
                    action=Action.READ,
                    constraints=[Constraint("purpose", Operator.EQ, "research")],
                    transformations=[Transformation(Action.ANONYMIZE, "patient_id")],
                    duties=[Duty(Action.ATTRIBUTE, attributed_party="ministry")]
                )
            ],
            prohibitions=[
                Prohibition(action=Action.SELL),
                Prohibition(action=Action.DISTRIBUTE)
            ]
        )
    """
    
    uid: str
    policy_type: PolicyType = PolicyType.SET
    profile: Optional[str] = None  # URL del perfil ODRL
    
    # Partes
    assigner: Optional[Party] = None  # Proveedor
    assignee: Optional[Party] = None  # Consumidor
    
    # Asset (dataset al que aplica esta política)
    target: Optional[str] = None  # UID del dataset
    
    # Reglas
    permissions: List[Permission] = field(default_factory=list)
    prohibitions: List[Prohibition] = field(default_factory=list)
    
    # Metadatos
    created: Optional[str] = None
    description: Optional[str] = None
    
    def __post_init__(self):
        if not self.created:
            self.created = datetime.now().isoformat()
    
    def compute_hash(self) -> str:
        """Calcula hash SHA-256 de la política (para verificar integridad)."""
        policy_dict = self.to_dict()
        policy_json = json.dumps(policy_dict, sort_keys=True)
        return hashlib.sha256(policy_json.encode()).hexdigest()
    
    def get_all_duties(self) -> List[Duty]:
        """Obtiene todos los duties de todos los permisos."""
        duties = []
        for perm in self.permissions:
            duties.extend(perm.duties)
        return duties
    
    def to_dict(self) -> Dict[str, Any]:
        """Serializa a JSON-LD compatible con ODRL."""
        result = {
            "@context": "http://www.w3.org/ns/odrl.jsonld",
            "@type": self.policy_type.value,
            "uid": self.uid
        }
        
        if self.profile:
            result["profile"] = self.profile
        if self.description:
            result["dc:description"] = self.description
        if self.assigner:
            result["assigner"] = self.assigner.to_dict()
        if self.assignee:
            result["assignee"] = self.assignee.to_dict()
        if self.target:
            result["target"] = {"uid": self.target}
        if self.permissions:
            result["permission"] = [p.to_dict() for p in self.permissions]
        if self.prohibitions:
            result["prohibition"] = [p.to_dict() for p in self.prohibitions]
        
        return result
    
    def to_json(self, indent: int = 2) -> str:
        """Serializa a JSON string."""
        return json.dumps(self.to_dict(), indent=indent, ensure_ascii=False)
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ODRLPolicy":
        """Deserializa desde diccionario JSON-LD.

        Acepta tanto la forma "framed" sin prefijo (e.g. {"@type": "Offer",
        "permission": [...]}) como la forma JSON-LD nativa con prefijo
        (e.g. {"@type": "odrl:Offer", "odrl:permission": [{"odrl:action":
        {"@id": "odrl:read"}}]}). La normalización es recursiva.
        """
        data = _strip_odrl_prefix(data)
        raw_type = data.get("@type", "Set")
        policy_type = PolicyType(raw_type)
        
        # Parsear permisos
        permissions = []
        for perm_data in data.get("permission", []):
            action = Action(perm_data.get("action", "use"))
            constraints = [
                Constraint.from_dict(c) 
                for c in perm_data.get("constraint", [])
            ]
            duties = [
                Duty.from_dict(d)
                for d in perm_data.get("duty", [])
            ]
            permissions.append(Permission(
                action=action,
                target=perm_data.get("target"),
                constraints=constraints,
                duties=duties
            ))
        
        # Parsear prohibiciones
        prohibitions = []
        for proh_data in data.get("prohibition", []):
            action = Action(proh_data.get("action", "distribute"))
            prohibitions.append(Prohibition(
                action=action,
                target=proh_data.get("target"),
                assignee=proh_data.get("assignee")
            ))
        
        return cls(
            uid=data.get("uid", "policy:unknown"),
            policy_type=policy_type,
            profile=data.get("profile"),
            description=data.get("dc:description"),
            permissions=permissions,
            prohibitions=prohibitions
        )
