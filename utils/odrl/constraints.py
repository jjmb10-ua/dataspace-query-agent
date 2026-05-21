"""
ODRL Constraints - Condiciones de acceso.

Un Constraint define una condición que el usuario debe cumplir para acceder.
Se declaran en los catálogos JSON dentro de cada permiso:

    "permission": [{
        "action": "read",
        "constraint": [
            {"leftOperand": "purpose", "operator": "isAnyOf", "rightOperand": ["research", "academic"]},
            {"leftOperand": "role", "operator": "eq", "rightOperand": "researcher"}
        ]
    }]

Cuando el PolicyEvaluator recibe las claims del usuario:
    claims = {"purpose": "research", "role": "student"}

Evalúa cada constraint contra esas claims para decidir si hay acceso.
"""

from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import Enum
from typing import Any, Dict, List, Optional, Union

import isodate


class Operator(str, Enum):
    """Operadores ODRL para constraints."""
    
    # Igualdad
    EQ = "eq"                    # Igual a
    NEQ = "neq"                  # No igual a
    
    # Comparación numérica
    LT = "lt"                    # Menor que
    LTEQ = "lteq"                # Menor o igual
    GT = "gt"                    # Mayor que
    GTEQ = "gteq"                # Mayor o igual
    
    # Conjuntos
    IS_A = "isA"                 # Es un tipo de
    HAS_PART = "hasPart"         # Tiene parte
    IS_PART_OF = "isPartOf"      # Es parte de
    IS_ALL_OF = "isAllOf"        # Es todos los valores
    IS_ANY_OF = "isAnyOf"        # Es alguno de los valores
    IS_NONE_OF = "isNoneOf"      # No es ninguno de
    
    def evaluate(self, left: Any, right: Any) -> bool:
        """Evalúa el operador con los operandos dados."""
        try:
            if self == Operator.EQ:
                return left == right
            elif self == Operator.NEQ:
                return left != right
            elif self == Operator.LT:
                return left < right
            elif self == Operator.LTEQ:
                return left <= right
            elif self == Operator.GT:
                return left > right
            elif self == Operator.GTEQ:
                return left >= right
            elif self == Operator.IS_ANY_OF:
                if isinstance(right, (list, tuple, set)):
                    return left in right
                return left == right
            elif self == Operator.IS_ALL_OF:
                if isinstance(left, (list, tuple, set)):
                    return all(item in right for item in left)
                return left in right
            elif self == Operator.IS_NONE_OF:
                if isinstance(right, (list, tuple, set)):
                    return left not in right
                return left != right
            elif self == Operator.IS_A:
                # Para jerarquías de tipos
                return left == right or str(left).startswith(str(right))
            elif self == Operator.HAS_PART:
                if isinstance(left, (list, tuple, set)):
                    return right in left
                return right in str(left)
            elif self == Operator.IS_PART_OF:
                if isinstance(right, (list, tuple, set)):
                    return left in right
                return str(left) in str(right)
            else:
                return False
        except (TypeError, ValueError):
            return False


@dataclass
class Constraint:
    """
    Constraint ODRL que define una condición.
    
    Ejemplo:
        Constraint("purpose", Operator.EQ, "research")
        Constraint("spatial", Operator.IS_ANY_OF, ["ES", "FR", "DE"])
        Constraint("dateTime", Operator.LT, "2025-12-31")
    """
    
    left_operand: str           # Nombre del operando izquierdo
    operator: Operator          # Operador de comparación
    right_operand: Any          # Valor del operando derecho
    unit: Optional[str] = None  # Unidad (para duraciones, etc.)
    
    # Metadatos
    uid: Optional[str] = None
    data_type: Optional[str] = None  # "xsd:date", "xsd:integer", etc.
    
    def evaluate(self, claims: Dict[str, Any]) -> bool:
        """
        Evalúa si las claims cumplen este constraint.
        
        Args:
            claims: Dict con las claims del usuario
                    Ej: {"purpose": "research", "spatial": "ES"}
        
        Returns:
            True si el constraint se cumple
        """
        # Si la claim solicitada no está presente, el constraint no se cumple.
        claim_value = claims.get(self.left_operand)
        if claim_value is None:
            return False
        
        # Normalizar valores temporales si aplica
        if self._is_temporal():
            return self._evaluate_temporal(claim_value)
        
        # Evaluación estándar
        return self.operator.evaluate(claim_value, self.right_operand)
    
    def _is_temporal(self) -> bool:
        """Determina si es un constraint temporal."""
        temporal_operands = {"dateTime", "date", "time", "elapsedTime"}
        return self.left_operand in temporal_operands
    
    def _evaluate_temporal(self, claim_value: Any) -> bool:
        """Evalúa constraints temporales."""
        try:
            # Manejar duraciones ISO 8601 (P30D, P1Y, etc.)
            if isinstance(self.right_operand, str) and self.right_operand.startswith("P"):
                duration = self._parse_duration(self.right_operand)
                if self.left_operand == "elapsedTime":
                    # claim_value debería ser la fecha de inicio
                    start = datetime.fromisoformat(str(claim_value))
                    elapsed = datetime.now() - start
                    return self.operator.evaluate(elapsed, duration)
            
            # Manejar fechas ISO
            if isinstance(claim_value, str):
                claim_date = datetime.fromisoformat(claim_value.replace("Z", "+00:00"))
            else:
                claim_date = claim_value
                
            if isinstance(self.right_operand, str):
                right_date = datetime.fromisoformat(self.right_operand.replace("Z", "+00:00"))
            else:
                right_date = self.right_operand
            
            return self.operator.evaluate(claim_date, right_date)
            
        except (ValueError, TypeError):
            return False
    
    def _parse_duration(self, duration_str: str) -> timedelta:
        """
        Parsea duración ISO 8601 (P30D, P1Y2M, P2W, PT1H30M, etc.).
        
        Usa isodate para soportar el estándar completo:
        - Años, meses, semanas, días: P1Y2M3W4D
        - Horas, minutos, segundos: PT1H30M45S
        - Fracciones: P0.5Y, PT0.5H
        """
        try:
            duration = isodate.parse_duration(duration_str)
            # isodate devuelve timedelta o Duration (para años/meses)
            if isinstance(duration, timedelta):
                return duration
            # Duration tiene years, months - convertir a timedelta aproximado
            total_days = (duration.years or 0) * 365 + (duration.months or 0) * 30 + (duration.days or 0)
            return timedelta(days=total_days)
        except isodate.ISO8601Error:
            return timedelta()
    
    def to_dict(self) -> Dict[str, Any]:
        """Serializa a diccionario ODRL."""
        result = {
            "leftOperand": self.left_operand,
            "operator": self.operator.value,
            "rightOperand": self.right_operand
        }
        if self.unit:
            result["unit"] = self.unit
        if self.uid:
            result["uid"] = self.uid
        return result
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> Union["Constraint", "LogicalConstraint"]:
        """
        Deserializa desde diccionario ODRL.
        
        Detecta automáticamente si es un Constraint simple o un LogicalConstraint:
        - Si tiene "and", "or", "xone" → LogicalConstraint
        - Si tiene "leftOperand" → Constraint simple
        
        Ejemplo Constraint simple:
            {"leftOperand": "purpose", "operator": "eq", "rightOperand": "research"}
        
        Ejemplo LogicalConstraint (OR):
            {"or": [
                {"leftOperand": "role", "operator": "eq", "rightOperand": "professor"},
                {"leftOperand": "purpose", "operator": "eq", "rightOperand": "research"}
            ]}
        """
        # Detectar si es LogicalConstraint
        for operand in ("and", "or", "xone", "andSequence"):
            if operand in data:
                nested_constraints = [
                    Constraint.from_dict(c) for c in data[operand]
                ]
                return LogicalConstraint(operand=operand, constraints=nested_constraints)
        
        # Es un Constraint simple
        return cls(
            left_operand=data.get("leftOperand", ""),
            operator=Operator(data.get("operator", "eq")),
            right_operand=data.get("rightOperand"),
            unit=data.get("unit"),
            uid=data.get("uid")
        )
    
    def __str__(self) -> str:
        return f"{self.left_operand} {self.operator.value} {self.right_operand}"


@dataclass
class LogicalConstraint:
    """
    Constraint lógico que combina múltiples constraints con AND/OR.
    
    Ejemplo:
        LogicalConstraint("and", [
            Constraint("purpose", Operator.EQ, "research"),
            Constraint("spatial", Operator.IS_ANY_OF, ["ES", "FR"])
        ])
    """
    
    operand: str  # "and", "or", "andSequence", "xone"
    constraints: List[Union[Constraint, "LogicalConstraint"]] = field(default_factory=list)
    
    def evaluate(self, claims: Dict[str, Any]) -> bool:
        """Evalúa el constraint lógico."""
        if not self.constraints:
            return True
        
        results = [c.evaluate(claims) for c in self.constraints]
        
        if self.operand == "and" or self.operand == "andSequence":
            return all(results)
        elif self.operand == "or":
            return any(results)
        elif self.operand == "xone":
            # Exactamente uno es true
            return sum(results) == 1
        else:
            return False
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            self.operand: [c.to_dict() for c in self.constraints]
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "LogicalConstraint":
        """
        Deserializa desde diccionario ODRL.
        
        Ejemplo:
            {"or": [
                {"leftOperand": "role", "operator": "eq", "rightOperand": "professor"},
                {"leftOperand": "purpose", "operator": "eq", "rightOperand": "research"}
            ]}
        """
        for operand in ("and", "or", "xone", "andSequence"):
            if operand in data:
                nested_constraints = [
                    Constraint.from_dict(c) for c in data[operand]
                ]
                return cls(operand=operand, constraints=nested_constraints)
        
        # Si no tiene operador lógico, retornar vacío
        return cls(operand="and", constraints=[])
