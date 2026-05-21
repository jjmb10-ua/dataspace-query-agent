"""
ODRL Policy Evaluator - Motor de decisión de acceso.

Este es el CORAZÓN del sistema ODRL. Toma:
1. Una política (ODRLPolicy cargada del catálogo)
2. Las claims del usuario (purpose, role, spatial, etc.)

Y devuelve:
- Decision: PERMIT o DENY
- Transformaciones que el proveedor debe aplicar antes de entregar datos
- Duties que el consumidor debe cumplir después

ALGORITMO DE EVALUACIÓN:
========================
1. ¿La acción está PROHIBIDA? → DENY inmediato
2. ¿Hay PERMISO para esta acción? → Verificar constraints
3. ¿El usuario cumple los CONSTRAINTS? → PERMIT + transformaciones + duties
4. ¿No cumple? → DENY + explicación de qué falta

USADO POR:
==========
- governance/odrl_integrator.py: Evalúa acceso a datasets
- governance/policy_engine.py: Generación y validación de políticas
- refine_nodes.py: Validación de acceso en el flujo del agente
"""

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple, TYPE_CHECKING

if TYPE_CHECKING:
    from .policy import Permission  # Para type hints en failed_permissions

from .actions import Action
from .constraints import Constraint, LogicalConstraint
from .policy import ODRLPolicy, Permission, Prohibition, Duty, Transformation


class Decision(str, Enum):
    """Decisiones posibles del evaluador."""
    PERMIT = "Permit"
    DENY = "Deny"
    INDETERMINATE = "Indeterminate"
    NOT_APPLICABLE = "NotApplicable"


@dataclass
class EvaluationResult:
    """Resultado de evaluar una solicitud contra una política."""
    
    decision: Decision
    
    # Permisos que aplican (si PERMIT)
    matched_permissions: List[Permission] = field(default_factory=list)
    
    # Permisos que NO aplican (para trazabilidad/auditoría)
    failed_permissions: List[Tuple["Permission", List[str]]] = field(default_factory=list)
    
    # Transformaciones a aplicar (PRE-acceso, por el proveedor)
    required_transformations: List[Transformation] = field(default_factory=list)
    
    # Duties que deben cumplirse (POST-acceso, por el consumidor)
    applicable_duties: List[Duty] = field(default_factory=list)
    
    # Prohibiciones violadas (si DENY)
    violated_prohibitions: List[Prohibition] = field(default_factory=list)
    
    # Claims que faltan
    missing_claims: List[str] = field(default_factory=list)
    
    # Constraints que no se cumplieron
    failed_constraints: List[Constraint] = field(default_factory=list)
    
    # Explicación en lenguaje natural
    explanation: str = ""
    
    # Metadatos
    policy_uid: Optional[str] = None
    requested_action: Optional[str] = None
    
    def to_dict(self) -> Dict[str, Any]:
        """Convierte a diccionario."""
        return {
            "decision": self.decision.value,
            "matched_permissions": len(self.matched_permissions),
            "failed_permissions": len(self.failed_permissions),
            "required_transformations": [t.to_dict() for t in self.required_transformations],
            "applicable_duties": [d.to_dict() for d in self.applicable_duties],
            "violated_prohibitions": len(self.violated_prohibitions),
            "missing_claims": self.missing_claims,
            "explanation": self.explanation,
            "policy_uid": self.policy_uid,
            "requested_action": self.requested_action
        }


class PolicyEvaluator:
    """
    Evaluador de políticas ODRL (Policy Decision Point).
    
    Uso:
        policy = ODRLPolicy(...)
        evaluator = PolicyEvaluator(policy)
        
        claims = {"purpose": "research", "role": "researcher", "spatial": "ES"}
        result = evaluator.evaluate(Action.READ, claims)
        
        if result.decision == Decision.PERMIT:
            # Aplicar transformaciones
            for t in result.required_transformations:
                data = apply_transformation(data, t)
            # Registrar duties pendientes
            for d in result.applicable_duties:
                register_duty(user_id, d)
    """
    
    def __init__(self, policy: ODRLPolicy):
        self.policy = policy
    
    def evaluate(
        self,
        action: Action,
        claims: Dict[str, Any]
    ) -> EvaluationResult:
        """
        Evalúa si una acción está permitida dadas las claims del solicitante.
        
        Args:
            action: Acción solicitada
            claims: Claims del usuario (purpose, role, spatial, etc.)
        
        Returns:
            EvaluationResult con la decisión y detalles
        """
        result = EvaluationResult(
            decision=Decision.NOT_APPLICABLE,
            policy_uid=self.policy.uid,
            requested_action=action.value
        )
        
        # 1. Verificar prohibiciones primero
        for prohibition in self.policy.prohibitions:
            if prohibition.action == action:
                if prohibition.applies(claims):
                    result.decision = Decision.DENY
                    result.violated_prohibitions.append(prohibition)
                    result.explanation = self._build_prohibition_explanation(prohibition)
                    return result
        
        # 2. Buscar permisos que coincidan
        #
        # NOTA: Múltiples permisos para la misma acción funcionan como OR implícito.
        # Si hay 2 permisos para READ:
        #   - Permission(READ, role=professor)  ← falla
        #   - Permission(READ, purpose=research) ← pasa
        # Resultado: PERMIT (basta con que UNO pase)
        #
        # Por eso verificamos matching_permissions ANTES que failed_permissions.
        # Guardamos ambos para trazabilidad/auditoría.
        matching_permissions = []
        failed_permissions = []
        
        for permission in self.policy.permissions:
            if permission.action == action:
                if permission.evaluate_constraints(claims):
                    matching_permissions.append(permission)
                else:
                    missing = permission.get_missing_claims(claims)
                    failed_permissions.append((permission, missing))
        
        # Guardar failed_permissions para trazabilidad (incluso si hay matching)
        result.failed_permissions = failed_permissions
        
        # 3. Si hay permisos válidos (OR implícito: basta con que uno pase)
        if matching_permissions:
            result.decision = Decision.PERMIT
            result.matched_permissions = matching_permissions
            
            # Recopilar transformaciones y duties
            for perm in matching_permissions:
                result.required_transformations.extend(perm.transformations)
                result.applicable_duties.extend(perm.duties)
            
            result.explanation = self._build_permit_explanation(
                action, matching_permissions
            )
            return result
        
        # 4. Si hay permisos pero fallan constraints
        if failed_permissions:
            result.decision = Decision.DENY
            all_missing = []
            for perm, missing in failed_permissions:
                all_missing.extend(missing)
            result.missing_claims = list(set(all_missing))
            result.explanation = self._build_constraint_failure_explanation(
                action, result.missing_claims
            )
            return result
        
        # 5. No hay permisos para esta acción
        result.decision = Decision.NOT_APPLICABLE
        result.explanation = f"No hay permisos definidos para la acción '{action.value}'"
        return result
    
    def get_permitted_actions(self) -> List[Action]:
        """
        Obtiene lista de acciones que tienen permisos definidos en la política.
        
        NOTA: Esto NO evalúa claims. Solo lista qué acciones tienen Permission.
        Para saber si un usuario específico puede hacer una acción, usar evaluate().
        
        Returns:
            Lista de acciones con al menos un Permission definido
        """
        return list({perm.action for perm in self.policy.permissions})
    
    def get_prohibited_actions(self) -> List[Action]:
        """
        Obtiene lista de acciones que tienen prohibiciones definidas.
        
        Returns:
            Lista de acciones con al menos una Prohibition definida
        """
        return list({prohibition.action for prohibition in self.policy.prohibitions})
    
    def get_required_claims(self, action: Action) -> List[str]:
        """Obtiene las claims requeridas para una acción."""
        required = set()
        for perm in self.policy.permissions:
            if perm.action == action:
                for constraint in perm.constraints:
                    required.update(self._extract_left_operands(constraint))
        return list(required)
    
    def _extract_left_operands(self, constraint) -> List[str]:
        """
        Extrae left_operands de un constraint (simple o lógico).
        
        Para Constraint simple: devuelve [left_operand]
        Para LogicalConstraint: extrae recursivamente de todos los sub-constraints
        """
        if isinstance(constraint, LogicalConstraint):
            operands = []
            for c in constraint.constraints:
                operands.extend(self._extract_left_operands(c))
            return operands
        else:
            return [constraint.left_operand]
    
    def _build_permit_explanation(
        self,
        action: Action,
        permissions: List[Permission]
    ) -> str:
        """Construye explicación para decisión PERMIT."""
        lines = [f"[OK] Acceso permitido para la accion '{action.value}'"]
        
        lines.append("Condiciones cumplidas:")
        for perm in permissions:
            for constraint in perm.constraints:
                lines.append(f"  • {self._format_constraint(constraint)}")
        
        if permissions[0].duties:
            lines.append("Obligaciones que debes cumplir:")
            for duty in permissions[0].duties:
                lines.append(f"  • {duty.action.value}")
        
        if permissions[0].transformations:
            lines.append("Transformaciones aplicadas a los datos:")
            for trans in permissions[0].transformations:
                lines.append(f"  • {trans.action.value} en {trans.target}")
        
        return "\n".join(lines)
    
    def _format_constraint(self, constraint) -> str:
        """
        Formatea un constraint para mostrar al usuario.
        
        Constraint simple: "purpose eq research"
        LogicalConstraint: "(role eq professor OR purpose eq research)"
        """
        if isinstance(constraint, LogicalConstraint):
            parts = [self._format_constraint(c) for c in constraint.constraints]
            joiner = f" {constraint.operand.upper()} "
            return f"({joiner.join(parts)})"
        else:
            return f"{constraint.left_operand} {constraint.operator.value} {constraint.right_operand}"
    
    def _build_prohibition_explanation(self, prohibition: Prohibition) -> str:
        """Construye explicación para prohibición."""
        return f"[PROHIBIDO] Accion prohibida: '{prohibition.action.value}'\nEsta accion esta prohibida incondicionalmente para este asset."
    
    def _build_constraint_failure_explanation(
        self,
        action: Action,
        missing: List[str]
    ) -> str:
        """Construye explicación para fallo de constraints."""
        lines = [f"[DENEGADO] Acceso denegado"]
        lines.append("Condiciones que no cumples:")
        for claim in missing:
            lines.append(f"  • Se requiere: {claim}")
        return "\n".join(lines)