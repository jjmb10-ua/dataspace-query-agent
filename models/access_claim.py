"""
models/access_claim.py — Modelo de credenciales de acceso del usuario.

AccessClaim representa una claim de identidad o propósito que el usuario
presenta al sistema para que el motor ODRL evalúe sus permisos sobre los
datasets.

En producción estas claims vendrían de un JWT / token de autenticación.
Para desarrollo / tests, usar get_example_user_claims().
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional


@dataclass
class AccessClaim:
    """Una claim de acceso del usuario.

    Ejemplos:
        AccessClaim("role", "researcher", issuer="universidad.edu", verified=True)
        AccessClaim("purpose", "research", verified=True)
        AccessClaim("country", "ES")
    """
    claim_type: str           # "role" | "purpose" | "country" | "institution_type" …
    claim_value: str          # "researcher" | "academic" | "ES" …
    issuer: Optional[str] = None   # Quién la emitió (ej. "universidad.edu")
    verified: bool = False         # Si fue verificada (ej. JWT firmado)

    def matches(self, other: AccessClaim) -> bool:
        """Devuelve True si tipo y valor coinciden."""
        return self.claim_type == other.claim_type and self.claim_value == other.claim_value

    def to_tuple(self) -> tuple:
        return (self.claim_type, self.claim_value)

    def to_dict(self) -> Dict:
        return {
            "type": self.claim_type,
            "value": self.claim_value,
            "issuer": self.issuer,
            "verified": self.verified,
        }


# ---------------------------------------------------------------------------
# Perfiles de ejemplo (desarrollo / testing)
# ---------------------------------------------------------------------------

_PROFILES: Dict[str, List[AccessClaim]] = {
    "researcher": [
        AccessClaim("role", "researcher", issuer="universidad.edu", verified=True),
        AccessClaim("purpose", "research", verified=True),
        AccessClaim("country", "ES"),
        AccessClaim("institution_type", "university"),
    ],
    "student": [
        AccessClaim("role", "university_student", issuer="universidad.edu", verified=True),
        AccessClaim("purpose", "academic", verified=True),
        AccessClaim("country", "ES"),
    ],
    "highschool_student": [
        AccessClaim("role", "highschool_student", issuer="instituto.edu", verified=True),
        AccessClaim("purpose", "academic", verified=True),
        AccessClaim("country", "ES"),
    ],
    "journalist": [
        AccessClaim("role", "journalist", issuer="medio.com", verified=True),
        AccessClaim("purpose", "journalism"),
        AccessClaim("country", "ES"),
    ],
    "commercial": [
        AccessClaim("role", "business_analyst", issuer="empresa.com", verified=True),
        AccessClaim("purpose", "commercial"),
        AccessClaim("country", "ES"),
    ],
    "public": [
        AccessClaim("role", "citizen", verified=False),
        AccessClaim("country", "ES"),
    ],
}


def get_example_user_claims(profile: str = "researcher") -> List[AccessClaim]:
    """Devuelve claims de ejemplo para el perfil indicado.

    En producción reemplazar por la extracción del JWT del usuario.

    Args:
        profile: "researcher" | "student" | "highschool_student" |
                 "journalist" | "commercial" | "public"

    Returns:
        Lista de AccessClaim para ese perfil (fallback: "public").
    """
    return _PROFILES.get(profile, _PROFILES["public"])
