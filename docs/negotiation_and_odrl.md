# ODRL y Negociación (`utils/odrl/`)

Motor de evaluación de políticas ODRL 2.2 utilizado tanto en `catalog_agent.py` (para definir políticas al onboarding) como en `extract_agent.py` (para evaluar acceso antes de una consulta).

## Ficheros

| Fichero | Contenido principal |
|---|---|
| `policy.py` | Clases base del modelo ODRL |
| `constraints.py` | Evaluación de restricciones individuales |
| `actions.py` | Enumeración de acciones ODRL |
| `builder.py` | Construcción de políticas desde especificaciones |
| `profile.py` | Patrones predefinidos y perfiles de usuario |
| `evaluator.py` | Motor de evaluación completo |
| `serializer.py` | Serialización a JSON-LD |

---

## `policy.py`

```python
class PolicyType(Enum):
    OFFER, AGREEMENT, SET

class ODRLPolicy:
    uid: str
    policy_type: PolicyType
    permissions: List[Permission]
    prohibitions: List[Prohibition]
    duties: List[Duty]

class Permission:
    action: Action
    constraints: List[Constraint]
    duties: List[Duty]          # obligaciones post-acceso

class Prohibition:
    action: Action
    constraints: List[Constraint]

class Duty:
    action: Action              # ej. anonymize, attribute
    constraints: List[Constraint]
```

---

## `constraints.py`

Una `Constraint` es una tripleta `(leftOperand, operator, rightOperand)`.

- `leftOperand`: atributo del contexto evaluado (ej. `purpose`, `dateTime`, `spatial`).
- `operator`: comparación (`eq`, `gt`, `lt`, `in`, `isAnyOf`, etc.).
- `rightOperand`: valor esperado.

Cada `Constraint` se evalúa de forma booleana contra el `AccessClaim` del usuario.

---

## `actions.py`

`Action` define los verbos ODRL soportados: `read`, `use`, `distribute`, `aggregate`, `anonymize`, `attribute`, `compensate`.

---

## `builder.py`

`build_policy_from_spec(spec: CustomPolicySpec) → ODRLPolicy`

Construye una `ODRLPolicy` completa a partir de una especificación estructurada. Usado por `catalog_agent` al final del nodo `define_policy`.

`GovernanceParsed` y `GovernancePlan` son modelos Pydantic intermedios para estructurar la información recogida en `collect_governance`.

---

## `profile.py`

`POLICY_PATTERNS` — diccionario con 6 plantillas de política predefinidas:

| Patrón | Descripción |
|---|---|
| `open-data` | Acceso libre sin restricciones |
| `confidential` | Solo usuarios autorizados explícitamente |
| `research-only` | Uso restringido a investigación |
| `academic` | Acceso para instituciones académicas |
| `commercial` | Requiere compensación/licencia comercial |
| `attribution` | Acceso libre con obligación de citar la fuente |

`DataSpaceProfile` define atributos del perfil de usuario (rol, organización, propósito) usados para evaluar restricciones contextuales.

---

## `evaluator.py`

Evalúa si un `AccessClaim` (perfil del usuario + acción solicitada) cumple las reglas de una `ODRLPolicy`.

Proceso:
1. Busca `Permission` para la `Action` solicitada.
2. Evalúa todas las `Constraint` de esa Permission contra el `AccessClaim`.
3. Comprueba que no haya `Prohibition` activa que sobreescriba el permiso.
4. Si hay permisos con `Duty`, los devuelve como obligaciones que `negotiate.py` comunica al usuario.

Devuelve `EvaluationResult` con: `allowed: bool`, `reason: str`, `required_transformations: List[str]`.

---

## `serializer.py`

`to_dataspace_jsonld(catalog: DataspaceCatalog) → dict`

Serializa el catálogo completo (incluyendo la política ODRL) a un documento JSON-LD válido con los namespaces de DCAT v3, Dublin Core Terms, CBM y EDC.

---

## Flujo de negociación en `extract_agent`

```
analyze_query → valida ODRL via evaluator.py
    │ restrictions found
    ▼
negotiate (interrupt)
    → muestra required_transformations al usuario
    → si acepta → negotiation_terms = {aggregation_only, requires_anonymization, ...}
    → negotiation_terms se propaga a table_qa para ajustar la SQL
```

El ejemplo real del sistema: política `confidential` con `aggregation_only = true`. Si el usuario pide datos individuales, `negotiate` presenta la restricción y el usuario debe aceptar recibir solo la media/cuenta.
