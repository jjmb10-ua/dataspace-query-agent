# Análisis del Catálogo del Espacio de Datos

## 1. Terminología y el por qué del `@`

El `dataspace-catalog.json` está escrito en **JSON-LD** (*JSON for Linked Data*), que es JSON enriquecido con semántica. El `@` no es decorativo: es sintaxis JSON-LD con significado técnico preciso.

| Símbolo | Qué hace |
|---|---|
| `@context` | Define los prefijos/namespaces usados en todo el documento |
| `@id` | URI único e irrepetible que identifica el recurso en la web semántica |
| `@type` | Declara el tipo del objeto según una ontología estándar |
| `@vocab` | Namespace por defecto para términos sin prefijo explícito |

Sin el `@context`, `dcat:distribution` es solo un string. Con él, el motor del dataspace sabe que `dcat` = `http://www.w3.org/ns/dcat#` y puede hacer razonamiento semántico, federar catálogos heterogéneos y validar el esquema. Es la diferencia entre datos y **datos interoperables**.

---

### Los tres vocabularios principales

**`dct` — Dublin Core Terms**
El estándar más veterano y universal para metadatos descriptivos. Es el "quién, qué, cuándo, cómo" de un dataset:
```json
"dct:title": "Hotspots in Bizkaia",
"dct:description": "Get a list of hotspots in Bizkaia",
"dct:issued": "2026-02-20T08:20:28+00:00",
"dct:license": "https://opendatacommons.org/licenses/odbl/1.0/",
"dct:accessRights": "https://...PUBLIC"
```
Fíjate que `dct:license` y `dct:accessRights` no son strings libres, son **URIs que apuntan a recursos reales**. Esto permite que una máquina entienda la licencia sin que un humano la lea.

---

**`dcat` — Data Catalog Vocabulary (W3C)**
Estándar W3C para estructurar catálogos de datos. Define cómo se distribuye y accede al dataset:
```json
"dcat:distribution": [{
    "@type": "dcat:Distribution",
    "dct:format": { "@id": "HttpData-PULL" },
    "dcat:accessService": { "@id": "51cb9aa5-...", "@type": "dcat:DataService" }
}]
```
Hay **dos distribuciones** (PULL y PUSH) porque un mismo dataset puede consumirse de dos formas. `dcat:accessService` referencia el conector EDC que sirve los datos. Esto es lo que permite al dataspace negociar y transferir datos automáticamente.

---

**`cbm` — Common Business Model** (namespace propio del dataspace)
Es el vocabulario **customizado** del ecosistema. No es un estándar W3C, es la extensión que añade el operador del dataspace para describir la estructura interna de los datos:
```json
"cbm:hasDataDictionary": {
    "@type": "cbm:DataDictionary",
    "cbm:hasField": [{ "@type": "cbm:Field", ... }]
}
```

---

## 2. Por qué `cbm:hasDataDictionary > hasField > Field` en lugar de `"columns": [...]`

Esta es la pregunta clave, y la respuesta tiene varias capas:

### La diferencia real

Tu estructura actual:
```json
"columns": [
  { "name": "Número", "description": "...", "type": "integer" }
]
```

La estructura del dataspace:
```json
"cbm:hasDataDictionary": {
  "@type": "cbm:DataDictionary",
  "cbm:hasField": [{
    "@type": "cbm:Field",
    "schema:name": "locationId",
    "dct:description": "...",
    "cbm:datatype": "string",
    "cbm:sampleValue": "L2521366"
  }]
}
```

### Por qué aporta (y cuándo)

**1. Cada campo es un objeto tipado, no un objeto anónimo**
Al declarar `"@type": "cbm:Field"`, el campo puede ser validado, consultado y razonado por un motor semántico. Un sistema que recibe tu catálogo puede preguntar *"dame todos los campos de tipo `cbm:Field` que tengan `cbm:datatype: number`"* usando SPARQL o JSON-LD framing. Con `"columns": []` eso no es posible sin conocer la estructura interna de tu JSON específico.

**2. Los predicados son vocabularios estándar**
`schema:name` viene de schema.org, `dct:description` de Dublin Core. Dos catálogos de proveedores distintos que usen estos vocabularios son **automáticamente comparables** por una máquina, aunque vengan de sistemas diferentes.

**3. `cbm:sampleValue` es crítico para la negociación**
Es el único campo que no tienes en tu agente. En el contexto de un dataspace, el consumidor necesita evaluar si los datos le sirven **antes de contratarlos**. El `sampleValue` permite esa evaluación sin acceder al dataset real. Tus `examples` hacen lo mismo conceptualmente, pero no están bajo un vocabulario reconocido.

**4. El anidamiento `DataDictionary > hasField > Field` permite versionar el diccionario**
Puedes tener `cbm:hasDataDictionary` con `@id` propio, lo que significa que el diccionario de datos es un recurso independiente que puede evolucionar, ser referenciado, cacheado o sustituido sin tocar el resto del catálogo.

### Cuándo la complejidad **no** aporta nada

Si tu agente genera catálogos solo para consumo interno o para un sistema que tú controlas completamente, `"columns": []` es perfectamente válido y más fácil de mantener. La complejidad de JSON-LD tiene sentido cuando el catálogo va a ser **federado**, es decir, consumido por sistemas heterogéneos que no conocen tu esquema propietario.

---

## 3. Qué le falta a tu catálogo para ser compatible

Comparando ambos JSONs, los elementos estructurales imprescindibles que faltan son:

**Identidad semántica:**
- `@id` — URI único del asset en el dataspace
- `@type` — tipo del recurso (`dct:Dataset`, `cbm:Sample`, etc.)
- `@context` — sin esto, nada de lo anterior tiene significado semántico

**Distribución y acceso:**
- `dcat:distribution` con `dct:format` (PULL/PUSH) y `dcat:accessService` — sin esto el dataspace no sabe cómo transferir los datos

**Gobernanza:**
- `dct:license` como URI (no solo texto)
- `dct:accessRights` como URI
- `dspace:participantId` — quién provee el dato dentro del dataspace

**Estructura de datos:**
- Migrar `columns` a `cbm:hasDataDictionary > cbm:hasField`
- Añadir `cbm:sampleValue` por campo (lo tienes en `examples` pero bajo vocabulario propio)

Lo que **sí tienes bien** y es equivalente: `title`, `description`, `format`, `row_count`, `generated_at`, y la descripción de columnas con nombre, tipo y ejemplos. La base conceptual es correcta, solo necesita ser expresada en el vocabulario adecuado para que el dataspace la entienda.