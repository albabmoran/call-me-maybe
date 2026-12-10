# Documentación del proyecto `call-me-maybe`

## 1. Objetivo

Este proyecto convierte prompts en lenguaje natural en **llamadas a función** con formato JSON, usando *constrained decoding* (decodificación restringida) sobre un modelo pequeño (`Qwen/Qwen3-0.6B` por defecto).

La salida no se deja a que el modelo “adivine” JSON libremente: el código **fuerza** la estructura y restringe los tokens válidos para que el resultado sea JSON válido y cumpla el esquema de funciones.

## 2. Estructura del código

```text
src/
├── __main__.py                    # Punto de entrada CLI
├── parser.py                      # Parseo de args y validación de JSON de entrada
├── models.py                      # Modelos Pydantic (esquema de funciones/prompts)
├── constrained_decoding.py        # Shim de compatibilidad (reexporta el decoder)
└── constrained_decoder/
    ├── __init__.py                # Exporta ConstrainedDecoder
    ├── decoder.py                 # Orquestador principal
    ├── function_name.py           # Generación restringida del nombre de función
    ├── parameter_name.py          # Generación restringida de nombres de parámetros
    ├── string_value.py            # FSM + generación restringida de strings
    ├── number_value.py            # FSM + generación restringida de números
    ├── boolean_value.py           # Generación restringida de booleanos
    ├── tree.py                    # Árbol de prefijos de tokens + utilidades comunes
    └── json_output.py             # Parseo/construcción del JSON final y escritura
```

## 3. Flujo de información (end-to-end)

### 3.1 Entrada y validación

1. `src/__main__.py` ejecuta `main()`.
2. `main()` crea un `Parser()` (`src/parser.py`).
3. `Parser`:
   - define argumentos CLI (`--functions_definition`, `--input`, `--output`) con los defaults del subject;
   - carga y valida `functions_definition.json` como `list[FunctionDef]`;
   - carga y valida `function_calling_tests.json` como `list[PromptDef]`;
   - comprueba que ambas listas no estén vacías;
   - guarda la ruta de salida.
4. `main()` crea `ConstrainedDecoder(parser.functions, parser.prompts, parser.output)`.
5. Al construir `ConstrainedDecoder` se ejecuta automáticamente `run()`.

### 3.2 Preparación del decoder

En `ConstrainedDecoder.__init__` (`src/constrained_decoder/decoder.py`):

- se guarda el modelo (`Small_LLM_Model`, por defecto `Qwen/Qwen3-0.6B`);
- se tokenizan los nombres de funciones (`tokenize_functions`) como literales JSON con comillas (`"fn_name"`);
- se construye un árbol de prefijos (`build_token_tree`) con las secuencias de tokens válidas para los nombres de función;
- se inicializa la lista `self.json` donde se acumulan los resultados;
- se llama a `run()`.

### 3.3 Procesado de cada prompt

`run()`:

1. Renderiza las funciones disponibles (`get_functions()`).
2. Itera por cada prompt y llama a `_process_prompt()`.
3. Al final escribe el JSON acumulado con `dump_json()`.

`_process_prompt()` hace el flujo completo de una llamada:

1. **Construye contexto** con `get_context()`:
   - instrucciones,
   - ejemplo(s) genéricos,
   - firmas de funciones disponibles,
   - prompt del usuario,
   - prefijo `Assistant: `.
2. **Inyecta estructura JSON inicial** manualmente:
   - texto canónico: `context + '{"name": '`
   - se codifica a `input_ids`.
3. **Genera el nombre de función** de forma restringida (`generate_function_name`):
   - solo se permiten tokens válidos según el árbol de nombres de función;
   - se elige el token válido con mayor logit.
4. **Resuelve la función** (`select_function_definition`): si no coincide con una función conocida, se registra error y se salta ese prompt.
5. **Inyecta estructura intermedia**: añade la función seleccionada y `, "parameters": {` al texto canónico y lo re-codifica (importante por BPE).
6. **Genera parámetros uno a uno** (solo los del esquema de la función seleccionada):
   - se construye un árbol con los parámetros restantes (`generate_parameter_name`);
   - se genera el nombre del parámetro restringido por ese árbol;
   - se añade `: ` al JSON canónico;
   - se genera el valor según su tipo (`_generate_value`);
   - se añade el literal generado y la coma/cierre `, ` o `}}` según corresponda;
   - se elimina el parámetro de `remaining_params`.
7. **Construye el objeto final** (`create_json_object`) decodificando tokens y parseando valores al tipo Python esperado.
8. Si algo falla en una fase crítica (nombre incompleto, parámetro inválido, valor incompleto, parseo inválido), se imprime error y **se omite ese prompt** (no se fabrica un valor truncado).

## 4. Decodificación restringida: cómo se fuerza la validez

### 4.1 Estructura JSON inyectada manualmente

La estructura JSON la escribe el código (no el modelo), por ejemplo:

- `{"name": `
- `, "parameters": {`
- `: `
- `, ` / `}}`

Esto garantiza la forma del JSON. Después de cada inserción se re-codifica el texto completo (`_append_literal` / `_encode_text`) para evitar desajustes de tokenización BPE.

### 4.2 Selección por logits, pero solo entre tokens válidos

El modelo se usa para obtener logits (`get_logits_from_input_ids`), pero **no** se elige libremente el `argmax` global.  
Se filtra primero el conjunto de tokens permitidos y luego se selecciona el de mayor logit dentro de ese conjunto.

- Para nombres/booleanos: árboles de prefijos de tokens.
- Para strings/números: validación por FSM (máquina de estados finitos).

### 4.3 Nombres de función y parámetros (árbol de tokens)

Se tokenizan las opciones válidas (por ejemplo `"fn_sum"` o `"source_string"`) y se construye un árbol de prefijos.

- `get_valid_tokens()` devuelve los siguientes tokens posibles dado el prefijo ya generado y si la secuencia ya está completa.
- `generate_from_tree()` repite el bucle de generación:
  1. pedir logits,
  2. elegir token válido,
  3. añadir token a `input_ids` y a la secuencia generada,
  4. recalcular tokens válidos.

Esto se usa para:
- nombre de función (`function_name.py`),
- nombre de parámetro (`parameter_name.py`),
- booleanos (`boolean_value.py`).

### 4.4 Strings (FSM)

`string_value.py` implementa una FSM para JSON string:

- Estados: `START`, `IN_STRING`, `ESCAPE`, `UNICODE`, `END`.
- Valida escapes JSON estándar (`\" \\ / b f n r t uXXXX`).
- Rechaza caracteres de control no escapados.
- Acepta comilla de cierre, o comilla seguida de una cola estructural válida (`", ` / `}}`) cuando el token la incluye; la cola estructural real la inyecta el decoder de forma canónica.

Además hay una red de seguridad (`has_degenerate_repetition`) para detectar bucles degenerados claros y evitar cuelgues. No corrige semánticamente contenido válido; solo aborta casos patológicos.

### 4.5 Números (FSM)

`number_value.py` implementa una FSM para números JSON (`START`, `SIGN`, `INTEGER`, `DECIMAL...`, `EXPONENT...`, `END`).

- Solo acepta transiciones numéricas válidas.
- Cuando el número ya está completo, permite detectar un delimitador estructural (`,` o `}`) como fin.
- El delimitador no se consume como parte del número (la estructura la inyecta el decoder).

### 4.6 Booleanos

`boolean_value.py` restringe la salida a los literales `true` o `false` mediante un árbol de tokens de dos opciones.

## 5. Construcción del JSON final

`json_output.py` convierte las secuencias de tokens generadas en un objeto Python/JSON:

- `create_json_object()`:
  - decodifica nombre de función y nombres de parámetros;
  - decodifica cada valor y llama a `parse_generated_value()`;
  - arma `{"prompt": ..., "name": ..., "parameters": {...}}`.
- `parse_generated_value()`:
  - string: extrae literal JSON y lo parsea con `json.loads` para obtener el string real;
  - number: intenta `int` y luego `float`;
  - boolean: acepta solo `true`/`false`.
- `dump_json()` crea directorios si hace falta y escribe el JSON con indentación.

`json.loads` aquí se usa para **parsear el literal JSON ya generado** (por ejemplo escapes de string), no para “arreglar” una salida libre del modelo.

## 6. Manejo de errores

- `Parser.load_parse_json()` sale con error claro (`sys.exit`) si:
  - no existe el archivo,
  - el JSON tiene formato inválido,
  - falla la validación de Pydantic.
- `Parser.validate()` también valida que las listas de funciones/prompts no estén vacías.
- Durante generación (`decoder.py` y generadores de valores):
  - si no se puede completar un nombre/valor,
  - si no hay token válido,
  - si se detecta un bucle degenerado (string),
  - si falla el parseo del valor,
  se imprime un error y se salta ese prompt.
- La escritura de salida se hace al final con `dump_json()`.

## 7. Referencia rápida de funciones

### `src/__main__.py`
- `main()`: parsea entradas y lanza el decoder.

### `src/parser.py`
- `Parser.add_args()`: registra argumentos CLI.
- `Parser.load_parse_json()`: carga y valida un JSON con Pydantic.
- `Parser.validate()`: parsea args y valida contenido.

### `src/models.py`
- `ValueType`: tipos soportados (`number`, `string`, `boolean`).
- `ParamDef`, `ReturnDef`, `FunctionDef`, `PromptDef`: esquema de entrada.

### `src/constrained_decoder/tree.py`
- `build_token_tree()`: crea árbol de prefijos de secuencias de tokens.
- `get_valid_tokens()`: devuelve tokens válidos siguientes y si ya hay secuencia completa.
- `select_token()`: elige el token válido con mayor logit.
- `get_top_tokens()`: obtiene top-k índices de logits.
- `generate_from_tree()`: bucle genérico de generación restringida por árbol.

### `src/constrained_decoder/function_name.py`
- `tokenize_functions()`: tokeniza nombres de funciones.
- `generate_function_name()`: genera tokens del nombre de función.
- `select_function_definition()`: mapea tokens generados a `FunctionDef`.

### `src/constrained_decoder/parameter_name.py`
- `tokenize_parameters()`: tokeniza nombres de parámetros disponibles.
- `generate_parameter_name()`: genera un nombre de parámetro válido (entre los restantes).

### `src/constrained_decoder/string_value.py`
- `update_string_state()`: transición/validación FSM para strings.
- `get_valid_string_tokens()`: filtra tokens top-k que cumplen la FSM.
- `select_string_token()`: elige mejor candidato string válido.
- `has_degenerate_repetition()`: safety net anti-bucle.
- `extract_json_string_literal()`: recorta el literal string JSON.
- `generate_string()`: genera un string JSON restringido.

### `src/constrained_decoder/number_value.py`
- `update_number_state()`: transición/validación FSM para números.
- `get_valid_number_token()`: busca token top-k válido para la FSM numérica.
- `generate_number()`: genera un número JSON restringido.

### `src/constrained_decoder/boolean_value.py`
- `tokenize_boolean()`: tokeniza `true`/`false`.
- `generate_boolean()`: genera booleano restringido por árbol.

### `src/constrained_decoder/json_output.py`
- `parse_generated_value()`: convierte literal generado a tipo Python.
- `create_json_object()`: construye el objeto final de la llamada.
- `dump_json()`: escribe el archivo de salida.

### `src/constrained_decoder/decoder.py` (orquestador)
- `get_functions()`: renderiza firmas de funciones para el prompt.
- `get_context()`: construye el prompt completo.
- `_encode_text()` / `_decode_tokens()`: wrappers de tokenización/decodificación.
- `_append_literal()`: añade texto canónico y re-codifica.
- `_generate_value()`: dispatch por tipo (`boolean`, `string`, `number`).
- `_process_prompt()`: genera una llamada completa para un prompt.
- `run()`: ejecuta todos los prompts y vuelca el JSON.

## 8. Nota sobre compatibilidad

`src/constrained_decoding.py` se mantiene como shim de compatibilidad y reexporta `ConstrainedDecoder` desde `src/constrained_decoder/`. Esto evita romper imports existentes.
