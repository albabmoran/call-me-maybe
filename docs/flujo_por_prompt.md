# Flujo detallado por prompt

Este documento explica qué ocurre con **cada prompt** desde que entra al decoder hasta que se decide añadir (o no) su objeto JSON al resultado.

Archivo principal: `src/constrained_decoder/decoder.py`.

## Resumen rápido

Para cada prompt, el programa:

1. Construye el contexto para el modelo.
2. Fuerza el inicio del JSON (`{"name": `).
3. Genera el nombre de función con restricciones (árbol de tokens).
4. Comprueba que la función exista en el esquema.
5. Genera parámetros uno a uno, también restringidos por esquema.
6. Genera cada valor según su tipo (`string`, `number`, `boolean`) con restricciones.
7. Construye el objeto JSON final y lo valida al parsear valores.
8. Si todo va bien, lo añade a la lista; si falla algo, salta ese prompt.

---

## 0) Antes de procesar prompts (una sola vez)

Esto ocurre en `ConstrainedDecoder.__init__()` y `run()`:

- Se cargan las funciones y prompts ya validados por `Parser`.
- Se crea el modelo: `Small_LLM_Model(model_name=model)`.
- Se tokenizan los nombres de función con `tokenize_functions()`:
  - cada nombre se codifica como JSON string con comillas, p. ej. `"fn_sum"`.
- Se construye `self.func_tree` con `build_token_tree(self.func_tokens)`.
- `run()` calcula `all_functions = self.get_functions()` (firmas de funciones para el contexto).
- Luego hace `for prompt in self.prompts: self._process_prompt(...)`.
- Al terminar todos los prompts, llama `dump_json(...)`.

> Nota: la validez de los archivos de entrada (existencia, JSON válido, Pydantic, no vacíos) ya se comprobó antes en `src/parser.py`.

---

## 1) Construcción del contexto del prompt

Función: `get_context(prompt, all_functions)`

Se crea un texto con:

- instrucciones de tarea (elegir función y extraer parámetros),
- instrucción de devolver solo JSON que cumpla el esquema,
- instrucción específica para regex (patrón general, no lista literal de coincidencias),
- ejemplos few-shot,
- lista de funciones disponibles (`name(params) - description`),
- el prompt real del usuario,
- prefijo final `Assistant: `.

Este texto es el prefijo que verá el modelo para predecir los siguientes tokens.

---

## 2) Inicio del JSON canónico (inyectado por código)

En `_process_prompt()`:

```text
current_text = context + '{"name": '
input_ids = _encode_text(current_text)
```

Comprobación/garantía importante:

- La clave `"name"` y la estructura inicial **no las genera el modelo**; las inyecta el código.
- `input_ids` se obtiene codificando el texto canónico completo.

Esto evita depender de que el modelo abra bien el JSON.

---

## 3) Generación del nombre de función (constrained decoding)

Funciones implicadas:
- `generate_function_name()` (`function_name.py`)
- `generate_from_tree()` (`tree.py`)
- `select_function_definition()` (`function_name.py`)

### 3.1 Qué se genera

Se genera una secuencia de tokens (`func_gen_tokens`) que debe corresponder a uno de los nombres de función tokenizados.

### 3.2 Cómo se restringe

`generate_from_tree()` usa el `func_tree`:

1. `get_valid_tokens()` mira qué tokens son válidos según el prefijo ya generado.
2. Si no hay tokens válidos, para.
3. Pide logits al modelo: `model.get_logits_from_input_ids(input_ids)`.
4. `select_token()` enmascara logits no válidos (`-inf`) y elige el `argmax` entre los válidos.
5. Añade el token elegido a:
   - `func_gen_tokens` (lo que se está generando),
   - `input_ids` (contexto para el siguiente paso).
6. Repite hasta llegar a un nodo completo (`None` en el árbol) o no poder continuar.

### 3.3 Comprobaciones

- `select_function_definition()` busca una coincidencia exacta entre `func_gen_tokens` y `self.func_tokens`.
- Si encuentra nombre, busca el `FunctionDef` correspondiente en `self.functions`.
- Si no hay coincidencia o no se encuentra la definición:
  - imprime `Error: Could not complete function name for prompt: ...`
  - hace `return` (se omite ese prompt).

> Detalle: no se usa un `is_complete` explícito aquí; la comprobación real es la coincidencia exacta con una función conocida.

---

## 4) Inyección de estructura de parámetros

Si la función fue resuelta:

```text
current_text += <nombre_funcion_generado> + ', "parameters": {'
input_ids = re-encode(current_text)
```

Se usa `_append_literal()` (que concatena y re-codifica).

Comprobación/garantía importante:

- La coma, la clave `"parameters"` y la apertura `{` las inyecta el código.
- Se re-codifica todo el texto canónico para mantener consistencia de tokens (BPE).

Luego se copian los parámetros del esquema:

```python
remaining_params = selected_func.parameters.copy()
```

Si la función no tiene parámetros, se cierra directamente con `}}`.

---

## 5) Bucle por cada parámetro (nombre + valor)

Mientras queden parámetros en `remaining_params`:

### 5.1 Generar nombre de parámetro (restringido)

Funciones implicadas:
- `generate_parameter_name()` (`parameter_name.py`)
- `tokenize_parameters()`
- `build_token_tree()` + `generate_from_tree()`

Qué hace:

1. Tokeniza solo los parámetros que quedan (`remaining_params`), no todos los del esquema.
2. Construye un árbol con esos nombres.
3. Genera tokens con `generate_from_tree()`.
4. Busca coincidencia exacta del token sequence generado con `param_tokens`.

Comprobaciones:

- Si no está completo (`is_complete` falso) o no hay coincidencia de nombre:
  - `generate_parameter_name()` devuelve `None`.
  - `_process_prompt()` imprime error y hace `return` (salta el prompt).

Si es válido:

- se guarda la secuencia de tokens del nombre (`param_gen_tokens`),
- se añade el nombre al JSON canónico,
- se añade `: `.

### 5.2 Preparar cola estructural esperada

```python
is_last_param = len(remaining_params) == 1
expected_tail = "}}" if is_last_param else ", "
```

Esto se usa sobre todo para strings: si el modelo emite la comilla de cierre junto con una cola estructural, la FSM puede aceptarla solo si encaja con la cola esperada.

### 5.3 Generar valor según tipo

`_generate_value()` hace dispatch por `param.type`:

- `boolean` -> `generate_boolean()`
- `string` -> inyecta `"`, luego `generate_string()`
- `number` -> `generate_number()`

#### Booleano (`boolean_value.py`)

- Tokeniza `true` y `false`.
- Construye árbol de 2 opciones.
- Genera con `generate_from_tree()`.

Comprobaciones:

- Si no está completo o el texto decodificado no es `true`/`false`:
  - imprime error,
  - devuelve `None` (el prompt se aborta).

#### String (`string_value.py`)

Antes de generar contenido:
- el decoder inyecta la comilla de apertura `"` en el JSON canónico.

Generación:
- estado inicial FSM: `IN_STRING` (porque la apertura ya se forzó).
- se van pidiendo logits y se filtran tokens válidos con `get_valid_string_tokens()`.
- cada token candidato se valida con `update_string_state()`.

Comprobaciones de validez (FSM):
- solo se permiten transiciones válidas de JSON string;
- se permiten escapes válidos (`\"`, `\\`, `\n`, `\uXXXX`, etc.);
- se rechazan controles no escapados (`ord(char) < 0x20`);
- se acepta cierre `"`;
- también se acepta cierre + cola estructural compatible con `expected_tail` (pero esa cola no se consume como contenido del string).

Comprobaciones de robustez:
- si no hay token string válido: error y aborta prompt;
- safety net anti-bucle: si detecta repetición degenerada clara (`has_degenerate_repetition`) antes de cerrar el string, error y aborta prompt;
- si llega al máximo de tokens sin `END`: error "Incomplete string generation..." y aborta prompt.

Normalización:
- `extract_json_string_literal()` recorta el literal para quedarse solo con el string JSON (sin cola estructural).

Luego el decoder añade `literal[1:]` porque la comilla de apertura ya estaba en el texto canónico.

#### Número (`number_value.py`)

Generación con FSM numérica (`START`, `SIGN`, `INTEGER`, `DECIMAL...`, `EXPONENT...`).

Comprobaciones:
- cada token debe mantener una transición numérica válida (`update_number_state`);
- si el número ya está completo, se acepta un delimitador estructural `,` o `}` como señal de fin (`END`), pero **no se consume**;
- si no se encuentra token válido, se rompe el bucle;
- si no termina en `END`: imprime error, muestra el número parcial decodificado y aborta prompt;
- hay límite de pasos (`max_number_steps = 64`) para evitar bucles raros.

### 5.4 Cierre del valor en el JSON canónico

Si el valor se generó bien:

- se añade el literal al texto canónico (`_append_literal`);
- se guarda la versión tokenizada del literal en `type_gen_tokens`;
- se elimina el parámetro de `remaining_params`;
- se inyecta `, ` o `}}` según queden parámetros.

Otra vez: la estructura (comas, llaves) la controla el código.

---

## 6) Construcción del objeto final y validación de parseo

Cuando ya no quedan parámetros:

`create_json_object()` (`json_output.py`) construye:

```json
{
  "prompt": "...",
  "name": "...",
  "parameters": { ... }
}
```

Pasos y comprobaciones:

1. Decodifica tokens del nombre de función y quita comillas.
2. Para cada parámetro:
   - decodifica nombre del parámetro,
   - decodifica valor bruto (`raw_value`),
   - busca su definición de tipo en `f_name.parameters[param_name]`,
   - parsea con `parse_generated_value()`.
3. `parse_generated_value()` valida por tipo:
   - **string**: extrae literal JSON, hace `json.loads`, verifica que el resultado sea `str`;
   - **number**: intenta `int`, luego `float`;
   - **boolean**: acepta solo `"true"` o `"false"`.
4. Si hay error (`ValueError`, `KeyError`, `JSONDecodeError`), `create_json_object()` lanza `ValueError` con contexto del parámetro.
5. `_process_prompt()` captura ese `ValueError`, imprime error y hace `return` (omite el prompt).

Si todo pasa, el objeto se añade a `self.json`.

---

## 7) Escritura final

Al terminar el bucle de prompts, `run()` llama `dump_json(self.output_path, self.json)`:

- crea directorios padre si no existen,
- escribe el JSON con `indent=4`.

Importante:

- el archivo se escribe **una vez al final**;
- solo contiene los prompts que se procesaron correctamente (los fallidos se omiten).

---

## 8) Qué garantiza el diseño (y qué no)

### Garantiza (por construcción)

- JSON bien formado a nivel estructural (llaves, comas, comillas de claves, etc.).
- Nombre de función elegido dentro de la lista de funciones tokenizadas.
- Nombres de parámetros dentro del esquema de la función seleccionada.
- Valores `boolean`/`number`/`string` válidos según las restricciones implementadas.

### No garantiza al 100%

- Que la función elegida sea semánticamente la mejor para el prompt (depende del modelo).
- Que el contenido de un string sea semánticamente perfecto (ej. regex ideal), aunque sea JSON válido.
- Que todos los prompts produzcan salida: si una generación falla, ese prompt se omite.
