# Cómo se construye y valida el JSON final

Este documento explica **desde dónde** se pasa de tokens generados a un JSON final, qué comprobaciones se hacen y qué parte del sistema garantiza cada cosa.

## 1) Dónde se construye el JSON (visión general)

La construcción final ocurre en dos niveles:

1. **Durante la generación (en vivo, por prompt)**: `src/constrained_decoder/decoder.py`
   - inyecta la estructura JSON (`{"name": ... , "parameters": ...}`)
   - genera nombres/valores restringidos
   - re-codifica el texto canónico tras cada inserción

2. **Al final del prompt (conversión a objeto Python)**: `src/constrained_decoder/json_output.py`
   - decodifica tokens
   - parsea valores según tipo
   - crea el diccionario final
   - lo guarda en la lista de resultados

3. **Al final de todos los prompts (persistencia)**:
   - `dump_json()` escribe `function_calls.json`

---

## 2) Punto exacto donde "nace" el JSON

En `ConstrainedDecoder._process_prompt()` se empieza con texto canónico:

```text
current_text = context + '{"name": '
```

A partir de ahí, el JSON se construye incrementalmente:

- se añade el nombre de función generado,
- se añade `, "parameters": {`,
- por cada parámetro: nombre + `:` + valor + `,` o `}}`.

La estructura la controla el código. El modelo solo genera piezas restringidas (nombre de función, nombre de parámetro, valor).

---

## 3) ¿Quién genera qué?

## 3.1 Nombres de función
- Generación: `function_name.generate_function_name()` + `tree.generate_from_tree()`
- Fuente de verdad: `self.func_tokens` / `self.func_tree` (derivados del esquema)
- Selección final: `select_function_definition()` (coincidencia exacta de tokens)

## 3.2 Nombres de parámetros
- Generación: `parameter_name.generate_parameter_name()`
- Fuente de verdad: `remaining_params` del esquema de la función seleccionada
- Restricción: solo se tokenizan parámetros restantes (evita repetir o inventar)

## 3.3 Valores
- Dispatch: `decoder._generate_value()` según `ValueType`
- String: `string_value.generate_string()` (FSM + safety net)
- Number: `number_value.generate_number()` (FSM)
- Boolean: `boolean_value.generate_boolean()` (árbol `true`/`false`)

## 3.4 Objeto final
- Conversión: `json_output.create_json_object()`
- Parseo de literales: `json_output.parse_generated_value()`
- Escritura a disco: `json_output.dump_json()`

---

## 4) Comprobaciones durante la generación (antes del JSON final)

## 4.1 Comprobaciones de estructura (inyectada por código)

El código inserta explícitamente:

- `{"name": `
- `, "parameters": {`
- `: `
- `, ` entre parámetros
- `}}` al cerrar objeto/parámetros

Después de cada inserción usa `_append_literal()`:
- concatena texto,
- re-codifica con `_encode_text()` (tokenización canónica completa).

**Por qué importa:** evita errores por desajustes de BPE al concatenar tokens sueltos.

## 4.2 Comprobaciones de nombre de función

En `_process_prompt()`:

- si `select_function_definition()` devuelve `None`:
  - imprime error
  - no crea JSON para ese prompt
  - pasa al siguiente

Esto evita crear objetos con funciones inexistentes.

## 4.3 Comprobaciones de nombre de parámetro

En `generate_parameter_name()`:

- genera tokens según árbol de parámetros restantes
- exige:
  - `is_complete == True`
  - coincidencia exacta con un nombre tokenizado

Si falla:
- devuelve `None`
- `_process_prompt()` imprime error y aborta ese prompt

## 4.4 Comprobaciones de string

En `string_value.py`:

### FSM (`update_string_state`)
Comprueba carácter a carácter:
- comilla inicial válida
- cierre de comilla válido
- escapes JSON válidos: `" \ / b f n r t u`
- secuencias `\uXXXX` con 4 hexadecimales
- rechazo de caracteres de control no escapados (`< 0x20`)

También acepta cierre con cola estructural compatible (`", ` o `}}`) cuando el token viene pegado a estructura.

### Selección de tokens (`get_valid_string_tokens`)
- explora top-k logits (k creciente: 100, 200, ...)
- decodifica tokens candidatos y los filtra por FSM
- si no encuentra ninguno, devuelve lista vacía

### Generación (`generate_string`)
- si no hay token válido -> error
- si detecta repetición degenerada clara (`has_degenerate_repetition`) -> error (safety net anti-cuelgue)
- si no llega a estado `END` dentro del límite -> error
- si termina bien, normaliza con `extract_json_string_literal()`

## 4.5 Comprobaciones de número

En `number_value.py`:

### FSM (`update_number_state`)
Valida transiciones de número JSON:
- signo opcional
- entero (`0` o dígitos sin cero inicial)
- decimales
- exponente (`e/E`, signo opcional, dígitos)

Además, si el número ya está en estado completo:
- acepta delimitador estructural `,` o `}` como fin
- solo si la cola del token es estructural (`espacios`, `,`, `}`, `]`)
- no consume el delimitador

### Generación (`generate_number`)
- elige tokens válidos por FSM usando top-k logits
- si no hay token válido, corta
- si no termina en `END` (o supera pasos máximos) -> error y aborta prompt

## 4.6 Comprobaciones de booleano

En `boolean_value.py`:

- árbol de prefijos con solo `true` y `false`
- genera con `generate_from_tree()`
- valida al final:
  - secuencia completa
  - texto decodificado exactamente `true` o `false`

Si falla, aborta el prompt.

---

## 5) Paso de tokens a JSON final (`json_output.py`)

Aquí es donde se transforma lo generado en un objeto Python serializable.

## 5.1 `create_json_object(...)`

Entrada:
- `prompt` (texto original)
- `f_name` (`FunctionDef` seleccionada)
- `function_tokens` (tokens del nombre de función)
- `param_token_lists` (lista de tokens de nombres de parámetros)
- `type_token_lists` (lista de tokens/literales de valores)
- `decode_tokens` (función para decodificar tokens)

Proceso:
1. Crea el esqueleto:
   - `prompt`
   - `name` (decodificado y sin comillas)
   - `parameters = {}`
2. Recorre parámetros en orden generado.
3. Decodifica nombre y valor bruto.
4. Busca el tipo esperado en el esquema (`f_name.parameters[param_name]`).
5. Llama a `parse_generated_value()` para convertir al tipo Python correcto.
6. Inserta en `result["parameters"][param_name]`.

Comprobaciones:
- si falla parseo o el parámetro no existe en el esquema (`KeyError`), lanza `ValueError` con contexto.

## 5.2 `parse_generated_value(param, raw_t)`

### String
- limpia espacios externos (`strip`)
- extrae literal JSON con `extract_json_string_literal()`
- parsea con `json.loads(literal)`
- verifica que el resultado sea `str`

Si falla:
- `JSONDecodeError` -> `ValueError("invalid generated JSON string: ...")`
- no es `str` -> `ValueError("decoded JSON string is not a string")`

### Number
- limpia texto
- intenta `int(text)`
- si no, intenta `float(text)`

Si falla:
- `ValueError("invalid number literal: ...")`

### Boolean
- limpia texto
- acepta solo `"true"` o `"false"`
- convierte a `True` / `False`

Si falla:
- `ValueError("invalid boolean literal: ...")`

## 5.3 Por qué se usa `json.loads` en strings

No se usa para "arreglar" JSON libre del modelo. Se usa para convertir un **literal JSON string ya generado y restringido** a un valor Python real.

Ejemplo: si el literal contiene escapes como `\n` o `\"`, `json.loads` los interpreta correctamente.

---

## 6) Escritura a archivo (`dump_json`)

`dump_json(output_path, data)`:

- crea la carpeta padre si no existe (`mkdir(parents=True, exist_ok=True)`)
- abre el archivo en modo escritura UTF-8
- serializa con `json.dump(data, file, indent=4)`

Se llama una sola vez al final de `run()`.

---

## 7) Comprobaciones previas (antes de generar/construir JSON)

Aunque no están en `json_output.py`, son parte de la garantía del resultado:

En `src/parser.py` (`load_parse_json` / `validate`):

- el archivo debe existir/ser legible (captura `OSError`)
- el contenido debe ser JSON válido (`JSONDecodeError`)
- cada entrada debe cumplir el esquema Pydantic (`ValidationError`)
- la lista de funciones no puede estar vacía
- la lista de prompts no puede estar vacía

Si algo falla, el programa termina con `sys.exit(...)` y mensaje de error.

---

## 8) Qué hace el sistema cuando algo falla

- **Error de entrada (parser):** termina el programa completo.
- **Error en un prompt durante generación/parseo:** imprime error y salta ese prompt.
- **Prompts válidos:** se acumulan en `self.json` y se escriben al final.

Esto evita fabricar valores truncados, pero significa que un fallo puede dejar ese prompt fuera del output final.
