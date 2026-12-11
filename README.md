*This project has been created as part of the 42 curriculum by albben-a.*

<div align="center">

<pre>
 ██████╗ █████╗ ██╗     ██╗     ███╗   ███╗███████╗
██╔════╝██╔══██╗██║     ██║     ████╗ ████║██╔════╝
██║     ███████║██║     ██║     ██╔████╔██║█████╗  
██║     ██╔══██║██║     ██║     ██║╚██╔╝██║██╔══╝  
╚██████╗██║  ██║███████╗███████╗██║ ╚═╝ ██║███████╗
 ╚═════╝╚═╝  ╚═╝╚══════╝╚══════╝╚═╝     ╚═╝╚══════╝
   ███╗   ███╗ █████╗ ██╗   ██╗██████╗ ███████╗
   ████╗ ████║██╔══██╗╚██╗ ██╔╝██╔══██╗██╔════╝
 ██╔████╔██║███████║ ╚████╔╝ ██████╔╝█████╗
 ██║╚██╔╝██║██╔══██║  ╚██╔╝  ██╔══██╗██╔══╝
   ██║ ╚═╝ ██║██║  ██║   ██║   ██████╔╝███████╗
   ╚═╝     ╚═╝╚═╝  ╚═╝   ╚═╝   ╚═════╝ ╚══════╝
</pre>
</div>

> **A constrained decoding approach to function calling with language models.**

## Table of Contents

- [Description](#description)
- [Features](#features)
- [Project Structure](#project-structure)
- [Instructions](#instructions)
  - [Requirements](#requirements)
  - [Dependency Management with uv](#dependency-management-with-uv)
  - [Installation](#installation)
  - [Execution](#execution)
  - [Custom Input and Output Files](#custom-input-and-output-files)
  - [Additional Makefile Commands](#additional-makefile-commands)
- [Example Usage](#example-usage)
- [Algorithm Explanation](#algorithm-explanation)
  - [Initialization](#1-initialization)
  - [Context Construction](#2-context-construction)
  - [Function Name Generation](#3-function-name-generation)
  - [Parameter Name Generation](#4-parameter-name-generation)
  - [Value Generation](#5-value-generation)
  - [JSON Construction](#6-json-construction)
  - [Complete Generation Flow](#7-complete-generation-flow)
  - [Prefix Tree Generation](#prefix-tree-generation)
  - [Finite State Machines](#finite-state-machines)
- [Design Decisions](#design-decisions)
- [Performance Analysis](#performance-analysis)
- [Challenges Faced](#challenges-faced)
- [Testing Strategy](#testing-strategy)
- [Resources](#resources)
- [AI Usage](#ai-usage)

---

## Description

CallMeMaybe is a function-calling project that converts natural-language prompts into structured JSON function calls.

Given a set of available function definitions and a user prompt, the program uses a language model to identify the appropriate function and generate its arguments. The output follows a predefined JSON structure and respects the parameter names and types specified in the function definitions.

The main challenge is to constrain the model's generation so that it produces valid function names, parameter names and values, rather than relying exclusively on unrestricted text generation.

To achieve this, the project implements a **constrained decoding system** on top of a language model. It combines token prefix trees, finite-state machines and programmatically constructed JSON.

The model used by default is `Qwen/Qwen3-0.6B`.

## Features

- Converts natural-language prompts into structured function calls.
- Supports functions with `number`, `string` and `boolean` parameters.
- Restricts function names and parameter names to the available definitions.
- Validates generated string and number values during decoding.
- Handles JSON string escaping and Unicode escape sequences.
- Builds the final JSON structure programmatically.
- Processes multiple prompts from an input file.
- Supports custom function definitions, input files and output paths.

## Project Structure

```text
call-me-maybe/
├── Makefile
├── pyproject.toml
├── uv.lock
├── data/
│   └── input/                  # Provided input files
│       ├── functions_definition.json
│       └── function_calling_tests.json
├── llm_sdk/                    # SDK provided for the project
│   ├── pyproject.toml
│   └── llm_sdk/
│       └── __init__.py
└── src/
    ├── __init__.py
    ├── __main__.py
    ├── parser.py
    ├── models.py
    └── constrained_decoder/
        ├── __init__.py
        ├── decoder.py
        ├── tree.py
        ├── function_name.py
        ├── parameter_name.py
        ├── string_value.py
        ├── number_value.py
        ├── boolean_value.py
        └── json_output.py
```

The implementation developed for this project is located in `src/`.

The `llm_sdk/` directory contains the SDK provided with the project. It supplies the language model interface used by the decoder; it is not part of the implementation developed here.

Likewise, the files in `data/input/` are provided project resources. They contain the function definitions and the prompts used to evaluate the program.

## Instructions

### Requirements

- **Python 3.11 or newer.**
- **[uv](https://docs.astral.sh/uv/)**, for Python project and dependency management.
- Internet access on the first execution, so the model and tokenizer can be downloaded from Hugging Face.
- Sufficient memory to load the language model.

The bundled SDK automatically selects an available execution device:

- Apple Silicon: MPS.
- Compatible NVIDIA GPU: CUDA.
- Otherwise: CPU.

### Dependency Management with uv

This project uses `uv` to manage dependencies and the virtual environment.

Some useful commands:

| Command | Description |
|---|---|
| `uv init` | Initializes a new project and creates its configuration file. |
| `uv add <package>` | Adds a dependency to the project and installs it in the virtual environment. |
| `uv run <script.py>` | Runs a Python script inside the project environment, making sure the required dependencies are available. |
| `uv sync` | Synchronizes the environment with the dependencies declared in the project and lock files. |

`uv.lock` records the resolved dependency versions, helping reproduce the same environment across installations.

### Installation

Clone the repository and move into the project directory:

```bash
git clone <repository-url>
cd call-me-maybe
```

Install the dependencies:

```bash
make install
```

This target checks whether `uv` is available and installs it through `pip` if necessary. It then runs `uv sync` to create or synchronize the project environment.

Alternatively, if `uv` is already installed:

```bash
uv sync
```

### Execution

Run the program with the default input files:

```bash
make run
```

Or directly through the Python module:

```bash
uv run python -m src
```

By default, the program uses:

- **Function definitions:** `data/input/functions_definition.json`
- **Input prompts:** `data/input/function_calling_tests.json`
- **Output file:** `data/output/function_calls.json`

The model is loaded once and then used to process the prompts sequentially. The first execution may take longer because the model needs to be downloaded.

### Custom Input and Output Files

The program accepts three command-line arguments:

| Argument | Description |
|---|---|
| `--functions_definition` | Path to the JSON file containing the available function definitions. |
| `--input` | Path to the JSON file containing the prompts to process. |
| `--output` | Destination path for the generated function calls. |

Example:

```bash
uv run python -m src \
    --functions_definition data/input/functions_definition.json \
    --input data/input/function_calling_tests.json \
    --output data/output/function_calls.json
```

The same options can be passed through the Makefile:

```bash
make run \
    FUNCTIONS=data/input/functions_definition.json \
    INPUT=data/input/function_calling_tests.json \
    OUTPUT=data/output/function_calls.json
```

### Additional Makefile Commands

| Command | Description |
|---|---|
| `make install` | Installs uv if necessary and synchronizes dependencies. |
| `make run` | Runs the application. |
| `make debug` | Runs the application using Python's debugger. |
| `make lint` | Runs Flake8 and MyPy checks. |
| `make lint-strict` | Runs stricter linting and type checks. |
| `make clean` | Removes generated caches and temporary files. |
| `make fclean` | Removes generated caches, temporary files and .venv. |

## Example Usage

The following examples illustrate the expected behavior using the functions provided in the project.

### Available Functions

The input definitions include five functions:

| Function | Parameters | Description |
|---|---|---|
| `fn_add_numbers` | `a: number`, `b: number` | Adds two numbers. |
| `fn_greet` | `name: string` | Generates a greeting. |
| `fn_reverse_string` | `s: string` | Reverses a string. |
| `fn_get_square_root` | `a: number` | Calculates the square root of a number. |
| `fn_substitute_string_with_regex` | `source_string: string`, `regex: string`, `replacement: string` | Replaces matches in a string using a regular expression. |

### Example Prompts and Expected Outputs

**1. Addition**

Prompt:

```text
I need to calculate the sum of 2 and 3.
```

Expected output:

```json
{
    "prompt": "I need to calculate the sum of 2 and 3.",
    "name": "fn_add_numbers",
    "parameters": {
        "a": 2,
        "b": 3
    }
}
```

**2. Greeting**

Prompt:

```text
Say hello to shrek.
```

Expected output:

```json
{
    "prompt": "Say hello to shrek.",
    "name": "fn_greet",
    "parameters": {
        "name": "shrek"
    }
}
```

**3. Replace numbers using a regular expression**

Prompt:

```text
Replace every number in "Hello 34 I'm 233 years old" with "NUMBERS".
```

Expected output:

```json
{
    "prompt": "Replace every number in \"Hello 34 I'm 233 years old\" with \"NUMBERS\".",
    "name": "fn_substitute_string_with_regex",
    "parameters": {
        "source_string": "Hello 34 I'm 233 years old",
        "regex": "([0-9]+)",
        "replacement": "NUMBERS"
    }
}
```

These examples show the expected function names and argument values. The actual output is generated by the model and serialized into the configured output file.

## Algorithm Explanation

The central component of the project is the **constrained decoder**. Instead of allowing the language model to generate an unrestricted response, the decoder controls which tokens can be selected at each stage.

The process combines two complementary techniques:

- **Prefix trees:** restrict the generation of function names, parameter names and boolean values to predefined alternatives.
- **Finite-state machines (FSMs):** validate the syntax of generated strings and numbers while they are being produced.

The final JSON structure is assembled programmatically, reducing the amount of structural syntax that the model needs to generate.

### 1. Initialization

When the decoder starts:

1. The language model and tokenizer are initialized.
2. The available function definitions are loaded.
3. Function names are tokenized.
4. A shared prefix tree is built from the tokenized function names.

This tree is reused for every prompt, avoiding the need to rebuild it during each generation.

### 2. Context Construction

For each input prompt, the decoder builds a context containing:

- Instructions for the model.
- Examples of the expected function-calling format.
- Available function definitions and their parameter signatures.
- The user's natural-language prompt.

The decoder then starts constructing the JSON output itself.

It injects the initial structure:

```json
{"name":
```

The model is only responsible for generating the function name, under the restrictions imposed by the prefix tree.

### 3. Function Name Generation

Function names are generated using a token prefix tree.

A prefix tree represents valid token sequences as paths. At each generation step, only tokens that continue at least one valid function name are allowed.

For example, if the available functions include:

```text
fn_add_numbers
fn_greet
fn_reverse_string
```

the model cannot generate an arbitrary function name. Its next token must follow one of the valid paths in the tree.

The process works as follows:

1. The model calculates the logits for the next token.
2. The decoder retrieves the valid next tokens from the tree.
3. All invalid tokens are excluded.
4. The highest-scoring valid token is selected.
5. The process continues until a complete sequence is reached.

Once generation finishes, the resulting token sequence is matched against the available function definitions to retrieve the corresponding function and its parameters.

### 4. Parameter Name Generation

After selecting a function, the decoder injects the next part of the JSON structure:

```json
, "parameters": {
```

Parameter names are generated using another prefix tree.

Unlike the function-name tree, this tree is built dynamically from the parameters of the selected function that have not yet been generated.

This ensures that:

- Only parameters belonging to the selected function can be generated.
- A parameter cannot be generated more than once.
- The model cannot introduce arbitrary parameter names.
- The decoder knows which type of value must be generated next.

Once a parameter name is selected, the decoder dispatches value generation according to its declared type.

### 5. Value Generation

The decoder supports three parameter types: `string`, `number` and `boolean`.

Each type has its own generation strategy.

#### String Values: Finite-State Machine

String generation is controlled by a finite-state machine that follows JSON string syntax.

It uses the following states:

| State | Purpose |
|---|---|
| `START` | Expects the opening quotation mark. |
| `IN_STRING` | Accepts valid characters inside the string. |
| `ESCAPE` | Handles escaped characters after a backslash. |
| `UNICODE` | Validates hexadecimal digits in Unicode escape sequences. |
| `END` | Marks the end of the string. |

The FSM validates:

- Opening and closing quotation marks.
- Standard JSON escape sequences, such as `\"`, `\\`, `\n` and `\t`.
- Unicode escape sequences using `\u` followed by hexadecimal digits.
- The rejection of unescaped control characters.

At each step, the decoder examines candidate tokens from the model's logits and checks whether they are valid according to the current FSM state.

The candidate search starts with the top 100 tokens. If none are valid, the search range is increased until a valid candidate is found or the vocabulary has been checked.

String generation is limited to 96 steps and includes a repetition check to help prevent degenerate generation loops.

The FSM validates the JSON syntax of the string, not its semantic meaning. For example, it can ensure that a string is correctly escaped, but it does not determine whether its content is the most appropriate argument for the user's request.

#### Number Values: Finite-State Machine

Numbers are generated using a separate FSM that follows the JSON number grammar.

Its states are:

| State | Purpose |
|---|---|
| `START` | Expects the beginning of a number. |
| `SIGN` | Handles an optional minus sign. |
| `ZERO` | Handles the special case of zero. |
| `INTEGER` | Reads integer digits. |
| `DECIMAL_POINT` | Expects digits after a decimal point. |
| `DECIMAL` | Reads decimal digits. |
| `EXPONENT` | Handles the beginning of an exponent. |
| `EXPONENT_SIGN` | Handles an optional exponent sign. |
| `EXPONENT_DIGITS` | Reads exponent digits. |
| `END` | Marks a complete number. |

This allows valid JSON numbers such as:

```text
42
-15
3.14
1.5e3
-2.7E-4
```

The FSM prevents invalid number formats, including incomplete decimals and malformed exponents.

As with string generation, candidate tokens are selected from the model's logits and checked against the current state. The search starts with the top 100 candidates and expands when necessary.

Number generation is limited to 64 steps.

When a number is complete, the decoder can stop generation upon detecting a structural delimiter without consuming that delimiter as part of the value.

#### Boolean Values: Prefix Tree

Boolean values have only two valid JSON representations:

```json
true
false
```

The decoder tokenizes these two alternatives and builds a prefix tree containing their valid token sequences.

Generation then follows the same restricted token-selection process used for function and parameter names.

The resulting literal is checked to ensure it is exactly `true` or `false`.

### 6. JSON Construction

The decoder does not ask the model to generate the entire JSON object.

Instead, it injects structural elements itself, including:

- Opening and closing braces.
- Parameter separators.
- Colons.
- Commas.
- Quotation marks where required.

After each generated value, the decoder updates the JSON text and re-encodes it before continuing with the next generation step.

Once all parameters have been generated, the resulting text is converted into a Python dictionary.

The output object contains three fields:

```json
{
    "prompt": "Original user prompt",
    "name": "selected_function",
    "parameters": {
        "parameter_name": "parameter_value"
    }
}
```

The output module converts values into their appropriate Python types, parses string literals to interpret JSON escapes and serializes the final list of results using `json.dump`.

The resulting file is formatted with indentation for readability.

### 7. Complete Generation Flow

The following diagram summarizes the complete process, from loading the input files to writing the generated JSON output.

```mermaid
flowchart TD
    A["Load function definitions and prompts"] --> B["Initialize model and tokenizer"]
    B --> C["Build function-name prefix tree"]
    C --> D["Process next prompt"]
    D --> E["Build model context"]
    E --> F["Generate function name using prefix tree"]
    F --> G["Retrieve selected function definition"]
    G --> H["Build parameter prefix tree"]
    H --> I["Generate next parameter name"]
    I --> J{"Parameter type"}
    J -->|String| K["String FSM"]
    J -->|Number| L["Number FSM"]
    J -->|Boolean| M["Boolean prefix tree"]
    K --> N["Insert generated value"]
    L --> N
    M --> N
    N --> O{"More parameters?"}
    O -->|Yes| I
    O -->|No| P["Build and parse JSON object"]
    P --> Q{"More prompts?"}
    Q -->|Yes| D
    Q -->|No| R["Write output JSON file"]
```

If generation fails for a prompt, that prompt is skipped and processing can continue with the remaining prompts. Consequently, the output file may contain fewer entries than the input file.

### Prefix Tree Generation

Prefix trees restrict token generation to a predefined set of valid sequences. They are used for function names, parameter names and boolean values.

At each step, the decoder retrieves the valid next tokens from the tree and masks all other tokens before selecting the highest-scoring candidate.

```mermaid
flowchart TD
    A["Build Prefix Tree"] --> B["Get Model Logits"]
    B --> C["Retrieve Valid Next Tokens"]
    C --> D["Mask Invalid Tokens"]
    D --> E["Select Highest-Scoring Valid Token"]
    E --> F{"Sequence Complete?"}
    F -->|No| B
    F -->|Yes| G["Return Generated Sequence"]
```

This approach guarantees that the generated sequence follows one of the alternatives represented in the tree. For parameter names, the tree is dynamically built from the parameters that remain available for the selected function.

### Finite State Machines

Finite-state machines are used for `string` and `number` values, whose valid representations follow more complex syntax rules.

Rather than restricting generation to a fixed list of alternatives, the FSM checks each candidate token against the current state and only accepts tokens that preserve a valid JSON representation.

```mermaid
flowchart TD
    A["Start Generation"] --> B["Get Candidate Tokens"]
    B --> C["Validate Candidates Against FSM"]
    C --> D{"Valid Token Found?"}
    D -->|No| E["Expand Candidate Search"]
    E --> C
    D -->|Yes| F["Select Valid Token"]
    F --> G["Update FSM State"]
    G --> H{"End State Reached?"}
    H -->|No| B
    H -->|Yes| I["Return Generated Value"]
```

The string and number generators use separate state definitions and validation rules. Boolean values are handled using a prefix tree instead.

## Design Decisions

### Constrained Generation Instead of Unrestricted Generation

The main design decision was to restrict the model's output **at generation time** instead of generating arbitrary text and attempting to repair it afterwards.

This is particularly important for function names and parameter names, which must match the available definitions exactly.

### Prefix Trees for Predefined Alternatives

Prefix trees are a natural fit for values that belong to a finite set of known alternatives.

They allow the decoder to restrict the model to valid token sequences without having to generate a complete value and validate it afterwards.

The same approach can be reused for function names, parameter names and boolean values.

### Finite-State Machines for Structured Values

Strings and numbers have more complex syntax than predefined names.

Finite-state machines provide a way to validate each generation step according to the grammar of the value being produced.

Keeping separate FSMs for strings and numbers makes their rules easier to understand, implement and maintain.

### Programmatic JSON Construction

The model is not responsible for generating the complete JSON structure.

The decoder inserts structural elements itself and only delegates the generation of values to the model. This reduces the number of opportunities for malformed JSON syntax.

### Sequential Prompt Processing

The model is initialized once and reused for all prompts.

Prompts are processed sequentially, avoiding repeated model initialization and keeping the generation flow straightforward.

## Performance Analysis

Performance should be evaluated through three main aspects: **accuracy, generation speed and reliability**.

No benchmark results are included here, so the following points describe the expected behavior and the factors that should be measured rather than claiming unverified results.

### Accuracy

Accuracy measures whether the model selects the correct function and extracts the correct parameter values from each prompt.

The constrained decoder guarantees that generated function and parameter names belong to the available definitions. It also restricts strings, numbers and booleans to syntactically valid representations.

However, these constraints do not guarantee semantic correctness.

For example, a string can be valid JSON but still contain the wrong value. Similarly, a number can follow the JSON grammar while being unrelated to the user's request.

Accuracy should therefore be measured by comparing the generated function names and parameter values against the expected outputs.

### Speed

Generation speed depends on several factors:

- Model size and hardware.
- Model loading time.
- Number of prompts.
- Number of generated tokens.
- Tokenizer performance.
- The cost of filtering candidate tokens during constrained decoding.

The model is loaded once per execution, which avoids repeating the initialization cost for every prompt.

However, constrained decoding introduces additional processing because candidate tokens must be checked against the corresponding prefix tree or FSM.

The program measures total execution time using `time.perf_counter()`.

For meaningful comparisons, model download and initialization time should be distinguished from the time spent processing prompts.

### Reliability

Reliability focuses on whether the output remains structurally valid, including when generated values contain special characters or complex number formats.

The implementation improves reliability through:

- Restricted function and parameter names.
- Dynamic removal of already-generated parameters.
- FSM validation of strings and numbers.
- Explicit validation of boolean literals.
- Programmatic construction of JSON syntax.
- JSON parsing and serialization before writing the output file.

These mechanisms reduce formatting errors, but they do not eliminate every possible generation failure. A prompt may still be skipped if the decoder cannot complete its generation successfully.

## Challenges Faced

### Controlling Token Generation

One of the main challenges is that language models generate tokens based on probability distributions, while function calling requires strict output constraints.

The decoder needs to combine the model's logits with a mechanism that identifies which tokens are valid at each step.

Prefix trees solve this for predefined alternatives, while FSMs handle values with more complex syntax.

### Handling Tokenization

A text value does not necessarily correspond to a single token. Function names, parameter names and JSON literals can be split into several tokens.

The decoder therefore operates on token sequences rather than comparing generated text directly with complete strings.

This also makes it necessary to keep the generated token sequence synchronized with the text being constructed.

### Implementing JSON String Validation

Strings require special handling because JSON allows escaped characters and Unicode sequences.

The FSM must distinguish between normal characters, escape sequences and the end of the string, while preventing invalid control characters.

### Validating Number Formats

Numbers have several valid forms, including negative values, decimals and scientific notation.

The number FSM needs to distinguish between incomplete and complete numbers so that generation stops only when a valid number has been produced.

### Maintaining Valid JSON Throughout Generation

Since the model generates individual names and values rather than a complete object, the decoder must manage the surrounding JSON structure itself.

Keeping the generated text, tokenized input and injected structural elements synchronized is essential for the next generation step to work correctly.

## Testing Strategy

The provided `function_calling_tests.json` file contains 11 prompts covering the five available functions.

These prompts provide a functional test set for checking whether the decoder selects the expected function and extracts its arguments.

### Functional Testing

Run the default test set:

```bash
make run
```

Then inspect the generated file:

```text
data/output/function_calls.json
```

For each prompt, verify:

1. The correct function name was selected.
2. All expected parameters are present.
3. Parameter names match the function definition.
4. Parameter values match the expected values.
5. Values use the correct JSON types.
6. The output is valid JSON.

### Edge Cases

Additional tests should cover:

| Area | Cases to test |
|---|---|
| Strings | Empty strings, quotation marks, backslashes, newlines and Unicode characters. |
| Numbers | Negative values, zero, decimals and scientific notation. |
| Booleans | Both `true` and `false`. |
| Parameters | Functions with different numbers of parameters and multiple parameters of the same type. |
| Function selection | Prompts that distinguish between functions with similar names or purposes. |
| Generation limits | Values that approach the configured token limits. |

### Code Quality

The Makefile also provides linting and type-checking commands:

```bash
make lint
make lint-strict
```

These checks help identify style issues and potential type errors.

The project includes the provided functional input dataset, but does not include a separate automated unit-test suite. The edge cases listed above are additional tests that can be used to extend the validation process.

## Resources

### References

- [Hugging Face Transformers](https://huggingface.co/docs/transformers/index) — Documentation for loading and using pretrained language models.
- [Hugging Face Model Hub](https://huggingface.co/models) — Model repository, including `Qwen/Qwen3-0.6B`.
- [Qwen3](https://huggingface.co/Qwen/Qwen3-0.6B) — Model used by default in this project.
- [Python documentation](https://docs.python.org/3/) — Python language and standard library reference.
- [Python JSON documentation](https://docs.python.org/3/library/json.html) — JSON parsing and serialization.
- [uv documentation](https://docs.astral.sh/uv/) — Python package and project management.
- [Pydantic documentation](https://docs.pydantic.dev/) — Data validation and model definitions.

## AI Usage

AI assistance was used as a support tool during the preparation and review of this README, including organizing the explanations and improving the clarity of the technical documentation.

The project implementation and its algorithmic decisions are described according to the actual source code. The use of AI for documentation assistance should not be interpreted as authorship of the supplied SDK or input data.
