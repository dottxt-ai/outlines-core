<div align="center" style="margin-bottom: 1em;">

<img src="./docs/assets/images/logo.png" alt="Outlines-core Logo" width=500></img>

[![Latest Version]][crates.io] [![License]][github] ![MSRV][version] ![downloads-badge]

[Latest Version]: https://img.shields.io/crates/v/outlines-core.svg
[crates.io]: https://crates.io/crates/outlines-core
[License]: https://img.shields.io/github/license/dottxt-ai/outlines-core.svg?color=blue&cachedrop
[github]: https://github.com/dottxt-ai/outlines-core/blob/main/LICENSE
[MSRV]: MSRV
[version]: https://img.shields.io/crates/msrv/outlines-core.svg?label=msrv&color=lightgrayy
[downloads-badge]: https://img.shields.io/pypi/dm/outlines-core?color=A6B4A3&logo=python&logoColor=white&style=flat-square

*Structured generation (in Rust).*

</div>

## Outlines-core

This package provides the core functionality for structured generation, formerly implemented in [Outlines][outlines],
with a focus on performance and portability, it offers a convenient way to:

- build regular expressions from JSON schemas

- construct an `Index` object by combining a `Vocabulary` and regular expression to efficiently map tokens from a given vocabulary to state transitions in a finite-state automation

### Example

Basic example of how it all fits together.

```rust
use outlines_core::prelude::*;

// Define a JSON schema
let schema = r#"{
    "type": "object",
    "properties": {
        "name": { "type": "string" },
        "age": { "type": "integer" }
    },
    "required": ["name", "age"]
}"#;

// Generate a regular expression from it
let regex = json_schema::regex_from_str(&schema, None)?;

// Create `Vocabulary` from pretrained large language model (but manually is also possible)
let vocabulary = Vocabulary::from_pretrained("openai-community/gpt2", None)?;

// Create new `Index` from regex and a given `Vocabulary`
let index = Index::new(&regex, &vocabulary)?;

let initial_state = index.initial_state();
let allowed_tokens = index.allowed_tokens(&initial_state).expect("Some allowed token ids");
let token_id = allowed_tokens.first().expect("First token id");
let next_state = index.next_state(&initial_state, token_id);
let final_states = index.final_states();
```

### Vocabulary

You can create a `Vocabulary` in three ways:

1. **`Vocabulary::from_pretrained(model, parameters)`** - Loads from a pretrained model (as in the example above)

2. **Manual creation** - You can create a vocabulary from token mappings:

    1. **`Vocabulary::new(eos_token_id)`** - Creates an empty vocabulary, then add tokens with `try_insert()`:

        ```rust
        let mut vocabulary = Vocabulary::new(50256);
        vocabulary.try_insert("hello", 0)?;
        vocabulary.try_insert(vec![32], 1)?;
        ```

    2. **`Vocabulary::try_from((eos_token_id, tokens))`** - Creates a vocabulary by directly providing the token mappings.

        - It can be done either with the tokens as strings:

            ```rust
            use rustc_hash::FxHashMap as HashMap;

            let eos_token_id: u32 = 50256;
            let mut tokens: HashMap<String, Vec<u32>> = HashMap::default();
            tokens.insert("hello".to_string(), vec![0]);
            tokens.insert("world".to_string(), vec![1]);

            let vocabulary = Vocabulary::try_from((eos_token_id, tokens))?;
            ```

        - Or with the tokens as byte vector keys:

            ```rust
            use rustc_hash::FxHashMap as HashMap;

            let eos_token_id: u32 = 50256;
            let mut tokens: HashMap<Vec<u8>, Vec<u32>> = HashMap::default();
            tokens.insert(b"hello".to_vec(), vec![0]);
            tokens.insert(b"world".to_vec(), vec![1]);

            let vocabulary = Vocabulary::try_from((eos_token_id, tokens))?;
            ```

**Important**: When creating a `Vocabulary` manually from tokenizer data, ensure tokens are converted to their string representations to replace special tokens that wouldn't be recognized by the DFA.

## Python Bindings

Additionally, project provides interfaces to integrate the crate's functionality with Python.

``` python
import json

from outlines_core.json_schema import build_regex_from_schema
from outlines_core import Guide, Index, Vocabulary

schema =  {
  "title": "Foo",
  "type": "object",
  "properties": {"date": {"type": "string", "format": "date"}}
}
regex = build_regex_from_schema(json.dumps(schema))

vocabulary = Vocabulary.from_pretrained("openai-community/gpt2")
index = Index(regex, vocabulary)
guide = Guide(index)

# Get current state of the Guide:
current_state = guide.get_state()

# Get allowed tokens for the current state of the Guide:
allowed_tokens = guide.get_tokens()

# Advance Guide to the next state via some token_id and return allowed tokens for that new state:
next_allowed_tokens = guide.advance(allowed_tokens[-1])

# To check if Guide is finished:
guide.is_finished()

# If it's finished then this assertion holds:
assert guide.get_tokens() == [vocabulary.get_eos_token_id()]
```

## How to contribute?

### Setup

Fork the repository on GitHub and clone the fork locally:

```bash
git clone git@github.com/YourUserName/outlines-core.git
cd outlines-core
```

Create a new virtual environment and install the dependencies in editable mode:

``` bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[test]"
pre-commit install
```

#### Windows source builds

To build from source on Windows x64 or ARM64, you need to set up Python, Rust, and
Visual Studio C++ build tools matching your architecture, with Cargo, LLVM,
CMake, and Ninja on `PATH` (also NASM for x64). Start PowerShell from the matching
Visual Studio Native Tools Command Prompt and activate your Python virtual
environment. Then set the necessary environment variables and build from the
repository root. For example, on ARM64 (for x64, replace
`aarch64_pc_windows_msvc` with `x86_64_pc_windows_msvc`):

```powershell
$env:CC_aarch64_pc_windows_msvc = "clang-cl"
$env:CXX_aarch64_pc_windows_msvc = "clang-cl"
$env:CMAKE_GENERATOR = "Ninja"
$env:CARGO_TARGET_DIR = Join-Path $PWD "target\windows-clang-cl"
python -m pip install .
```

### Before pushing your code

If working with Python bindings don't forget to build Rust extension before testing, for example, in debug mode:

```bash
make build-extension-debug
```

Run Python tests:

``` bash
pytest
```

Run Rust tests:

``` bash
cargo test
```

Or alternatively using Makefile for both:

``` bash
make test
```

Finally, run the code style checks:

``` bash
pre-commit run --all-files
```

Or using Makefile:

``` bash
make pcc
```

If necessary you can run benchmarks locally:

``` bash
make pybench
```

## Join us

- 💡 **Have an idea?** Come chat with us on [Discord][discord]
-  **Found a bug?** Open an [issue](https://github.com/dottxt-ai/outlines-core/issues)

[outlines]: https://github.com/dottxt-ai/outlines
[discord]: https://discord.gg/R9DSu34mGd
