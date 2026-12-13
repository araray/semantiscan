> **Note (v0.23.x):** Before adding an ANTLR parser, consider whether
> **tree-sitter** meets your needs.  Tree-sitter provides AST-aware
> chunking for 100+ languages out of the box — no grammar files to build,
> no JRE dependency.  Install with `pip install semantiscan[tree-sitter]`
> and set `default_strategy = "tree_sitter"`.
>
> Use ANTLR when you need custom hybrid content chunks, very fine-grained
> AST control, or support for a language not covered by tree-sitter.
> See the [chunking guide](semantiscan_non-antlr_chunking_guide.md#2-tree-sitter-strategy-recommended)
> for a detailed comparison.

---

## **Adding an ANTLR 4 Parser to Semantiscan**

This guide details the process of integrating a new language parser, based on ANTLR v4 grammars, into the semantiscan project. This allows semantiscan to perform syntax-aware chunking for the newly added language.

**Prerequisites:**

* Python 3.11+  
* Java Runtime Environment (JRE) installed.  
* ANTLR v4 Complete JAR file downloaded from the [ANTLR website](https://www.antlr.org/download.html). You'll need the path to this JAR file (e.g., antlr-4.x.y-complete.jar).  
* semantiscan installed from a checkout (`pip install -e .`), plus the ANTLR runtime, which is optional and is not installed with it: `pip install antlr4-python3-runtime==4.13.2`. The runtime version must match the JAR that generated the parsers.

**Steps:**

### **1\. Obtain the ANTLR Grammar Files (.g4)**

* **Source:** Find the ANTLR v4 grammar files (.g4) for the language you want to add. A common repository is the official [ANTLR Grammars repository (grammars-v4)](https://github.com/antlr/grammars-v4). Look within the appropriate language directory (e.g., grammars-v4/golang/).  
* **Files Needed:** You typically need at least two files:  
  * LanguageLexer.g4: Defines how the input text is broken into tokens.  
  * LanguageParser.g4: Defines the grammatical structure using the tokens from the lexer.  
  * Sometimes, grammars are combined into a single file or might include other helper .g4 files (imports). Ensure you get all necessary files.  
* **Check for Special Requirements:** Examine the README.md or any accompanying files within the grammar's directory (in grammars-v4 or wherever you obtained it). Some grammars require:  
  * **Preprocessing:** Specific scripts might need to be run on the .g4 files *before* generating the parser (like the Python3 grammar requires transformGrammar.py).  
  * **Base Classes:** Custom Python base classes (e.g., LanguageLexerBase.py, LanguageParserBase.py) that the generated code needs to inherit from.

### **2\. Add Grammar Files to the Project**

Place the obtained .g4 files into the ./grammars/ directory within your semantiscan project root.

```bash
  semantiscan/
  ├── grammars/ # <-- Add new grammar files here
  │   ├── GoLexer.g4
  │   ├── GoParser.g4
  │   ├── Java.g4
  │   ├── Python3.g4
  │   └── ...
  ├── scripts/
  ├── semantiscan/
  └── ...
```

### **3\. Handle Preprocessing and Base Classes (If Required)**

* **Preprocessing:** If the grammar requires a preprocessing script (like ./scripts/Python3/transformGrammar.py):  
  * Place the script in an appropriate location (e.g., create a ./scripts/Go/ directory if adding Go).  
  * You will need to **manually run this script** on the .g4 files *before* proceeding to the next step. The main build script (build\_antlr\_parsers.py) currently only has special handling for Python3's script. For other languages, you'd run it like:  
    \# Example for a hypothetical Go transform script  
    \# python ./scripts/Go/transform\_go\_grammar.py ./grammars/GoLexer.g4 ./grammars/GoParser.g4

    *Note: You might need to adapt the main build script (build\_antlr\_parsers.py) if preprocessing becomes common for many languages.*  
* **Base Classes:** If the grammar requires custom base classes (like ./scripts/Python3/Python3LexerBase.py and Python3ParserBase.py):  
  * Place these required Python files (.py) alongside the preprocessing script (e.g., in ./scripts/Go/).  
  * The scripts/build\_antlr\_parsers.py script needs to be aware of these base classes to copy them into the correct output directory alongside the generated parser code. Currently, it only does this automatically for "Python3". You would need to modify the generate\_parser\_for\_language function in build\_antlr\_parsers.py to copy the corresponding base files for your new language.

### **4. Generate the Python Parser Code**

* Run the `scripts/build_antlr_parsers.py` script, providing the path to your downloaded ANTLR JAR file.  
```bash
python scripts/build_antlr_parsers.py --antlr-jar /path/to/your/antlr-4.x.y-complete.jar
```

* **What it Does:**  
  * Detects the .g4 files in ./grammars/.  
  * Groups them by language name (derived from the filename, e.g., GoLexer.g4 -> Go).  
  * For each language:  
    * Creates a temporary directory.  
    * Copies the relevant .g4 files.  
    * **Special Case (Python3):** Runs the transformGrammar.py script automatically. (Needs modification for other languages requiring preprocessing).  
    * Invokes the ANTLR tool (`java -jar ...`) to generate Python 3 (`-Dlanguage=Python3`) lexer, parser, listener, and visitor classes.  
    * Specifies the output directory (`-o`) as `./semantiscan/core/chunking/antlr_parsers/<LanguageName>/`.
    * Sets the Python package (`-package`) for the generated code (e.g., `semantiscan.core.chunking.antlr_parsers.Go`).
    * **Special Case (Python3):** Copies the `Python3LexerBase.py` and `Python3ParserBase.py` files into the output directory. (Needs modification for other languages requiring base classes).  
    * Generates an `__init__.py` file within the output directory to make the generated classes easily importable.  
* **Output Location:** The generated Python files will be placed in a new subdirectory under `./semantiscan/core/chunking/antlr_parsers/`.

```bash
  semantiscan/  
  ├── core/  
  │   ├── chunking/  
  │   │   ├── antlr_parsers/  
  │   │   │   ├── __init__.py  
  │   │   │   ├── Go/             # <-- New directory for Go parser  
  │   │   │   │   ├── __init__.py # <-- Generated __init__.py  
  │   │   │   │   ├── GoLexer.py  
  │   │   │   │   ├── GoParser.py  
  │   │   │   │   ├── GoParserListener.py  
  │   │   │   │   ├── GoParserVisitor.py  
  │   │   │   │   └── GoLexerBase.py # <-- Copied if base classes were needed & handled
  │   │   │   ├── Java/
  │   │   │   └── Python3/  
  │   │   └── ...  
  │   └── ...  
  └── ...
```

### **5. Configure Semantiscan to Use the New Parser**

* Edit your configuration file:
  * **Unified mode (with llmcore):** Settings go under `[semantiscan.chunking.strategies]` in llmcore's `config.toml`
  * **Standalone mode:** Settings go under `[chunking.strategies]` in semantiscan's own `config.toml`
* Add a new strategy definition under the strategies section.
```toml
  # --- Chunking Configuration ---  
  [chunking]  
  # ... other settings ...

  # Define chunking strategies based on file types/extensions  
  [chunking.strategies]
    # --- ANTLR-based strategies (require generated parsers) ---
    [chunking.strategies.python_code]  
    extensions = [".py", ".pyw"]
    grammar = "Python3" # Matches the generated package name  
    entry_points = ["classDef", "functionDef", "decorated"]

    [chunking.strategies.java_code]  
    extensions = [".java"]  
    grammar = "Java"  
    entry_points = ["classDeclaration", "methodDeclaration", "interfaceDeclaration", "enumDeclaration", "constructorDeclaration"]

    # --- ADD YOUR NEW STRATEGY HERE ---  
    [chunking.strategies.go_code] # Give it a descriptive name  
    extensions = [".go"] # List the file extensions for this language  
    grammar = "Go"       # *** CRITICAL: Must match the generated package name (Go) ***
    # Define which grammar rules constitute a chunk boundary.  
    # Consult the GoParser.g4 file to find appropriate rule names.  
    # Example (hypothetical, check the actual grammar):  
    entry_points = ["functionDecl", "methodDecl", "typeDecl", "constDecl", "varDecl"]

    # --- Format-specific strategies ---  
    # ...

    # --- Agnostic strategies (fallback methods) ---  
    # ...

  # Parameters for the different chunking methods  
  [chunking.parameters]
    # ...
```

* **Key Fields:**  
  * **[chunking.strategies.<your_strategy\_name>]**: A unique name for your strategy rule (e.g., go_code).  
  * **extensions**: A list of file extensions (including the dot, e.g., [".go"]) that should use this parser.  
  * **grammar**: The name of the language parser. **This must exactly match the name of the directory created in Step 4** (e.g., "Go" for `./semantiscan/core/chunking/antlr_parsers/Go/`). This is used by semantiscan to dynamically load the correct parser module.  
  * **entry_points**: A list of strings representing the ANTLR parser rule names (from the `.g4` file) that define the boundaries of a code chunk (e.g., function definitions, class definitions). You **must** consult the *LanguageParser.g4* file to identify the correct rule names for the language constructs you want to capture as chunks.

### **6. Potential Tweaks and Verification**

* **Generated Code:** Occasionally, the Python code generated by ANTLR might require minor tweaks to work seamlessly, especially if the grammar uses advanced features or actions. This is less common but possible. If semantiscan throws errors during chunking related to the new parser, you might need to inspect the generated files in `./semantiscan/core/chunking/antlr_parsers/<LanguageName>/`. 
* **Scope Tracking:** The `AntlrChunkExtractor` in `antlr\_strategy.py` uses specific methods like `enterClassDef`, `exitClassDef`, `enterFunctionDef`, etc., to track the parent scope of a chunk (e.g., `Class<MyClass>.Function<my_method>`). You might need to add corresponding `enterRuleName`/`exitRuleName` methods to `AntlrChunkExtractor` for the key scoping constructs (classes, functions, methods, interfaces, etc.) of your new language to get accurate parent\_scope metadata in the chunks. Use the rule names from the `.g4` file.  
* **Testing:** After adding the parser and configuration, run the semantiscan ingest command on a directory containing files of the new language. Check the logs (**DEBUG** level recommended) to ensure:  
  * The correct ANTLR strategy is being selected for the files.
  * The parser runs without syntax errors (or handles them gracefully).
  * Chunks are being generated based on your configured entry\_points.
  * Run `semantiscan ask` with queries related to the new language files to verify retrieval and generation work as expected.
