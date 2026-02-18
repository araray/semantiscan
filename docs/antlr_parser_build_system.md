> **Note (v0.23.x):** ANTLR parser building is only needed when you require
> custom ANTLR-based chunking for specific languages.  For most use cases,
> **tree-sitter** provides AST-aware chunking for 100+ languages with zero
> build steps — just `pip install semantiscan[tree-sitter]`.
> See the [chunking guide](semantiscan_non-antlr_chunking_guide.md#2-tree-sitter-strategy-recommended)
> for when to use ANTLR vs. tree-sitter.

---

# ANTLR Parser Build System

## Overview

The `build_antlr_parsers.py` script generates Python parser code from ANTLR v4 grammar files (.g4). This script is designed for **cross-platform compatibility** and works seamlessly on both Windows 11+ and Linux systems.

## Key Features

- **Cross-Platform Support**: Works identically on Windows and Linux
- **Safe Subprocess Execution**: Uses argument lists instead of shell commands
- **Explicit Java Detection**: Uses `shutil.which("java")` to find the Java executable
- **Robust Error Handling**: Provides actionable error messages
- **Path Safety**: Uses `pathlib.Path` for all path operations

## Prerequisites

### Required Software

1. **Python 3.11+**
   - Must be in your PATH

2. **Java Runtime Environment (JRE)**
   - Required to run ANTLR
   - Download from: https://www.oracle.com/java/technologies/downloads/
   - Or use your system's package manager:
     ```bash
     # Linux (Ubuntu/Debian)
     sudo apt-get install default-jre

     # Linux (Fedora/RHEL)
     sudo dnf install java-latest-openjdk

     # macOS
     brew install openjdk

     # Windows
     # Download installer from Oracle and add to PATH
     ```

3. **ANTLR 4 Complete JAR**
   - Download from: https://www.antlr.org/download.html
   - Get the `-complete.jar` version (e.g., `antlr-4.13.1-complete.jar`)

### Python Dependencies

```bash
pip install antlr4-python3-runtime
```

## Usage

### Basic Usage

```bash
# Linux/macOS
python scripts/build_antlr_parsers.py --antlr-jar /path/to/antlr-4.13.1-complete.jar

# Windows
python scripts\build_antlr_parsers.py --antlr-jar C:\Tools\antlr-4.13.1-complete.jar
```

### Workflow

1. **Place Grammar Files**: Put your `.g4` grammar files in the `grammars/` directory
2. **Run the Script**: Execute with the path to your ANTLR JAR
3. **Generated Output**: Find generated parsers in `semantiscan/core/chunking/antlr_parsers/<Language>/`

## How It Works

### Step-by-Step Process

1. **Java Detection**
   - Uses `shutil.which("java")` to locate Java executable
   - Validates Java is accessible before proceeding

2. **JAR Validation**
   - Checks ANTLR JAR file exists and has correct extension
   - Validates JAR is readable

3. **Grammar Discovery**
   - Scans `grammars/` directory for `.g4` files
   - Groups files by language name (extracted from filename)

4. **Parser Generation** (for each language)
   - Creates temporary working directory
   - Copies grammar files
   - Runs preprocessing scripts (Python3 only)
   - Invokes ANTLR with safe subprocess call
   - Generates Python parser code
   - Creates `__init__.py` with imports

5. **Cleanup**
   - Removes temporary directories
   - Reports success/failure summary

### Command Construction

The script builds subprocess commands as **lists of arguments**, never as shell strings:

```python
# ✅ CORRECT - Safe, cross-platform
cmd = [
    java_exe,              # "/usr/bin/java" or "C:\...\java.exe"
    "-jar",
    str(jar_path),
    "-Dlanguage=Python3",
    "-o", str(output_dir),
    "-visitor",
    "-listener",
    "-package", package_path,
] + grammar_filenames

subprocess.run(cmd, capture_output=True, text=True, check=True, cwd=str(temp_dir))

# ❌ WRONG - Platform-dependent, security risk
cmd = f"java -jar {jar_path} -Dlanguage=Python3 ..."
subprocess.run(cmd, shell=True)  # DON'T DO THIS
```

## Directory Structure

```
semantiscan/
├── grammars/                    # Input: Place .g4 files here
│   ├── Python3Lexer.g4
│   ├── Python3Parser.g4
│   ├── JavaLexer.g4
│   ├── JavaParser.g4
│   └── ...
├── scripts/
│   ├── build_antlr_parsers.py  # This script
│   └── Python3/                 # Language-specific helpers
│       ├── transformGrammar.py
│       ├── Python3LexerBase.py
│       └── Python3ParserBase.py
└── semantiscan/
    └── core/
        └── chunking/
            └── antlr_parsers/   # Output: Generated parsers
                ├── Python3/
                │   ├── __init__.py
                │   ├── Python3Lexer.py
                │   ├── Python3Parser.py
                │   ├── Python3ParserListener.py
                │   └── ...
                ├── Java/
                └── ...
```

## Error Handling

### Common Errors and Solutions

#### Java Not Found

**Error Message:**
```
ERROR - 'java' executable not found in PATH.
Please install Java Runtime Environment (JRE) and ensure it is in your PATH.
```

**Solution:**
1. Install JRE (see Prerequisites above)
2. Add Java to your system PATH:
   - **Linux/macOS**: Add to `~/.bashrc` or `~/.zshrc`:
     ```bash
     export PATH="/path/to/java/bin:$PATH"
     ```
   - **Windows**: System Properties → Environment Variables → Edit PATH
     Add: `C:\Program Files\Java\jdk-17\bin`
3. Verify installation: `java -version`

#### ANTLR JAR Not Found

**Error Message:**
```
ERROR - ANTLR JAR file not found at: /path/to/antlr.jar
```

**Solution:**
1. Download ANTLR JAR from https://www.antlr.org/download.html
2. Provide correct path to `--antlr-jar` argument
3. Use absolute path or relative to current directory

#### Grammar Syntax Errors

**Error Message:**
```
ERROR - Failed to generate parser components for Python3.
Return Code: 1
Error Output: line 45:4 mismatched input 'class' expecting ...
```

**Solution:**
1. Check grammar file syntax
2. Refer to ANTLR documentation
3. Validate grammar with ANTLR GUI tool
4. Check grammar-specific requirements (preprocessing, base classes)

## Testing

### Running Unit Tests

```bash
# Run all tests
pytest tests/scripts/test_build_antlr_parsers.py -v

# Run specific test class
pytest tests/scripts/test_build_antlr_parsers.py::TestJavaExecutableResolution -v

# Run with coverage
pytest tests/scripts/test_build_antlr_parsers.py --cov=scripts.build_antlr_parsers --cov-report=html
```

### Test Coverage

The test suite covers:
- Java executable resolution with `shutil.which()`
- ANTLR JAR validation
- Command construction and subprocess calls
- Error handling and logging
- Cross-platform path handling
- Grammar file processing
- __init__.py generation

All subprocess calls are mocked to avoid requiring actual Java/ANTLR installation during testing.

## Adding New Languages

To add support for a new language:

1. **Obtain Grammar Files**
   - Find ANTLR v4 grammars (e.g., from https://github.com/antlr/grammars-v4)
   - Download `.g4` files for your language

2. **Place Grammar Files**
   ```bash
   cp GoLexer.g4 GoParser.g4 grammars/
   ```

3. **Check for Special Requirements**
   - Some grammars need preprocessing scripts
   - Some require base classes
   - Check grammar documentation

4. **Generate Parsers**
   ```bash
   python scripts/build_antlr_parsers.py --antlr-jar /path/to/antlr.jar
   ```

5. **Verify Output**
   ```bash
   ls semantiscan/core/chunking/antlr_parsers/Go/
   # Should see: __init__.py, GoLexer.py, GoParser.py, etc.
   ```

6. **Test Parser**
   ```python
   from semantiscan.core.chunking.antlr_parsers.Go import GoLexer, GoParser
   # Use in your code
   ```

## Cross-Platform Considerations

### Windows-Specific Notes

- **Path Separators**: The script automatically handles Windows path separators (`\`)
- **Java Installation**: Default location is usually `C:\Program Files\Java\...`
- **Long Paths**: Windows has 260-character path limit (enable long paths if needed)

### Linux-Specific Notes

- **Java Packages**: Use `default-jre` or `openjdk-*-jre`
- **Permissions**: Ensure script is executable: `chmod +x scripts/build_antlr_parsers.py`
- **Case Sensitivity**: File names are case-sensitive

### Best Practices

1. **Always use pathlib.Path**: Handles platform differences automatically
2. **Use argument lists for subprocess**: Avoid shell injection vulnerabilities
3. **Use shutil.which()**: Portable executable discovery
4. **Handle both POSIX and Windows paths**: Test on both platforms
5. **Provide absolute paths when possible**: Avoids working directory issues

## Performance

### Typical Generation Times

- **Small grammar** (< 100 rules): 2-5 seconds
- **Medium grammar** (100-500 rules): 5-15 seconds
- **Large grammar** (500+ rules): 15-60 seconds

### Optimization Tips

1. **Parallel Generation**: Modify script to process languages in parallel
2. **Cache JAR Location**: Set environment variable for ANTLR JAR path
3. **Skip Unchanged**: Only regenerate when grammar files change

## Troubleshooting

### Script Hangs

**Possible Causes:**
- Java waiting for input
- ANTLR generating very large parser

**Solutions:**
- Check Java installation
- Verify grammar syntax
- Increase timeout in script if needed

### Import Errors After Generation

**Problem:** `ImportError: cannot import name 'Python3Parser'`

**Solutions:**
1. Check generated files exist:
   ```bash
   ls semantiscan/core/chunking/antlr_parsers/Python3/
   ```
2. Verify `__init__.py` has correct imports
3. Reinstall package: `pip install -e .`

### Version Compatibility

**ANTLR Runtime vs. Generator:**
- Python runtime version should match JAR version
- Example: ANTLR 4.13.1 JAR → `antlr4-python3-runtime==4.13.1`

## References

- **ANTLR Official Site**: https://www.antlr.org/
- **ANTLR GitHub**: https://github.com/antlr/antlr4
- **Grammar Repository**: https://github.com/antlr/grammars-v4
- **ANTLR Python Target**: https://github.com/antlr/antlr4/blob/master/doc/python-target.md
