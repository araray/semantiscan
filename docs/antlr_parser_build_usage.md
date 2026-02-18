> **Note (v0.23.x):** ANTLR parser building is only needed when you require
> custom ANTLR-based chunking for specific languages.  For most use cases,
> **tree-sitter** provides AST-aware chunking for 100+ languages with zero
> build steps — just `pip install semantiscan[tree-sitter]`.
> See the [chunking guide](semantiscan_non-antlr_chunking_guide.md#2-tree-sitter-strategy-recommended)
> for when to use ANTLR vs. tree-sitter.

---

# ANTLR Parser Build - Usage Guide

This guide provides practical examples for using the cross-platform ANTLR parser build system.

## Quick Start

### 1. One-Time Setup

```bash
# Install Java (if not already installed)
# Linux (Ubuntu/Debian)
sudo apt-get update
sudo apt-get install default-jre

# Verify Java installation
java -version
# Should output: openjdk version "11.0.x" or higher

# Download ANTLR JAR
cd ~/Downloads
wget https://www.antlr.org/download/antlr-4.13.1-complete.jar

# Verify download
ls -lh antlr-4.13.1-complete.jar
```

### 2. Build Parsers

```bash
# Navigate to semantiscan project root
cd /path/to/semantiscan

# Run build script
python scripts/build_antlr_parsers.py --antlr-jar ~/Downloads/antlr-4.13.1-complete.jar
```

### 3. Verify Generated Parsers

```bash
# Check generated files
ls -R semantiscan/core/chunking/antlr_parsers/

# Expected output structure:
# semantiscan/core/chunking/antlr_parsers/
# ├── __init__.py
# ├── Python3/
# │   ├── __init__.py
# │   ├── Python3Lexer.py
# │   ├── Python3Parser.py
# │   ├── Python3ParserListener.py
# │   └── ...
# └── Java/
#     ├── __init__.py
#     ├── JavaLexer.py
#     └── ...
```

## Platform-Specific Instructions

### Linux

```bash
# Install Java
sudo apt-get install default-jre  # Ubuntu/Debian
sudo dnf install java-latest-openjdk  # Fedora/RHEL
sudo pacman -S jre-openjdk  # Arch

# Download ANTLR
wget https://www.antlr.org/download/antlr-4.13.1-complete.jar -O ~/antlr-4.13.1.jar

# Build parsers
python scripts/build_antlr_parsers.py --antlr-jar ~/antlr-4.13.1.jar
```

### macOS

```bash
# Install Java using Homebrew
brew install openjdk

# Download ANTLR
curl -O https://www.antlr.org/download/antlr-4.13.1-complete.jar

# Build parsers
python scripts/build_antlr_parsers.py --antlr-jar ./antlr-4.13.1-complete.jar
```

### Windows

```powershell
# Download Java installer from:
# https://www.oracle.com/java/technologies/downloads/#jdk17-windows

# After installing, verify in PowerShell:
java -version

# Download ANTLR JAR to a known location
# e.g., C:\Tools\antlr-4.13.1-complete.jar

# Build parsers
python scripts\build_antlr_parsers.py --antlr-jar C:\Tools\antlr-4.13.1-complete.jar
```

## Common Workflows

### Workflow 1: Adding a New Language

```bash
# 1. Obtain grammar files
cd /tmp
git clone https://github.com/antlr/grammars-v4.git
cd grammars-v4/golang

# 2. Copy grammar files to project
cp GoLexer.g4 GoParser.g4 /path/to/semantiscan/grammars/

# 3. Generate parsers
cd /path/to/semantiscan
python scripts/build_antlr_parsers.py --antlr-jar ~/antlr-4.13.1.jar

# 4. Verify generation
ls semantiscan/core/chunking/antlr_parsers/Go/

# 5. Test import
python -c "from semantiscan.core.chunking.antlr_parsers.Go import GoLexer, GoParser; print('Success!')"
```

### Workflow 2: Updating Existing Grammars

```bash
# 1. Replace grammar files in grammars/ directory
cp new_Python3Lexer.g4 grammars/Python3Lexer.g4
cp new_Python3Parser.g4 grammars/Python3Parser.g4

# 2. Regenerate parsers
python scripts/build_antlr_parsers.py --antlr-jar ~/antlr-4.13.1.jar

# 3. Test with sample code
python -c "
from semantiscan.core.chunking.strategies.antlr_strategy import chunk_with_antlr
# Your test code here
"
```

### Workflow 3: CI/CD Integration

```yaml
# .github/workflows/build-parsers.yml
name: Build ANTLR Parsers

on:
  push:
    paths:
      - 'grammars/**/*.g4'
      - 'scripts/build_antlr_parsers.py'

jobs:
  build:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v3

      - name: Set up Python
        uses: actions/setup-python@v4
        with:
          python-version: '3.11'

      - name: Install Java
        uses: actions/setup-java@v3
        with:
          distribution: 'temurin'
          java-version: '17'

      - name: Download ANTLR
        run: |
          wget https://www.antlr.org/download/antlr-4.13.1-complete.jar

      - name: Build Parsers
        run: |
          python scripts/build_antlr_parsers.py --antlr-jar antlr-4.13.1-complete.jar

      - name: Run Tests
        run: |
          pytest tests/scripts/test_build_antlr_parsers.py -v
```

### Workflow 4: Docker Integration

```dockerfile
# Dockerfile
FROM python:3.11-slim

# Install Java
RUN apt-get update && \
    apt-get install -y default-jre wget && \
    rm -rf /var/lib/apt/lists/*

# Download ANTLR
RUN wget https://www.antlr.org/download/antlr-4.13.1-complete.jar -O /opt/antlr.jar

# Copy project
COPY . /app
WORKDIR /app

# Build parsers
RUN python scripts/build_antlr_parsers.py --antlr-jar /opt/antlr.jar

# Install package
RUN pip install -e .

# Run application
CMD ["python", "-m", "semantiscan"]
```

## Advanced Usage

### Custom ANTLR Options

You can modify the script to add custom ANTLR options:

```python
# In build_antlr_parsers.py, modify the base_cmd in generate_parser_for_language():

base_cmd = [
    java_exe,
    "-jar",
    str(jar_path),
    "-Dlanguage=Python3",
    "-o", str(output_dir),
    "-visitor",
    "-listener",
    "-package", package_path,
    # Add custom options here:
    "-Xexact-output-dir",  # Don't create package subdirectory
    "-lib", str(lib_dir),  # Import library directory
]
```

### Batch Processing Multiple JAR Versions

```bash
#!/bin/bash
# build_all_versions.sh

JARS=(
    "antlr-4.11.1-complete.jar"
    "antlr-4.12.0-complete.jar"
    "antlr-4.13.1-complete.jar"
)

for jar in "${JARS[@]}"; do
    echo "Building with $jar..."
    python scripts/build_antlr_parsers.py --antlr-jar ~/jars/$jar

    # Run tests
    pytest tests/ -v

    if [ $? -eq 0 ]; then
        echo "✓ Success with $jar"
    else
        echo "✗ Failed with $jar"
    fi
done
```

### Environment Variable Configuration

```bash
# Set in ~/.bashrc or ~/.zshrc
export ANTLR_JAR_PATH="$HOME/tools/antlr-4.13.1-complete.jar"

# Create wrapper script: build_parsers.sh
#!/bin/bash
if [ -z "$ANTLR_JAR_PATH" ]; then
    echo "Error: ANTLR_JAR_PATH not set"
    exit 1
fi

python scripts/build_antlr_parsers.py --antlr-jar "$ANTLR_JAR_PATH"
```

## Debugging Tips

### Enable Debug Logging

```bash
# Set logging level to DEBUG
python -c "
import logging
logging.basicConfig(level=logging.DEBUG)

import sys
sys.path.insert(0, 'scripts')
from build_antlr_parsers import main
main()
"
```

### Inspect Generated Command

Add this to `build_antlr_parsers.py` before `subprocess.run()`:

```python
logger.debug(f"Running ANTLR command: {' '.join(cmd)}")
logger.debug(f"Working directory: {temp_grammar_dir}")

# Optionally, write to file for inspection
with open('/tmp/antlr_command.txt', 'w') as f:
    f.write(' '.join(cmd))
```

### Validate Generated Parsers

```python
#!/usr/bin/env python3
"""validate_parsers.py - Verify generated parsers are importable."""

import sys
from pathlib import Path

def validate_parser(language_name):
    """Test that parser can be imported."""
    try:
        module_path = f"semantiscan.core.chunking.antlr_parsers.{language_name}"

        # Try importing main classes
        lexer_class = f"{language_name}Lexer"
        parser_class = f"{language_name}Parser"

        exec(f"from {module_path} import {lexer_class}, {parser_class}")
        print(f"✓ {language_name}: OK")
        return True
    except ImportError as e:
        print(f"✗ {language_name}: FAILED - {e}")
        return False

if __name__ == "__main__":
    languages = ["Python3", "Java", "TypeScript"]  # Add your languages

    results = [validate_parser(lang) for lang in languages]

    if all(results):
        print("\nAll parsers validated successfully!")
        sys.exit(0)
    else:
        print("\nSome parsers failed validation!")
        sys.exit(1)
```

## Performance Optimization

### Parallel Generation (Experimental)

```python
# parallel_build.py
import concurrent.futures
from pathlib import Path
from build_antlr_parsers import generate_parser_for_language

def build_parallel(language_groups, java_exe, jar_path):
    """Generate parsers for multiple languages in parallel."""
    with concurrent.futures.ProcessPoolExecutor(max_workers=4) as executor:
        futures = {
            executor.submit(
                generate_parser_for_language,
                lang_name,
                g_files,
                java_exe,
                jar_path
            ): lang_name
            for lang_name, g_files in language_groups.items()
        }

        results = {}
        for future in concurrent.futures.as_completed(futures):
            lang_name = futures[future]
            try:
                results[lang_name] = future.result()
            except Exception as e:
                print(f"Error building {lang_name}: {e}")
                results[lang_name] = False

        return results
```

### Incremental Builds

```python
# incremental_build.py
def should_rebuild(grammar_files, output_dir):
    """Check if parsers need rebuilding based on timestamps."""
    if not output_dir.exists():
        return True

    # Get newest grammar file timestamp
    grammar_mtime = max(f.stat().st_mtime for f in grammar_files)

    # Get oldest generated file timestamp
    generated_files = list(output_dir.glob("*.py"))
    if not generated_files:
        return True

    generated_mtime = min(f.stat().st_mtime for f in generated_files)

    # Rebuild if grammar is newer
    return grammar_mtime > generated_mtime
```

## Testing

### Manual Testing

```bash
# Test script execution
python scripts/build_antlr_parsers.py --antlr-jar ~/antlr.jar

# Test with mock data
mkdir -p test_grammars
echo "grammar Test; start: 'test';" > test_grammars/Test.g4

python scripts/build_antlr_parsers.py \
    --antlr-jar ~/antlr.jar \
    # (Modify GRAMMAR_DIR in script temporarily)
```

### Automated Testing

```bash
# Run unit tests
pytest tests/scripts/test_build_antlr_parsers.py -v

# Run with coverage
pytest tests/scripts/test_build_antlr_parsers.py \
    --cov=scripts.build_antlr_parsers \
    --cov-report=html \
    --cov-report=term

# View coverage report
open htmlcov/index.html  # macOS
xdg-open htmlcov/index.html  # Linux
```

## Integration Examples

### Pre-commit Hook

```bash
# .git/hooks/pre-commit
#!/bin/bash

# Check if grammar files changed
if git diff --cached --name-only | grep -q "^grammars/.*\.g4$"; then
    echo "Grammar files changed, rebuilding parsers..."

    python scripts/build_antlr_parsers.py --antlr-jar ~/antlr.jar

    if [ $? -ne 0 ]; then
        echo "Parser build failed! Commit aborted."
        exit 1
    fi

    # Add generated files to commit
    git add semantiscan/core/chunking/antlr_parsers/
fi

exit 0
```

### Makefile Integration

```makefile
# Makefile

ANTLR_JAR ?= $(HOME)/antlr-4.13.1-complete.jar
PYTHON := python3

.PHONY: parsers
parsers:
	@echo "Building ANTLR parsers..."
	$(PYTHON) scripts/build_antlr_parsers.py --antlr-jar $(ANTLR_JAR)

.PHONY: test-parsers
test-parsers: parsers
	@echo "Testing parsers..."
	pytest tests/scripts/test_build_antlr_parsers.py -v

.PHONY: clean-parsers
clean-parsers:
	@echo "Cleaning generated parsers..."
	rm -rf semantiscan/core/chunking/antlr_parsers/*/
	find semantiscan/core/chunking/antlr_parsers -name "*.py" ! -name "__init__.py" -delete

.PHONY: rebuild-parsers
rebuild-parsers: clean-parsers parsers
	@echo "Parsers rebuilt successfully"
```

Usage:
```bash
make parsers              # Build parsers
make test-parsers         # Build and test
make clean-parsers        # Remove generated files
make rebuild-parsers      # Clean and rebuild
```

## Troubleshooting Scenarios

### Scenario 1: "Java not found" on Windows

```powershell
# Check Java installation
java -version

# If not found, check PATH
$env:PATH -split ';' | Select-String -Pattern 'Java'

# Add Java to PATH (temporary)
$env:PATH += ";C:\Program Files\Java\jdk-17\bin"

# Add permanently (run as Administrator)
[System.Environment]::SetEnvironmentVariable(
    "PATH",
    $env:PATH + ";C:\Program Files\Java\jdk-17\bin",
    [System.EnvironmentVariableTarget]::Machine
)
```

### Scenario 2: Permission Errors on Linux

```bash
# Make script executable
chmod +x scripts/build_antlr_parsers.py

# If output directory permission issues
sudo chown -R $USER:$USER semantiscan/core/chunking/antlr_parsers/
chmod -R u+w semantiscan/core/chunking/antlr_parsers/
```

### Scenario 3: Grammar Syntax Errors

```bash
# Validate grammar with ANTLR TestRig
java -jar ~/antlr.jar grammars/Python3Lexer.g4 grammars/Python3Parser.g4

# Check error output carefully
# Common issues:
# - Missing imports
# - Undefined tokens
# - Circular dependencies
```

## Best Practices

1. **Version Control**
   - Commit grammar files (`.g4`)
   - Don't commit generated parsers (add to `.gitignore`)
   - Document ANTLR version used

2. **Documentation**
   - Document why each grammar was chosen
   - Note any modifications to standard grammars
   - Keep track of grammar sources

3. **Testing**
   - Test parsers with sample files after generation
   - Include parser tests in CI/CD
   - Verify backward compatibility

4. **Maintenance**
   - Regularly update ANTLR version
   - Check for grammar updates
   - Monitor ANTLR security advisories
