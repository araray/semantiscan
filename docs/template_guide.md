# Semantiscan Prompt Template Guide

## Introduction

Semantiscan's `ask` command uses a Large Language Model (LLM) to generate answers based on retrieved context from your codebase. Prompt templates allow you to customize the exact instructions given to the LLM, influencing the style, format, and focus of its responses.

By using templates, you can:

* **Tailor LLM Behavior:** Instruct the LLM to act as a specific persona, focus on certain aspects (e.g., security, performance), or provide summaries in a particular format.
* **Inject Dynamic Information:** Automatically include details like the current date, repository name, or user-defined variables into the prompt.
* **Ensure Consistency:** Maintain a consistent prompting strategy across different queries or users.
* **Experiment:** Easily switch between different prompt strategies by changing the template file.

This guide explains how to create, configure, and use prompt templates effectively with `semantiscan`.

## Creating a Template

1.  **File Format:** Prompt templates are simple plain text files, typically saved with a `.tmpl` extension (e.g., `my_rag_prompt.tmpl`).

2.  **Basic Structure:** Write the instructions for the LLM as you would normally. The key is to include specific placeholders that `semantiscan` will replace with dynamic content before sending the prompt to the LLM.

3.  **Mandatory Placeholders:** Your template **must** include the following two placeholders, as they are essential for the RAG process:
    * `{context}`: This will be replaced by the relevant code snippets and text chunks retrieved from your codebase based on the query.
    * `{question}`: This will be replaced by the final query (potentially rewritten by `semantiscan` if query rewriting is enabled) that the LLM should answer based on the provided context.

4.  **Built-in Placeholders:** You can use various built-in placeholders that `semantiscan` automatically provides. See the "Available Placeholders" section below for a full list (e.g., `{current_date}`, `{repo_name}`).

5.  **Custom Placeholders:** You can define your own placeholders using the `{your_placeholder_name}` syntax (using letters, numbers, and underscores). You will need to provide values for these custom placeholders when running the `ask` command (see below).

**Example Template (`detailed_analysis.tmpl`):**

```text
Act as an expert code reviewer. Analyze the following retrieved context based on the user's question.
Provide a detailed explanation, highlighting potential issues, best practices, and relevant file locations mentioned in the context.
Reference the original query if helpful: {query_original}

Retrieved Context (from repo: {repo_name}, ref: {git_ref}):
---------------------
{context}
---------------------

User's Question: {question}

Analysis (Generated on {current_date}):
Focus specifically on the {custom_focus_area} aspect mentioned by the user.

Answer:
```

*In this example, `{context}` and `{question}` are mandatory. `{repo_name}`, `{git_ref}`, `{query_original}`, and `{current_date}` are built-in. `{custom_focus_area}` is a custom placeholder.*

## Using Templates with `semantiscan ask`

There are several ways to tell `semantiscan` which template file to use:

1. **Configuration File (`config.toml`):**

    - Set the `prompt_template_path` key within the `[llm]` section of your `config.toml`.
    - This path is relative to the location of the `config.toml` file itself, or you can use an absolute path.
    - This is the recommended way to set a default template for your project or user profile.

    Ini, TOML

    ```
    [llm]
    # ... other llm settings ...
    prompt_template_path = "prompts/detailed_analysis.tmpl"
    ```

2. **Environment Variable:**

    - Set the `SEMANTISCAN_PROMPT_TEMPLATE_PATH` environment variable to the path of your template file.
    - This overrides the value set in the configuration file.

    Bash

    ```
    export SEMANTISCAN_PROMPT_TEMPLATE_PATH="/path/to/my/special_prompt.tmpl"
    semantiscan ask "Explain this function"
    ```

3. **Command-Line Override:**

    - Use the global `--prompt-template-path` flag when running `semantiscan`.
    - This overrides both the environment variable and the configuration file setting for that specific command execution.

    Bash

    ```
    semantiscan --prompt-template-path /path/to/another.tmpl ask "Summarize this class"
    ```

**Precedence:** Command-Line Flag > Environment Variable > Config File Setting.

**Default Template Loading:**

- If 

    ```
    prompt_template_path
    ```

     is not set via any of the above methods, 

    ```
    semantiscan
    ```

     will automatically look for a default template file named 

    ```
    default_rag.tmpl
    ```

     in the following locations (in order):

    1. `./prompts/default_rag.tmpl` (relative to the directory containing the loaded `config.toml`, if any)
    2. `./prompts/default_rag.tmpl` (relative to the current working directory)
    3. `~/.config/semantiscan/prompts/default_rag.tmpl` (in the user's config directory)

- If none of these default files are found, `semantiscan` falls back to using a built-in, hardcoded default prompt string.

**Providing Values for Custom Placeholders:**

If your template uses custom placeholders (like `{custom_focus_area}` in the example), you **must** provide values for them when running the `ask` command. Use these options:

1. **`--values-file <path/to/file.toml_or_json>`:**

    - Specify a path to a TOML or JSON file containing key-value pairs for your placeholders.

    - Keys in the file should match the placeholder names in your template (without the braces).

    - Example 

        ```
        values.toml
        ```

        :

        Ini, TOML

        ```
        custom_focus_area = "thread safety"
        another_var = "some detail"
        ```

    - Example 

        ```
        values.json
        ```

        :

        JSON

        ```
        {
          "custom_focus_area": "error handling",
          "another_var": "different detail"
        }
        ```

2. **`--set <key=value>`:**

    - Provide key-value pairs directly on the command line.
    - You can use this option multiple times for different placeholders.
    - Values provided via `--set` **override** values for the same key loaded from a `--values-file`.
    - Example: `--set custom_focus_area="memory usage" --set priority=high`

**Example `ask` Command with Custom Values:**

Bash

```
semantiscan \
  --prompt-template-path prompts/detailed_analysis.tmpl \
  ask "Review the caching logic" \
  --values-file config/analysis_vars.toml \
  --set custom_focus_area="cache invalidation"
```

*In this example, `prompts/detailed_analysis.tmpl` is used. Values are loaded from `config/analysis_vars.toml`, but the value for `custom_focus_area` is specifically overridden to `"cache invalidation"` by the `--set` flag.*

**Error Handling:** If your template contains a custom placeholder (e.g., `{my_var}`) but you don't provide a value for it via `--set` or `--values-file`, the `ask` command will fail with an error message indicating the missing value.

## Template Rendering Mechanism

Semantiscan uses a robust rendering process to avoid errors caused by literal curly braces (`{` or `}`) that might appear within the retrieved code context:

1. The raw template content is loaded.
2. The mandatory `{context}` and `{question}` placeholders are substituted using direct string replacement (`string.replace()`).
3. Values for all built-in placeholders (like `{current_date}`) and any custom placeholders provided via `--set` or `--values-file` are gathered.
4. The system iterates through the remaining placeholders found in the template (e.g., `{current_date}`, `{repo_name}`, `{custom_focus_area}`) and substitutes their corresponding values, again using direct string replacement.

This approach ensures that only the explicitly defined placeholders (`{context}`, `{question}`, built-ins, and user-provided custom ones) are processed, and any `{...}` patterns naturally occurring within the code context are left untouched, preventing accidental formatting errors like the one encountered previously.

## Managing Templates

`semantiscan` provides commands to help you manage and validate your templates:

1. `semantiscan prompt list`:
    - Searches the standard locations (`./prompts/` and `~/.config/semantiscan/prompts/`) for any files ending with `.tmpl`.
    - Lists the names of the found templates and the directory they were found in.
    - Useful for seeing which templates are readily available in common locations.
2. `semantiscan prompt validate <path/to/template.tmpl>`:
    - Checks a specific template file for common issues.
    - **Verifies:** Ensures the mandatory `{context}` and `{question}` placeholders are present. Reports an **error** if they are missing.
    - **Identifies:** Finds all placeholders (`{...}`) in the template.
    - **Reports:** Lists any placeholders found that are *not* mandatory or known built-ins. These are considered **custom placeholders**, and the command will issue a **warning** indicating they need values provided via `--set` or `--values-file`.
    - Use this command to check your template's structure before using it with `ask`.

## Available Placeholders

You can use the following placeholders within your template files.

**Essential Placeholders (Mandatory):**

- `{context}`: The retrieved context chunks relevant to the query.
- `{question}`: The final question (potentially rewritten) for the LLM to answer.

**Built-in Placeholders (Automatically Provided):**

- `{current_date}`: The current date (YYYY-MM-DD).
- `{current_time}`: The current time (HH:MM:SS).
- `{current_datetime_iso}`: The current date and time in ISO 8601 format.
- `{username}`: The username of the user running the command.
- `{hostname}`: The hostname of the machine running the command.
- `{cwd}`: The current working directory where the command was run.
- `{repo_name}`: The name of the repository being queried (from `--repo-name` during `ingest`). Will be "[Not Applicable]" if context doesn't yield this info.
- `{git_ref}`: The Git reference (commit hash) associated with the retrieved context. Will be "[Not Applicable]" if context doesn't yield this info.
- `{query_original}`: The original query string provided by the user to the `ask` command.
- `{query_rewritten}`: The query string after potential LLM rewriting (same as original if rewrite disabled/failed).

You can always see the up-to-date list of built-in placeholders and their descriptions by running:

Bash

```
semantiscan prompt placeholders
```

## Advanced: Adding More Built-in Placeholders

Adding new built-in placeholders requires modifying the `semantiscan` source code. This is intended for developers contributing to the tool.

1. **Define the Placeholder:** Add the new placeholder name and its description to the `BUILTIN_PLACEHOLDERS` dictionary in `semantiscan/cli/prompt_cmd.py`.
2. **Generate the Value:** Modify the `get_builtin_placeholder_values` function in `semantiscan/cli/prompt_cmd.py` to calculate and return the value for your new placeholder.
3. **Pass Data (If Needed):** If generating the value requires data not already available in `get_builtin_placeholder_values` (like specific configuration settings or pipeline results), you will need to modify the `QueryPipeline` in `semantiscan/pipelines/query.py` to gather that data and pass it when calling `get_builtin_placeholder_values` within the `_render_prompt_template` method.