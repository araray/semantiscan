# semantiscan/core/chunking/strategies/antlr_strategy.py
"""
ANTLR-based chunking strategy for code parsing.

NOTE: This module requires antlr4-python3-runtime for parsing.
Install with: pip install antlr4-python3-runtime

For lightweight installation without ANTLR, use agnostic chunking strategies.
"""

import importlib
import inspect
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Type

# --- Heavy Dependency: ANTLR4 ---
# Made conditional to support lightweight installation
try:
    from antlr4 import CommonTokenStream, InputStream, ParserRuleContext, ParseTreeWalker
    from antlr4.error.ErrorListener import ErrorListener
    from antlr4.tree.Tree import TerminalNode

    ANTLR_AVAILABLE = True
except ImportError:
    InputStream = None  # type: ignore
    CommonTokenStream = None  # type: ignore
    ParseTreeWalker = None  # type: ignore
    ParserRuleContext = None  # type: ignore
    ErrorListener = object  # type: ignore - base class fallback
    TerminalNode = None  # type: ignore
    ANTLR_AVAILABLE = False
    logging.debug(
        "antlr4-python3-runtime not installed. ANTLR-based chunking will not be available. "
        "Install with: pip install antlr4-python3-runtime"
    )

# Import base data model
from semantiscan.data_models import Chunk

logger = logging.getLogger(__name__)


# --- ANTLR Error Handling ---
class SyntaxErrorListener(ErrorListener):
    """Custom error listener to capture syntax errors during parsing."""

    def __init__(self, file_path: str):
        super().__init__()
        self.file_path = file_path
        self.errors = []

    def syntaxError(self, recognizer, offendingSymbol, line, column, msg, e):
        error_msg = f"Syntax error in {self.file_path} at line {line}:{column} - {msg}"
        self.errors.append(error_msg)
        logger.debug(error_msg)

    def reportAmbiguity(self, recognizer, dfa, startIndex, stopIndex, exact, ambigAlts, configs):
        pass

    def reportAttemptingFullContext(
        self, recognizer, dfa, startIndex, stopIndex, conflictingAlts, configs
    ):
        pass

    def reportContextSensitivity(self, recognizer, dfa, startIndex, stopIndex, prediction, configs):
        pass


# --- ANTLR Chunk Extractor (Listener Approach) ---
class AntlrChunkExtractor(object):
    """
    ANTLR Listener that extracts chunks based on entry points and adds parent scope metadata.
    Relies on ParseTreeWalker calling enterEveryRule. Specific enter/exit methods
    are added for scope tracking.
    """

    def __init__(
        self,
        grammar_name: str,
        input_stream: InputStream,
        file_path: str,
        entry_point_names: List[str],
    ):
        self.grammar_name = grammar_name
        self.input_stream = input_stream
        self.file_path = file_path
        self.entry_point_names_lower = {name.lower() for name in entry_point_names}
        self.chunks: List[Chunk] = []
        self._current_chunk_id_counter = 0
        self.scope_stack: List[str] = []
        logger.debug(f"Extractor initialized for {grammar_name}, entry points: {entry_point_names}")

    def _get_original_text(self, ctx: ParserRuleContext) -> str:
        """Extracts the original text corresponding to a context node."""
        try:
            if ctx.start is None or ctx.stop is None or self.input_stream is None:
                logger.warning(
                    f"Context or input stream missing info for text extraction in {self.file_path}. Start: {ctx.start}, Stop: {ctx.stop}"
                )
                return f"[Error extracting text for node starting line {ctx.start.line if ctx.start else 'unknown'}]"
            start_index = ctx.start.start
            stop_index = ctx.stop.stop

            if start_index < 0 or stop_index < 0 or stop_index < start_index:
                logger.warning(
                    f"Invalid indices for text extraction in {self.file_path}. Start index: {start_index}, Stop index: {stop_index}"
                )
                return f"[Error extracting text between lines {ctx.start.line}-{ctx.stop.line}]"
            # Ensure stop_index is within bounds (safer extraction)
            stream_size = self.input_stream.size
            if stop_index >= stream_size:
                logger.debug(
                    f"Adjusting stop index from {stop_index} to {stream_size - 1} for file {self.file_path}"
                )
                stop_index = stream_size - 1
                if (
                    start_index > stop_index
                ):  # Handle edge case where start is now after adjusted stop
                    logger.warning(
                        f"Start index {start_index} is beyond adjusted stop index {stop_index} after stream size check."
                    )
                    return f"[Error extracting text - invalid range after size adjustment]"

            return self.input_stream.getText(start_index, stop_index)
        except AttributeError as ae:
            logger.warning(
                f"AttributeError getting original text in {self.file_path}: {ae}. Context type: {type(ctx)}"
            )
            return f"[AttributeError extracting text for node starting line {ctx.start.line if ctx.start else 'unknown'}]"
        except Exception as e:
            logger.error(
                f"Unexpected error getting original text in {self.file_path}: {e}", exc_info=True
            )
            return f"[Exception extracting text for node starting line {ctx.start.line if ctx.start else 'unknown'}]"

    def _extract_name_from_context(self, ctx: ParserRuleContext) -> str:
        """
        Attempts to extract a name (IDENTIFIER) from common context patterns.
        This is heuristic and might need adjustment per grammar.
        Includes check for None children.
        """
        # 1. Check for a 'name' attribute
        name_node = getattr(ctx, "name", None)
        if name_node:
            if hasattr(name_node, "text"):
                return name_node.text
            if hasattr(name_node, "getText"):
                return name_node.getText()

        # 2. Check for common methods/attributes
        for potential_name_attr in ["IDENTIFIER", "Identifier", "identifier", "Name", "name"]:
            if hasattr(ctx, potential_name_attr):
                try:
                    node_or_method = getattr(ctx, potential_name_attr)
                    if callable(node_or_method):
                        result = node_or_method()
                        if isinstance(result, list) and result:
                            result = result[0]
                        if hasattr(result, "getText"):
                            return result.getText()
                        if hasattr(result, "text"):
                            return result.text
                    elif hasattr(node_or_method, "getText"):
                        return node_or_method.getText()
                    elif hasattr(node_or_method, "text"):
                        return node_or_method.text
                except Exception as e:
                    logger.debug(f"Error trying to extract name via {potential_name_attr}: {e}")
                    continue

        # 3. Look for the first TerminalNode (check if children is iterable)
        # --- ADDED CHECK HERE ---
        if hasattr(ctx, "children") and ctx.children is not None:
            try:
                for child in ctx.children:
                    if isinstance(child, TerminalNode):
                        text = child.getText()
                        # Basic check if it looks like an identifier
                        if text and text.isidentifier():
                            return text
            except TypeError:
                # This catch might be redundant if the initial check works, but added for safety
                logger.warning(
                    f"TypeError iterating children of {type(ctx).__name__} even after check. Children: {ctx.children}"
                )
        else:
            logger.debug(
                f"Context node {type(ctx).__name__} has no iterable children attribute. Cannot extract name by iterating children."
            )
        # --- END ADDED CHECK ---

        return "[Unknown]"  # Fallback

    # --- Scope Tracking Methods ---
    def _enter_scope(self, ctx: ParserRuleContext, scope_type: str):
        name = self._extract_name_from_context(ctx)
        scope_name = f"{scope_type}<{name}>"
        self.scope_stack.append(scope_name)
        logger.debug(f"Entering scope: {self.scope_stack}")

    def _exit_scope(self):
        if self.scope_stack:
            self.scope_stack.pop()
        logger.debug(f"Exiting scope: {self.scope_stack}")

    # Example: Python3
    def enterClassDef(self, ctx: ParserRuleContext):
        self._enter_scope(ctx, "Class")

    def exitClassDef(self, ctx: ParserRuleContext):
        self._exit_scope()

    def enterFunctionDef(self, ctx: ParserRuleContext):
        self._enter_scope(ctx, "Function")

    def exitFunctionDef(self, ctx: ParserRuleContext):
        self._exit_scope()

    def enterDecorated(self, ctx: ParserRuleContext):
        # Decorated might contain class or function, try to find the actual definition
        func_def = getattr(ctx, "functionDef", lambda: None)()
        class_def = getattr(ctx, "classDef", lambda: None)()
        if func_def:
            self._enter_scope(func_def, "Function")
        elif class_def:
            self._enter_scope(class_def, "Class")
        else:
            logger.debug("Entering decorated scope without direct class/func def")

    def exitDecorated(self, ctx: ParserRuleContext):
        self._exit_scope()

    # Example: Java
    def enterClassDeclaration(self, ctx: ParserRuleContext):
        self._enter_scope(ctx, "Class")

    def exitClassDeclaration(self, ctx: ParserRuleContext):
        self._exit_scope()

    def enterInterfaceDeclaration(self, ctx: ParserRuleContext):
        self._enter_scope(ctx, "Interface")

    def exitInterfaceDeclaration(self, ctx: ParserRuleContext):
        self._exit_scope()

    def enterEnumDeclaration(self, ctx: ParserRuleContext):
        self._enter_scope(ctx, "Enum")

    def exitEnumDeclaration(self, ctx: ParserRuleContext):
        self._exit_scope()

    def enterMethodDeclaration(self, ctx: ParserRuleContext):
        self._enter_scope(ctx, "Method")

    def exitMethodDeclaration(self, ctx: ParserRuleContext):
        self._exit_scope()

    def enterConstructorDeclaration(self, ctx: ParserRuleContext):
        self._enter_scope(ctx, "Constructor")

    def exitConstructorDeclaration(self, ctx: ParserRuleContext):
        self._exit_scope()

    # --- Chunk Processing Method ---
    def process_entry_point(self, ctx: ParserRuleContext):
        """Checks if the current context node matches one of the target entry points and creates a chunk."""
        ctx_class_name = type(ctx).__name__
        rule_name = None
        if ctx_class_name.endswith("Context"):
            rule_name = ctx_class_name[:-7]
            rule_name_lower = rule_name.lower()
        else:
            return

        if rule_name_lower in self.entry_point_names_lower:
            chunk_content = self._get_original_text(ctx)
            if not chunk_content or not chunk_content.strip():
                return

            start_line = ctx.start.line if ctx.start else 0
            end_line = ctx.stop.line if ctx.stop else start_line
            start_col = ctx.start.column if ctx.start else 0
            end_col = (ctx.stop.column + len(ctx.stop.text)) if ctx.stop else 0

            chunk_id = f"{self.file_path}::{self.grammar_name}:{rule_name}:{start_line}-{end_line}::{self._current_chunk_id_counter}"
            self._current_chunk_id_counter += 1

            # Add Parent Scope to Metadata
            current_scope_name = f"{rule_name.capitalize()}<{self._extract_name_from_context(ctx)}>"
            parent_stack = (
                self.scope_stack[:-1]
                if (self.scope_stack and self.scope_stack[-1] == current_scope_name)
                else self.scope_stack
            )
            parent_scope_str = ".".join(parent_stack) if parent_stack else "[Global]"

            metadata = {
                "file_path": self.file_path,
                "language": self.grammar_name,
                "chunk_method": "ANTLR",
                "chunk_type": rule_name,
                "start_line": start_line,
                "end_line": end_line,
                "start_column": start_col,
                "end_column": end_col,
                "parent_scope": parent_scope_str,
            }
            self.chunks.append(Chunk(id=chunk_id, content=chunk_content, metadata=metadata))
            logger.debug(
                f"Created ANTLR chunk: {chunk_id} (type: {rule_name}, parent: {parent_scope_str})"
            )

    # --- Standard Listener Methods ---
    def enterEveryRule(self, ctx: ParserRuleContext):
        # This method is called by the walker *before* specific enter methods like enterClassDef.
        # We rely on the specific enter<RuleName> methods for scope tracking.
        # We call process_entry_point here to catch configured entry points that might *not*
        # have specific scope tracking methods defined (though they usually should).
        try:
            self.process_entry_point(ctx)
        except Exception as e:
            logger.error(
                f"Error processing entry point in enterEveryRule for {type(ctx).__name__} in {self.file_path}: {e}",
                exc_info=True,
            )

    def exitEveryRule(self, ctx: ParserRuleContext):
        pass

    def visitTerminal(self, node: TerminalNode):
        pass

    def visitErrorNode(self, node):
        logger.warning(f"ANTLR error node encountered: {node.getText()} in {self.file_path}")


# --- Dynamic Loader & Main Function ---


def dynamically_load_antlr_components(grammar_name: str) -> Optional[Tuple[Type, Type, Type]]:
    """
    Loads the Lexer, Parser, and Listener base class for a given grammar name dynamically.
    Returns a tuple (LexerClass, ParserClass, ListenerBaseClass) or None if loading fails.
    """
    base_package = "semantiscan.core.chunking.antlr_parsers"
    language_module_path = f"{base_package}.{grammar_name}"
    lexer_class, parser_class, listener_class = None, None, None

    try:
        language_module = importlib.import_module(language_module_path)

        lexer_class_name = f"{grammar_name}Lexer"
        parser_class_name = f"{grammar_name}Parser"
        listener_class_name = f"{grammar_name}Listener"  # Try standard name first
        if not hasattr(language_module, listener_class_name):
            listener_class_name = f"{grammar_name}ParserListener"  # Fallback

        lexer_class = getattr(language_module, lexer_class_name, None)
        parser_class = getattr(language_module, parser_class_name, None)
        listener_class = getattr(language_module, listener_class_name, None)

        if not (lexer_class and inspect.isclass(lexer_class)):
            logger.error(
                f"Failed to load valid Lexer class '{lexer_class_name}' from {language_module_path}."
            )
            return None
        if not (parser_class and inspect.isclass(parser_class)):
            logger.error(
                f"Failed to load valid Parser class '{parser_class_name}' from {language_module_path}."
            )
            return None
        if not (listener_class and inspect.isclass(listener_class)):
            logger.warning(
                f"Failed to load Listener class '{listener_class_name}' from {language_module_path}. Walking might fail."
            )
            # Return None here as the listener is crucial for the extractor
            return None

        logger.debug(f"Successfully loaded ANTLR components for grammar '{grammar_name}'")
        return lexer_class, parser_class, listener_class

    except ModuleNotFoundError as e:
        logger.error(
            f"Could not find generated ANTLR package for grammar '{grammar_name}'. Module path: {language_module_path}. Error: {e}"
        )
        logger.error(f"Ensure parsers generated correctly using 'scripts/build_antlr_parsers.py'.")
        return None
    except AttributeError as e:
        logger.error(
            f"Unexpected AttributeError loading components from '{language_module_path}': {e}"
        )
        return None
    except Exception as e:
        logger.error(
            f"An unexpected error occurred loading ANTLR components for '{grammar_name}': {e}",
            exc_info=True,
        )
        return None


def chunk_with_antlr(content: str, file_path: str, params: Dict[str, Any]) -> List[Chunk]:
    """Chunks code using a specified ANTLR grammar and entry points.

    Requires antlr4-python3-runtime to be installed.
    """
    if not ANTLR_AVAILABLE:
        raise RuntimeError(
            "ANTLR-based chunking requires 'antlr4-python3-runtime' to be installed. "
            "Install with: pip install antlr4-python3-runtime"
        )

    grammar_name = params.get("grammar")
    entry_points = params.get("entry_points")

    if not grammar_name or not entry_points:
        logger.error(f"ANTLR params missing grammar or entry_points for {file_path}.")
        return []

    logger.debug(
        f"Applying ANTLR: grammar='{grammar_name}', entry_points={entry_points} to {file_path}"
    )

    components = dynamically_load_antlr_components(grammar_name)
    if not components:
        logger.error(
            f"Failed to load ANTLR components for grammar '{grammar_name}'. Skipping file {file_path}."
        )
        return []
    LexerClass, ParserClass, ListenerBaseClass = components

    error_listener = SyntaxErrorListener(file_path)
    try:
        input_stream = InputStream(content)
        lexer = LexerClass(input_stream)
        lexer.removeErrorListeners()
        lexer.addErrorListener(error_listener)

        token_stream = CommonTokenStream(lexer)
        parser = ParserClass(token_stream)
        parser.removeErrorListeners()
        parser.addErrorListener(error_listener)
    except Exception as e:
        logger.error(f"Failed to instantiate Lexer/Parser for {file_path}: {e}", exc_info=True)
        return []

    parse_tree = None
    top_level_rule_name = None
    common_top_rules = [
        "compilationUnit",
        "file_input",
        "program",
        "sourceFile",
        "root",
        "translationUnit",
        "prog",
        "start",
        "document",
        "module",
    ]
    parser_rule_names = getattr(ParserClass, "ruleNames", [])

    for rule_name in common_top_rules:
        if rule_name in parser_rule_names:
            top_level_rule_name = rule_name
            break
    if not top_level_rule_name and parser_rule_names:
        top_level_rule_name = parser_rule_names[0]

    if top_level_rule_name:
        try:
            logger.debug(f"Parsing {file_path} using rule: '{top_level_rule_name}'")
            parse_function = getattr(parser, top_level_rule_name)
            parse_tree = parse_function()
        except Exception as parse_e:
            logger.error(
                f"Error parsing {file_path} with rule '{top_level_rule_name}': {parse_e}",
                exc_info=True,
            )
            if error_listener.errors:
                logger.warning(
                    f"Syntax errors during parsing of {file_path}:\n"
                    + "\n".join(error_listener.errors)
                )
            return []
    else:
        logger.error(
            f"Could not determine top-level parsing rule for {grammar_name}. Aborting {file_path}."
        )
        return []

    if error_listener.errors:
        logger.warning(
            f"{len(error_listener.errors)} syntax errors found in {file_path}. Proceeding with chunking may yield partial results."
        )

    try:
        # Ensure the loaded ListenerBaseClass is compatible with our extractor
        # Our extractor doesn't inherit, it's just passed to the walker.
        # We need to check if the ListenerBaseClass is the one ANTLR generated.
        if not issubclass(ListenerBaseClass, object):  # Basic check
            logger.error(f"Loaded listener class for {grammar_name} is not a valid class type.")
            return []

        listener_instance = AntlrChunkExtractor(
            grammar_name=grammar_name,
            input_stream=input_stream,
            file_path=file_path,
            entry_point_names=entry_points,
        )
        walker = ParseTreeWalker()
        logger.debug(f"Walking parse tree for {file_path}...")
        # --- Wrap walk in try/except for the TypeError ---
        try:
            walker.walk(listener_instance, parse_tree)
        except TypeError as te:
            # Specifically catch the 'NoneType' is not iterable error
            if "'NoneType' object is not iterable" in str(te):
                logger.error(
                    f"Caught TypeError (likely ctx.children is None) during tree walk for {file_path}. Skipping further processing of this file. Error: {te}",
                    exc_info=False,
                )  # Don't need full traceback again
                return []  # Stop processing this file
            else:
                raise  # Re-raise other TypeErrors
        # --- End try/except block ---
        logger.debug(f"Finished walking parse tree for {file_path}.")

        final_chunk_count = len(listener_instance.chunks)
        if final_chunk_count > 0:
            logger.info(f"Created {final_chunk_count} chunks via ANTLR for {file_path}")
        else:
            logger.info(f"No chunks matching entry points found via ANTLR for {file_path}")
        return listener_instance.chunks
    except Exception as walk_e:
        logger.error(f"Error walking parse tree for {file_path}: {walk_e}", exc_info=True)
        return []
