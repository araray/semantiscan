import logging
import importlib
from typing import List, Dict, Any, Optional, Tuple, Type
from pathlib import Path
import inspect # Import inspect module

# Ensure ANTLR runtime is available
try:
    from antlr4 import InputStream, CommonTokenStream, ParseTreeWalker, ParserRuleContext
    from antlr4.error.ErrorListener import ErrorListener
except ImportError:
    logging.error("ANTLR4 Python runtime not found. Please install it: pip install antlr4-python3-runtime")
    # Or re-raise the error if it's critical for the module to load
    raise

# Import base data model
from ....data_models import Chunk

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
        logger.debug(error_msg) # Log debug level, aggregate later if needed

    def reportAmbiguity(self, recognizer, dfa, startIndex, stopIndex, exact, ambigAlts, configs):
        pass # Ignore for now

    def reportAttemptingFullContext(self, recognizer, dfa, startIndex, stopIndex, conflictingAlts, configs):
        pass # Ignore for now

    def reportContextSensitivity(self, recognizer, dfa, startIndex, stopIndex, prediction, configs):
        pass # Ignore for now

# --- ANTLR Chunk Extractor (Listener Approach) ---
class AntlrChunkExtractor(object):
    """
    Base class for ANTLR Listeners designed to extract chunks.
    Subclasses should implement enter/exit methods for specific grammar entry points.
    This generic version uses enterEveryRule.
    """
    def __init__(self, grammar_name: str, input_stream: InputStream, file_path: str, entry_point_names: List[str]):
        self.grammar_name = grammar_name # This is the language name (e.g., Python3)
        self.input_stream = input_stream
        self.file_path = file_path
        # Store entry points as lowercase for case-insensitive matching
        self.entry_point_names_lower = {name.lower() for name in entry_point_names}
        self.chunks: List[Chunk] = []
        self._current_chunk_id_counter = 0
        logger.debug(f"Extractor initialized for {grammar_name}, entry points: {entry_point_names}")

    def _get_original_text(self, ctx: ParserRuleContext) -> str:
        """Extracts the original text corresponding to a context node."""
        try:
            if ctx.start is None or ctx.stop is None or self.input_stream is None:
                 logger.warning(f"Context or input stream missing info for text extraction in {self.file_path}. Start: {ctx.start}, Stop: {ctx.stop}")
                 return f"[Error extracting text for node starting line {ctx.start.line if ctx.start else 'unknown'}]"
            start_index = ctx.start.start
            stop_index = ctx.stop.stop
            if start_index < 0 or stop_index < 0 or stop_index < start_index:
                 logger.warning(f"Invalid indices for text extraction in {self.file_path}. Start index: {start_index}, Stop index: {stop_index}")
                 return f"[Error extracting text between lines {ctx.start.line}-{ctx.stop.line}]"
            return self.input_stream.getText(start_index, stop_index)
        except AttributeError as ae:
            logger.warning(f"AttributeError getting original text in {self.file_path}: {ae}. Context type: {type(ctx)}")
            return f"[AttributeError extracting text for node starting line {ctx.start.line if ctx.start else 'unknown'}]"
        except Exception as e:
             logger.error(f"Unexpected error getting original text in {self.file_path}: {e}", exc_info=True)
             return f"[Exception extracting text for node starting line {ctx.start.line if ctx.start else 'unknown'}]"

    def process_entry_point(self, ctx: ParserRuleContext):
        """Checks if the current context node matches one of the target entry points and creates a chunk."""
        ctx_class_name = type(ctx).__name__
        rule_name = None
        if ctx_class_name.endswith("Context"):
            rule_name = ctx_class_name[:-7]
            rule_name_lower = rule_name.lower()
        else:
            # logger.debug(f"Context class name does not end with 'Context': {ctx_class_name}")
            return

        if rule_name_lower in self.entry_point_names_lower:
            chunk_content = self._get_original_text(ctx)
            if not chunk_content.strip():
                 # logger.debug(f"Skipping empty chunk for rule {rule_name} in {self.file_path}")
                 return

            start_line = ctx.start.line if ctx.start else 0
            end_line = ctx.stop.line if ctx.stop else start_line
            start_col = ctx.start.column if ctx.start else 0
            end_col = ctx.stop.column if ctx.stop else 0

            chunk_id = f"{self.file_path}::{self.grammar_name}:{rule_name}:{start_line}-{end_line}::{self._current_chunk_id_counter}"
            self._current_chunk_id_counter += 1

            metadata = {
                "file_path": self.file_path, "language": self.grammar_name,
                "chunk_method": "ANTLR", "chunk_type": rule_name,
                "start_line": start_line, "end_line": end_line,
                "start_column": start_col, "end_column": end_col,
            }
            self.chunks.append(Chunk(id=chunk_id, content=chunk_content, metadata=metadata))
            # logger.debug(f"Created ANTLR chunk: {chunk_id} (type: {rule_name})")

    # --- Listener Methods ---
    def enterEveryRule(self, ctx:ParserRuleContext): self.process_entry_point(ctx)
    def exitEveryRule(self, ctx:ParserRuleContext): pass
    def visitTerminal(self, node): pass
    def visitErrorNode(self, node): logger.warning(f"ANTLR error node: {node.getText()} in {self.file_path}")


# --- Dynamic Loader & Main Function ---

def dynamically_load_antlr_components(grammar_name: str) -> Optional[Tuple[Type, Type, Type]]:
    """
    Loads the Lexer, Parser, and Listener classes for a given grammar name dynamically.
    Returns a tuple (LexerClass, ParserClass, ListenerClass) or None if loading fails.
    """
    base_package = "semantiscan.core.chunking.antlr_parsers"
    language_module_path = f"{base_package}.{grammar_name}"
    lexer_class, parser_class, listener_class = None, None, None # Initialize to None

    try:
        language_module = importlib.import_module(language_module_path)

        lexer_class_name = f"{grammar_name}Lexer"
        parser_class_name = f"{grammar_name}Parser"
        listener_class_name = f"{grammar_name}ParserListener" # Adjusted name

        # Get attributes, they might be None if imports in __init__.py failed
        lexer_class = getattr(language_module, lexer_class_name, None)
        parser_class = getattr(language_module, parser_class_name, None)
        listener_class = getattr(language_module, listener_class_name, None)

        # *** ADDED CHECKS ***
        # Check if essential components were loaded successfully (are not None and are classes)
        if not (lexer_class and inspect.isclass(lexer_class)):
             logger.error(f"Failed to load valid Lexer class '{lexer_class_name}' from {language_module_path}.")
             return None
        if not (parser_class and inspect.isclass(parser_class)):
             logger.error(f"Failed to load valid Parser class '{parser_class_name}' from {language_module_path}.")
             return None
        if not (listener_class and inspect.isclass(listener_class)):
             logger.error(f"Failed to load valid Listener class '{listener_class_name}' from {language_module_path}.")
             return None

        logger.debug(f"Successfully loaded ANTLR components for grammar '{grammar_name}'")
        return lexer_class, parser_class, listener_class

    except ModuleNotFoundError as e:
        logger.error(f"Could not find generated ANTLR package for grammar '{grammar_name}'.")
        logger.error(f"Attempted to import module: {language_module_path}")
        logger.error(f"Specific error: {e}")
        logger.error(f"Ensure parsers generated correctly using 'scripts/build_antlr_parsers.py'.")
        return None
    except AttributeError as e: # Should be less likely now with getattr default=None
        logger.error(f"Unexpected AttributeError loading components from '{language_module_path}': {e}")
        return None
    except Exception as e:
        logger.error(f"An unexpected error occurred loading ANTLR components for '{grammar_name}': {e}", exc_info=True)
        return None


def chunk_with_antlr(
    content: str, file_path: str, params: Dict[str, Any]
) -> List[Chunk]:
    """Chunks code using a specified ANTLR grammar and entry points."""
    grammar_name = params.get("grammar")
    entry_points = params.get("entry_points")

    if not grammar_name or not entry_points:
        logger.error(f"ANTLR params missing for {file_path}.")
        return []

    logger.debug(f"Applying ANTLR: grammar='{grammar_name}', entry_points={entry_points} to {file_path}")

    # 1. Load components
    components = dynamically_load_antlr_components(grammar_name)
    # *** This check should now correctly catch failures from the loader ***
    if not components:
        logger.error(f"Failed to load ANTLR components for grammar '{grammar_name}'. Skipping file {file_path}.")
        return []
    LexerClass, ParserClass, ListenerClass = components

    # 2. Create lexer
    try:
        input_stream = InputStream(content)
        lexer = LexerClass(input_stream) # This line caused the previous TypeError
        lexer.removeErrorListeners()
        error_listener = SyntaxErrorListener(file_path)
        lexer.addErrorListener(error_listener)
    except Exception as e:
        logger.error(f"Failed to instantiate Lexer for {file_path}: {e}", exc_info=True)
        return []

    # 3. Create parser
    try:
        token_stream = CommonTokenStream(lexer)
        parser = ParserClass(token_stream)
        parser.removeErrorListeners()
        parser.addErrorListener(error_listener)
    except Exception as e:
        logger.error(f"Failed to instantiate Parser for {file_path}: {e}", exc_info=True)
        return []

    # 4. Parse
    parse_tree = None
    top_level_rule_name = None
    common_top_rules = ['file_input', 'compilationUnit', 'program', 'sourceFile', 'root', 'translationUnit', 'prog', 'start', 'document', 'module']
    if hasattr(ParserClass, 'ruleNames'):
        parser_rule_names = ParserClass.ruleNames
        for rule_name in common_top_rules:
            if rule_name in parser_rule_names: top_level_rule_name = rule_name; break
        if not top_level_rule_name and parser_rule_names: top_level_rule_name = parser_rule_names[0]
    else: # Fallback if ruleNames missing
        if hasattr(parser, 'compilationUnit'): top_level_rule_name = 'compilationUnit'
        elif hasattr(parser, 'file_input'): top_level_rule_name = 'file_input'

    if top_level_rule_name:
        try:
            logger.debug(f"Parsing {file_path} using rule: '{top_level_rule_name}'")
            parse_function = getattr(parser, top_level_rule_name)
            parse_tree = parse_function()
            # logger.debug(f"Parsing successful for {file_path}")
        except Exception as parse_e:
            logger.error(f"Error parsing {file_path} with rule '{top_level_rule_name}': {parse_e}", exc_info=True)
            if error_listener.errors: logger.warning(f"Syntax errors during parsing of {file_path}:\n" + "\n".join(error_listener.errors))
            return []
    else:
        logger.error(f"Could not determine top-level rule for {grammar_name}. Aborting {file_path}.")
        return []

    if error_listener.errors:
        logger.warning(f"{len(error_listener.errors)} syntax errors in {file_path}. Proceeding with chunking.")

    # 5. Walk tree
    try:
        listener_instance = AntlrChunkExtractor(
            grammar_name=grammar_name, input_stream=input_stream,
            file_path=file_path, entry_point_names=entry_points
        )
        walker = ParseTreeWalker()
        # logger.debug(f"Walking parse tree for {file_path}...")
        walker.walk(listener_instance, parse_tree)
        # logger.debug(f"Finished walking parse tree for {file_path}.")
        logger.info(f"Created {len(listener_instance.chunks)} chunks via ANTLR for {file_path}")
        return listener_instance.chunks
    except Exception as walk_e:
         logger.error(f"Error walking parse tree for {file_path}: {walk_e}", exc_info=True)
         return []
