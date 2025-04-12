import logging
import importlib
from typing import List, Dict, Any, Optional, Tuple, Type
from pathlib import Path

from antlr4 import InputStream, CommonTokenStream, ParseTreeWalker, ParserRuleContext
from antlr4.error.ErrorListener import ErrorListener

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
        pass

    def reportAttemptingFullContext(self, recognizer, dfa, startIndex, stopIndex, conflictingAlts, configs):
        pass

    def reportContextSensitivity(self, recognizer, dfa, startIndex, stopIndex, prediction, configs):
        pass

# --- ANTLR Chunk Extractor (Listener Approach) ---
class AntlrChunkExtractor(object):
    """
    Base class for ANTLR Listeners designed to extract chunks.
    Subclasses should implement enter/exit methods for specific grammar entry points.
    """
    def __init__(self, grammar_name: str, input_stream: InputStream, file_path: str, entry_point_names: List[str]):
        self.grammar_name = grammar_name # This is the language name (e.g., Python3)
        self.input_stream = input_stream
        self.file_path = file_path
        self.entry_point_names_lower = {name.lower() for name in entry_point_names}
        self.chunks: List[Chunk] = []
        self._current_chunk_id_counter = 0

    def _get_original_text(self, ctx: ParserRuleContext) -> str:
        """Extracts the original text corresponding to a context node."""
        try:
            start_index = ctx.start.start
            stop_index = ctx.stop.stop
            return self.input_stream.getText(start_index, stop_index)
        except AttributeError:
            logger.warning(f"Could not get original text for node in {self.file_path} using InputStream.getText. Context type: {type(ctx)}")
            return f"[Text for node starting line {ctx.start.line}]"


    def process_entry_point(self, ctx: ParserRuleContext):
        """
        Checks if the current context node matches one of the target entry points
        and creates a chunk if it does.
        """
        ctx_class_name = type(ctx).__name__.lower()
        if ctx_class_name.endswith("context"):
            ctx_class_name = ctx_class_name[:-7]

        if ctx_class_name in self.entry_point_names_lower:
            chunk_content = self._get_original_text(ctx)
            start_line = ctx.start.line
            end_line = ctx.stop.line
            # Use grammar_name (language name) in the chunk ID
            chunk_id = f"{self.file_path}::{self.grammar_name}:{ctx_class_name}:{start_line}-{end_line}::{self._current_chunk_id_counter}"
            self._current_chunk_id_counter += 1

            metadata = {
                "file_path": self.file_path,
                "language": self.grammar_name, # Use language name from config
                "chunk_method": "ANTLR",
                "chunk_type": ctx_class_name, # The matched entry point name
                "start_line": start_line,
                "end_line": end_line,
                "start_column": ctx.start.column,
                "end_column": ctx.stop.column,
            }
            self.chunks.append(Chunk(id=chunk_id, content=chunk_content, metadata=metadata))
            logger.debug(f"Created ANTLR chunk: {chunk_id} (type: {ctx_class_name})")

    def enterEveryRule(self, ctx:ParserRuleContext):
        self.process_entry_point(ctx)

    def exitEveryRule(self, ctx:ParserRuleContext):
        pass

    def visitTerminal(self, node):
        pass

    def visitErrorNode(self, node):
        pass


# --- Dynamic Loader & Main Function ---

def dynamically_load_antlr_components(grammar_name: str) -> Optional[Tuple[Type, Type, Type]]:
    """
    Loads the Lexer, Parser, and Listener for a given grammar name (language name) dynamically.
    Assumes parsers are generated in the structure: antlr_parsers/{grammar_name}/{grammar_name}Lexer.py etc.

    Args:
        grammar_name: The name of the grammar/language (e.g., "Python3", "Java", "TypeScript").

    Returns:
        A tuple (LexerClass, ParserClass, ListenerClass) or None if loading fails.
    """
    base_package = "semantiscan.core.chunking.antlr_parsers"
    # Module path points to the language-specific directory
    language_module_path = f"{base_package}.{grammar_name}"

    try:
        # Import the specific Lexer, Parser, Listener modules
        # The class names conventionally include the grammar name prefix
        lexer_module = importlib.import_module(f"{language_module_path}.{grammar_name}Lexer")
        parser_module = importlib.import_module(f"{language_module_path}.{grammar_name}Parser")
        listener_module = importlib.import_module(f"{language_module_path}.{grammar_name}Listener")

        # Get the classes from their respective modules
        lexer_class = getattr(lexer_module, f"{grammar_name}Lexer")
        parser_class = getattr(parser_module, f"{grammar_name}Parser")
        # The Listener class generated by ANTLR might be named just {grammar_name}Listener
        listener_class = getattr(listener_module, f"{grammar_name}Listener")

        logger.debug(f"Successfully loaded ANTLR components for grammar '{grammar_name}'")
        return lexer_class, parser_class, listener_class

    except ModuleNotFoundError as e:
        logger.error(f"Could not find generated ANTLR modules for grammar '{grammar_name}'.")
        logger.error(f"Attempted to load from package: {language_module_path}")
        logger.error(f"Specific error: {e}")
        logger.error("Ensure parsers are generated correctly into the '{grammar_name}' subdirectory within 'antlr_parsers' using 'scripts/build_antlr_parsers.py'.")
        return None
    except AttributeError as e:
        logger.error(f"Could not find expected classes (e.g., {grammar_name}Lexer, {grammar_name}Parser, {grammar_name}Listener) within the loaded modules for grammar '{grammar_name}': {e}")
        return None
    except Exception as e:
        logger.error(f"An unexpected error occurred loading ANTLR components for '{grammar_name}': {e}", exc_info=True)
        return None


def chunk_with_antlr(
    content: str, file_path: str, params: Dict[str, Any]
) -> List[Chunk]:
    """
    Chunks code using a specified ANTLR grammar and entry points.

    Args:
        content: The source code content.
        file_path: The path to the source file.
        params: Dictionary containing 'grammar' name (language name) and 'entry_points' list.

    Returns:
        A list of Chunk objects.
    """
    # grammar_name now refers to the language (e.g., Python3)
    grammar_name = params.get("grammar")
    entry_points = params.get("entry_points")

    if not grammar_name or not entry_points:
        logger.error(f"ANTLR strategy called for {file_path} without 'grammar' or 'entry_points' in params.")
        return []

    logger.debug(f"Applying ANTLR strategy: grammar='{grammar_name}', entry_points={entry_points} to {file_path}")

    # 1. Load ANTLR components dynamically using the language name
    components = dynamically_load_antlr_components(grammar_name)
    if not components:
        return [] # Error logged in loader function
    LexerClass, ParserClass, BaseListenerClass = components # BaseListenerClass is the generated one

    # 2. Create ANTLR stream and lexer
    input_stream = InputStream(content)
    lexer = LexerClass(input_stream)
    lexer.removeErrorListeners()
    error_listener = SyntaxErrorListener(file_path)
    lexer.addErrorListener(error_listener)

    # 3. Create token stream and parser
    token_stream = CommonTokenStream(lexer)
    parser = ParserClass(token_stream)
    parser.removeErrorListeners()
    parser.addErrorListener(error_listener)

    # 4. Parse the code
    parse_tree = None
    top_level_rule_name = None
    # Determine top-level rule (adjust list as needed for different languages)
    common_top_rules = ['file_input', 'compilationUnit', 'program', 'sourceFile', 'root', 'translationUnit', 'prog', 'start', 'document']
    for rule_name in common_top_rules:
        if hasattr(parser, rule_name):
            top_level_rule_name = rule_name
            break
    # Fallback to first rule if no common one found
    if not top_level_rule_name and len(parser.ruleNames) > 0:
         top_level_rule_name = parser.ruleNames[0]
         logger.debug(f"Using first rule '{top_level_rule_name}' as top-level entry point for {grammar_name}")

    if top_level_rule_name:
        try:
            logger.debug(f"Attempting to parse using top-level rule: '{top_level_rule_name}'")
            parse_tree = getattr(parser, top_level_rule_name)()
        except Exception as parse_e:
            logger.error(f"Error calling top-level rule '{top_level_rule_name}' for {grammar_name} on {file_path}: {parse_e}", exc_info=True)
            if error_listener.errors:
                logger.warning(f"Syntax errors detected in {file_path}:\n" + "\n".join(error_listener.errors))
            return []
    else:
        logger.error(f"Could not determine a top-level rule to start parsing for grammar {grammar_name}. Checked common names.")
        return []

    if error_listener.errors:
        logger.warning(f"{len(error_listener.errors)} syntax errors detected in {file_path}. Proceeding with chunk extraction attempt.")

    # 5. Walk the tree with a listener to extract chunks
    # Use the generic extractor which checks class names against entry_points
    listener = AntlrChunkExtractor(
        grammar_name=grammar_name, # Pass language name
        input_stream=input_stream,
        file_path=file_path,
        entry_point_names=entry_points
    )
    walker = ParseTreeWalker()
    try:
        walker.walk(listener, parse_tree)
    except Exception as walk_e:
         logger.error(f"Error walking parse tree for {file_path}: {walk_e}", exc_info=True)
         return []

    logger.debug(f"Created {len(listener.chunks)} chunks using ANTLR for {file_path}")
    return listener.chunks
