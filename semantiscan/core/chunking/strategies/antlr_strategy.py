import logging
import importlib
from typing import List, Dict, Any, Optional, Tuple, Type
from pathlib import Path
import inspect

# Ensure ANTLR runtime is available
try:
    from antlr4 import InputStream, CommonTokenStream, ParseTreeWalker, ParserRuleContext
    from antlr4.error.ErrorListener import ErrorListener
    from antlr4.tree.Tree import TerminalNode # Import TerminalNode for type checking
except ImportError:
    logging.error("ANTLR4 Python runtime not found. Please install it: pip install antlr4-python3-runtime")
    # Or re-raise the error if it's critical for the module to load
    raise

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
    ANTLR Listener that extracts chunks based on entry points and adds parent scope metadata.
    Relies on ParseTreeWalker calling enterEveryRule. Specific enter/exit methods
    are added for scope tracking.
    """
    def __init__(self, grammar_name: str, input_stream: InputStream, file_path: str, entry_point_names: List[str]):
        self.grammar_name = grammar_name # This is the language name (e.g., Python3)
        self.input_stream = input_stream
        self.file_path = file_path
        # Store entry points as lowercase for case-insensitive matching
        self.entry_point_names_lower = {name.lower() for name in entry_point_names}
        self.chunks: List[Chunk] = []
        self._current_chunk_id_counter = 0
        # --- NEW: Stack for scope tracking ---
        self.scope_stack: List[str] = []
        logger.debug(f"Extractor initialized for {grammar_name}, entry points: {entry_point_names}")

    def _get_original_text(self, ctx: ParserRuleContext) -> str:
        """Extracts the original text corresponding to a context node."""
        # (Implementation remains the same as previous version)
        try:
            if ctx.start is None or ctx.stop is None or self.input_stream is None:
                 logger.warning(f"Context or input stream missing info for text extraction in {self.file_path}. Start: {ctx.start}, Stop: {ctx.stop}")
                 return f"[Error extracting text for node starting line {ctx.start.line if ctx.start else 'unknown'}]"
            start_index = ctx.start.start
            stop_index = ctx.stop.stop
            # Add check for start/stop index validity relative to stream size if needed
            # stream_size = self.input_stream.size
            # if start_index < 0 or stop_index < 0 or stop_index < start_index or stop_index >= stream_size:

            if start_index < 0 or stop_index < 0 or stop_index < start_index:
                 logger.warning(f"Invalid indices for text extraction in {self.file_path}. Start index: {start_index}, Stop index: {stop_index}")
                 # Try to get text just for the start token if stop is invalid?
                 # Or return error marker.
                 return f"[Error extracting text between lines {ctx.start.line}-{ctx.stop.line}]"
            return self.input_stream.getText(start_index, stop_index)
        except AttributeError as ae:
            logger.warning(f"AttributeError getting original text in {self.file_path}: {ae}. Context type: {type(ctx)}")
            return f"[AttributeError extracting text for node starting line {ctx.start.line if ctx.start else 'unknown'}]"
        except Exception as e:
             logger.error(f"Unexpected error getting original text in {self.file_path}: {e}", exc_info=True)
             return f"[Exception extracting text for node starting line {ctx.start.line if ctx.start else 'unknown'}]"

    def _extract_name_from_context(self, ctx: ParserRuleContext) -> str:
        """
        Attempts to extract a name (IDENTIFIER) from common context patterns.
        This is heuristic and might need adjustment per grammar.
        """
        # 1. Check for a 'name' attribute (common in some generated parsers)
        name_node = getattr(ctx, 'name', None)
        if name_node:
            if hasattr(name_node, 'text'): return name_node.text # e.g., attribute holding token
            if hasattr(name_node, 'getText'): return name_node.getText() # e.g., attribute holding context

        # 2. Check for a method like IDENTIFIER() or name() returning a node/token
        for potential_name_attr in ['IDENTIFIER', 'Identifier', 'identifier', 'Name', 'name']:
             if hasattr(ctx, potential_name_attr):
                 try:
                     node_or_method = getattr(ctx, potential_name_attr)
                     if callable(node_or_method): # Check if it's a method
                          result = node_or_method()
                          # If the method returns a list, take the first element? Common pattern.
                          if isinstance(result, list) and result:
                              result = result[0]
                          if hasattr(result, 'getText'): return result.getText()
                          if hasattr(result, 'text'): return result.text # Less common for methods
                     elif hasattr(node_or_method, 'getText'): # Check if it's a node attribute
                          return node_or_method.getText()
                     elif hasattr(node_or_method, 'text'):
                          return node_or_method.text
                 except Exception as e:
                      logger.debug(f"Error trying to extract name via {potential_name_attr}: {e}")
                      continue # Try next attribute

        # 3. Look for the first TerminalNode that might be the identifier
        if hasattr(ctx, 'children'):
             for child in ctx.children:
                 if isinstance(child, TerminalNode):
                      # Check if the terminal node's type corresponds to an identifier (grammar specific)
                      # This requires knowing the token type index, which is less robust.
                      # A simpler check: is the text a plausible identifier?
                      text = child.getText()
                      if text and text[0].isalpha() and text.isidentifier(): # Basic check
                           return text

        return "[Unknown]" # Fallback


    # --- Scope Tracking Methods ---
    # These methods push/pop names onto the scope_stack.
    # Add more enter/exit methods here for other languages/scopes as needed.

    def _enter_scope(self, ctx: ParserRuleContext, scope_type: str):
        """Helper to enter a scope and push name to stack."""
        name = self._extract_name_from_context(ctx)
        scope_name = f"{scope_type}<{name}>"
        self.scope_stack.append(scope_name)
        logger.debug(f"Entering scope: {self.scope_stack}")

    def _exit_scope(self):
        """Helper to exit a scope and pop from stack."""
        if self.scope_stack:
            self.scope_stack.pop()
        logger.debug(f"Exiting scope: {self.scope_stack}")

    # Example: Python3
    def enterClassDef(self, ctx: ParserRuleContext): self._enter_scope(ctx, "Class")
    def exitClassDef(self, ctx: ParserRuleContext): self._exit_scope()
    def enterFunctionDef(self, ctx: ParserRuleContext): self._enter_scope(ctx, "Function")
    def exitFunctionDef(self, ctx: ParserRuleContext): self._exit_scope()
    # Add async versions if needed: enterAsyncFunctionDef, exitAsyncFunctionDef

    # Example: Java
    def enterClassDeclaration(self, ctx: ParserRuleContext): self._enter_scope(ctx, "Class")
    def exitClassDeclaration(self, ctx: ParserRuleContext): self._exit_scope()
    def enterInterfaceDeclaration(self, ctx: ParserRuleContext): self._enter_scope(ctx, "Interface")
    def exitInterfaceDeclaration(self, ctx: ParserRuleContext): self._exit_scope()
    def enterEnumDeclaration(self, ctx: ParserRuleContext): self._enter_scope(ctx, "Enum")
    def exitEnumDeclaration(self, ctx: ParserRuleContext): self._exit_scope()
    def enterMethodDeclaration(self, ctx: ParserRuleContext): self._enter_scope(ctx, "Method")
    def exitMethodDeclaration(self, ctx: ParserRuleContext): self._exit_scope()
    def enterConstructorDeclaration(self, ctx: ParserRuleContext): self._enter_scope(ctx, "Constructor")
    def exitConstructorDeclaration(self, ctx: ParserRuleContext): self._exit_scope()
    # Add packageDeclaration, importDeclaration if namespace tracking is desired

    # --- Chunk Processing Method ---
    def process_entry_point(self, ctx: ParserRuleContext):
        """Checks if the current context node matches one of the target entry points and creates a chunk."""
        ctx_class_name = type(ctx).__name__
        rule_name = None
        if ctx_class_name.endswith("Context"):
            rule_name = ctx_class_name[:-7] # Remove 'Context' suffix
            rule_name_lower = rule_name.lower()
        else:
            # This might happen for terminal nodes or other unexpected types
            # logger.debug(f"Context class name does not end with 'Context': {ctx_class_name}")
            return # Ignore non-rule contexts for chunking

        # Check if this rule is one of the configured entry points for chunking
        if rule_name_lower in self.entry_point_names_lower:
            chunk_content = self._get_original_text(ctx)
            if not chunk_content or not chunk_content.strip():
                 # logger.debug(f"Skipping empty chunk for rule {rule_name} in {self.file_path}")
                 return

            start_line = ctx.start.line if ctx.start else 0
            end_line = ctx.stop.line if ctx.stop else start_line
            start_col = ctx.start.column if ctx.start else 0
            # Adjust end_col calculation if needed, stop.column often points to the start of the stop token
            end_col = (ctx.stop.column + len(ctx.stop.text)) if ctx.stop else 0

            chunk_id = f"{self.file_path}::{self.grammar_name}:{rule_name}:{start_line}-{end_line}::{self._current_chunk_id_counter}"
            self._current_chunk_id_counter += 1

            # --- Add Parent Scope to Metadata ---
            # Join the current stack items to form the parent scope string
            # Exclude the current chunk's own scope if it was just pushed (e.g., chunking functionDef itself)
            current_scope_name = f"{rule_name.capitalize()}<{self._extract_name_from_context(ctx)}>" # Reconstruct potential scope name
            parent_stack = self.scope_stack[:-1] if (self.scope_stack and self.scope_stack[-1] == current_scope_name) else self.scope_stack
            parent_scope_str = ".".join(parent_stack) if parent_stack else "[Global]"
            # ---

            metadata = {
                "file_path": self.file_path,
                "language": self.grammar_name,
                "chunk_method": "ANTLR",
                "chunk_type": rule_name, # The type of the chunk itself (e.g., methodDeclaration)
                "start_line": start_line,
                "end_line": end_line,
                "start_column": start_col,
                "end_column": end_col,
                "parent_scope": parent_scope_str # Add the calculated parent scope
            }
            self.chunks.append(Chunk(id=chunk_id, content=chunk_content, metadata=metadata))
            logger.debug(f"Created ANTLR chunk: {chunk_id} (type: {rule_name}, parent: {parent_scope_str})")

    # --- Standard Listener Methods ---
    # These are called by the ParseTreeWalker

    def enterEveryRule(self, ctx: ParserRuleContext):
        """Called when entering any rule node."""
        # Check if this rule is an entry point and process it for chunking
        self.process_entry_point(ctx)

        # Check if this rule defines a scope and call the specific enter method if it exists
        # (This is redundant if we define specific enter<RuleName> methods like enterClassDef,
        # as the walker calls those directly. Keeping process_entry_point here covers cases
        # where an entry point might not have a specific scope method defined).

    def exitEveryRule(self, ctx: ParserRuleContext):
        """Called when exiting any rule node."""
        # Specific exit<RuleName> methods handle popping the scope stack.
        pass

    def visitTerminal(self, node: TerminalNode):
        """Called when visiting a terminal node (token)."""
        pass

    def visitErrorNode(self, node):
        """Called when visiting an error node in the parse tree."""
        logger.warning(f"ANTLR error node encountered: {node.getText()} in {self.file_path}")


# --- Dynamic Loader & Main Function ---

def dynamically_load_antlr_components(grammar_name: str) -> Optional[Tuple[Type, Type, Type]]:
    """
    Loads the Lexer, Parser, and Listener base class for a given grammar name dynamically.
    Returns a tuple (LexerClass, ParserClass, ListenerBaseClass) or None if loading fails.
    Note: We return the *base* Listener class generated by ANTLR, not our extractor.
    """
    base_package = "semantiscan.core.chunking.antlr_parsers"
    language_module_path = f"{base_package}.{grammar_name}"
    lexer_class, parser_class, listener_class = None, None, None # Initialize to None

    try:
        language_module = importlib.import_module(language_module_path)

        lexer_class_name = f"{grammar_name}Lexer"
        parser_class_name = f"{grammar_name}Parser"
        # Use the standard ANTLR-generated listener name
        listener_class_name = f"{grammar_name}Listener" # Standard ANTLR name
        # Check for adjusted name if standard one fails (backward compatibility?)
        if not hasattr(language_module, listener_class_name):
             listener_class_name = f"{grammar_name}ParserListener"


        # Get attributes, they might be None if imports in __init__.py failed
        lexer_class = getattr(language_module, lexer_class_name, None)
        parser_class = getattr(language_module, parser_class_name, None)
        listener_class = getattr(language_module, listener_class_name, None)

        # *** Check if essential components were loaded successfully ***
        if not (lexer_class and inspect.isclass(lexer_class)):
             logger.error(f"Failed to load valid Lexer class '{lexer_class_name}' from {language_module_path}.")
             return None
        if not (parser_class and inspect.isclass(parser_class)):
             logger.error(f"Failed to load valid Parser class '{parser_class_name}' from {language_module_path}.")
             return None
        # Listener is optional for basic parsing but needed for our walk
        if not (listener_class and inspect.isclass(listener_class)):
             logger.warning(f"Failed to load Listener class '{listener_class_name}' from {language_module_path}. Walking might fail.")
             # Allow proceeding but log warning, walker might fail later if listener needed

        logger.debug(f"Successfully loaded ANTLR components for grammar '{grammar_name}'")
        return lexer_class, parser_class, listener_class

    except ModuleNotFoundError as e:
        logger.error(f"Could not find generated ANTLR package for grammar '{grammar_name}'.")
        logger.error(f"Attempted to import module: {language_module_path}")
        logger.error(f"Specific error: {e}")
        logger.error(f"Ensure parsers generated correctly using 'scripts/build_antlr_parsers.py'.")
        return None
    except AttributeError as e:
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
        logger.error(f"ANTLR params missing grammar or entry_points for {file_path}.")
        return []

    logger.debug(f"Applying ANTLR: grammar='{grammar_name}', entry_points={entry_points} to {file_path}")

    # 1. Load components
    components = dynamically_load_antlr_components(grammar_name)
    if not components:
        logger.error(f"Failed to load ANTLR components for grammar '{grammar_name}'. Skipping file {file_path}.")
        return []
    LexerClass, ParserClass, _ = components # We don't need the base Listener class here

    # 2. Create lexer
    try:
        input_stream = InputStream(content)
        lexer = LexerClass(input_stream)
        lexer.removeErrorListeners() # Remove default console listener
        error_listener = SyntaxErrorListener(file_path)
        lexer.addErrorListener(error_listener)
    except Exception as e:
        logger.error(f"Failed to instantiate Lexer for {file_path}: {e}", exc_info=True)
        return []

    # 3. Create parser
    try:
        token_stream = CommonTokenStream(lexer)
        parser = ParserClass(token_stream)
        parser.removeErrorListeners() # Remove default console listener
        parser.addErrorListener(error_listener) # Add our custom listener
    except Exception as e:
        logger.error(f"Failed to instantiate Parser for {file_path}: {e}", exc_info=True)
        return []

    # 4. Parse (determine entry rule)
    parse_tree = None
    top_level_rule_name = None
    # Try common top-level rule names first
    common_top_rules = ['compilationUnit', 'file_input', 'program', 'sourceFile', 'root', 'translationUnit', 'prog', 'start', 'document', 'module']
    parser_rule_names = getattr(ParserClass, 'ruleNames', [])

    for rule_name in common_top_rules:
        if rule_name in parser_rule_names:
            top_level_rule_name = rule_name
            break
    # Fallback to the first rule if no common one found
    if not top_level_rule_name and parser_rule_names:
        top_level_rule_name = parser_rule_names[0]

    # Attempt parsing using the determined top-level rule
    if top_level_rule_name:
        try:
            logger.debug(f"Parsing {file_path} using rule: '{top_level_rule_name}'")
            parse_function = getattr(parser, top_level_rule_name)
            parse_tree = parse_function()
            # logger.debug(f"Parsing successful for {file_path}")
        except Exception as parse_e:
            logger.error(f"Error parsing {file_path} with rule '{top_level_rule_name}': {parse_e}", exc_info=True)
            if error_listener.errors: logger.warning(f"Syntax errors during parsing of {file_path}:\n" + "\n".join(error_listener.errors))
            return [] # Stop if parsing fails
    else:
        logger.error(f"Could not determine top-level parsing rule for {grammar_name}. Aborting {file_path}.")
        return []

    # Log syntax errors if any occurred, but proceed with walking if parse tree exists
    if error_listener.errors:
        logger.warning(f"{len(error_listener.errors)} syntax errors found in {file_path}. Proceeding with chunking may yield partial results.")
        # Optionally, return here if strict parsing is required: return []

    # 5. Walk tree using our custom extractor
    try:
        # Instantiate our custom listener/extractor
        listener_instance = AntlrChunkExtractor(
            grammar_name=grammar_name,
            input_stream=input_stream, # Pass stream for text extraction
            file_path=file_path,
            entry_point_names=entry_points
        )
        walker = ParseTreeWalker()
        logger.debug(f"Walking parse tree for {file_path}...")
        walker.walk(listener_instance, parse_tree)
        logger.debug(f"Finished walking parse tree for {file_path}.")

        # Log final count and return chunks
        final_chunk_count = len(listener_instance.chunks)
        if final_chunk_count > 0:
             logger.info(f"Created {final_chunk_count} chunks via ANTLR for {file_path}")
        else:
             logger.info(f"No chunks matching entry points found via ANTLR for {file_path}")
        return listener_instance.chunks
    except Exception as walk_e:
         logger.error(f"Error walking parse tree for {file_path}: {walk_e}", exc_info=True)
         return [] # Return empty list on walking error
