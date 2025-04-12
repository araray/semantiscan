from pydantic import BaseModel, Field
from typing import Optional, Dict, Any, List

class Chunk(BaseModel):
    """Represents a chunk of text extracted from a source file."""
    id: str = Field(..., description="Unique identifier for the chunk (e.g., filepath:start_line:end_line or hash)")
    content: str = Field(..., description="The actual text content of the chunk")
    metadata: Dict[str, Any] = Field(default_factory=dict, description="Metadata associated with the chunk")

    # Example metadata fields (can be extended)
    # file_path: Optional[str] = None
    # start_line: Optional[int] = None
    # end_line: Optional[int] = None
    # language: Optional[str] = None
    # chunk_type: Optional[str] = None # e.g., 'function', 'class', 'paragraph', 'yaml_doc'
