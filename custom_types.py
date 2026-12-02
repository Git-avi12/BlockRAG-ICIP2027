import pydantic

class ChunkMetadata(pydantic.BaseModel):
    document_id: str
    version: int = 1
    parent_id: str
    child_id: str
    parent_index: int
    child_index: int
    page_numbers: list[int]
    source_id: str
    parent_text: str
    child_text: str

from integrity.types import IntegrityChunkStatus

class RAGChunkANDSrc(pydantic.BaseModel):
    chunks: list[ChunkMetadata]
    source_id: str | None = None

class RAGUpsertResult(pydantic.BaseModel):
    ingested: int

class RAGSearchResult(pydantic.BaseModel):
    contexts: list[str]
    sources: list[str]
    child_texts: list[str]
    page_numbers: list[list[int]]
    scores: list[float]
    confidence: float
    confidence_label: str
    selected_k: int
    integrity_verified: bool = True
    is_unverified: bool = False
    integrity_badge: str | None = None
    excluded_tampered_count: int = 0
    excluded_unverifiable_count: int = 0
    integrity_statuses: list[IntegrityChunkStatus] = []

class RAGQueryResult(pydantic.BaseModel):
    answer: str
    sources: list[str]
    num_contexts: int
    scores: list[float]
    confidence: float
    confidence_label: str
    selected_k: int
    integrity_verified: bool = True
    is_unverified: bool = False
    integrity_badge: str | None = None
    excluded_tampered_count: int = 0
    excluded_unverifiable_count: int = 0
    integrity_statuses: list[IntegrityChunkStatus] = []