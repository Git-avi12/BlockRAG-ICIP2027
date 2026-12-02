from enum import Enum
import pydantic


class IntegrityStatus(str, Enum):
    VALID = "VALID"
    TEXT_TAMPERED = "TEXT_TAMPERED"
    VECTOR_TAMPERED = "VECTOR_TAMPERED"
    BOTH_TAMPERED = "BOTH_TAMPERED"
    PROOF_INVALID = "PROOF_INVALID"
    MANIFEST_MISSING = "MANIFEST_MISSING"
    NOT_COMMITTED = "NOT_COMMITTED"
    STALE_VERSION = "STALE_VERSION"
    CHAIN_UNAVAILABLE = "CHAIN_UNAVAILABLE"
    UNKNOWN_CHUNK = "UNKNOWN_CHUNK"
    UNKNOWN = "UNKNOWN"


class IntegrityChunkStatus(pydantic.BaseModel):
    document_id: str
    version: int
    child_id: str
    status: IntegrityStatus
    is_valid: bool
    details: str | None = None


class IntegrityMetadata(pydantic.BaseModel):
    chunk_hash: str
    vector_hash: str
    leaf_hash: str
    merkle_root: str | None = None
    integrity_verified: bool | None = None  # None = unknown/unverified


class DocumentLeaf(pydantic.BaseModel):
    child_id: str
    leaf_index: int
    leaf_hash: str
    chunk_hash: str | None = None
    vector_hash: str | None = None


class DocumentCommitment(pydantic.BaseModel):
    document_id: str
    version: int
    merkle_root: str
    leaves: list[DocumentLeaf]


class IntegrityIngestResult(pydantic.BaseModel):
    document_id: str
    version: int
    merkle_root: str
    tx_hash: str | None = None
    manifest_path: str
    committed: bool
