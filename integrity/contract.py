from datetime import datetime, timezone
import json
from pathlib import Path

import pydantic
from web3 import Web3
from web3.contract import Contract
from web3.exceptions import ContractLogicError, Web3RPCError

from integrity.config import GANACHE_DEPLOYER_PRIVATE_KEY, INTEGRITY_CONTRACT_ADDRESS
from integrity.ganache import get_web3

import time

ABI_FILE_PATH = Path(__file__).parent.parent / "contracts" / "IntegrityRegistry.abi.json"

# Configurable Commitment Cache settings
COMMITMENT_CACHE_ENABLED: bool = True
COMMITMENT_CACHE_TTL: float = 30.0  # seconds

# Structure: key -> (CommitmentResult | None, expiry_timestamp)
_COMMITMENT_CACHE: dict[tuple[str, int | None], tuple["CommitmentResult | None", float]] = {}


def set_commitment_cache_config(enabled: bool = True, ttl: float = 30.0) -> None:
    """Configure or disable the in-memory commitment cache."""
    global COMMITMENT_CACHE_ENABLED, COMMITMENT_CACHE_TTL
    COMMITMENT_CACHE_ENABLED = enabled
    COMMITMENT_CACHE_TTL = ttl
    if not enabled:
        _COMMITMENT_CACHE.clear()


class CommitmentResult(pydantic.BaseModel):
    """Pydantic model representing an on-chain commitment record."""

    document_id: str
    version: int
    merkle_root: str  # Hex string converted back from bytes32
    timestamp: datetime


def load_abi() -> list:
    """Load IntegrityRegistry ABI from contracts/IntegrityRegistry.abi.json."""
    if not ABI_FILE_PATH.exists():
        raise FileNotFoundError(
            f"Contract ABI file not found at {ABI_FILE_PATH}. "
            "Please run scripts/deploy_contract.py first to compile the contract and generate the ABI."
        )
    with open(ABI_FILE_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def get_contract(w3: Web3, address: str | None = None) -> Contract:
    """Get a Contract instance bound to the provided Web3 instance.

    Uses provided address or INTEGRITY_CONTRACT_ADDRESS from environment.
    """
    target_address = address or INTEGRITY_CONTRACT_ADDRESS
    if not target_address:
        raise ValueError(
            "INTEGRITY_CONTRACT_ADDRESS is not set in environment or provided as argument."
        )
    checksum_address = w3.to_checksum_address(target_address)
    abi = load_abi()
    return w3.eth.contract(address=checksum_address, abi=abi)


def invalidate_cache(document_id: str) -> None:
    """Invalidate all cached commitments for a specific document_id."""
    keys_to_delete = [k for k in _COMMITMENT_CACHE if k[0] == document_id]
    for key in keys_to_delete:
        _COMMITMENT_CACHE.pop(key, None)


def commit_document(
    document_id: str, version: int, merkle_root: str, contract_address: str | None = None
) -> str:
    """Commit a document version's Merkle root to the chain.

    merkle_root: 32-byte hex string (from integrity.merkle.get_merkle_root).
    Returns transaction hash hex string.
    Propagates GanacheUnavailableError if Ganache is down.
    """
    clean_hex = merkle_root.removeprefix("0x")
    root_bytes = bytes.fromhex(clean_hex)
    if len(root_bytes) != 32:
        raise ValueError(
            f"merkle_root must be exactly 32 bytes (64 hex characters), got {len(root_bytes)} bytes."
        )

    w3 = get_web3()
    contract = get_contract(w3, address=contract_address)

    if GANACHE_DEPLOYER_PRIVATE_KEY:
        account = w3.eth.account.from_key(GANACHE_DEPLOYER_PRIVATE_KEY)
        sender_address = account.address
        tx_func = contract.functions.commitDocument(document_id, version, root_bytes)
        nonce = w3.eth.get_transaction_count(sender_address)
        built_tx = tx_func.build_transaction({
            "from": sender_address,
            "nonce": nonce,
            "gas": 300000,
            "gasPrice": w3.eth.gas_price,
        })
        signed_tx = w3.eth.account.sign_transaction(built_tx, GANACHE_DEPLOYER_PRIVATE_KEY)
        tx_hash = w3.eth.send_raw_transaction(signed_tx.raw_transaction)
    else:
        # Fallback to dev account 0 from Ganache
        accounts = w3.eth.accounts
        if not accounts:
            raise ValueError("No deployer private key provided and no Web3 accounts available.")
        sender_address = accounts[0]
        tx_hash = contract.functions.commitDocument(
            document_id, version, root_bytes
        ).transact({"from": sender_address})

    receipt = w3.eth.wait_for_transaction_receipt(tx_hash)
    if receipt.status != 1:
        raise ContractLogicError(
            f"commitDocument reverted for document_id={document_id}, version={version} "
            f"(likely a duplicate commitment)"
        )
    invalidate_cache(document_id)
    return receipt.transactionHash.hex()


def get_commitment(
    document_id: str, version: int | None = None, contract_address: str | None = None
) -> CommitmentResult | None:
    """Retrieve commitment for a document_id (and optional version).

    If version is None, retrieves the latest commitment.
    Returns None if no commitment exists (narrowly catches revert error messages).
    Propagates GanacheUnavailableError if Ganache is down.
    """
    cache_key = (document_id, version)
    now = time.time()

    if COMMITMENT_CACHE_ENABLED and cache_key in _COMMITMENT_CACHE:
        cached_res, expiry = _COMMITMENT_CACHE[cache_key]
        if now < expiry:
            return cached_res
        else:
            _COMMITMENT_CACHE.pop(cache_key, None)

    w3 = get_web3()
    contract = get_contract(w3, address=contract_address)

    try:
        if version is None:
            v, root_bytes, ts = contract.functions.getLatestCommitment(document_id).call()
        else:
            root_bytes, ts = contract.functions.getCommitment(document_id, version).call()
            v = version
    except (ContractLogicError, Web3RPCError) as err:
        err_msg = str(err).lower()
        if "not found" in err_msg or "no commitments" in err_msg:
            if COMMITMENT_CACHE_ENABLED:
                _COMMITMENT_CACHE[cache_key] = (None, now + COMMITMENT_CACHE_TTL)
            return None
        raise

    root_hex = root_bytes.hex()
    dt = datetime.fromtimestamp(ts, tz=timezone.utc)
    result = CommitmentResult(
        document_id=document_id,
        version=v,
        merkle_root=root_hex,
        timestamp=dt,
    )
    if COMMITMENT_CACHE_ENABLED:
        _COMMITMENT_CACHE[cache_key] = (result, now + COMMITMENT_CACHE_TTL)
    return result
