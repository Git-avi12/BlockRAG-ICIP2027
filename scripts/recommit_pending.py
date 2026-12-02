#!/usr/bin/env python3
"""scripts/recommit_pending.py

Scans integrity_manifests/ directory for any manifest whose committed_tx_hash is null or empty,
and attempts to commit its Merkle root to the IntegrityRegistry smart contract on Ganache.
Updates the manifest with the resulting tx_hash and timestamp upon success.
"""

import json
import logging
from pathlib import Path
import sys

# Ensure root dir is in sys.path
ROOT_DIR = Path(__file__).parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from integrity.contract import commit_document, get_commitment
from integrity.ganache import GanacheUnavailableError, get_web3

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("recommit_pending")


def recommit_pending_manifests(
    manifest_dir: Path | str = "integrity_manifests",
    contract_address: str | None = None
) -> list[dict]:
    """Finds manifests without committed_tx_hash and commits them to the blockchain.

    Returns a list of dicts with details of recommitted manifests.
    """
    path = Path(manifest_dir)
    if not path.exists():
        logger.info(f"Manifest directory '{manifest_dir}' does not exist.")
        return []

    try:
        w3 = get_web3()
        if not w3.is_connected():
            raise GanacheUnavailableError("Web3 connection check returned False.")
    except Exception as exc:
        logger.error(f"Cannot reach blockchain RPC: {exc}. Aborting recommit.")
        raise GanacheUnavailableError(f"Blockchain unavailable: {exc}") from exc

    results = []
    manifest_files = sorted(list(path.glob("*__v*.json")))

    for m_file in manifest_files:
        try:
            with open(m_file, "r", encoding="utf-8") as f:
                data = json.load(f)

            tx_hash = data.get("committed_tx_hash")
            if tx_hash:
                continue

            doc_id = data.get("document_id")
            version = data.get("version")
            merkle_root = data.get("merkle_root")

            if not doc_id or version is None or not merkle_root:
                logger.warning(f"Skipping malformed manifest: {m_file}")
                continue

            logger.info(f"Recommitting pending document '{doc_id}' v{version} (root: {merkle_root[:10]}...)...")

            # Check if already on chain first
            existing = get_commitment(doc_id, version, contract_address=contract_address)
            if existing:
                clean_existing = existing.merkle_root.lower().removeprefix("0x")
                clean_pending = merkle_root.lower().removeprefix("0x")
                if clean_existing == clean_pending:
                    logger.info(f"Document '{doc_id}' v{version} is already committed on-chain with identical root. Updating manifest.")
                    data["committed_tx_hash"] = "existing_on_chain"
                else:
                    logger.error(
                        f"[VERSION COLLISION] Document '{doc_id}' v{version} already exists on chain with a DIFFERENT root!\n"
                        f"  On-chain root:  {clean_existing}\n"
                        f"  Manifest root:  {clean_pending}\n"
                        f"Will not overwrite. To resolve this collision, re-ingest the document using:\n"
                        f"  uv run python -c \"from main import run_ingest_pdf; run_ingest_pdf('<pdf_path>', source_id='{doc_id.removeprefix('doc_')}')\""
                    )
                    continue
            else:
                new_tx = commit_document(doc_id, version, merkle_root, contract_address=contract_address)
                data["committed_tx_hash"] = new_tx
                logger.info(f"Successfully committed '{doc_id}' v{version}. Tx: {new_tx}")

            with open(m_file, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2)

            results.append({
                "file": str(m_file),
                "document_id": doc_id,
                "version": version,
                "tx_hash": data["committed_tx_hash"]
            })
        except Exception as err:
            logger.error(f"Failed to recommit manifest '{m_file}': {err}")

    logger.info(f"Recommit scan completed. Total committed/updated: {len(results)}")
    return results


if __name__ == "__main__":
    recommit_pending_manifests()
