import hashlib
from pathlib import Path
import pytest
import solcx

from integrity.config import GANACHE_RPC_URL
from integrity.contract import (
    CommitmentResult,
    commit_document,
    get_commitment,
    get_contract,
    load_abi,
)
from integrity.ganache import GanacheUnavailableError, get_web3

CONTRACT_FILE = Path(__file__).parent.parent / "contracts" / "IntegrityRegistry.sol"
ABI_FILE = Path(__file__).parent.parent / "contracts" / "IntegrityRegistry.abi.json"


@pytest.fixture(scope="module")
def ganache_w3():
    """Fixture that returns a Web3 instance connected to Ganache, or skips if Ganache is offline."""
    try:
        w3 = get_web3()
        return w3
    except GanacheUnavailableError:
        pytest.skip(f"Ganache is not running at {GANACHE_RPC_URL}. Skipping integration tests.")


@pytest.fixture(scope="module")
def deployed_contract(ganache_w3):
    """Fixture that compiles IntegrityRegistry.sol, deploys it to local Ganache, and returns its address."""
    w3 = ganache_w3
    solcx.install_solc("0.8.20")
    compiled = solcx.compile_files(
        [str(CONTRACT_FILE)],
        output_values=["abi", "bin"],
        solc_version="0.8.20",
    )
    key = [k for k in compiled.keys() if k.endswith(":IntegrityRegistry")][0]
    abi = compiled[key]["abi"]
    bytecode = compiled[key]["bin"]

    # Ensure ABI file is written
    ABI_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(ABI_FILE, "w", encoding="utf-8") as f:
        import json
        json.dump(abi, f, indent=2)

    factory = w3.eth.contract(abi=abi, bytecode=bytecode)
    accounts = w3.eth.accounts
    deployer = accounts[0]
    tx_hash = factory.constructor().transact({"from": deployer})
    receipt = w3.eth.wait_for_transaction_receipt(tx_hash)
    return receipt.contractAddress


@pytest.mark.integration
def test_1_connectivity(ganache_w3):
    """Test 1: Connectivity.

    get_web3() succeeds when Ganache is running.
    """
    assert ganache_w3.is_connected() is True


@pytest.mark.integration
def test_2_commit_and_read_back(ganache_w3, deployed_contract):
    """Test 2: Commit + read back.

    Commit a document, version, and Merkle root. Read it back via get_commitment.
    Confirm merkle_root (hex string exact round-trip) and timestamp match.
    """
    doc_id = "doc_test_commit_001"
    version = 1
    # 32-byte hex string Merkle root (64 hex characters)
    merkle_root = hashlib.sha256(b"merkle_root_test_2").hexdigest()

    tx_hash = commit_document(doc_id, version, merkle_root, contract_address=deployed_contract)
    assert isinstance(tx_hash, str) and len(tx_hash) > 0

    res = get_commitment(doc_id, version, contract_address=deployed_contract)
    assert res is not None
    assert isinstance(res, CommitmentResult)
    assert res.document_id == doc_id
    assert res.version == version
    assert res.merkle_root.lower() == merkle_root.lower()
    assert res.timestamp is not None


@pytest.mark.integration
def test_3_latest_version(ganache_w3, deployed_contract):
    """Test 3: Latest version lookup.

    Commit version 1, then version 2 for the same document_id.
    Confirm get_commitment(document_id) (no version arg) returns version 2.
    """
    doc_id = "doc_test_latest_002"
    root_v1 = hashlib.sha256(b"root_v1").hexdigest()
    root_v2 = hashlib.sha256(b"root_v2").hexdigest()

    commit_document(doc_id, 1, root_v1, contract_address=deployed_contract)
    commit_document(doc_id, 2, root_v2, contract_address=deployed_contract)

    latest = get_commitment(doc_id, version=None, contract_address=deployed_contract)
    assert latest is not None
    assert latest.version == 2
    assert latest.merkle_root.lower() == root_v2.lower()


@pytest.mark.integration
def test_4_duplicate_commit_rejected(ganache_w3, deployed_contract):
    """Test 4: Duplicate commit rejected.

    Committing the same (document_id, version) twice should revert / raise exception.
    """
    doc_id = "doc_test_dup_003"
    version = 1
    root = hashlib.sha256(b"root_dup").hexdigest()

    commit_document(doc_id, version, root, contract_address=deployed_contract)

    with pytest.raises(Exception):
        commit_document(doc_id, version, root, contract_address=deployed_contract)


@pytest.mark.integration
def test_5_not_found(ganache_w3, deployed_contract):
    """Test 5: Not found.

    get_commitment("nonexistent_doc") returns None, doesn't raise.
    """
    res = get_commitment("nonexistent_doc_999999", contract_address=deployed_contract)
    assert res is None


@pytest.mark.integration
def test_6_event_emitted(ganache_w3, deployed_contract):
    """Test 6: Event emitted.

    Query for DocumentCommitted event on transaction receipt and confirm its fields match.
    """
    doc_id = "doc_test_event_004"
    version = 1
    root = hashlib.sha256(b"root_event").hexdigest()

    tx_hash_hex = commit_document(doc_id, version, root, contract_address=deployed_contract)
    receipt = ganache_w3.eth.get_transaction_receipt(tx_hash_hex)

    contract = get_contract(ganache_w3, address=deployed_contract)
    events = contract.events.DocumentCommitted().process_receipt(receipt)

    assert len(events) == 1
    event_args = events[0]["args"]

    assert event_args["documentId"] == doc_id
    assert event_args["version"] == version
    assert event_args["merkleRoot"].hex().lower() == root.lower()
    assert event_args["timestamp"] > 0


def test_7_ganache_down_handling(monkeypatch):
    """Test 7: Ganache-down handling.

    With GANACHE_RPC_URL pointed at a closed port, get_web3() raises GanacheUnavailableError.
    """
    monkeypatch.setattr("integrity.config.GANACHE_RPC_URL", "http://127.0.0.1:59999")
    monkeypatch.setattr("integrity.ganache.GANACHE_RPC_URL", "http://127.0.0.1:59999")
    with pytest.raises(GanacheUnavailableError) as exc_info:
        get_web3()

    assert "Could not connect" in str(exc_info.value) or "Network error" in str(exc_info.value)


@pytest.mark.integration
def test_8_unauthorized_commit_reverts(ganache_w3, deployed_contract):
    """Test 8: commit from an unauthorised account reverts."""
    contract = get_contract(ganache_w3, address=deployed_contract)
    unauth_account = ganache_w3.eth.accounts[5]  # account 5 is not authorized

    # Verify not authorized
    assert contract.functions.authorizedIngesters(unauth_account).call() is False

    doc_id = "doc_test_unauth_001"
    version = 1
    root_bytes = bytes.fromhex(hashlib.sha256(b"unauth_test").hexdigest())

    with pytest.raises(Exception) as exc_info:
        contract.functions.commitDocument(doc_id, version, root_bytes).transact({"from": unauth_account})

    err_msg = str(exc_info.value).lower()
    assert "not authorized" in err_msg or "revert" in err_msg


@pytest.mark.integration
def test_9_authorized_account_can_commit(ganache_w3, deployed_contract):
    """Test 9: authorised account can commit."""
    contract = get_contract(ganache_w3, address=deployed_contract)
    owner = contract.functions.owner().call()

    # The owner is authorized by constructor
    assert contract.functions.authorizedIngesters(owner).call() is True

    doc_id = "doc_test_auth_001"
    version = 1
    root = hashlib.sha256(b"auth_test").hexdigest()

    tx_hash = commit_document(doc_id, version, root, contract_address=deployed_contract)
    assert tx_hash is not None

    res = get_commitment(doc_id, version, contract_address=deployed_contract)
    assert res is not None
    assert res.merkle_root.lower() == root.lower()


@pytest.mark.integration
def test_10_owner_can_add_and_remove_ingester(ganache_w3, deployed_contract):
    """Test 10: owner can add and remove an ingester; a removed ingester can no longer commit."""
    contract = get_contract(ganache_w3, address=deployed_contract)
    owner = contract.functions.owner().call()
    target_ingester = ganache_w3.eth.accounts[6]

    # Initially not authorized
    assert contract.functions.authorizedIngesters(target_ingester).call() is False

    # Non-owner cannot add ingester
    non_owner = ganache_w3.eth.accounts[4]
    with pytest.raises(Exception):
        contract.functions.addIngester(target_ingester).transact({"from": non_owner})

    # Owner adds ingester
    tx_add = contract.functions.addIngester(target_ingester).transact({"from": owner})
    receipt_add = ganache_w3.eth.wait_for_transaction_receipt(tx_add)
    events_add = contract.events.IngesterAdded().process_receipt(receipt_add)
    assert len(events_add) == 1
    assert events_add[0]["args"]["ingester"].lower() == target_ingester.lower()
    assert contract.functions.authorizedIngesters(target_ingester).call() is True

    # Now authorized ingester can commit
    doc_id_1 = "doc_test_added_ingester_001"
    root_1 = bytes.fromhex(hashlib.sha256(b"added_ingester_1").hexdigest())
    tx_commit = contract.functions.commitDocument(doc_id_1, 1, root_1).transact({"from": target_ingester})
    receipt_commit = ganache_w3.eth.wait_for_transaction_receipt(tx_commit)
    assert receipt_commit.status == 1

    # Owner removes ingester
    tx_rem = contract.functions.removeIngester(target_ingester).transact({"from": owner})
    receipt_rem = ganache_w3.eth.wait_for_transaction_receipt(tx_rem)
    events_rem = contract.events.IngesterRemoved().process_receipt(receipt_rem)
    assert len(events_rem) == 1
    assert events_rem[0]["args"]["ingester"].lower() == target_ingester.lower()
    assert contract.functions.authorizedIngesters(target_ingester).call() is False

    # Removed ingester can no longer commit
    doc_id_2 = "doc_test_removed_ingester_002"
    root_2 = bytes.fromhex(hashlib.sha256(b"removed_ingester_2").hexdigest())
    with pytest.raises(Exception) as exc_rem:
        contract.functions.commitDocument(doc_id_2, 1, root_2).transact({"from": target_ingester})
    err_rem = str(exc_rem.value).lower()
    assert "not authorized" in err_rem or "revert" in err_rem
