import json
from pathlib import Path
import sys

import solcx
from web3 import Web3

# Add root directory to sys.path to support imports when running as standalone script
ROOT_DIR = Path(__file__).parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from integrity.config import GANACHE_DEPLOYER_PRIVATE_KEY
from integrity.ganache import get_web3

CONTRACT_FILE = ROOT_DIR / "contracts" / "IntegrityRegistry.sol"
ABI_OUTPUT_FILE = ROOT_DIR / "contracts" / "IntegrityRegistry.abi.json"


def main():
    print("Connecting to Ganache...")
    w3 = get_web3()

    print("Installing solc 0.8.20 if needed...")
    solcx.install_solc("0.8.20")

    print(f"Compiling {CONTRACT_FILE}...")
    compiled_sol = solcx.compile_files(
        [str(CONTRACT_FILE)],
        output_values=["abi", "bin"],
        solc_version="0.8.20",
    )

    contract_id = f"{CONTRACT_FILE}:IntegrityRegistry"
    if contract_id not in compiled_sol:
        # Fallback key check if path key format differs
        keys = list(compiled_sol.keys())
        contract_id = [k for k in keys if k.endswith(":IntegrityRegistry")][0]

    contract_interface = compiled_sol[contract_id]
    abi = contract_interface["abi"]
    bytecode = contract_interface["bin"]

    print(f"Writing contract ABI to {ABI_OUTPUT_FILE}...")
    ABI_OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(ABI_OUTPUT_FILE, "w", encoding="utf-8") as f:
        json.dump(abi, f, indent=2)

    registry_factory = w3.eth.contract(abi=abi, bytecode=bytecode)

    if GANACHE_DEPLOYER_PRIVATE_KEY:
        account = w3.eth.account.from_key(GANACHE_DEPLOYER_PRIVATE_KEY)
        deployer_address = account.address
        print(f"Deploying contract using account {deployer_address}...")
        nonce = w3.eth.get_transaction_count(deployer_address)
        tx = registry_factory.constructor().build_transaction({
            "from": deployer_address,
            "nonce": nonce,
            "gasPrice": w3.eth.gas_price,
        })
        signed_tx = w3.eth.account.sign_transaction(tx, GANACHE_DEPLOYER_PRIVATE_KEY)
        tx_hash = w3.eth.send_raw_transaction(signed_tx.raw_transaction)
    else:
        accounts = w3.eth.accounts
        if not accounts:
            raise RuntimeError("No accounts available on Ganache node.")
        deployer_address = accounts[0]
        print(f"Deploying contract using default Ganache account {deployer_address}...")
        tx_hash = registry_factory.constructor().transact({"from": deployer_address})

    print(f"Waiting for deployment transaction receipt (tx: {tx_hash.hex()})...")
    tx_receipt = w3.eth.wait_for_transaction_receipt(tx_hash)
    if tx_receipt.status != 1:
        raise RuntimeError(f"Contract deployment failed and reverted on-chain (tx: {tx_hash.hex()}).")
    contract_address = tx_receipt.contractAddress
    deployed_contract = w3.eth.contract(address=contract_address, abi=abi)

    # Ensure ingester account from .env is authorized
    ingester_addr = None
    if GANACHE_DEPLOYER_PRIVATE_KEY:
        ingester_addr = w3.eth.account.from_key(GANACHE_DEPLOYER_PRIVATE_KEY).address
    elif accounts:
        ingester_addr = accounts[0]

    if ingester_addr:
        is_auth = deployed_contract.functions.authorizedIngesters(ingester_addr).call()
        if not is_auth:
            print(f"Authorizing ingester account {ingester_addr}...")
            if GANACHE_DEPLOYER_PRIVATE_KEY:
                auth_tx = deployed_contract.functions.addIngester(ingester_addr).build_transaction({
                    "from": deployer_address,
                    "nonce": w3.eth.get_transaction_count(deployer_address),
                    "gasPrice": w3.eth.gas_price,
                })
                signed_auth = w3.eth.account.sign_transaction(auth_tx, GANACHE_DEPLOYER_PRIVATE_KEY)
                auth_hash = w3.eth.send_raw_transaction(signed_auth.raw_transaction)
            else:
                auth_hash = deployed_contract.functions.addIngester(ingester_addr).transact({"from": deployer_address})
            auth_receipt = w3.eth.wait_for_transaction_receipt(auth_hash)
            if auth_receipt.status != 1:
                raise RuntimeError("Failed to authorize ingester account.")
            print(f"Ingester {ingester_addr} authorized successfully.")
        else:
            print(f"Ingester {ingester_addr} is already authorized.")

    print("\n" + "=" * 60)
    print("SUCCESS: IntegrityRegistry contract deployed successfully!")
    print(f"Deployed Contract Address: {contract_address}")
    print("=" * 60)
    print("\nPlease copy the address above and set it in your .env file:")
    print(f"INTEGRITY_CONTRACT_ADDRESS={contract_address}\n")


if __name__ == "__main__":
    main()
