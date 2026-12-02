import os
from dotenv import load_dotenv

load_dotenv()

GANACHE_RPC_URL: str = os.getenv("GANACHE_RPC_URL", "http://127.0.0.1:8545")
GANACHE_CHAIN_ID: int = int(os.getenv("GANACHE_CHAIN_ID", "1337"))
GANACHE_DEPLOYER_ADDRESS: str = os.getenv("GANACHE_DEPLOYER_ADDRESS", "")
GANACHE_DEPLOYER_PRIVATE_KEY: str = os.getenv("GANACHE_DEPLOYER_PRIVATE_KEY", "")
INTEGRITY_CONTRACT_ADDRESS: str = os.getenv("INTEGRITY_CONTRACT_ADDRESS", "")
INTEGRITY_STRICT_MODE: bool = os.getenv("INTEGRITY_STRICT_MODE", "false").lower() == "true"
