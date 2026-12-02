"""Ganache setup and connection utility.

Ganache Setup Command (persistent storage & deterministic accounts):
ganache --deterministic --db ./ganache_data --host 127.0.0.1 --port 8545
"""

import requests.exceptions
from web3 import Web3
import integrity.config as config

# Re-export for monkeypatch compatibility
GANACHE_RPC_URL = config.GANACHE_RPC_URL


class GanacheUnavailableError(Exception):
    """Raised when Ganache node is not reachable at configured GANACHE_RPC_URL."""

    pass


def get_web3() -> Web3:
    """Returns a configured Web3 instance connected to GANACHE_RPC_URL.

    Raises GanacheUnavailableError if the node is not connected or reachable.
    Does NOT make decisions on fail-open / fail-closed behavior.
    """
    rpc_url = getattr(config, "GANACHE_RPC_URL", GANACHE_RPC_URL)
    try:
        w3 = Web3(Web3.HTTPProvider(rpc_url))
        if not w3.is_connected():
            raise GanacheUnavailableError(
                f"Could not connect to Ganache RPC at {rpc_url}"
            )
        return w3
    except (requests.exceptions.ConnectionError, requests.exceptions.RequestException) as e:
        raise GanacheUnavailableError(
            f"Network error connecting to Ganache at {rpc_url}: {e}"
        ) from e
