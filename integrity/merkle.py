from dataclasses import dataclass
import hashlib
from typing import Literal


@dataclass
class MerkleTree:
    """Dataclass holding Merkle tree leaves and all level representations."""

    leaves: list[str]
    levels: list[list[str]]

    @property
    def root(self) -> str:
        """Returns the Merkle root hash (topmost single node)."""
        return self.levels[-1][0]


def build_merkle_tree(leaves: list[str]) -> MerkleTree:
    """Build a domain-separated Merkle tree from a list of leaf hashes (hex strings).

    Domain separation & rules:
    - Empty list: raises ValueError.
    - Single-leaf tree: root equals the leaf hash itself; no domain separation applied
      at the top level.
    - Internal nodes: SHA256(b'\\x01' + left_bytes + right_bytes) where left_bytes and
      right_bytes are raw bytes from bytes.fromhex(...).
    - Odd leaf count handling: promotes the unpaired node unchanged to the next level
      without duplication (mitigates duplicate-transaction Merkle malleability).
    """
    if not leaves:
        raise ValueError("Cannot build Merkle tree from empty leaf list")

    levels: list[list[str]] = [list(leaves)]
    current_level = list(leaves)

    while len(current_level) > 1:
        next_level: list[str] = []
        i = 0
        n = len(current_level)
        while i < n:
            if i + 1 < n:
                left_bytes = bytes.fromhex(current_level[i])
                right_bytes = bytes.fromhex(current_level[i + 1])
                parent_bytes = b"\x01" + left_bytes + right_bytes
                parent_hash = hashlib.sha256(parent_bytes).hexdigest()
                next_level.append(parent_hash)
                i += 2
            else:
                # Unpaired node promoted unchanged to next level
                next_level.append(current_level[i])
                i += 1
        levels.append(next_level)
        current_level = next_level

    return MerkleTree(leaves=list(leaves), levels=levels)


def get_merkle_root(tree: MerkleTree) -> str:
    """Returns the Merkle root hash of the given tree."""
    return tree.root


def generate_proof(tree: MerkleTree, leaf_index: int) -> list[tuple[str, Literal["L", "R"]]]:
    """Generate Merkle proof path for a leaf at leaf_index.

    Returns a list of tuples: (sibling_hash, side), where side is "L" if the sibling
    is on the left, or "R" if the sibling is on the right.

    If a node was promoted unhashed at a level (no sibling), no tuple is added for
    that level.
    """
    if leaf_index < 0 or leaf_index >= len(tree.leaves):
        raise IndexError(f"Leaf index {leaf_index} out of range (0-{len(tree.leaves) - 1})")

    proof: list[tuple[str, Literal["L", "R"]]] = []
    current_idx = leaf_index

    for level_idx in range(len(tree.levels) - 1):
        level_nodes = tree.levels[level_idx]
        if current_idx % 2 == 1:
            # Right child -> left sibling at current_idx - 1
            sibling_hash = level_nodes[current_idx - 1]
            proof.append((sibling_hash, "L"))
        else:
            # Left child -> right sibling at current_idx + 1 (if present)
            if current_idx + 1 < len(level_nodes):
                sibling_hash = level_nodes[current_idx + 1]
                proof.append((sibling_hash, "R"))
            # If no right sibling exists, node was promoted unhashed (no tuple added)
        current_idx //= 2

    return proof


def verify_proof(leaf: str, proof: list[tuple[str, str]], root: str) -> bool:
    """Verify a Merkle proof against a target root hash.

    Recomputes the root starting from leaf using internal domain separation (b'\\x01').
    """
    current_hash = leaf
    for sibling_hash, side in proof:
        if side == "L":
            left_bytes = bytes.fromhex(sibling_hash)
            right_bytes = bytes.fromhex(current_hash)
        elif side == "R":
            left_bytes = bytes.fromhex(current_hash)
            right_bytes = bytes.fromhex(sibling_hash)
        else:
            raise ValueError(f"Invalid side indicator '{side}'. Must be 'L' or 'R'.")
        parent_bytes = b"\x01" + left_bytes + right_bytes
        current_hash = hashlib.sha256(parent_bytes).hexdigest()
    return current_hash == root
