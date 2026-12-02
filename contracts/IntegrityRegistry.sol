// SPDX-License-Identifier: MIT
pragma solidity ^0.8.20;

/**
 * @title IntegrityRegistry
 * @dev Immutable on-chain registry for storing document version Merkle roots.
 */
contract IntegrityRegistry {
    address public owner;
    mapping(address => bool) public authorizedIngesters;

    struct Commitment {
        bytes32 merkleRoot;
        uint256 timestamp;
        bool exists;
    }

    // documentId => version => Commitment
    mapping(string => mapping(uint256 => Commitment)) public commitments;
    // documentId => latest version number
    mapping(string => uint256) public latestVersion;
    // documentId => flag indicating at least one version committed
    mapping(string => bool) public hasCommitments;

    event DocumentCommitted(
        string documentId,
        uint256 indexed version,
        bytes32 merkleRoot,
        uint256 timestamp
    );

    event IngesterAdded(address indexed ingester);
    event IngesterRemoved(address indexed ingester);

    modifier onlyOwner() {
        require(msg.sender == owner, "Only owner can call this function");
        _;
    }

    modifier onlyAuthorized() {
        require(authorizedIngesters[msg.sender], "Not authorized ingester");
        _;
    }

    constructor() {
        owner = msg.sender;
        authorizedIngesters[msg.sender] = true;
        emit IngesterAdded(msg.sender);
    }

    function addIngester(address ingester) external onlyOwner {
        require(ingester != address(0), "Invalid ingester address");
        require(!authorizedIngesters[ingester], "Ingester already authorized");
        authorizedIngesters[ingester] = true;
        emit IngesterAdded(ingester);
    }

    function removeIngester(address ingester) external onlyOwner {
        require(authorizedIngesters[ingester], "Ingester not authorized");
        authorizedIngesters[ingester] = false;
        emit IngesterRemoved(ingester);
    }

    /**
     * @dev Commit a document version's Merkle root to the chain.
     * Reverts if a commitment already exists for the given (documentId, version)
     * or if msg.sender is not an authorized ingester.
     */
    function commitDocument(
        string memory documentId,
        uint256 version,
        bytes32 merkleRoot
    ) external onlyAuthorized {
        require(
            !commitments[documentId][version].exists,
            "Commitment already exists for this version"
        );

        commitments[documentId][version] = Commitment({
            merkleRoot: merkleRoot,
            timestamp: block.timestamp,
            exists: true
        });

        if (!hasCommitments[documentId] || version > latestVersion[documentId]) {
            latestVersion[documentId] = version;
            hasCommitments[documentId] = true;
        }

        emit DocumentCommitted(documentId, version, merkleRoot, block.timestamp);
    }

    /**
     * @dev Retrieve commitment for a specific documentId and version.
     * Reverts if no commitment exists for that specific version.
     */
    function getCommitment(
        string memory documentId,
        uint256 version
    ) external view returns (bytes32 merkleRoot, uint256 timestamp) {
        require(
            commitments[documentId][version].exists,
            "Commitment not found"
        );
        Commitment memory c = commitments[documentId][version];
        return (c.merkleRoot, c.timestamp);
    }

    /**
     * @dev Retrieve the latest commitment for a documentId.
     * Reverts if no commitments have been made for the documentId.
     */
    function getLatestCommitment(
        string memory documentId
    ) external view returns (uint256 version, bytes32 merkleRoot, uint256 timestamp) {
        require(
            hasCommitments[documentId],
            "No commitments found for document"
        );
        uint256 v = latestVersion[documentId];
        Commitment memory c = commitments[documentId][v];
        return (v, c.merkleRoot, c.timestamp);
    }
}
