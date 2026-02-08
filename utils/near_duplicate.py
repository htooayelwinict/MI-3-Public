#!/usr/bin/env python3
"""
MI-3 Near Duplicate Detection - Clustering and Novelty Weighting
Implements SimHash-based clustering for near-duplicate detection with novelty scoring.
"""

import hashlib
import re
from typing import List, Tuple, Dict, Set
from collections import defaultdict
import logging

logger = logging.getLogger(__name__)

class SimHash:
    """
    Simple SimHash implementation for near-duplicate detection.
    """
    
    def __init__(self, hashbits: int = 64):
        self.hashbits = hashbits
    
    def _tokenize(self, text: str) -> List[str]:
        """
        Tokenize text into words for hashing.
        
        Args:
            text: Input text to tokenize
            
        Returns:
            List of tokens
        """
        if not text:
            return []
        
        # Convert to lowercase and clean
        text = text.lower()
        
        # Remove punctuation and split on whitespace
        text = re.sub(r'[^\w\s]', ' ', text)
        tokens = text.split()
        
        # Filter out very short tokens and common stop words
        stop_words = {'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for', 'of', 'with', 'by', 'is', 'are', 'was', 'were', 'be', 'been', 'have', 'has', 'had', 'do', 'does', 'did', 'will', 'would', 'could', 'should', 'may', 'might', 'can', 'cannot'}
        
        filtered_tokens = []
        for token in tokens:
            if len(token) > 2 and token not in stop_words:
                filtered_tokens.append(token)
        
        return filtered_tokens
    
    def _hash_token(self, token: str) -> int:
        """
        Hash a token to integer.
        
        Args:
            token: Token to hash
            
        Returns:
            Hash value as integer
        """
        return int(hashlib.md5(token.encode('utf-8')).hexdigest(), 16)
    
    def compute(self, text: str) -> int:
        """
        Compute SimHash for given text.
        
        Args:
            text: Text to hash
            
        Returns:
            SimHash value as integer
        """
        tokens = self._tokenize(text)
        
        if not tokens:
            return 0
        
        # Initialize bit vector
        v = [0] * self.hashbits
        
        # Process each token
        for token in tokens:
            token_hash = self._hash_token(token)
            
            # Update bit vector based on token hash
            for i in range(self.hashbits):
                if token_hash & (1 << i):
                    v[i] += 1
                else:
                    v[i] -= 1
        
        # Generate final hash
        simhash = 0
        for i in range(self.hashbits):
            if v[i] > 0:
                simhash |= (1 << i)
        
        return simhash
    
    def hamming_distance(self, hash1: int, hash2: int) -> int:
        """
        Calculate Hamming distance between two hashes.
        
        Args:
            hash1: First hash
            hash2: Second hash
            
        Returns:
            Hamming distance
        """
        return bin(hash1 ^ hash2).count('1')

def normalize_content(title: str, summary: str = "") -> str:
    """
    Normalize content for duplicate detection.
    
    Args:
        title: News item title
        summary: News item summary
        
    Returns:
        Normalized content string
    """
    # Combine title and leading part of summary
    content = title
    if summary:
        # Take first 200 chars of summary to focus on lead
        summary_lead = summary[:200]
        content += " " + summary_lead
    
    # Basic normalization
    content = content.lower().strip()
    
    # Remove common prefixes that might vary between sources
    prefixes_to_remove = [
        r'^breaking:?\s*',
        r'^exclusive:?\s*',
        r'^update:?\s*',
        r'^reuters:?\s*',
        r'^bloomberg:?\s*',
        r'^cnbc:?\s*',
        r'^\w+\s*-\s*',  # "LONDON - ", "NEW YORK - "
    ]
    
    for prefix in prefixes_to_remove:
        content = re.sub(prefix, '', content, flags=re.IGNORECASE)
    
    return content.strip()

def cluster_items(items: List[Tuple[str, str, str]], similarity_threshold: int = 3) -> Tuple[Dict[str, str], Dict[str, int]]:
    """
    Cluster items using SimHash for near-duplicate detection.
    
    Args:
        items: List of (id, title, summary) tuples
        similarity_threshold: Maximum Hamming distance for same cluster
        
    Returns:
        Tuple of (item_to_cluster mapping, cluster_size mapping)
    """
    if not items:
        return {}, {}
    
    simhash = SimHash()
    item_hashes = {}
    
    # Compute hashes for all items
    for item_id, title, summary in items:
        normalized_content = normalize_content(title, summary)
        hash_value = simhash.compute(normalized_content)
        item_hashes[item_id] = hash_value
        logger.debug(f"Item {item_id[:8]}... hash: {hash_value:016x}")
    
    # Build clusters using union-find approach
    clusters = {}  # item_id -> cluster_id
    cluster_representatives = {}  # cluster_id -> representative_hash
    
    for item_id, hash_value in item_hashes.items():
        # Find existing cluster within similarity threshold
        assigned_cluster = None
        
        for cluster_id, rep_hash in cluster_representatives.items():
            distance = simhash.hamming_distance(hash_value, rep_hash)
            if distance <= similarity_threshold:
                assigned_cluster = cluster_id
                break
        
        if assigned_cluster is None:
            # Create new cluster
            cluster_id = _generate_cluster_id(hash_value)
            cluster_representatives[cluster_id] = hash_value
            assigned_cluster = cluster_id
        
        clusters[item_id] = assigned_cluster
    
    # Calculate cluster sizes
    cluster_sizes = defaultdict(int)
    for cluster_id in clusters.values():
        cluster_sizes[cluster_id] += 1
    
    logger.info(f"Clustered {len(items)} items into {len(cluster_sizes)} clusters")
    
    return dict(clusters), dict(cluster_sizes)

def _generate_cluster_id(hash_value: int) -> str:
    """
    Generate stable cluster ID from hash value.
    
    Args:
        hash_value: SimHash value
        
    Returns:
        Cluster ID as hex string
    """
    # Use first 8 hex chars of hash as cluster ID
    return f"c{hash_value:016x}"[:9]

def novelty_weight(cluster_size: int) -> float:
    """
    Calculate novelty weight based on cluster size.
    
    Args:
        cluster_size: Number of items in cluster
        
    Returns:
        Novelty weight (1.0 / cluster_size)
    """
    if cluster_size is None or cluster_size <= 0:
        return 1.0
    
    return 1.0 / cluster_size

def batch_cluster_items(all_items: List[Tuple[str, str, str]], batch_size: int = 1000) -> Tuple[Dict[str, str], Dict[str, int]]:
    """
    Cluster large numbers of items in batches for memory efficiency.
    
    Args:
        all_items: List of all (id, title, summary) tuples
        batch_size: Number of items to process per batch
        
    Returns:
        Tuple of (item_to_cluster mapping, cluster_size mapping)
    """
    if len(all_items) <= batch_size:
        return cluster_items(all_items)
    
    # Process in batches and merge clusters
    global_clusters = {}
    global_cluster_sizes = defaultdict(int)
    
    for i in range(0, len(all_items), batch_size):
        batch = all_items[i:i + batch_size]
        batch_clusters, batch_sizes = cluster_items(batch)
        
        # Merge into global mapping
        for item_id, cluster_id in batch_clusters.items():
            global_clusters[item_id] = cluster_id
        
        for cluster_id, size in batch_sizes.items():
            global_cluster_sizes[cluster_id] += size
    
    logger.info(f"Batch clustered {len(all_items)} items into {len(global_cluster_sizes)} clusters")
    
    return global_clusters, dict(global_cluster_sizes)

def get_cluster_stats(cluster_sizes: Dict[str, int]) -> Dict[str, float]:
    """
    Calculate cluster statistics.
    
    Args:
        cluster_sizes: Mapping of cluster_id to size
        
    Returns:
        Dictionary of statistics
    """
    if not cluster_sizes:
        return {}
    
    sizes = list(cluster_sizes.values())
    total_items = sum(sizes)
    total_clusters = len(sizes)
    
    # Calculate stats
    avg_size = total_items / total_clusters
    max_size = max(sizes)
    min_size = min(sizes)
    
    # Count singletons (unique items)
    singletons = sum(1 for size in sizes if size == 1)
    
    # Calculate duplicate ratio
    duplicates = total_items - singletons
    duplicate_ratio = duplicates / total_items if total_items > 0 else 0
    
    return {
        "total_items": total_items,
        "total_clusters": total_clusters,
        "avg_cluster_size": avg_size,
        "max_cluster_size": max_size,
        "min_cluster_size": min_size,
        "singleton_clusters": singletons,
        "duplicate_items": duplicates,
        "duplicate_ratio": duplicate_ratio,
        "compression_ratio": total_clusters / total_items if total_items > 0 else 0
    }

def find_related_items(target_item_id: str, item_to_cluster: Dict[str, str], 
                      max_related: int = 10) -> List[str]:
    """
    Find items related to target item (same cluster).
    
    Args:
        target_item_id: Item to find relations for
        item_to_cluster: Mapping of item_id to cluster_id
        max_related: Maximum number of related items to return
        
    Returns:
        List of related item IDs
    """
    if target_item_id not in item_to_cluster:
        return []
    
    target_cluster = item_to_cluster[target_item_id]
    
    # Find all items in same cluster (excluding target)
    related = []
    for item_id, cluster_id in item_to_cluster.items():
        if cluster_id == target_cluster and item_id != target_item_id:
            related.append(item_id)
            if len(related) >= max_related:
                break
    
    return related