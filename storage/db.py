#!/usr/bin/env python3
"""
MI-3 Storage - SQLite Database Layer
Provides schema management and bulk operations for the MI-3 financial news analytics system.
"""

import sqlite3
import logging
from typing import List, Dict, Tuple, Optional, Any
from contextlib import contextmanager
from datetime import datetime, timezone
import json

logger = logging.getLogger(__name__)

def get_conn(db_path: str = "mi3.db") -> sqlite3.Connection:
    """
    Get SQLite connection with dict-like row factory and improved settings.

    Args:
        db_path: Path to SQLite database file

    Returns:
        sqlite3.Connection: Connection with row factory configured
    """
    conn = sqlite3.connect(db_path, timeout=30.0)
    conn.row_factory = sqlite3.Row  # Enable dict-like access

    # Enable WAL mode for better concurrent access
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=NORMAL")
    conn.execute("PRAGMA cache_size=10000")

    return conn

@contextmanager
def get_connection(db_path: str = "mi3.db"):
    """Context manager for database connections."""
    conn = None
    try:
        conn = get_conn(db_path)
        yield conn
        conn.commit()
    except Exception as e:
        if conn:
            conn.rollback()
        logger.error(f"Database error: {e}")
        raise
    finally:
        if conn:
            conn.close()

def init_schema(db_path: str = "mi3.db") -> None:
    """
    Initialize database schema with all required tables and indices.
    Idempotent - can be called multiple times safely.
    
    Args:
        db_path: Path to SQLite database file
    """
    with get_connection(db_path) as conn:
        cursor = conn.cursor()
        
        # Sources table - feed/source metadata with quality scores
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS sources (
                source_id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT UNIQUE NOT NULL,
                quality REAL DEFAULT 0.8,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)
        
        # Items table - core news items
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS items (
                id TEXT PRIMARY KEY,
                title TEXT NOT NULL,
                link TEXT NOT NULL,
                published TIMESTAMP NOT NULL,
                source TEXT NOT NULL,
                source_id INTEGER,
                publisher TEXT,
                summary TEXT,
                category TEXT,
                inserted_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (source_id) REFERENCES sources(source_id)
            )
        """)
        
        # Item topics table - many-to-many mapping for topic classification
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS item_topics (
                item_id TEXT NOT NULL,
                topic TEXT NOT NULL,
                PRIMARY KEY (item_id, topic),
                FOREIGN KEY (item_id) REFERENCES items(id) ON DELETE CASCADE
            )
        """)
        
        # Entity links table - item to financial target mapping
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS entity_links (
                item_id TEXT NOT NULL,
                target TEXT NOT NULL,
                score REAL NOT NULL DEFAULT 1.0,
                PRIMARY KEY (item_id, target),
                FOREIGN KEY (item_id) REFERENCES items(id) ON DELETE CASCADE
            )
        """)
        
        # Clusters table - duplicate detection clusters
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS clusters (
                cluster_id TEXT PRIMARY KEY,
                hash TEXT NOT NULL,
                size INTEGER NOT NULL DEFAULT 1,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)
        
        # Item cluster mapping
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS item_cluster (
                item_id TEXT PRIMARY KEY,
                cluster_id TEXT NOT NULL,
                FOREIGN KEY (item_id) REFERENCES items(id) ON DELETE CASCADE,
                FOREIGN KEY (cluster_id) REFERENCES clusters(cluster_id)
            )
        """)
        
        # Sentiments table - ML sentiment scores per item and model
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS sentiments (
                item_id TEXT NOT NULL,
                model TEXT NOT NULL,
                label TEXT NOT NULL,
                score REAL NOT NULL,
                p_pos REAL NOT NULL DEFAULT 0.0,
                p_neg REAL NOT NULL DEFAULT 0.0,
                p_neu REAL NOT NULL DEFAULT 0.0,
                conf REAL NOT NULL DEFAULT 0.0,
                scored_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                PRIMARY KEY (item_id, model),
                FOREIGN KEY (item_id) REFERENCES items(id) ON DELETE CASCADE
            )
        """)
        
        # Sentiment sentences table - sentence-level sentiment breakdown
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS sentiment_sentences (
                item_id TEXT NOT NULL,
                sent_idx INTEGER NOT NULL,
                s REAL NOT NULL,
                c REAL NOT NULL,
                PRIMARY KEY (item_id, sent_idx),
                FOREIGN KEY (item_id) REFERENCES items(id) ON DELETE CASCADE
            )
        """)
        
        # Sentiment series table - aggregated time series features
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS sentiment_series (
                ts_bucket TIMESTAMP NOT NULL,
                target TEXT NOT NULL,
                window TEXT NOT NULL,
                S REAL NOT NULL,
                Z REAL,
                dS REAL,
                breadth REAL,
                disagree REAL,
                count INTEGER NOT NULL,
                -- Hedge-fund grade momentum features
                velocity REAL DEFAULT 0.0,
                acceleration REAL DEFAULT 0.0,
                momentum_strength REAL DEFAULT 0.0,
                reversal_risk REAL DEFAULT 0.0,
                pos_momentum REAL DEFAULT 0.0,
                neu_momentum REAL DEFAULT 0.0,
                neg_momentum REAL DEFAULT 0.0,
                pos_breadth REAL DEFAULT 0.0,
                neu_breadth REAL DEFAULT 0.0,
                neg_breadth REAL DEFAULT 0.0,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                PRIMARY KEY (ts_bucket, target, window)
            )
        """)
        
        # Migrate existing sentiment_series table to add momentum columns if they don't exist
        _migrate_sentiment_series_momentum(cursor)
        
        # Create indices for performance
        indices = [
            "CREATE INDEX IF NOT EXISTS idx_items_published ON items(published)",
            "CREATE INDEX IF NOT EXISTS idx_items_source ON items(source)",
            "CREATE INDEX IF NOT EXISTS idx_items_source_id ON items(source_id)",
            "CREATE INDEX IF NOT EXISTS idx_item_topics_topic ON item_topics(topic)",
            "CREATE INDEX IF NOT EXISTS idx_entity_links_target ON entity_links(target)",
            "CREATE INDEX IF NOT EXISTS idx_entity_links_score ON entity_links(score)",
            "CREATE INDEX IF NOT EXISTS idx_sentiments_model ON sentiments(model)",
            "CREATE INDEX IF NOT EXISTS idx_sentiments_scored_at ON sentiments(scored_at)",
            "CREATE INDEX IF NOT EXISTS idx_sentiment_series_target ON sentiment_series(target)",
            "CREATE INDEX IF NOT EXISTS idx_sentiment_series_ts_bucket ON sentiment_series(ts_bucket)",
            "CREATE INDEX IF NOT EXISTS idx_clusters_hash ON clusters(hash)"
        ]
        
        for index_sql in indices:
            cursor.execute(index_sql)
        
        logger.info("Database schema initialized")

def _migrate_sentiment_series_momentum(cursor):
    """Migrate sentiment_series table to add momentum columns if they don't exist."""
    # Check if momentum columns exist
    cursor.execute("PRAGMA table_info(sentiment_series)")
    columns = [col[1] for col in cursor.fetchall()]
    
    momentum_columns = [
        ('velocity', 'REAL DEFAULT 0.0'),
        ('acceleration', 'REAL DEFAULT 0.0'), 
        ('momentum_strength', 'REAL DEFAULT 0.0'),
        ('reversal_risk', 'REAL DEFAULT 0.0'),
        ('pos_momentum', 'REAL DEFAULT 0.0'),
        ('neu_momentum', 'REAL DEFAULT 0.0'),
        ('neg_momentum', 'REAL DEFAULT 0.0'),
        ('pos_breadth', 'REAL DEFAULT 0.0'),
        ('neu_breadth', 'REAL DEFAULT 0.0'),
        ('neg_breadth', 'REAL DEFAULT 0.0')
    ]
    
    for col_name, col_def in momentum_columns:
        if col_name not in columns:
            try:
                cursor.execute(f"ALTER TABLE sentiment_series ADD COLUMN {col_name} {col_def}")
                logger.info(f"Added momentum column: {col_name}")
            except Exception as e:
                logger.warning(f"Failed to add column {col_name}: {e}")

def upsert_sources(sources: List[Tuple[str, float]], db_path: str = "mi3.db") -> None:
    """
    Upsert source records with quality scores.
    
    Args:
        sources: List of (name, quality) tuples
        db_path: Path to SQLite database file
    """
    with get_connection(db_path) as conn:
        cursor = conn.cursor()
        cursor.executemany("""
            INSERT OR REPLACE INTO sources (name, quality)
            VALUES (?, ?)
        """, sources)
        logger.debug(f"Upserted {len(sources)} sources")

def insert_items(items: List[Dict[str, Any]], db_path: str = "mi3.db") -> None:
    """
    Bulk insert news items with conflict resolution.
    
    Args:
        items: List of item dictionaries
        db_path: Path to SQLite database file
    """
    with get_connection(db_path) as conn:
        cursor = conn.cursor()
        
        # Prepare data for bulk insert
        item_data = []
        for item in items:
            item_data.append((
                item.get('id'),
                item.get('title'),
                item.get('link'),
                item.get('published'),
                item.get('source'),
                item.get('source_id'),
                item.get('publisher'),
                item.get('summary'),
                item.get('category')
            ))
        
        cursor.executemany("""
            INSERT OR REPLACE INTO items 
            (id, title, link, published, source, source_id, publisher, summary, category)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, item_data)
        
        logger.debug(f"Inserted {len(items)} items")

def insert_item_topics(topic_links: List[Tuple[str, str]], db_path: str = "mi3.db") -> None:
    """
    Bulk insert item-topic relationships.
    
    Args:
        topic_links: List of (item_id, topic) tuples
        db_path: Path to SQLite database file
    """
    with get_connection(db_path) as conn:
        cursor = conn.cursor()
        cursor.executemany("""
            INSERT OR IGNORE INTO item_topics (item_id, topic)
            VALUES (?, ?)
        """, topic_links)
        logger.debug(f"Inserted {len(topic_links)} topic links")

def insert_entity_links(entity_links: List[Tuple[str, str, float]], db_path: str = "mi3.db") -> None:
    """
    Bulk insert item-entity relationships.
    
    Args:
        entity_links: List of (item_id, target, score) tuples
        db_path: Path to SQLite database file
    """
    with get_connection(db_path) as conn:
        cursor = conn.cursor()
        cursor.executemany("""
            INSERT OR REPLACE INTO entity_links (item_id, target, score)
            VALUES (?, ?, ?)
        """, entity_links)
        logger.debug(f"Inserted {len(entity_links)} entity links")

def upsert_cluster_map(item_to_cluster: Dict[str, str], cluster_sizes: Dict[str, int], db_path: str = "mi3.db") -> None:
    """
    Upsert cluster mapping and sizes.
    
    Args:
        item_to_cluster: Mapping of item_id to cluster_id
        cluster_sizes: Mapping of cluster_id to size
        db_path: Path to SQLite database file
    """
    with get_connection(db_path) as conn:
        cursor = conn.cursor()
        
        # Upsert clusters
        cluster_data = [(cid, "", size) for cid, size in cluster_sizes.items()]
        cursor.executemany("""
            INSERT OR REPLACE INTO clusters (cluster_id, hash, size)
            VALUES (?, ?, ?)
        """, cluster_data)
        
        # Upsert item-cluster mapping
        mapping_data = list(item_to_cluster.items())
        cursor.executemany("""
            INSERT OR REPLACE INTO item_cluster (item_id, cluster_id)
            VALUES (?, ?)
        """, mapping_data)
        
        logger.debug(f"Upserted {len(cluster_sizes)} clusters and {len(mapping_data)} mappings")

def fetch_unscored_items(model: str, limit: int = 100, db_path: str = "mi3.db") -> List[Tuple[str, str, str, str]]:
    """
    Fetch items that haven't been scored by the specified model.
    
    Args:
        model: Model name to check for existing scores
        limit: Maximum number of items to return
        db_path: Path to SQLite database file
        
    Returns:
        List of (id, title, summary, source) tuples
    """
    with get_connection(db_path) as conn:
        cursor = conn.cursor()
        cursor.execute("""
            SELECT i.id, i.title, COALESCE(i.summary, '') as summary, i.source
            FROM items i
            LEFT JOIN sentiments s ON i.id = s.item_id AND s.model = ?
            WHERE s.item_id IS NULL
            ORDER BY i.inserted_at DESC
            LIMIT ?
        """, (model, limit))
        
        return cursor.fetchall()

def insert_sentiments(sentiments: List[Tuple[str, str, str, float, float, float, float, float]], db_path: str = "mi3.db") -> None:
    """
    Bulk insert sentiment scores.
    
    Args:
        sentiments: List of (item_id, model, label, score, p_pos, p_neg, p_neu, conf) tuples
        db_path: Path to SQLite database file
    """
    with get_connection(db_path) as conn:
        cursor = conn.cursor()
        cursor.executemany("""
            INSERT OR REPLACE INTO sentiments 
            (item_id, model, label, score, p_pos, p_neg, p_neu, conf)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """, sentiments)
        logger.debug(f"Inserted {len(sentiments)} sentiment scores")

def insert_sentiment_sentences(sentence_data: List[Tuple[str, int, float, float]], db_path: str = "mi3.db") -> None:
    """
    Bulk insert sentence-level sentiment data.
    
    Args:
        sentence_data: List of (item_id, sent_idx, s, c) tuples
        db_path: Path to SQLite database file
    """
    with get_connection(db_path) as conn:
        cursor = conn.cursor()
        cursor.executemany("""
            INSERT OR REPLACE INTO sentiment_sentences (item_id, sent_idx, s, c)
            VALUES (?, ?, ?, ?)
        """, sentence_data)
        logger.debug(f"Inserted {len(sentence_data)} sentence sentiment scores")

def write_series_point(ts_bucket: str, target: str, window: str, S: float, Z: Optional[float], 
                      dS: Optional[float], breadth: Optional[float], disagree: Optional[float], 
                      count: int, momentum_features: Optional[Dict] = None, db_path: str = "mi3.db") -> None:
    """
    Write a single sentiment series data point with hedge-fund grade momentum features.
    
    Args:
        ts_bucket: Timestamp bucket (ISO format)
        target: Financial target (BTC, DXY, SPX, etc.)
        window: Time window (5m, 15m, 1h, etc.)
        S: Weighted sentiment score
        Z: Z-score vs historical
        dS: Change in sentiment
        breadth: Breadth (% positive items)
        disagree: Disagreement (std dev)
        count: Number of items in calculation
        momentum_features: Dict with momentum analysis features
        db_path: Path to SQLite database file
    """
    # Extract momentum features or use defaults
    momentum = momentum_features or {}
    
    with get_connection(db_path) as conn:
        cursor = conn.cursor()
        cursor.execute("""
            INSERT OR REPLACE INTO sentiment_series 
            (ts_bucket, target, window, S, Z, dS, breadth, disagree, count,
             velocity, acceleration, momentum_strength, reversal_risk,
             pos_momentum, neu_momentum, neg_momentum, pos_breadth, neu_breadth, neg_breadth)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            ts_bucket, target, window, S, Z, dS, breadth, disagree, count,
            momentum.get('velocity', 0.0),
            momentum.get('acceleration', 0.0),
            momentum.get('momentum_strength', 0.0),
            momentum.get('reversal_risk', 0.0),
            momentum.get('pos_momentum', 0.0),
            momentum.get('neu_momentum', 0.0),
            momentum.get('neg_momentum', 0.0),
            momentum.get('pos_breadth', breadth or 0.0),  # Use overall breadth as fallback
            momentum.get('neu_breadth', 0.0),
            momentum.get('neg_breadth', 0.0)
        ))
        logger.debug(f"Wrote series point for {target}/{window} at {ts_bucket} with momentum features")

def get_source_id(source_name: str, db_path: str = "mi3.db") -> Optional[int]:
    """
    Get source_id for a given source name.
    
    Args:
        source_name: Name of the source
        db_path: Path to SQLite database file
        
    Returns:
        source_id or None if not found
    """
    with get_connection(db_path) as conn:
        cursor = conn.cursor()
        cursor.execute("SELECT source_id FROM sources WHERE name = ?", (source_name,))
        result = cursor.fetchone()
        return result['source_id'] if result else None

def get_latest_items(limit: int = 50, topic: Optional[str] = None,
                    source: Optional[str] = None, target: Optional[str] = None,
                    db_path: str = "mi3.db") -> List[Dict[str, Any]]:
    """
    Get latest items with optional filtering.

    Args:
        limit: Maximum number of items
        topic: Filter by topic
        source: Filter by source
        target: Filter by entity target
        db_path: Path to SQLite database file

    Returns:
        List of item dictionaries
    """
    with get_connection(db_path) as conn:
        cursor = conn.cursor()

        # If no filters specified, create a balanced feed from diverse sources
        if not topic and not source and not target:
            return get_balanced_news_feed(limit, conn)

        # Original query for filtered results
        query = """
            SELECT DISTINCT i.*, sent.label as sentiment_label, sent.score as sentiment_score,
                   sent.conf as sentiment_confidence
            FROM items i
            LEFT JOIN sentiments sent ON i.id = sent.item_id AND sent.model = 'THLLM'
        """

        conditions = []
        params = []

        if topic:
            query += " JOIN item_topics it ON i.id = it.item_id"
            conditions.append("it.topic = ?")
            params.append(topic)

        if target:
            query += " JOIN entity_links el ON i.id = el.item_id"
            conditions.append("el.target = ?")
            params.append(target)

        if source:
            conditions.append("i.source = ?")
            params.append(source)

        if conditions:
            query += " WHERE " + " AND ".join(conditions)

        query += " ORDER BY i.published DESC LIMIT ?"
        params.append(limit)

        cursor.execute(query, params)
        return [dict(row) for row in cursor.fetchall()]

def get_balanced_news_feed(limit: int, conn) -> List[Dict[str, Any]]:
    """
    Get a balanced news feed from diverse sources.

    Args:
        limit: Maximum number of items
        conn: Database connection

    Returns:
        List of item dictionaries with diverse source representation
    """
    # Define priority sources with better quality scores
    priority_sources = [
        'CoinDesk',
        'Cointelegraph',
        'Bloomberg - Markets',
        'Financial Times - Markets',
        'CNBC - Top News',
        'Yahoo Finance - Latest News',
        'Google News - Bitcoin',
        'Google News - Stock Market',
        'SEC EDGAR - Press Releases',
        'Federal Reserve - Press Releases'
    ]

    items_per_source = max(1, limit // len(priority_sources))  # Ensure at least 1 item per source
    all_items = []

    # Get recent items from each priority source
    for source in priority_sources:
        query = """
            SELECT DISTINCT i.*, sent.label as sentiment_label, sent.score as sentiment_score,
                   sent.conf as sentiment_confidence,
                   GROUP_CONCAT(DISTINCT el.target) as targets
            FROM items i
            LEFT JOIN sentiments sent ON i.id = sent.item_id AND sent.model = 'THLLM'
            LEFT JOIN entity_links el ON i.id = el.item_id
            WHERE i.source = ?
            GROUP BY i.id, sent.label, sent.score, sent.conf
            ORDER BY i.published DESC
            LIMIT ?
        """

        cursor = conn.cursor()
        cursor.execute(query, (source, items_per_source))
        source_items = [dict(row) for row in cursor.fetchall()]
        all_items.extend(source_items)

    # If we don't have enough items, fill with other sources
    if len(all_items) < limit:
        remaining = limit - len(all_items)

        # Get items from sources not in priority list
        query = """
            SELECT DISTINCT i.*, sent.label as sentiment_label, sent.score as sentiment_score,
                   sent.conf as sentiment_confidence,
                   GROUP_CONCAT(DISTINCT el.target) as targets
            FROM items i
            LEFT JOIN sentiments sent ON i.id = sent.item_id AND sent.model = 'THLLM'
            LEFT JOIN entity_links el ON i.id = el.item_id
            WHERE i.source NOT IN ({})
            GROUP BY i.id, sent.label, sent.score, sent.conf
            ORDER BY i.published DESC
            LIMIT ?
        """.format(','.join(['?'] * len(priority_sources)))

        params = priority_sources + [remaining]
        cursor.execute(query, params)
        other_items = [dict(row) for row in cursor.fetchall()]
        all_items.extend(other_items)

    # Sort by published date to get chronological order while maintaining diversity
    all_items.sort(key=lambda x: x.get('published', ''), reverse=True)

    return all_items[:limit]

def get_features_latest(target: str, window: str, db_path: str = "mi3.db") -> Optional[Dict[str, Any]]:
    """
    Get latest features for a target/window combination.
    
    Args:
        target: Financial target (BTC, DXY, etc.)
        window: Time window (5m, 15m, 1h)
        db_path: Path to SQLite database file
        
    Returns:
        Feature dictionary or None
    """
    with get_connection(db_path) as conn:
        cursor = conn.cursor()
        cursor.execute("""
            SELECT * FROM sentiment_series 
            WHERE target = ? AND window = ?
            ORDER BY ts_bucket DESC LIMIT 1
        """, (target, window))
        
        result = cursor.fetchone()
        return dict(result) if result else None

def get_features_history(target: str, window: str, from_ts: Optional[str] = None, 
                        to_ts: Optional[str] = None, db_path: str = "mi3.db") -> List[Dict[str, Any]]:
    """
    Get historical features for a target/window combination.
    
    Args:
        target: Financial target
        window: Time window
        from_ts: Start timestamp (ISO format)
        to_ts: End timestamp (ISO format)
        db_path: Path to SQLite database file
        
    Returns:
        List of feature dictionaries
    """
    with get_connection(db_path) as conn:
        cursor = conn.cursor()
        
        query = "SELECT * FROM sentiment_series WHERE target = ? AND window = ?"
        params = [target, window]
        
        if from_ts:
            query += " AND ts_bucket >= ?"
            params.append(from_ts)
            
        if to_ts:
            query += " AND ts_bucket <= ?"
            params.append(to_ts)
            
        query += " ORDER BY ts_bucket ASC"
        
        cursor.execute(query, params)
        return [dict(row) for row in cursor.fetchall()]

def query_latest_features(targets: Optional[List[str]] = None, window: str = "15m", db_path: str = "mi3.db") -> List[Dict[str, Any]]:
    """
    Get latest sentiment features for specified targets and window.
    
    Args:
        targets: List of financial targets (None for all targets)
        window: Time window (5m, 15m, 1h)
        db_path: Path to SQLite database file
        
    Returns:
        List of latest feature dictionaries
    """
    with get_connection(db_path) as conn:
        cursor = conn.cursor()
        
        if targets:
            # Specific targets
            placeholders = ",".join("?" * len(targets))
            query = f"""
                SELECT ss.*
                FROM sentiment_series ss
                WHERE ss.target IN ({placeholders}) AND ss.window = ?
                AND ss.ts_bucket = (
                    SELECT MAX(ts_bucket) 
                    FROM sentiment_series ss2 
                    WHERE ss2.target = ss.target AND ss2.window = ?
                )
                ORDER BY ss.target
            """
            params = targets + [window, window]
        else:
            # All targets - get latest data for each target in the specified window
            query = """
                SELECT ss.*
                FROM sentiment_series ss
                WHERE ss.window = ?
                AND ss.ts_bucket = (
                    SELECT MAX(ts_bucket) 
                    FROM sentiment_series ss2 
                    WHERE ss2.target = ss.target AND ss2.window = ?
                )
                ORDER BY ss.target
            """
            params = [window, window]
        
        cursor.execute(query, params)
        results = cursor.fetchall()
        
        # Convert to list of dicts and add derived fields
        features = []
        for row in results:
            feature = dict(row)
            
            # Add derived sentiment fields for dashboard
            sentiment = feature.get('S', 0) or 0
            feature['weighted_sentiment'] = sentiment
            
            window_count = feature.get('count', 0) or 0
            feature['window_count'] = window_count

            # Add confidence and trailing hour coverage for context
            cursor.execute("""
                SELECT AVG(s.conf), COUNT(DISTINCT i.id)
                FROM entity_links el
                JOIN items i ON i.id = el.item_id
                JOIN sentiments s ON s.item_id = i.id AND s.model = 'THLLM'
                WHERE el.target = ?
                AND i.published >= datetime('now', '-1 hour')
            """, (feature.get('target'),))
            
            conf_result = cursor.fetchone()
            feature['confidence'] = conf_result[0] if conf_result[0] else 0.5
            feature['hour_count'] = conf_result[1] if conf_result[1] else 0
            
            features.append(feature)

        return features
