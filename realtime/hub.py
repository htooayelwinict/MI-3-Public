#!/usr/bin/env python3
"""
MI-3 News Scraper - Real-time API Hub
FastAPI server providing real-time access to news data from RSS, WebSocket, webhook, and newswire sources.
"""

import json
import asyncio
import logging
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Dict, Any, Optional
from dataclasses import dataclass

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import StreamingResponse, JSONResponse, FileResponse, HTMLResponse
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
import uvicorn

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Initialize FastAPI app
app = FastAPI(
    title="MI-3 News Scraper API",
    description="Real-time news feed API",
    version="1.0.0"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure as needed
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@dataclass
class UnifiedDataManager:
    """
    Manages access to unified feed data from multiple sources.
    
    Combines data from:
    - RSS feeds (legacy file-based)
    - Event bus (WebSocket, webhook, newswire via news.raw channel)
    """
    rss_data_file: Path
    _last_modified: Optional[float] = None
    _cached_rss_data: Optional[Dict[str, Any]] = None
    
    def __post_init__(self):
        self.rss_data_file = Path(self.rss_data_file)
    
    def _load_rss_data(self) -> Dict[str, Any]:
        """Load RSS data from JSON file with caching"""
        if not self.rss_data_file.exists():
            return {"items": [], "last_updated": None, "total_items": 0}
        
        try:
            current_mtime = self.rss_data_file.stat().st_mtime
            
            # Check if we need to reload
            if (self._cached_rss_data is None or 
                self._last_modified is None or 
                current_mtime > self._last_modified):
                
                with open(self.rss_data_file, 'r', encoding='utf-8') as f:
                    self._cached_rss_data = json.load(f)
                self._last_modified = current_mtime
                logger.debug("Reloaded RSS data from file")
            
            return self._cached_rss_data
            
        except Exception as e:
            logger.error(f"Error loading RSS data: {e}")
            return {"items": [], "last_updated": None, "total_items": 0}
    
    def _get_event_bus_items(self, limit: int = 100) -> List[Dict[str, Any]]:
        """Get recent items from event bus"""
        try:
            from bus.stream import get_recent_raw_news
            return get_recent_raw_news(limit)
        except Exception as e:
            logger.error(f"Error getting event bus items: {e}")
            return []
    
    def get_latest_items(self, limit: int = 50) -> List[Dict[str, Any]]:
        """Get latest items from all sources (RSS + event bus)"""
        # Get RSS items
        rss_data = self._load_rss_data()
        rss_items = rss_data.get("items", [])
        
        # Get event bus items  
        event_items = self._get_event_bus_items(limit * 2)
        
        # Combine and deduplicate by ID
        all_items = []
        seen_ids = set()
        
        # Add event bus items first (more real-time)
        for item in event_items:
            item_id = item.get('id')
            if item_id and item_id not in seen_ids:
                all_items.append(item)
                seen_ids.add(item_id)
        
        # Add RSS items (fallback to legacy)
        for item in rss_items:
            item_id = item.get('id')
            if item_id and item_id not in seen_ids:
                # Convert legacy format if needed
                if 'category' in item and 'topic' not in item:
                    item['topic'] = item['category']
                all_items.append(item)
                seen_ids.add(item_id)
        
        # Sort by published date (most recent first)
        try:
            all_items.sort(key=lambda x: x.get('published', ''), reverse=True)
        except Exception as e:
            logger.warning(f"Error sorting items: {e}")
        
        return all_items[:limit]
    
    def get_stats(self) -> Dict[str, Any]:
        """Get statistics from all sources"""
        rss_data = self._load_rss_data()
        event_items = self._get_event_bus_items(1000)  # Sample for stats
        
        # Combine source counts
        rss_sources = set(item.get("source", "") for item in rss_data.get("items", []))
        event_sources = set(item.get("source", "") for item in event_items)
        all_sources = rss_sources | event_sources
        
        # Get event bus stats
        try:
            from bus.stream import stream
            bus_stats = stream.get_stats()
        except Exception:
            bus_stats = {}
        
        return {
            "rss_items": rss_data.get("total_items", 0),
            "event_bus_items": len(event_items),
            "total_sources": len(all_sources),
            "rss_last_updated": rss_data.get("last_updated"),
            "event_bus_stats": bus_stats,
            "unified_sources": list(all_sources)
        }

# Global data manager instance
data_manager = None

def get_data_manager() -> UnifiedDataManager:
    """Get unified data manager instance"""
    global data_manager
    if data_manager is None:
        from config.settings import settings
        data_manager = UnifiedDataManager(rss_data_file=settings.realtime.feed_data_file)
    return data_manager

@app.on_event("startup")
async def startup_event():
    """Initialize on startup"""
    from config.settings import settings
    
    # Initialize event bus
    try:
        from bus.stream import stream
        logger.info("Event bus initialized")
    except Exception as e:
        logger.error(f"Failed to initialize event bus: {e}")
    
    # Log startup status
    if not settings.realtime.enabled:
        logger.warning("Realtime RSS polling disabled (REALTIME_ENABLED=false)")
    
    if settings.event_driven.enabled:
        logger.warning("Event-driven mode requested but adapters are disabled in this build")

    logger.info("MI-3 Real-time API Hub started")

# Mount static files for examples
try:
    app.mount("/examples", StaticFiles(directory="examples"), name="examples")
except Exception:
    logger.warning("Could not mount /examples directory - test pages not available")

@app.get("/")
async def root():
    """Redirect to trading dashboard"""
    from fastapi.responses import RedirectResponse
    return RedirectResponse(url="/dashboard")

@app.get("/test-page")
async def serve_test_page():
    """Serve the SSE test page"""
    try:
        return FileResponse("examples/sse_test_page.html", media_type="text/html")
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="Test page not found")

@app.get("/dashboard")
async def dashboard():
    """Serve enhanced trading dashboard with momentum analysis"""
    try:
        with open("enhanced_dashboard.html", "r") as f:
            content = f.read()
        return HTMLResponse(content=content)
    except FileNotFoundError:
        # Fallback to basic dashboard
        try:
            with open("dashboard.html", "r") as f:
                content = f.read()
            return HTMLResponse(content=content)
        except FileNotFoundError:
            return HTMLResponse(content="<h1>Dashboard not found</h1><p>Please ensure dashboard.html exists in the project root.</p>", status_code=404)

@app.get("/latest")
async def get_latest_items(
    limit: int = 50, 
    source: Optional[str] = None,
    topic: Optional[str] = None,
    target: Optional[str] = None
):
    """
    Get latest news items with optional filtering
    
    Args:
        limit: Maximum number of items to return (default: 50, max: 500)
        source: Filter by source name (optional)
        topic: Filter by topic (optional)
        target: Filter by financial target (optional)
    """
    # Validate limit
    limit = max(1, min(limit, 500))
    
    try:
        # Import here to avoid circular imports
        from storage.db import get_latest_items as db_get_latest_items
        
        # Get items from database with filtering
        items = db_get_latest_items(
            limit=limit,
            topic=topic,
            source=source,
            target=target
        )
        
        return {
            "items": items,
            "count": len(items),
            "limit": limit,
            "filters": {
                "source": source,
                "topic": topic,
                "target": target
            },
            "timestamp": datetime.now(timezone.utc).isoformat()
        }
        
    except Exception as e:
        logger.error(f"Error in /latest endpoint: {e}")
        raise HTTPException(status_code=500, detail="Internal server error")

@app.get("/features/latest")
async def get_features_latest(target: Optional[str] = None, window: str = "15m"):
    """
    Get latest sentiment features for targets and window
    
    Args:
        target: Financial target (BTC, DXY, SPX, etc.) or None for all targets
        window: Time window (5m, 15m, 1h)
    """
    try:
        from storage.db import query_latest_features
        
        if target:
            # Single target
            result = query_latest_features(targets=[target], window=window)
            if not result:
                raise HTTPException(status_code=404, detail=f"No features found for {target}/{window}")
            return result[0] if result else None
        else:
            # All targets
            result = query_latest_features(window=window)
            return result
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error in /features/latest endpoint: {e}")
        raise HTTPException(status_code=500, detail="Internal server error")

@app.get("/features/history")
async def get_features_history(
    target: str, 
    window: str = "15m",
    from_ts: Optional[str] = None,
    to_ts: Optional[str] = None
):
    """
    Get historical sentiment features for a target and window
    
    Args:
        target: Financial target (BTC, DXY, SPX, etc.)
        window: Time window (5m, 15m, 1h)
        from_ts: Start timestamp (ISO format, optional)
        to_ts: End timestamp (ISO format, optional)
    """
    try:
        from storage.db import get_features_history as db_get_features_history
        
        results = db_get_features_history(target, window, from_ts, to_ts)
        
        return {
            "target": target,
            "window": window,
            "time_range": {
                "from": from_ts,
                "to": to_ts
            },
            "features": results,
            "count": len(results),
            "timestamp": datetime.now(timezone.utc).isoformat()
        }
        
    except Exception as e:
        logger.error(f"Error in /features/history endpoint: {e}")
        raise HTTPException(status_code=500, detail="Internal server error")

@app.get("/items/explain/{item_id}")
async def explain_item(item_id: str):
    """
    Get detailed explanation of item weights and related items
    
    Args:
        item_id: Item ID to explain
    """
    try:
        from storage.db import get_connection
        from utils.near_duplicate import find_related_items
        
        with get_connection() as conn:
            cursor = conn.cursor()
            
            # Get item details with all associated data
            cursor.execute("""
                SELECT 
                    i.*,
                    sent.label as sentiment_label,
                    sent.score as sentiment_score,
                    sent.p_pos, sent.p_neg, sent.p_neu, sent.conf as sentiment_confidence,
                    so.quality as source_quality,
                    c.size as cluster_size,
                    c.cluster_id
                FROM items i
                LEFT JOIN sentiments sent ON i.id = sent.item_id AND sent.model = 'THLLM'
                LEFT JOIN sources so ON i.source_id = so.source_id
                LEFT JOIN item_cluster ic ON i.id = ic.item_id
                LEFT JOIN clusters c ON ic.cluster_id = c.cluster_id
                WHERE i.id = ?
            """, (item_id,))
            
            item = cursor.fetchone()
            if not item:
                raise HTTPException(status_code=404, detail="Item not found")
            
            item_dict = dict(item)
            
            # Get entity links
            cursor.execute("""
                SELECT target, score FROM entity_links
                WHERE item_id = ?
                ORDER BY score DESC
            """, (item_id,))
            entity_links = [dict(row) for row in cursor.fetchall()]
            
            # Get topics
            cursor.execute("""
                SELECT topic FROM item_topics
                WHERE item_id = ?
            """, (item_id,))
            topics = [row['topic'] for row in cursor.fetchall()]
            
            # Get sentence-level sentiment
            cursor.execute("""
                SELECT sent_idx, s, c FROM sentiment_sentences
                WHERE item_id = ?
                ORDER BY sent_idx
            """, (item_id,))
            sentences = [dict(row) for row in cursor.fetchall()]
        
        # Get related items in same cluster
        if item_dict.get('cluster_id'):
            # Get cluster mapping from database
            with get_connection() as conn:
                cursor = conn.cursor()
                cursor.execute("""
                    SELECT item_id FROM item_cluster 
                    WHERE cluster_id = ? AND item_id != ?
                    LIMIT 10
                """, (item_dict['cluster_id'], item_id))
                related_item_ids = [row['item_id'] for row in cursor.fetchall()]
        else:
            related_item_ids = []
        
        # Calculate weight components for explanation
        current_time = datetime.now(timezone.utc)
        if item_dict.get('published'):
            try:
                published_dt = datetime.fromisoformat(item_dict['published'].replace('Z', '+00:00'))
                age_minutes = (current_time - published_dt).total_seconds() / 60
            except:
                age_minutes = 0
        else:
            age_minutes = 0
        
        # Calculate decay (assuming 60min tau)
        decay_weight = math.exp(-age_minutes / 60) if age_minutes > 0 else 1.0
        
        weight_breakdown = {
            "relevance_scores": entity_links,
            "source_quality": item_dict.get('source_quality', 0.8),
            "novelty_weight": 1.0 / item_dict.get('cluster_size', 1) if item_dict.get('cluster_size') else 1.0,
            "confidence": item_dict.get('sentiment_confidence', 0.0),
            "time_decay": decay_weight,
            "age_minutes": age_minutes
        }
        
        return {
            "item": item_dict,
            "topics": topics,
            "entity_links": entity_links,
            "sentiment_sentences": sentences,
            "weight_breakdown": weight_breakdown,
            "related_items": related_item_ids,
            "cluster_info": {
                "cluster_id": item_dict.get('cluster_id'),
                "cluster_size": item_dict.get('cluster_size'),
                "novelty_weight": weight_breakdown["novelty_weight"]
            },
            "timestamp": datetime.now(timezone.utc).isoformat()
        }
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error in /items/explain endpoint: {e}")
        raise HTTPException(status_code=500, detail="Internal server error")

@app.get("/stats")
async def get_stats():
    """Get statistics about the feed data"""
    try:
        dm = get_data_manager()
        stats = dm.get_stats()
        
        return {
            "stats": stats,
            "api_status": "active",
            "timestamp": datetime.now(timezone.utc).isoformat()
        }
        
    except Exception as e:
        logger.error(f"Error in /stats endpoint: {e}")
        raise HTTPException(status_code=500, detail="Internal server error")

@app.get("/stream")
async def stream_items(request: Request, source: Optional[str] = None):
    """
    Server-Sent Events stream of new items
    
    Streams new items as they become available in real-time.
    Supports multiple concurrent clients with heartbeat to prevent timeouts.
    
    Args:
        source: Optional filter by source name
    """
    
    async def event_stream():
        """Async generator for SSE stream"""
        client_id = id(request)  # Unique client identifier
        logger.info(f"New SSE client connected: {client_id}")
        
        dm = get_data_manager()
        last_seen_items = set()
        heartbeat_counter = 0
        
        try:
            # Send connection established event
            connection_data = {
                "type": "connected",
                "client_id": str(client_id),
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "message": "SSE stream established"
            }
            yield f"data: {json.dumps(connection_data)}\n\n"
            
            # Initialize with current items
            current_items = dm.get_latest_items(200)
            if source:
                current_items = [item for item in current_items 
                               if item.get("source", "").lower() == source.lower()]
            
            last_seen_items = {item.get("id") for item in current_items if item.get("id")}
            
            # Send initial batch of recent items
            init_data = {
                "type": "initial_data",
                "count": len(current_items),
                "items": current_items[:10],  # Send first 10 items
                "total_available": len(current_items),
                "source_filter": source,
                "timestamp": datetime.now(timezone.utc).isoformat()
            }
            yield f"data: {json.dumps(init_data, ensure_ascii=False)}\n\n"
            
            logger.info(f"Client {client_id}: Initialized with {len(current_items)} items")
            
        except Exception as e:
            logger.error(f"Client {client_id}: Initialization error: {e}")
            error_data = {
                "type": "error",
                "message": "Stream initialization failed",
                "timestamp": datetime.now(timezone.utc).isoformat()
            }
            yield f"data: {json.dumps(error_data)}\n\n"
            return
        
        # Main streaming loop
        while True:
            try:
                # Check if client disconnected
                if await request.is_disconnected():
                    logger.info(f"Client {client_id}: Disconnected")
                    break
                
                # Get current items and check for new ones
                current_items = dm.get_latest_items(200)
                if source:
                    current_items = [item for item in current_items 
                                   if item.get("source", "").lower() == source.lower()]
                
                current_ids = {item.get("id") for item in current_items if item.get("id")}
                
                # Find new items since last check
                new_ids = current_ids - last_seen_items
                if new_ids:
                    new_items = [item for item in current_items if item.get("id") in new_ids]
                    
                    # Sort new items by published date (most recent first)
                    new_items.sort(key=lambda x: x.get("published", ""), reverse=True)
                    
                    # Send each new item as separate event
                    for item in new_items:
                        event_data = {
                            "type": "new_item",
                            "item": item,
                            "client_id": str(client_id),
                            "timestamp": datetime.now(timezone.utc).isoformat()
                        }
                        yield f"data: {json.dumps(event_data, ensure_ascii=False)}\n\n"
                    
                    # Send summary event for batch
                    batch_data = {
                        "type": "batch_complete",
                        "new_items_count": len(new_items),
                        "total_items_tracking": len(current_ids),
                        "timestamp": datetime.now(timezone.utc).isoformat()
                    }
                    yield f"data: {json.dumps(batch_data)}\n\n"
                    
                    # Update tracking
                    last_seen_items = current_ids
                    logger.info(f"Client {client_id}: Streamed {len(new_items)} new items")
                
                # Heartbeat every 15 seconds to prevent connection timeout
                heartbeat_counter += 1
                if heartbeat_counter % 3 == 0:  # Every 15s (3 * 5s)
                    stats = dm.get_stats()
                    heartbeat_data = {
                        "type": "heartbeat",
                        "client_id": str(client_id),
                        "items_tracking": len(last_seen_items),
                        "total_items_available": stats.get("total_items", 0),
                        "last_data_update": stats.get("last_updated"),
                        "uptime_checks": heartbeat_counter,
                        "timestamp": datetime.now(timezone.utc).isoformat()
                    }
                    yield f"data: {json.dumps(heartbeat_data)}\n\n"
                
                # Wait 5 seconds before next check (faster polling for real-time feel)
                await asyncio.sleep(5)
                
            except Exception as e:
                logger.error(f"Client {client_id}: Stream error: {e}")
                error_data = {
                    "type": "error",
                    "client_id": str(client_id),
                    "message": str(e),
                    "recoverable": True,
                    "timestamp": datetime.now(timezone.utc).isoformat()
                }
                yield f"data: {json.dumps(error_data)}\n\n"
                
                # Wait before retrying
                await asyncio.sleep(10)
        
        # Send disconnection event (if we reach here cleanly)
        try:
            disconnect_data = {
                "type": "disconnected",
                "client_id": str(client_id),
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "message": "Stream ended"
            }
            yield f"data: {json.dumps(disconnect_data)}\n\n"
        except:
            pass  # Client may already be disconnected
    
    # Return StreamingResponse with proper SSE headers
    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache, no-store, must-revalidate",
            "Connection": "keep-alive",
            "Access-Control-Allow-Origin": "*",
            "Access-Control-Allow-Headers": "Cache-Control",
            "Access-Control-Allow-Methods": "GET, OPTIONS",
            "X-Accel-Buffering": "no",  # Disable nginx buffering
            "Content-Type": "text/event-stream; charset=utf-8"
        }
    )

@app.get("/sources")
async def get_sources():
    """Get list of configured feed sources"""
    try:
        from config.settings import load_feed_sources, settings
        sources = load_feed_sources(settings.realtime.sources_file)
        
        return {
            "sources": sources,
            "count": len(sources),
            "timestamp": datetime.now(timezone.utc).isoformat()
        }
        
    except Exception as e:
        logger.error(f"Error in /sources endpoint: {e}")
        raise HTTPException(status_code=500, detail="Internal server error")

# Health check endpoint
@app.get("/health")
async def health_check():
    """Health check endpoint"""
    try:
        dm = get_data_manager()
        stats = dm.get_stats()
        
        return {
            "status": "healthy",
            "api_version": "1.0.0",
            "data_available": stats.get("rss_items", 0) > 0,
            "last_data_update": stats.get("last_updated"),
            "timestamp": datetime.now(timezone.utc).isoformat()
        }
        
    except Exception as e:
        return JSONResponse(
            status_code=503,
            content={
                "status": "unhealthy",
                "error": str(e),
                "timestamp": datetime.now(timezone.utc).isoformat()
            }
        )

def create_app() -> FastAPI:
    """Factory function to create FastAPI app"""
    return app

if __name__ == "__main__":
    from config.settings import settings
    
    # Check if realtime is enabled
    if not settings.realtime.enabled:
        logger.warning("REALTIME_ENABLED=false, but starting API server anyway")
        logger.warning("Set REALTIME_ENABLED=true to enable full functionality")
    
    # Start the server
    uvicorn.run(
        "realtime.hub:app",
        host=settings.realtime.api_host,
        port=settings.realtime.api_port,
        reload=False,
        log_level="info"
    )
