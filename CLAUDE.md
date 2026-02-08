# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

MI-3 is a financial news sentiment analysis system that ingests RSS feeds, scores articles using the Trading Hero LLM (THLLM), and produces hedge-fund grade sentiment features with momentum analysis. The system combines adaptive RSS polling, advanced sentiment processing, and real-time API serving.

## Core Architecture

### Processing Pipeline
```
RSS Feeds → Adaptive Worker → SQLite Storage → Sentiment Worker → Features Job → API Hub → Dashboard
```

### Key Components
- **Adaptive RSS Ingestion** (`ingest/adaptive_feeds_worker.py`): Per-host adaptive polling with exponential backoff, conditional GET, duplicate suppression
- **THLLM Sentiment Processing** (`sentiment/sentiment_worker.py`): Batch sentiment analysis with sentence-level breakdown, Bayesian smoothing, adaptive thresholding
- **Features Engine** (`jobs/features_job.py`): Sentiment aggregation with time decay, novelty weighting, momentum analysis (velocity, acceleration, reversal risk)
- **API Hub** (`realtime/hub.py`): FastAPI server serving JSON endpoints and SSE streams
- **Entity Linker** (`utils/entity_linker.py`): Financial target mapping (BTC, DXY, SPX, etc.) with context validation

### Database Schema (`storage/db.py`)
- `items`: Core news articles with deduplication
- `sources`: Feed metadata with quality scores
- `sentiments`: ML sentiment scores per item/model
- `sentiment_sentences`: Sentence-level sentiment breakdown
- `entity_links`: Item to financial target mapping
- `sentiment_series`: Aggregated time series features with momentum data

## Development Commands

### Full Stack
```bash
# Start all services using convenience script
./mi3 start

# Or using the full script
./scripts/start_mi3_stack.sh start

# Check status
./mi3 status

# Stop all services
./mi3 stop
```

### Individual Services
```bash
# RSS feed worker
python -m ingest.adaptive_feeds_worker

# Sentiment analysis worker
python -m sentiment.sentiment_worker --interval 30

# Features processing job
python -m jobs.features_job --interval 60

# API hub only
python -m uvicorn realtime.hub:app --host 127.0.0.1 --port 8000
```

### Testing
```bash
# Audit sentiment coverage
python scripts/sentiment_audit.py --targets BTC ETH FED GOLD --hours 24

# Run features once
python -m jobs.features_job --once

# Test API
curl http://127.0.0.1:8000/latest?limit=10
curl http://127.0.0.1:8000/features/latest?target=BTC&window=15m
```

## Environment Variables

### Core Controls
- `REALTIME_ENABLED`: Enable RSS polling (default: false)
- `ADVANCED_MODE`: Enable advanced sentiment algorithms (default: true)

### API Configuration
- `REALTIME_API_HOST`: API server host (default: 127.0.0.1)
- `REALTIME_API_PORT`: API server port (default: 8000)

### Adaptive Polling
- `POLL_BASELINE_SECONDS`: Baseline polling interval (default: 60)
- `POLL_MIN_SECONDS`: Minimum polling interval (default: 30)
- `POLL_MAX_SECONDS`: Maximum backoff interval (default: 900)
- `BACKOFF_FACTOR`: Exponential backoff multiplier (default: 2.0)

### Features Processing
- `FEATURES_HALF_LIFE_MIN`: EWMA half-life in minutes (default: 30)
- `FEATURES_DECAY_TAU_MIN`: Time decay constant in minutes (default: 60)
- `FEATURES_DEFAULT_QUALITY`: Default source quality (default: 0.8)

## Feed Configuration

RSS feeds are configured in `config/sources.yaml` with tiered organization:
- **Tier 1**: Crypto (CoinDesk, Cointelegraph)
- **Tier 2**: Market/FX (Reuters, FT, Bloomberg)
- **Tier 3**: Official (SEC, Federal Reserve, BLS)
- **Tier 4**: Supplemental (Google News topic feeds)

## Database Operations

### Bulk Operations (Preferred)
```python
from storage.db import insert_items, insert_sentiments, write_series_point

insert_items(items_list)
insert_sentiments(sentiment_data)
write_series_point(timestamp, target, window, features)
```

### Query Operations
```python
from storage.db import get_latest_items, query_latest_features

items = get_latest_items(limit=50)
features = query_latest_features(targets=['BTC', 'ETH'], window='15m')
```

## Advanced Algorithms

### Sentiment Analysis
- **Bayesian Smoothing**: Prevents confidence-based weighting distortion
- **Adaptive Thresholding**: Dynamic thresholds based on rolling statistics
- **Sentence-level Analysis**: Preserves financial patterns during segmentation
- `ADVANCED_MODE` env var controls legacy vs advanced behavior

### Momentum Features
- **Velocity**: Rate of sentiment change (first derivative)
- **Acceleration**: Change in velocity (second derivative)
- **Reversal Risk**: Early warning signals for trend changes
- **Cross-sentiment Dynamics**: Analysis of positive/neutral/negative momentum shifts

### Statistical Aggregation
Multiple normalization methods prevent weight explosion:
- Adaptive normalization (MAD-based)
- Softmax normalization
- Rank-based normalization
- Z-score normalization

## API Endpoints

### Data Access
- `GET /latest`: Latest news items with filtering
- `GET /features/latest`: Current sentiment features by target/window
- `GET /features/history`: Historical sentiment features
- `GET /items/explain/{item_id}`: Detailed item analysis

### System
- `GET /stats`: System statistics
- `GET /health`: Health check
- `GET /dashboard`: Enhanced trading dashboard

### Streaming
- `GET /stream`: Server-Sent Events stream

## Entity Linking

Financial targets supported: BTC, DXY, SPX, ETH, GOLD, OIL, USD, EUR, JPY, GBP, TREASURY, FED, INFLATION

```python
from utils.entity_linker import link_targets

targets = link_targets(title="Bitcoin surges past $50,000", summary="...")
# Returns: [('BTC', 0.9)]
```

## Development Notes

- Always activate virtual environment first: `source .venv/bin/activate`
- SQLite database (`mi3.db`) auto-initializes; delete to start fresh
- Logs go to `logs/` directory
- The system uses `RawItem` unified schema across all sources
- PID files for service management in `pids/` directory
