# MI-3 News Sentiment Analyzer

![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)
![License](https://img.shields.io/badge/license-MIT-green.svg)

**MI-3** is a financial news sentiment analysis system that ingests RSS feeds, scores articles using the Trading Hero LLM (THLLM), and produces hedge-fund grade sentiment features with momentum analysis.

> **Real-time financial sentiment analytics** for crypto, forex, commodities, and macro indicators.

---

## Features

- **Adaptive RSS Ingestion** – Per-host polling with exponential backoff, conditional GET, and duplicate suppression
- **THLLM Sentiment Analysis** – Sentence-level inference with Bayesian smoothing and adaptive thresholding
- **Hedge-Fund Features** – Momentum signals (velocity, acceleration, reversal risk) across multiple timeframes
- **Entity Linking** – Automatic mapping to financial targets (BTC, ETH, DXY, SPX, GOLD, OIL, etc.)
- **Real-time API** – JSON endpoints + Server-Sent Events stream
- **Dashboard** – Live sentiment visualization with breadth and confidence metrics

---

## Quick Start

### Prerequisites

- Python 3.10 or higher
- 4GB+ RAM recommended (for ML models)

### Installation

```bash
# Clone the repository
git clone https://github.com/htooayelwinict/MI-3-Public.git
cd MI-3-Public

# Create virtual environment
python3 -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate

# Install dependencies
pip install --upgrade pip
pip install -r requirements-base.txt -r requirements-ml.txt
```

### Run the System

```bash
# Start all services (RSS polling + sentiment + features + API)
./mi3 start

# Or manually
export REALTIME_ENABLED=true
python -m ingest.adaptive_feeds_worker &
python -m sentiment.sentiment_worker &
python -m jobs.features_job &
python -m uvicorn realtime.hub:app --host 127.0.0.1 --port 8000
```

Visit **http://127.0.0.1:8000/dashboard** to view the live dashboard.

---

## Management Commands

```bash
# Start all services
./mi3 start

# Check service status
./mi3 status

# View logs
./mi3 logs

# Stop all services
./mi3 stop
```

---

## API Endpoints

| Endpoint | Description |
|----------|-------------|
| `GET /latest?limit=50` | Latest news items with filtering |
| `GET /features/latest?target=BTC&window=15m` | Current sentiment features |
| `GET /features/history?target=BTC&window=1h` | Historical sentiment data |
| `GET /stats` | System statistics and sources |
| `GET /health` | Health check |
| `GET /stream` | Server-Sent Events stream |
| `GET /dashboard` | Live trading dashboard |

### Example Usage

```bash
# Get latest Bitcoin sentiment
curl http://127.0.0.1:8000/features/latest?target=BTC&window=15m

# Get recent news for specific target
curl http://127.0.0.1:8000/latest?target=BTC&limit=10

# Stream real-time updates
curl -N http://127.0.0.1:8000/stream
```

---

## Supported Financial Targets

| Target | Description |
|--------|-------------|
| `BTC` | Bitcoin |
| `ETH` | Ethereum |
| `DXY` | US Dollar Index |
| `SPX` | S&P 500 |
| `GOLD` | Gold |
| `OIL` | Crude Oil |
| `USD`, `EUR`, `JPY`, `GBP` | Major currencies |
| `FED` | Federal Reserve |
| `TREASURY` | Government bonds |

---

## Configuration

### Environment Variables

```bash
# Core Controls
REALTIME_ENABLED=true          # Enable RSS polling
ADVANCED_MODE=true             # Enable advanced algorithms

# API Configuration
REALTIME_API_HOST=127.0.0.1
REALTIME_API_PORT=8000

# Polling Behavior
POLL_BASELINE_SECONDS=60       # Baseline polling interval
POLL_MIN_SECONDS=30            # Minimum interval
BACKOFF_FACTOR=2.0             # Exponential backoff multiplier

# Features Processing
FEATURES_HALF_LIFE_MIN=30      # EWMA half-life (minutes)
FEATURES_DECAY_TAU_MIN=60      # Time decay constant (minutes)
```

### Feed Sources

Edit `config/sources.yaml` to add/remove RSS feeds:

```yaml
feeds:
  - name: "CoinDesk"
    url: "https://feeds.feedburner.com/coindesk"
    quality: 0.9
    category: "crypto"
```

---

## Docker Deployment

```bash
# Build image
docker build -t mi3-sentiment .

# Run with RSS polling
docker run --rm -p 8000:8000 \
  -e REALTIME_ENABLED=true \
  mi3-sentiment
```

---

## Troubleshooting

### Import errors or missing dependencies
```bash
source .venv/bin/activate
pip install -r requirements-base.txt -r requirements-ml.txt
```

### Dashboard not updating
```bash
./mi3 status  # Check all services are running
```

### Start fresh database
```bash
rm mi3.db  # Database will be recreated on next run
```

### Port already in use
```bash
# Change port in .env or environment variable
export REALTIME_API_PORT=8001
./mi3 start
```

---

## Project Structure

```
├── config/               # Settings and feed sources
├── ingest/               # Adaptive RSS worker
├── sentiment/            # THLLM sentiment processor
├── jobs/                 # Feature aggregation job
├── realtime/             # FastAPI hub & SSE
├── storage/              # SQLite database layer
├── utils/                # Entity linking & deduplication
├── scripts/              # Management & audit scripts
├── enhanced_dashboard.html  # Trading dashboard
└── mi3                   # Convenience launcher
```

---

## License

MIT License - see [LICENSE](LICENSE) for details.
