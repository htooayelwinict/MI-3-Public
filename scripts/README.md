# MI-3 Scripts Directory

This directory contains management scripts for the MI-3 Real-Time Sentiment Analytics System.

## 🚀 Quick Start

### Using the Convenience Launcher (Recommended)

```bash
# Start all services
./mi3 start

# Check service status
./mi3 status

# Stop all services
./mi3 stop

# Restart all services
./mi3 restart

# View logs
./mi3 logs
./mi3 logs sentiment_worker

# Check health
./mi3 health

# Show help
./mi3 help
```

### Using the Full Script Path

```bash
# Start all services
./scripts/start_mi3_stack.sh start

# Check service status
./scripts/start_mi3_stack.sh status

# Stop all services
./scripts/start_mi3_stack.sh stop
```

## 📋 Available Commands

| Command | Description |
|---------|-------------|
| `start` | Start all MI-3 services in proper dependency order |
| `stop` | Stop all running MI-3 services gracefully |
| `restart` | Stop and restart all services |
| `status` | Display current status of all services |
| `health` | Check health status of all services |
| `logs [service]` | Show logs (all services or specific one) |
| `help` | Display help information |

## 🔧 Service Dependencies

Services are started in this order to ensure proper initialization:

1. **Adaptive Feeds Worker** (`adaptive_feeds_worker`)
   - Ingests RSS/Atom feeds
   - Performs entity linking and topic classification
   - Required for all other services

2. **Realtime Hub** (`realtime_hub`)
   - FastAPI server providing REST API
   - Serves the dashboard
   - Provides health endpoints

3. **Sentiment Worker** (`sentiment_worker`)
   - Processes sentiment analysis using THLLM model
   - Depends on data from feeds worker

4. **Features Job** (`features_job`)
   - Creates sentiment time-series features
   - Depends on sentiment analysis results

## 📁 File Structure

```
MI-3/
├── scripts/
│   ├── start_mi3_stack.sh    # Main management script
│   └── README.md              # This file
├── logs/                     # Service logs (created automatically)
├── pids/                     # PID files (created automatically)
└── mi3                       # Convenience launcher

logs/
├── adaptive_feeds_worker.log
├── sentiment_worker.log
├── features_job.log
└── realtime_hub.log

pids/
├── adaptive_feeds_worker.pid
├── sentiment_worker.pid
├── features_job.pid
└── realtime_hub.pid
```

## 🌐 Service URLs

Once services are running, you can access:

- **Dashboard**: http://127.0.0.1:8000/dashboard
- **API Root**: http://127.0.0.1:8000/
- **Health Check**: http://127.0.0.1:8000/health
- **Latest News**: http://127.0.0.1:8000/latest
- **Sentiment Features**: http://127.0.0.1:8000/features/latest

## 🔒 Environment Variables

The script automatically sets these environment variables:

- `REALTIME_ENABLED=true` - Enable RSS feed polling
- `EVENT_DRIVEN_ENABLED=false` - Event-driven ingestion (disabled)
- `ADVANCED_MODE=true` - Advanced sentiment algorithms

## 📊 Monitoring

### Service Status
```bash
./mi3 status
```

### Health Checks
```bash
./mi3 health
```

### Log Monitoring
```bash
# All services
./mi3 logs

# Specific service
./mi3 logs sentiment_worker

# Follow logs in real-time
./mi3 logs realtime_hub | grep -E "(ERROR|WARN|INFO)"
```

### PID Management
The script automatically creates and manages PID files in the `pids/` directory. This allows:

- Proper service tracking
- Graceful shutdowns
- Prevention of duplicate service instances

## 🛠️ Troubleshooting

### Services Won't Start

1. **Check Virtual Environment**:
   ```bash
   ls -la .venv/
   source .venv/bin/activate
   ```

2. **Check Dependencies**:
   ```bash
   pip install -r requirements-base.txt -r requirements-ml.txt
   ```

3. **Check Logs**:
   ```bash
   ./mi3 logs adaptive_feeds_worker
   ```

4. **Manual Start**:
   ```bash
   source .venv/bin/activate
   export REALTIME_ENABLED=true
   python -m ingest.adaptive_feeds_worker
   ```

### Dashboard Not Updating

1. **Check All Services Are Running**:
   ```bash
   ./mi3 status
   ```

2. **Check Entity Links**:
   ```bash
   curl -s "http://127.0.0.1:8000/features/latest?window=15m" | jq '.[0] | {target, ts_bucket, S, count}'
   ```

3. **Check Recent Data**:
   ```bash
   curl -s "http://127.0.0.1:8000/latest?limit=5" | jq '.items[] | {title, published, sentiment_score}'
   ```

### Port Conflicts

The default port is `8000`. If you need to change it, modify the settings in `config/settings.py`:

```python
# In config/settings.py
class RealtimeSettings:
    api_port: int = 8000  # Change this if needed
```

## 🔧 Customization

### Environment Variables

You can override default settings by creating a `.env` file:

```bash
# .env
REALTIME_ENABLED=true
REALTIME_API_HOST=127.0.0.1
REALTIME_API_PORT=8000
ADVANCED_MODE=true
```

### Feed Sources

Modify feed sources in `config/sources.yaml`:

```yaml
feeds:
  - name: "Custom Feed"
    url: "https://example.com/rss.xml"
    quality: 0.9
    category: "crypto"
```

## 🚀 Production Deployment

### Using systemd (Linux)

Create a systemd service file:

```bash
sudo tee /etc/systemd/system/mi3.service > /dev/null <<EOF
[Unit]
Description=MI-3 Real-Time Sentiment Analytics
After=network.target

[Service]
Type=forking
User=$USER
WorkingDirectory=/path/to/MI-3
Environment=PATH=/path/to/MI-3/.venv/bin
ExecStart=/path/to/MI-3/mi3 start
ExecStop=/path/to/MI-3/mi3 stop
ExecReload=/path/to/MI-3/mi3 restart
Restart=always
RestartSec=10

[Install]
WantedBy=multi-user.target
EOF

sudo systemctl daemon-reload
sudo systemctl enable mi3
sudo systemctl start mi3
```

### Using Docker

See the project's Docker configuration for containerized deployment.

## 📞 Support

For issues and support:

1. Check the logs: `./mi3 logs`
2. Verify service status: `./mi3 status`
3. Check service health: `./mi3 health`
4. Review the main documentation in the project root

## 🔄 Version History

- **v1.0** - Initial release with comprehensive service management
- **v1.1** - Added PID management, improved error handling, and better logging
- **v1.2** - Added convenience launcher and comprehensive documentation