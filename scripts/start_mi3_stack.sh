#!/bin/bash

# MI-3 Real-Time Sentiment Analytics System - Startup Script
# This script starts all required services for the MI-3 dashboard
# Author: Claude Code Assistant
# Version: 1.0

set -euo pipefail

# Configuration
PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV_DIR="${PROJECT_DIR}/.venv"
LOG_DIR="${PROJECT_DIR}/logs"
PID_DIR="${PROJECT_DIR}/pids"

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# Logging functions
log_info() {
    echo -e "${BLUE}[INFO]${NC} $1"
}

log_success() {
    echo -e "${GREEN}[SUCCESS]${NC} $1"
}

log_warning() {
    echo -e "${YELLOW}[WARNING]${NC} $1"
}

log_error() {
    echo -e "${RED}[ERROR]${NC} $1"
}

# Create necessary directories
create_directories() {
    log_info "Creating necessary directories..."
    mkdir -p "$LOG_DIR" "$PID_DIR"
}

# Check if virtual environment exists
check_venv() {
    if [[ ! -d "$VENV_DIR" ]]; then
        log_error "Virtual environment not found at $VENV_DIR"
        log_info "Please create it with: python3 -m venv .venv"
        exit 1
    fi

    if [[ ! -f "$VENV_DIR/bin/activate" ]]; then
        log_error "Virtual environment activation script not found"
        exit 1
    fi
}

# Stop all running services
stop_services() {
    log_info "Stopping any existing MI-3 services..."

    # Kill processes by PID files if they exist
    for service in adaptive_feeds_worker sentiment_worker features_job realtime_hub; do
        pid_file="$PID_DIR/$service.pid"
        if [[ -f "$pid_file" ]]; then
            pid=$(cat "$pid_file")
            if kill -0 "$pid" 2>/dev/null; then
                log_info "Stopping $service (PID: $pid)..."
                kill "$pid"
                # Wait a moment for graceful shutdown
                sleep 2
                # Force kill if still running
                if kill -0 "$pid" 2>/dev/null; then
                    log_warning "Force stopping $service..."
                    kill -9 "$pid"
                fi
            fi
            rm -f "$pid_file"
        fi
    done

    # Also kill any processes by name
    pkill -f "python.*adaptive_feeds_worker" || true
    pkill -f "python.*sentiment_worker" || true
    pkill -f "python.*features_job" || true
    pkill -f "python.*realtime.hub" || true

    # Wait for processes to fully stop
    sleep 2
}

# Check if a service is running
is_service_running() {
    local service_name="$1"
    local pid_file="$PID_DIR/$service_name.pid"

    if [[ -f "$pid_file" ]]; then
        local pid=$(cat "$pid_file")
        if kill -0 "$pid" 2>/dev/null; then
            return 0
        else
            rm -f "$pid_file"
            return 1
        fi
    fi
    return 1
}

# Start a service in background with proper logging
start_service() {
    local service_name="$1"
    local service_cmd="$2"
    local log_file="$LOG_DIR/${service_name}.log"

    if is_service_running "$service_name"; then
        log_warning "$service_name is already running"
        return 0
    fi

    log_info "Starting $service_name..."
    nohup bash -c "source '$VENV_DIR/bin/activate' && export REALTIME_ENABLED=true && $service_cmd" \
        > "$log_file" 2>&1 &

    local pid=$!
    echo "$pid" > "$PID_DIR/$service_name.pid"

    # Give the service a moment to start
    sleep 3

    if is_service_running "$service_name"; then
        log_success "$service_name started successfully (PID: $pid)"
        return 0
    else
        log_error "Failed to start $service_name"
        tail -10 "$log_file"
        return 1
    fi
}

# Wait for service to be ready
wait_for_service() {
    local service_name="$1"
    local service_url="$2"
    local max_attempts=30
    local attempt=1

    log_info "Waiting for $service_name to be ready..."

    while [[ $attempt -le $max_attempts ]]; do
        if curl -s "$service_url" >/dev/null 2>&1; then
            log_success "$service_name is ready"
            return 0
        fi

        echo -n "."
        sleep 2
        ((attempt++))
    done

    echo
    log_error "$service_name failed to become ready after $max_attempts attempts"
    return 1
}

# Check service health
check_service_health() {
    local service_name="$1"
    local health_url="$2"

    if ! is_service_running "$service_name"; then
        log_error "$service_name is not running"
        return 1
    fi

    if ! curl -s "$health_url" >/dev/null 2>&1; then
        log_warning "$service_name is running but not responding to health checks"
        return 1
    fi

    return 0
}

# Display service status
show_status() {
    echo
    echo "=== MI-3 Service Status ==="
    echo

    local services=("adaptive_feeds_worker" "sentiment_worker" "features_job" "realtime_hub")
    local all_running=true

    for service in "${services[@]}"; do
        if is_service_running "$service"; then
            local pid=$(cat "$PID_DIR/$service.pid")
            echo -e "${GREEN}✓${NC} $service (PID: $pid)"
        else
            echo -e "${RED}✗${NC} $service (STOPPED)"
            all_running=false
        fi
    done

    echo
    if $all_running; then
        echo -e "${GREEN}All services are running!${NC}"
        echo
        echo "Dashboard URL: http://127.0.0.1:8000/dashboard"
        echo "API Health: http://127.0.0.1:8000/health"
        echo "Latest News: http://127.0.0.1:8000/latest"
    else
        echo -e "${RED}Some services are not running${NC}"
        return 1
    fi
}

# Main function
main() {
    local action="${1:-start}"

    case "$action" in
        "start")
            log_info "Starting MI-3 Real-Time Sentiment Analytics System..."
            create_directories
            check_venv

            # Stop any existing services
            stop_services

            # Start services in dependency order
            log_info "Starting services in dependency order..."

            # 1. Start Adaptive Feeds Worker (ingests data)
            if ! start_service "adaptive_feeds_worker" "python -m ingest.adaptive_feeds_worker"; then
                log_error "Failed to start adaptive feeds worker"
                exit 1
            fi

            # 2. Start Realtime Hub (API server)
            if ! start_service "realtime_hub" "python -m realtime.hub"; then
                log_error "Failed to start realtime hub"
                exit 1
            fi

            # Wait for API to be ready
            if ! wait_for_service "realtime_hub" "http://127.0.0.1:8000/health"; then
                log_error "Realtime hub failed to start properly"
                stop_services
                exit 1
            fi

            # 3. Start Sentiment Worker (processes sentiment)
            if ! start_service "sentiment_worker" "python -m sentiment.sentiment_worker --interval 30"; then
                log_error "Failed to start sentiment worker"
                exit 1
            fi

            # 4. Start Features Job (creates sentiment features)
            if ! start_service "features_job" "python -m jobs.features_job --interval 60"; then
                log_error "Failed to start features job"
                exit 1
            fi

            # Give services a moment to initialize
            sleep 5

            # Show final status
            show_status

            log_success "MI-3 system startup complete!"
            echo
            echo "🚀 Dashboard: http://127.0.0.1:8000/dashboard"
            echo "📊 API: http://127.0.0.1:8000"
            echo "❤️  Health: http://127.0.0.1:8000/health"
            echo
            ;;

        "stop")
            log_info "Stopping MI-3 services..."
            stop_services
            log_success "All services stopped"
            ;;

        "restart")
            log_info "Restarting MI-3 services..."
            stop_services
            sleep 2
            main "start"
            ;;

        "status")
            show_status
            ;;

        "logs")
            local service="${2:-all}"
            if [[ "$service" == "all" ]]; then
                log_info "Showing logs for all services (use Ctrl+C to exit):"
                tail -f "$LOG_DIR"/*.log
            else
                if [[ -f "$LOG_DIR/${service}.log" ]]; then
                    log_info "Showing logs for $service (use Ctrl+C to exit):"
                    tail -f "$LOG_DIR/${service}.log"
                else
                    log_error "No log file found for $service"
                    exit 1
                fi
            fi
            ;;

        "health")
            log_info "Checking service health..."
            local services=("adaptive_feeds_worker" "sentiment_worker" "features_job" "realtime_hub")
            local all_healthy=true

            for service in "${services[@]}"; do
                if check_service_health "$service" "http://127.0.0.1:8000/health"; then
                    echo -e "${GREEN}✓${NC} $service: Healthy"
                else
                    echo -e "${YELLOW}⚠${NC} $service: Issues detected"
                    all_healthy=false
                fi
            done

            if $all_healthy; then
                log_success "All services are healthy"
            else
                log_warning "Some services have health issues"
            fi
            ;;

        "help"|"--help"|"-h")
            cat << EOF
MI-3 Real-Time Sentiment Analytics System - Management Script

Usage: $0 [COMMAND] [OPTIONS]

COMMANDS:
    start       Start all MI-3 services
    stop        Stop all MI-3 services
    restart     Restart all MI-3 services
    status      Show current service status
    health      Check health of all services
    logs [SERVICE]  Show logs (all or specific service)
    help        Show this help message

SERVICES:
    adaptive_feeds_worker  - RSS/Atom feed ingestion with entity linking
    sentiment_worker     - Sentiment analysis using THLLM model
    features_job         - Creates sentiment time-series features
    realtime_hub         - FastAPI server and dashboard

URLS:
    Dashboard: http://127.0.0.1:8000/dashboard
    API:      http://127.0.0.1:8000
    Health:   http://127.0.0.1:8000/health

ENVIRONMENT VARIABLES:
    REALTIME_ENABLED=true  - Enable RSS feed polling
    EVENT_DRIVEN_ENABLED=false - Event-driven ingestion (disabled)
    ADVANCED_MODE=true      - Advanced sentiment algorithms

EXAMPLES:
    $0 start                    # Start all services
    $0 status                   # Show service status
    $0 logs sentiment_worker    # Show sentiment worker logs
    $0 health                   # Check service health
    $0 stop                     # Stop all services

EOF
            ;;

        *)
            log_error "Unknown command: $action"
            echo
            echo "Use '$0 help' for usage information"
            exit 1
            ;;
    esac
}

# Script entry point
if [[ "${BASH_SOURCE[0]}" == "${0}" ]]; then
    main "$@"
fi