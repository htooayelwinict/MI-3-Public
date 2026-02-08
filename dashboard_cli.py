#!/usr/bin/env python3
"""
MI-3 Trading Dashboard CLI
Command-line interface for viewing sentiment indicators like a trading dashboard
"""

import json
import time
import sys
from datetime import datetime
import requests

def print_header():
    """Print dashboard header"""
    print("\n" + "="*80)
    print("🚀 MI-3 HEDGE-FUND TRADING SENTIMENT DASHBOARD")
    print("="*80)
    print(f"⏰ Last Updated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("="*80)

def get_sentiment_emoji(sentiment_score):
    """Convert sentiment score to emoji indicator"""
    if sentiment_score > 0.2:
        return "🟢"  # Strong positive
    elif sentiment_score > 0.05:
        return "🟡"  # Weak positive  
    elif sentiment_score > -0.05:
        return "⚪"  # Neutral
    elif sentiment_score > -0.2:
        return "🟠"  # Weak negative
    else:
        return "🔴"  # Strong negative

def get_momentum_emoji(momentum_strength):
    """Convert momentum to emoji"""
    if momentum_strength > 0.1:
        return "⚡"  # High momentum
    elif momentum_strength > 0.05:
        return "📈"  # Medium momentum
    else:
        return "📊"  # Low momentum

def get_reversal_emoji(reversal_risk):
    """Convert reversal risk to emoji"""
    if reversal_risk > 0.7:
        return "🚨"  # High risk
    elif reversal_risk > 0.4:
        return "⚠️"   # Medium risk
    else:
        return "✅"  # Low risk

def display_target_dashboard(target, data):
    """Display dashboard for a single target"""
    sentiment = data.get('sentiment', 0.0)
    momentum = data.get('momentum_strength', 0.0)
    reversal = data.get('reversal_risk', 0.0)
    confidence = data.get('confidence', 0.0)
    count = data.get('count', 0)
    
    sent_emoji = get_sentiment_emoji(sentiment)
    momentum_emoji = get_momentum_emoji(momentum)
    reversal_emoji = get_reversal_emoji(reversal)
    
    print(f"{target:>6} │ {sent_emoji} {sentiment:+6.3f} │ {momentum_emoji} {momentum:6.3f} │ {reversal_emoji} {reversal:6.3f} │ {confidence:6.3f} │ {count:>5}")

def main():
    """Main dashboard loop"""
    api_base = "http://127.0.0.1:8000"
    
    while True:
        try:
            print_header()
            
            # Get all features
            response = requests.get(f"{api_base}/features/latest", timeout=5)
            
            if response.status_code == 200:
                all_features = response.json()
                
                if isinstance(all_features, dict) and all_features:
                    print("TARGET │ SENTIMENT │ MOMENTUM │ REVERSAL │   CONF   │ COUNT")
                    print("───────┼───────────┼──────────┼──────────┼──────────┼──────")
                    
                    # Sort targets for consistent display
                    targets = ['BTC', 'ETH', 'DXY', 'USD', 'EUR', 'JPY', 'GBP', 'SPX', 'GOLD', 'OIL', 'FED', 'TREASURY', 'INFLATION']
                    
                    for target in targets:
                        if target in all_features:
                            display_target_dashboard(target, all_features[target])
                    
                    # Show any additional targets not in the main list
                    for target in sorted(all_features.keys()):
                        if target not in targets:
                            display_target_dashboard(target, all_features[target])
                            
                else:
                    print("❌ No sentiment data available yet")
                    print("ℹ️  Waiting for RSS feeds → THLLM processing → Features calculation...")
            else:
                print(f"❌ API Error: {response.status_code}")
                print("ℹ️  Make sure MI-3 stack is running: ./scripts/run_realtime_stack.sh")
        
        except requests.exceptions.ConnectionError:
            print("❌ Connection failed - MI-3 stack not running")
            print("ℹ️  Start with: ./scripts/run_realtime_stack.sh")
            break
        except KeyboardInterrupt:
            print("\n👋 Dashboard closed")
            break
        except Exception as e:
            print(f"❌ Error: {e}")
        
        print("\n🔄 Refreshing in 15 seconds... (Ctrl+C to exit)")
        time.sleep(15)

if __name__ == "__main__":
    main()