#!/usr/bin/env python3
"""
MI-3 Features Job - Hedge-Fund Grade Sentiment Features
Computes weighted sentiment features with decay, quality, novelty, and confidence weighting.
"""

import argparse
import asyncio
import logging
import math
import os
import re
import time
from collections import defaultdict
from datetime import datetime, timezone, timedelta
from typing import Dict, List, Optional, Tuple
import statistics

# Advanced algorithm availability flags
ADVANCED_MODE = os.environ.get('ADVANCED_MODE', 'true').lower() == 'true'

# Statistical imports for advanced features
try:
    import numpy as np
    from scipy import stats
    from scipy.signal import savgol_filter
    STATISTICAL_AVAILABLE = True
except ImportError:
    STATISTICAL_AVAILABLE = False

# Try to import advanced features processor module
try:
    from jobs.advanced_features_processor import (
        AdvancedFeaturesProcessor as AdvancedFeaturesModule,
        AdvancedMomentumCalculator,
        FeatureConfig
    )
    ADVANCED_AVAILABLE = True
except ImportError:
    ADVANCED_AVAILABLE = False


from storage.db import get_connection, write_series_point

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

class StatisticalAggregator:
    """
    Statistical aggregation with multiple normalization methods.
    Fixes compounding weight bias and normalization issues.
    """

    def __init__(self):
        self.aggregation_methods = {
            'adaptive': self._adaptive_normalization,
            'softmax': self._softmax_normalization,
            'rank_based': self._rank_based_normalization,
            'z_score': self._z_score_normalization
        }
        self.default_method = 'adaptive'

    def normalize_weights(self, weights: Dict[str, float],
                         method: Optional[str] = None) -> Dict[str, float]:
        """
        Normalize weights using specified method with bounds checking.

        Args:
            weights: Dictionary of feature weights
            method: Normalization method to use

        Returns:
            Normalized weights dictionary
        """
        if not weights:
            return {}

        if not ADVANCED_MODE or not ADVANCED_AVAILABLE:
            # Legacy simple normalization (can cause weight explosion)
            total = sum(abs(w) for w in weights.values())
            if total > 0:
                return {k: abs(w) / total for k, w in weights.items()}
            return weights

        method = method or self.default_method

        try:
            if method in self.aggregation_methods:
                normalized = self.aggregation_methods[method](weights)
            else:
                logger.warning(f"Unknown aggregation method: {method}, using default")
                normalized = self.aggregation_methods[self.default_method](weights)

            # Apply bounds to prevent weight explosion
            max_weight = 0.4  # Maximum individual weight (40%)
            min_weight = 0.05  # Minimum weight (5%)

            bounded = {}
            for k, w in normalized.items():
                bounded[k] = max(min_weight, min(max_weight, w))

            # Renormalize after bounding
            total = sum(bounded.values())
            if total > 0:
                return {k: w / total for k, w in bounded.items()}

            return bounded

        except Exception as e:
            logger.warning(f"Weight normalization failed: {e}, using simple method")
            # Fallback to simple normalization
            total = sum(abs(w) for w in weights.values())
            if total > 0:
                return {k: abs(w) / total for k, w in weights.items()}
            return weights

    def _adaptive_normalization(self, weights: Dict[str, float]) -> Dict[str, float]:
        """Adaptive normalization based on weight distribution"""
        values = list(weights.values())
        if len(values) < 2:
            return {k: 1.0 for k in weights.keys()}

        median = statistics.median(values)
        mad = statistics.median([abs(v - median) for v in values])  # Median absolute deviation

        # Adaptive scaling using MAD (robust to outliers)
        if mad > 0:
            scale_factor = 1.0 / (1.0 + mad)
            return {k: 1.0 + (v - median) * scale_factor for k, v in weights.items()}
        else:
            # All weights are similar
            return {k: 1.0 for k in weights.keys()}

    def _softmax_normalization(self, weights: Dict[str, float], temperature: float = 1.0) -> Dict[str, float]:
        """Softmax normalization with temperature control"""
        if not STATISTICAL_AVAILABLE:
            # Fallback
            total = sum(abs(w) for w in weights.values())
            if total > 0:
                return {k: abs(w) / total for k, w in weights.items()}
            return weights

        values = np.array(list(weights.values()))
        # Apply temperature to control sharpness
        exp_values = np.exp(values / temperature)
        softmax_values = exp_values / np.sum(exp_values)

        return dict(zip(weights.keys(), softmax_values))

    def _rank_based_normalization(self, weights: Dict[str, float]) -> Dict[str, float]:
        """Rank-based normalization (robust to outliers)"""
        sorted_items = sorted(weights.items(), key=lambda x: x[1], reverse=True)
        n = len(sorted_items)

        if n == 0:
            return {}

        # Assign ranks with inverse weighting (higher rank = lower weight)
        ranks = {}
        for i, (key, _) in enumerate(sorted_items):
            ranks[key] = 1.0 / (i + 1)  # Inverse rank

        # Normalize ranks
        total = sum(ranks.values())
        if total > 0:
            return {k: v / total for k, v in ranks.items()}
        return ranks

    def _z_score_normalization(self, weights: Dict[str, float]) -> Dict[str, float]:
        """Z-score normalization with bounds"""
        values = list(weights.values())
        if len(values) < 2:
            return {k: 1.0 for k in weights.keys()}

        mean = statistics.mean(values)
        stdev = statistics.stdev(values) if len(values) > 1 else 0.0

        if stdev == 0:
            return {k: 1.0 for k in weights.keys()}

        # Calculate z-scores and convert to positive weights
        z_scores = [(v - mean) / stdev for v in values]
        # Shift to positive range and scale
        min_z = min(z_scores)
        max_z = max(z_scores)

        if max_z - min_z > 0:
            normalized = [(z - min_z) / (max_z - min_z) for z in z_scores]
        else:
            normalized = [0.5] * len(z_scores)

        return dict(zip(weights.keys(), normalized))

class AdvancedTimeDecay:
    """
    Advanced time decay with bounded multi-model approach.
    Fixes unstable exponential decay without bounds checking.
    """

    def __init__(self, tau_hours: float = 24.0, min_floor: float = 0.05):
        self.tau_hours = tau_hours
        self.min_floor = min_floor  # Minimum decay floor (5%)
        self.decay_models = {
            'exponential': self._exponential_decay,
            'power_law': self._power_law_decay,
            'linear': self._linear_decay,
            'hybrid': self._hybrid_decay
        }
        self.default_model = 'hybrid'

    def calculate_decay(self, age_hours: float, model: Optional[str] = None) -> float:
        """
        Calculate time decay with bounds checking.

        Args:
            age_hours: Age in hours
            model: Decay model to use

        Returns:
            Decay factor (0.0 to 1.0)
        """
        if not ADVANCED_MODE or not ADVANCED_AVAILABLE:
            # Legacy exponential decay (unstable)
            return math.exp(-age_hours / self.tau_hours)

        model = model or self.default_model

        try:
            if model in self.decay_models:
                decay = self.decay_models[model](age_hours)
            else:
                logger.warning(f"Unknown decay model: {model}, using default")
                decay = self.decay_models[self.default_model](age_hours)

            # Apply bounds
            return max(self.min_floor, min(1.0, decay))

        except Exception as e:
            logger.warning(f"Decay calculation failed: {e}, using simple exponential")
            # Fallback
            decay = math.exp(-age_hours / self.tau_hours)
            return max(self.min_floor, decay)

    def _exponential_decay(self, age_hours: float) -> float:
        """Bounded exponential decay"""
        return math.exp(-age_hours / self.tau_hours)

    def _power_law_decay(self, age_hours: float, exponent: float = 1.5) -> float:
        """Power law decay (slower initial decay)"""
        if age_hours <= 0:
            return 1.0
        return 1.0 / (1.0 + (age_hours / self.tau_hours) ** exponent)

    def _linear_decay(self, age_hours: float) -> float:
        """Linear decay with bounds"""
        if age_hours >= self.tau_hours:
            return self.min_floor
        return 1.0 - (age_hours / self.tau_hours) * (1.0 - self.min_floor)

    def _hybrid_decay(self, age_hours: float) -> float:
        """Hybrid decay combining multiple models"""
        if age_hours <= self.tau_hours / 4:
            # Use exponential for recent items
            exp_decay = self._exponential_decay(age_hours)
            power_decay = self._power_law_decay(age_hours)
            return 0.7 * exp_decay + 0.3 * power_decay
        else:
            # Use power law for older items
            power_decay = self._power_law_decay(age_hours)
            linear_decay = self._linear_decay(age_hours)
            return 0.6 * power_decay + 0.4 * linear_decay

class FeaturesProcessor:
    """
    Hedge-fund grade sentiment features processor.
    """
    
    def __init__(self,
                 half_life_min: float = 30.0,
                 decay_tau_min: float = 60.0,
                 default_quality: float = 0.8,
                 db_path: str = "mi3.db"):
        """
        Initialize features processor.

        Args:
            half_life_min: Half-life for EWMA in minutes
            decay_tau_min: Decay time constant in minutes
            default_quality: Default source quality
            db_path: Database path
        """
        self.half_life_min = half_life_min
        self.decay_tau_min = decay_tau_min
        self.default_quality = default_quality
        self.db_path = db_path

        # Initialize advanced algorithm components
        self.aggregator = StatisticalAggregator()
        self.time_decay = AdvancedTimeDecay(tau_hours=decay_tau_min / 60.0)
        
        # Time windows for features (minutes)
        self.windows = ['5m', '15m', '60m', '240m', '1440m']
        self.window_minutes_map = {
            '5m': 5,
            '15m': 15,
            '60m': 60,
            '1h': 60,   # alias support
            '240m': 240,
            '4h': 240,
            '1440m': 1440,
            '24h': 1440,
        }
        
        # Momentum analysis parameters
        self.momentum_lookback_periods = [3, 5, 10, 20]  # Number of periods to analyze
        self.reversal_threshold = 0.15  # Minimum momentum decay for reversal signal
        self.acceleration_threshold = 0.1  # Minimum acceleration change

        # Convert to seconds for calculations
        self.half_life_sec = half_life_min * 60
        self.base_decay_minutes = decay_tau_min

        # Keyword heuristics for price-action detection (soft weighting)
        self.price_keywords = {
            'price', 'prices', 'surge', 'slump', 'drops', 'rise', 'falls', 'selloff', 'sell-off',
            'gain', 'rally', 'plunge', 'spike', 'rebound', 'slips', 'support', 'resistance',
            '%', 'percent', 'record', 'high', 'low', 'volatility', 'liquidation', 'breakout', 'breakdown'
        }
        self.magnitude_pattern = re.compile(r"(\$\d+[\d\.,]*|\d+\.?\d*%)")

        # Source quality heuristics (values >1 boost, <1 soften influence)
        self.high_quality_sources = {
            'Bloomberg - Markets',
            'Financial Times - Markets',
            'Financial Times - Companies',
            'Yahoo Finance - Latest News',
            'MarketWatch - Top Stories'
        }
        self.aggregator_sources = {
            'Google News - Stock Market',
            'Google News - Bitcoin',
            'Google News - Business'
        }
        
        # Cache for rolling statistics (per target/window)
        self.rolling_stats = defaultdict(lambda: {
            'mean_30d': 0.0,
            'std_30d': 1.0,
            'history': []
        })
    
    def _calculate_time_decay(self, delta_seconds: float, tau_seconds: Optional[float] = None) -> float:
        """
        Calculate time-based decay weight with advanced algorithms.

        Args:
            delta_seconds: Time difference in seconds
            tau_seconds: Decay time constant override

        Returns:
            Decay weight [0, 1]
        """
        if not ADVANCED_MODE or not ADVANCED_AVAILABLE:
            # Legacy unstable exponential decay
            tau = tau_seconds if tau_seconds is not None else self.base_decay_minutes * 60
            if tau <= 0:
                return 1.0
            return math.exp(-delta_seconds / tau)

        # Advanced bounded time decay
        age_hours = delta_seconds / 3600.0
        return self.time_decay.calculate_decay(age_hours)

    def _normalize_title(self, title: str) -> str:
        if not title:
            return ""
        normalized = re.sub(r"\s+", " ", title.lower()).strip()
        normalized = re.sub(r"[^a-z0-9 %$]", "", normalized)
        return normalized

    def _price_signal_multiplier(self, title: str, summary: Optional[str]) -> float:
        text = f"{title or ''} {summary or ''}".lower()
        multiplier = 0.6  # base weight for ambiguous articles

        if any(keyword in text for keyword in self.price_keywords):
            multiplier += 0.3

        if self.magnitude_pattern.search(text):
            multiplier += 0.2

        # Cap within reasonable bounds
        return max(0.3, min(1.3, multiplier))

    def _source_quality_multiplier(self, source: Optional[str], price_multiplier: float) -> float:
        if not source:
            return 1.0
        if source in self.high_quality_sources:
            return 1.1
        if source in self.aggregator_sources and price_multiplier < 0.9:
            # Soften impact of general aggregators unless strong price signal is present
            return 0.7
        return 1.0
    
    def _calculate_novelty_weight(self, cluster_size: Optional[int]) -> float:
        """
        Calculate novelty weight based on cluster size.
        
        Args:
            cluster_size: Size of news cluster
            
        Returns:
            Novelty weight
        """
        if cluster_size is None or cluster_size <= 0:
            return 1.0
        return 1.0 / cluster_size
    
    def _get_items_for_window(self, target: str, window_end: datetime, window_minutes: int) -> List[Dict]:
        """
        Get items for a specific time window and target.
        
        Args:
            target: Financial target (BTC, DXY, etc.)
            window_end: End of time window
            window_minutes: Window size in minutes
            
        Returns:
            List of relevant items with all needed data
        """
        window_start = window_end - timedelta(minutes=window_minutes)
        
        with get_connection(self.db_path) as conn:
            cursor = conn.cursor()
            
            # Complex query to get all needed data
            cursor.execute("""
                SELECT 
                    i.id,
                    i.title,
                    i.published,
                    i.source,
                    i.summary,
                    el.score as relevance,
                    sent.score as sentiment_score,
                    sent.conf as confidence,
                    so.quality as source_quality,
                    c.size as cluster_size
                FROM items i
                JOIN entity_links el ON i.id = el.item_id
                LEFT JOIN sentiments sent ON i.id = sent.item_id AND sent.model = 'THLLM'
                LEFT JOIN sources so ON i.source_id = so.source_id
                LEFT JOIN item_cluster ic ON i.id = ic.item_id
                LEFT JOIN clusters c ON ic.cluster_id = c.cluster_id
                WHERE el.target = ?
                  AND i.published >= ?
                  AND i.published <= ?
                  AND sent.score IS NOT NULL
                ORDER BY i.published ASC
            """, (target, window_start.isoformat(), window_end.isoformat()))
            
            results = []
            for row in cursor.fetchall():
                results.append(dict(row))
            
            return results
    
    def _compute_weighted_sentiment(self, items: List[Dict], current_time: datetime, window_minutes: int) -> Dict:
        """
        Compute weighted sentiment features for items.
        
        Args:
            items: List of item dictionaries
            current_time: Current timestamp for decay calculation
            
        Returns:
            Dictionary with computed features
        """
        if not items:
            return {
                'S': 0.0,
                'breadth': 0.0,
                'disagree': 0.0,
                'count': 0,
                'total_weight': 0.0
            }
        
        weighted_scores = []
        weights = []
        sentiment_scores = []
        seen_titles = set()

        decay_minutes = min(self.base_decay_minutes, max(window_minutes // 2, 5))
        tau_seconds = decay_minutes * 60

        for item in items:
            title = item.get('title', '')
            summary = item.get('summary')
            source = item.get('source')

            normalized_title = self._normalize_title(title)
            if normalized_title in seen_titles:
                continue
            seen_titles.add(normalized_title)

            # Extract components
            relevance = item.get('relevance', 1.0)
            sentiment_score = item.get('sentiment_score', 0.0)
            confidence = item.get('confidence', 0.0)
            source_quality = item.get('source_quality', self.default_quality)
            cluster_size = item.get('cluster_size')
            published_str = item.get('published')
            
            # Parse timestamp
            try:
                published_dt = datetime.fromisoformat(published_str.replace('Z', '+00:00'))
                delta_seconds = (current_time - published_dt).total_seconds()
            except:
                delta_seconds = 0
            
            # Calculate component weights
            r_i = relevance if relevance is not None else 1.0
            d_i = self._calculate_time_decay(delta_seconds, tau_seconds)
            q_i = source_quality if source_quality is not None else self.default_quality
            n_i = self._calculate_novelty_weight(cluster_size)
            c_i = confidence if confidence is not None else 0.0
            price_multiplier = self._price_signal_multiplier(title, summary)
            source_multiplier = self._source_quality_multiplier(source, price_multiplier)

            if ADVANCED_MODE and ADVANCED_AVAILABLE:
                # Advanced weight normalization to prevent compounding bias
                raw_weights = {
                    'relevance': r_i,
                    'time_decay': d_i,
                    'quality': q_i,
                    'novelty': n_i,
                    'confidence': c_i,
                    'price_signal': price_multiplier,
                    'source_boost': source_multiplier
                }
                normalized_weights = self.aggregator.normalize_weights(raw_weights)

                # Calculate normalized combined weight
                weight = 1.0
                for component in raw_weights.keys():
                    weight *= normalized_weights[component]
            else:
                # Legacy compounding weights (causes weight explosion)
                weight = r_i * d_i * q_i * n_i * c_i * price_multiplier * source_multiplier
            
            if weight > 0:
                weighted_scores.append(sentiment_score * weight)
                weights.append(weight)
                sentiment_scores.append(sentiment_score)
        
        if not weights or sum(weights) == 0:
            return {
                'S': 0.0,
                'breadth': 0.0,
                'disagree': 0.0,
                'count': len(items),
                'total_weight': 0.0
            }
        
        # Weighted sentiment score
        total_weight = sum(weights)
        S = sum(weighted_scores) / total_weight
        
        # Breadth breakdown by sentiment class (for momentum analysis)
        positive_count = sum(1 for score in sentiment_scores if score > 0.2)
        neutral_count = sum(1 for score in sentiment_scores if -0.2 <= score <= 0.2)
        negative_count = sum(1 for score in sentiment_scores if score < -0.2)
        
        total_items = len(sentiment_scores) if sentiment_scores else 1
        breadth = positive_count / total_items  # Overall positive breadth
        pos_breadth = positive_count / total_items
        neu_breadth = neutral_count / total_items  
        neg_breadth = negative_count / total_items
        
        # Disagreement (standard deviation of sentiment scores)
        if len(sentiment_scores) > 1:
            disagree = statistics.stdev(sentiment_scores)
        else:
            disagree = 0.0
        
        return {
            'S': S,
            'breadth': breadth,
            'pos_breadth': pos_breadth,
            'neu_breadth': neu_breadth, 
            'neg_breadth': neg_breadth,
            'disagree': disagree,
            'count': len(items),
            'total_weight': total_weight
        }
    
    def _compute_momentum_features(self, target: str, window: str, current_time: datetime) -> Dict:
        """
        Compute hedge-fund grade momentum and trend reversal features.
        
        Args:
            target: Financial target (e.g., 'BTC', 'SPX')
            window: Time window (e.g., '5m', '15m')
            current_time: Current timestamp
            
        Returns:
            Dictionary with momentum features:
            - velocity: Rate of sentiment change
            - acceleration: Change in velocity (2nd derivative)
            - momentum_strength: Combined momentum indicator
            - reversal_risk: Early warning for trend reversals
            - pos_momentum, neu_momentum, neg_momentum: Per-class momentum
        """
        try:
            # Get historical sentiment data
            history = self._get_sentiment_history(target, window, current_time, periods=max(self.momentum_lookback_periods) + 1)
            
            if len(history) < 3:
                return self._empty_momentum_features()
            
            # Extract sentiment scores and timestamps
            timestamps = [datetime.fromisoformat(h['timestamp']) for h in history]
            sentiments = [h['sentiment'] for h in history]
            pos_breadths = [h.get('pos_breadth', 0) for h in history]
            neu_breadths = [h.get('neu_breadth', 0) for h in history] 
            neg_breadths = [h.get('neg_breadth', 0) for h in history]
            
            # Calculate velocity (1st derivative)
            velocities = []
            for i in range(1, len(sentiments)):
                dt = (timestamps[i] - timestamps[i-1]).total_seconds() / 60.0  # minutes
                if dt > 0:
                    velocity = (sentiments[i] - sentiments[i-1]) / dt
                    velocities.append(velocity)
            
            # Calculate acceleration (2nd derivative)
            accelerations = []
            for i in range(1, len(velocities)):
                dt = (timestamps[i+1] - timestamps[i]).total_seconds() / 60.0
                if dt > 0:
                    acceleration = (velocities[i] - velocities[i-1]) / dt
                    accelerations.append(acceleration)
            
            # Analyze momentum across different lookback periods
            momentum_signals = {}
            for period in self.momentum_lookback_periods:
                if len(sentiments) >= period:
                    momentum_signals[f'momentum_{period}p'] = self._analyze_momentum_period(
                        sentiments[-period:], pos_breadths[-period:], 
                        neu_breadths[-period:], neg_breadths[-period:]
                    )
            
            # Calculate current momentum strength and direction
            current_velocity = velocities[-1] if velocities else 0.0
            current_acceleration = accelerations[-1] if accelerations else 0.0
            
            # Momentum strength (combines velocity and acceleration)
            momentum_strength = abs(current_velocity) * (1 + abs(current_acceleration))
            
            # Detect trend reversal signals
            reversal_risk = self._detect_reversal_risk(
                sentiments, pos_breadths, neu_breadths, neg_breadths,
                velocities, accelerations
            )
            
            # Per-class momentum (positive, neutral, negative sentiment momentum)
            pos_momentum = self._calculate_class_momentum(pos_breadths)
            neu_momentum = self._calculate_class_momentum(neu_breadths)
            neg_momentum = self._calculate_class_momentum(neg_breadths)
            
            return {
                'velocity': current_velocity,
                'acceleration': current_acceleration,
                'momentum_strength': momentum_strength,
                'reversal_risk': reversal_risk,
                'pos_momentum': pos_momentum,
                'neu_momentum': neu_momentum,
                'neg_momentum': neg_momentum,
                **momentum_signals
            }
            
        except Exception as e:
            logger.error(f"Error computing momentum features for {target}/{window}: {e}")
            return self._empty_momentum_features()
    
    def _get_sentiment_history(self, target: str, window: str, current_time: datetime, periods: int) -> List[Dict]:
        """Get historical sentiment data for momentum analysis."""
        try:
            with get_connection(self.db_path) as conn:
                cursor = conn.cursor()
                cursor.execute("""
                    SELECT ts_bucket as timestamp, S as sentiment, pos_breadth, neu_breadth, neg_breadth
                    FROM sentiment_series
                    WHERE target = ? AND window = ?
                    ORDER BY ts_bucket DESC
                    LIMIT ?
                """, (target, window, periods))
                
                results = []
                for row in cursor.fetchall():
                    results.append(dict(row))
                
                return list(reversed(results))  # Chronological order
                
        except Exception as e:
            logger.error(f"Error getting sentiment history: {e}")
            return []
    
    def _analyze_momentum_period(self, sentiments: List[float], pos_breadths: List[float], 
                                neu_breadths: List[float], neg_breadths: List[float]) -> Dict:
        """
        Analyze momentum characteristics over a specific period.
        
        This is the core intelligence for detecting momentum shifts like:
        - Bitcoin positive for 5 days straight, but momentum weakening
        - Neutral/negative growing while positive decreases
        """
        if len(sentiments) < 2:
            return {'trend': 'insufficient_data', 'strength': 0.0, 'consistency': 0.0}
        
        # Trend direction and strength
        start_sentiment = sentiments[0]
        end_sentiment = sentiments[-1]
        trend_direction = 1 if end_sentiment > start_sentiment else -1 if end_sentiment < start_sentiment else 0
        
        # Calculate trend consistency (how monotonic is the trend)
        direction_changes = 0
        for i in range(1, len(sentiments)):
            if (sentiments[i] - sentiments[i-1]) * trend_direction < 0:
                direction_changes += 1
        
        consistency = 1.0 - (direction_changes / max(1, len(sentiments) - 1))
        
        # Momentum strength based on rate of change
        total_change = abs(end_sentiment - start_sentiment)
        periods = len(sentiments) - 1
        momentum_strength = total_change / max(1, periods)
        
        # Analyze cross-sentiment dynamics (the key insight you mentioned)
        pos_trend = pos_breadths[-1] - pos_breadths[0] if len(pos_breadths) >= 2 else 0
        neu_trend = neu_breadths[-1] - neu_breadths[0] if len(neu_breadths) >= 2 else 0  
        neg_trend = neg_breadths[-1] - neg_breadths[0] if len(neg_breadths) >= 2 else 0
        
        # Detect "positive weakening" pattern (your Bitcoin example)
        positive_weakening = (
            pos_trend < -0.1 and  # Positive sentiment declining
            (neu_trend > 0.05 or neg_trend > 0.05) and  # Neutral/negative growing
            end_sentiment > 0  # Still overall positive
        )
        
        # Detect "negative momentum building" 
        negative_building = neg_trend > 0.1 and neu_trend > 0.05
        
        return {
            'trend_direction': trend_direction,
            'trend_strength': momentum_strength,
            'consistency': consistency,
            'pos_trend': pos_trend,
            'neu_trend': neu_trend,
            'neg_trend': neg_trend,
            'positive_weakening': positive_weakening,
            'negative_building': negative_building
        }
    
    def _detect_reversal_risk(self, sentiments: List[float], pos_breadths: List[float],
                             neu_breadths: List[float], neg_breadths: List[float],
                             velocities: List[float], accelerations: List[float]) -> float:
        """
        Detect early warning signs of trend reversal using hedge-fund techniques.
        
        Returns reversal risk score 0-1 where 1 is high reversal probability.
        """
        if len(sentiments) < 5:
            return 0.0
        
        risk_factors = []
        
        # 1. Momentum decay: velocity decreasing while trend continues
        if len(velocities) >= 3:
            recent_velocities = velocities[-3:]
            if all(v > 0 for v in recent_velocities):  # Positive trend
                if recent_velocities[-1] < recent_velocities[0] * 0.7:  # 30% velocity drop
                    risk_factors.append(0.3)
            elif all(v < 0 for v in recent_velocities):  # Negative trend  
                if recent_velocities[-1] > recent_velocities[0] * 0.7:  # Negative velocity weakening
                    risk_factors.append(0.3)
        
        # 2. Acceleration reversal
        if len(accelerations) >= 2:
            if accelerations[-1] * accelerations[-2] < 0:  # Sign change in acceleration
                risk_factors.append(0.2)
        
        # 3. Cross-sentiment divergence (your key insight)
        if len(pos_breadths) >= 3 and len(neg_breadths) >= 3:
            pos_recent = pos_breadths[-3:]
            neg_recent = neg_breadths[-3:]
            
            # Positive sentiment declining while negative growing
            if (pos_recent[-1] < pos_recent[0] and 
                neg_recent[-1] > neg_recent[0] and
                abs(neg_recent[-1] - neg_recent[0]) > 0.1):
                risk_factors.append(0.4)
        
        # 4. Volatility spike (disagreement increasing)
        if len(sentiments) >= 5:
            recent_std = statistics.stdev(sentiments[-3:])
            historical_std = statistics.stdev(sentiments[-5:-2])
            if recent_std > historical_std * 1.5:
                risk_factors.append(0.2)
        
        # Combine risk factors (not simply additive)
        total_risk = min(1.0, sum(risk_factors))
        return total_risk
    
    def _calculate_class_momentum(self, breadths: List[float]) -> float:
        """Calculate momentum for a specific sentiment class (pos/neu/neg)."""
        if len(breadths) < 2:
            return 0.0
        
        # Simple momentum as rate of change
        return breadths[-1] - breadths[0]
    
    def _empty_momentum_features(self) -> Dict:
        """Return empty momentum features dict."""
        return {
            'velocity': 0.0,
            'acceleration': 0.0, 
            'momentum_strength': 0.0,
            'reversal_risk': 0.0,
            'pos_momentum': 0.0,
            'neu_momentum': 0.0,
            'neg_momentum': 0.0
        }
    
    def _calculate_z_score(self, current_value: float, target: str, window: str) -> Optional[float]:
        """
        Calculate Z-score against historical mean/std.
        
        Args:
            current_value: Current sentiment value
            target: Financial target
            window: Time window
            
        Returns:
            Z-score or None if insufficient history
        """
        key = f"{target}_{window}"
        stats = self.rolling_stats[key]
        
        if stats['std_30d'] == 0:
            return None
        
        return (current_value - stats['mean_30d']) / stats['std_30d']
    
    def _update_rolling_stats(self, target: str, window: str, value: float):
        """
        Update rolling statistics for Z-score calculation.
        
        Args:
            target: Financial target
            window: Time window
            value: New value to add to history
        """
        key = f"{target}_{window}"
        stats = self.rolling_stats[key]
        
        # Add new value to history
        stats['history'].append(value)
        
        # Keep only last 30 days worth (assuming 1 point per minute worst case)
        max_history = 30 * 24 * 60
        if len(stats['history']) > max_history:
            stats['history'] = stats['history'][-max_history:]
        
        # Update mean and std if we have enough data
        if len(stats['history']) >= 10:
            stats['mean_30d'] = statistics.mean(stats['history'])
            if len(stats['history']) > 1:
                stats['std_30d'] = statistics.stdev(stats['history'])
            else:
                stats['std_30d'] = 1.0
    
    def _get_previous_sentiment(self, target: str, window: str, minutes_back: int) -> Optional[float]:
        """
        Get sentiment value from minutes_back ago for dS calculation.
        
        Args:
            target: Financial target
            window: Time window
            minutes_back: How many minutes back to look
            
        Returns:
            Previous sentiment value or None
        """
        try:
            minutes = max(minutes_back, 15)
            cutoff_time = datetime.now(timezone.utc) - timedelta(minutes=minutes)
            
            with get_connection(self.db_path) as conn:
                cursor = conn.cursor()
                cursor.execute("""
                    SELECT S FROM sentiment_series
                    WHERE target = ? AND window = ? AND ts_bucket <= ?
                    ORDER BY ts_bucket DESC
                    LIMIT 1
                """, (target, window, cutoff_time.isoformat()))
                
                result = cursor.fetchone()
                return result['S'] if result else None
                
        except Exception as e:
            logger.warning(f"Error getting previous sentiment: {e}")
            return None
    
    async def process_minute(self, current_time: Optional[datetime] = None):
        """
        Process features for current minute across all targets and windows.
        
        Args:
            current_time: Override current time (for testing)
        """
        if current_time is None:
            current_time = datetime.now(timezone.utc)
        
        # Round to minute bucket
        minute_bucket = current_time.replace(second=0, microsecond=0)
        
        # Get all targets that have entity links
        targets = self._get_active_targets()
        
        logger.info(f"Processing features for {len(targets)} targets at {minute_bucket}")
        
        for target in targets:
            for window in self.windows:
                try:
                    await self._process_target_window(target, window, minute_bucket)
                except Exception as e:
                    logger.error(f"Error processing {target}/{window}: {e}")
    
    def _get_active_targets(self) -> List[str]:
        """Get list of targets that have recent entity links."""
        try:
            with get_connection(self.db_path) as conn:
                cursor = conn.cursor()
                cursor.execute("""
                    SELECT DISTINCT el.target
                    FROM entity_links el
                    JOIN items i ON el.item_id = i.id
                    WHERE i.published >= datetime('now', '-1 day')
                """)
                
                return [row['target'] for row in cursor.fetchall()]
        except Exception as e:
            logger.error(f"Error getting active targets: {e}")
            return []
    
    async def _process_target_window(self, target: str, window: str, current_time: datetime):
        """
        Process features for a specific target and window.
        
        Args:
            target: Financial target
            window: Time window (5m, 15m, 1h)
            current_time: Current timestamp
        """
        # Convert window to minutes with sensible fallback
        window_minutes = self.window_minutes_map.get(window, 15)

        # Get relevant items
        items = self._get_items_for_window(target, current_time, window_minutes)

        # Compute weighted features
        features = self._compute_weighted_sentiment(items, current_time, window_minutes)
        
        if features['count'] == 0:
            logger.debug(f"No items for {target}/{window}")
            return
        
        # Calculate Z-score
        S = features['S']
        Z = self._calculate_z_score(S, target, window)
        
        # Calculate change in sentiment (dS)
        prev_S = self._get_previous_sentiment(target, window, window_minutes)
        dS = S - prev_S if prev_S is not None else None
        
        # Compute hedge-fund grade momentum features  
        momentum_features = self._compute_momentum_features(target, window, current_time)
        
        # Add current breadth breakdown to momentum features for database storage
        momentum_features['pos_breadth'] = features.get('pos_breadth', 0.0)
        momentum_features['neu_breadth'] = features.get('neu_breadth', 0.0)
        momentum_features['neg_breadth'] = features.get('neg_breadth', 0.0)
        
        # Update rolling statistics
        self._update_rolling_stats(target, window, S)
        
        # Write to database
        write_series_point(
            ts_bucket=current_time.isoformat(),
            target=target,
            window=window,
            S=S,
            Z=Z,
            dS=dS,
            breadth=features['breadth'],
            disagree=features['disagree'],
            count=features['count'],
            momentum_features=momentum_features,
            db_path=self.db_path
        )
        
        logger.debug(f"Wrote features for {target}/{window}: S={S:.3f}, Z={Z}, count={features['count']}, reversal_risk={momentum_features.get('reversal_risk', 0):.3f}")

class FeaturesJob:
    """
    Job runner for features processing.
    """
    
    def __init__(self, **kwargs):
        self.processor = FeaturesProcessor(**kwargs)
        self.running = False
    
    async def run_continuous(self, interval_seconds: int = 60):
        """
        Run continuous features processing.
        
        Args:
            interval_seconds: Processing interval
        """
        logger.info(f"Starting continuous features processing (interval={interval_seconds}s)")
        self.running = True
        
        while self.running:
            try:
                start_time = time.time()
                await self.processor.process_minute()
                
                # Calculate sleep time to align with intervals
                elapsed = time.time() - start_time
                sleep_time = max(0, interval_seconds - elapsed)
                
                if sleep_time > 0:
                    await asyncio.sleep(sleep_time)
                    
            except Exception as e:
                logger.error(f"Error in features processing: {e}")
                await asyncio.sleep(interval_seconds)
    
    async def run_once(self):
        """Run features processing once."""
        await self.processor.process_minute()
    
    def stop(self):
        """Stop continuous processing."""
        logger.info("Stopping features job")
        self.running = False

async def main():
    """Main entry point"""
    parser = argparse.ArgumentParser(description="MI-3 Features Job")
    parser.add_argument("--half-life", type=float, default=30.0, help="Half-life in minutes")
    parser.add_argument("--decay-tau", type=float, default=60.0, help="Decay tau in minutes")
    parser.add_argument("--quality", type=float, default=0.8, help="Default source quality")
    parser.add_argument("--db", default="mi3.db", help="Database path")
    parser.add_argument("--interval", type=int, default=60, help="Processing interval in seconds")
    parser.add_argument("--once", action="store_true", help="Run once instead of continuous")
    
    args = parser.parse_args()
    
    # Override from environment
    half_life = float(os.getenv('FEATURES_HALF_LIFE_MIN', args.half_life))
    decay_tau = float(os.getenv('FEATURES_DECAY_TAU_MIN', args.decay_tau))
    quality = float(os.getenv('FEATURES_DEFAULT_QUALITY', args.quality))
    
    job = FeaturesJob(
        half_life_min=half_life,
        decay_tau_min=decay_tau,
        default_quality=quality,
        db_path=args.db
    )
    
    try:
        if args.once:
            await job.run_once()
        else:
            await job.run_continuous(args.interval)
    except KeyboardInterrupt:
        logger.info("Received interrupt signal")
    finally:
        job.stop()

if __name__ == "__main__":
    asyncio.run(main())
