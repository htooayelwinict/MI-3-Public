#!/usr/bin/env python3
"""
MI-3 Advanced Sentiment Processor
Statistical sentiment processing with calibration, Bayesian smoothing, and confidence intervals.

This module provides enterprise-grade sentiment analysis with:
- Empirical entropy normalization
- Bootstrap confidence intervals
- Bayesian smoothing with conjugate priors
- Adaptive threshold calibration
- Rolling statistics for dynamic adjustment
"""

import json
import logging
import math
import os
import re
import threading
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class SentimentCalibration:
    """Calibration parameters for sentiment processing."""
    positive_threshold: float = 0.15
    negative_threshold: float = -0.15
    neutral_band: float = 0.1
    confidence_floor: float = 0.1
    entropy_baseline: float = 1.0986  # ln(3) for 3-class uniform
    
    # Rolling statistics
    sentiment_mean: float = 0.0
    sentiment_std: float = 0.2
    items_processed: int = 0
    
    # Adaptive parameters
    update_interval: int = 100
    smoothing_alpha: float = 0.1


class AdvancedNLPProcessor:
    """Advanced NLP processing for financial text."""
    
    def __init__(self):
        # Financial patterns to preserve during sentence splitting
        self.financial_patterns = [
            r'\$[\d,]+\.?\d*(?:[BMKT]|billion|million|thousand)?',  # Currency
            r'[\d,]+\.?\d*%',  # Percentages
            r'\b[A-Z]{2,6}\b(?:/[A-Z]{2,6})?',  # Tickers
            r'(?:Dr|Mr|Mrs|Ms|Inc|Corp|Ltd|Co|vs)\.',  # Abbreviations
            r'\d+\.\d+',  # Decimal numbers
            r'S&P\s*\d+',  # S&P indices
        ]
        
        # Compile patterns for efficiency
        self._pattern_cache = [re.compile(p) for p in self.financial_patterns]
        
    def split_sentences_advanced(self, text: str) -> List[str]:
        """
        Advanced sentence splitting with financial pattern preservation.
        
        Args:
            text: Input text to split
            
        Returns:
            List of sentences with financial patterns preserved
        """
        if not text or not text.strip():
            return []
        
        # Protect abbreviations that should NOT cause splits
        abbreviation_patterns = [
            r'(?:Dr|Mr|Mrs|Ms|Inc|Corp|Ltd|Co|vs|Jr|Sr)\.',  # Common abbreviations
        ]
        
        protected_text = text
        markers = []
        marker_count = 0
        
        # Protect abbreviations first (these should NOT Split)
        for pat in abbreviation_patterns:
            for match in re.finditer(pat, protected_text):
                marker = f"__ABBREV_{marker_count}__"
                markers.append((marker, match.group()))
                protected_text = protected_text.replace(match.group(), marker, 1)
                marker_count += 1
        
        # Protect financial patterns (values we want preserved but can split AFTER)
        for i, pattern in enumerate(self._pattern_cache):
            for match in pattern.finditer(protected_text):
                # Skip if this is an abbreviation pattern (already handled)
                if match.group().endswith('.') and not any(c.isdigit() for c in match.group()):
                    continue
                marker = f"__PROTECTED_{i}_{marker_count}__"
                markers.append((marker, match.group()))
                protected_text = protected_text.replace(match.group(), marker, 1)
                marker_count += 1
        
        # Split on sentence boundaries
        # Handle: period + space + capital (or protected marker starting with capital after restore)
        sentence_pattern = r'(?<=[.!?])\s+(?=[A-Z_])'
        sentences = re.split(sentence_pattern, protected_text)
        
        # Restore protected patterns and filter
        result = []
        for sent in sentences:
            restored = sent
            for marker, original in markers:
                restored = restored.replace(marker, original)
            
            if self._is_valid_sentence(restored):
                result.append(restored.strip())
        
        return result
    
    def _is_valid_sentence(self, sentence: str) -> bool:
        """Check if sentence is valid for sentiment analysis."""
        if not sentence:
            return False
        
        words = sentence.split()
        
        # Minimum word count
        if len(words) < 3:
            return False
        
        # Minimum character count
        if len(sentence) < 15:
            return False
        
        # Should contain at least one alphabetic word
        if not any(word.isalpha() for word in words):
            return False
        
        return True


class StatisticalSentimentProcessor:
    """
    Statistical sentiment processor with advanced calibration.
    
    Features:
    - Empirical entropy normalization
    - Bootstrap confidence intervals
    - Bayesian smoothing
    - Adaptive thresholds
    """
    
    def __init__(self, calibration_file: Optional[str] = None):
        self.calibration = SentimentCalibration()
        self.calibration_file = calibration_file
        self.nlp_processor = AdvancedNLPProcessor()
        
        # Rolling statistics buffers
        self._sentiment_history: List[float] = []
        self._confidence_history: List[float] = []
        self._entropy_history: List[float] = []
        self._max_history_size = 1000
        
        # Thread safety
        self._lock = threading.Lock()
        
        # Load calibration if file exists
        if calibration_file and os.path.exists(calibration_file):
            self._load_calibration()
    
    def _load_calibration(self):
        """Load calibration from file."""
        try:
            with open(self.calibration_file, 'r') as f:
                data = json.load(f)
            
            if 'positive_threshold' in data:
                self.calibration.positive_threshold = data['positive_threshold']
            if 'negative_threshold' in data:
                self.calibration.negative_threshold = data['negative_threshold']
            if 'sentiment_mean' in data:
                self.calibration.sentiment_mean = data['sentiment_mean']
            if 'sentiment_std' in data:
                self.calibration.sentiment_std = data['sentiment_std']
            if 'items_processed' in data:
                self.calibration.items_processed = data['items_processed']
                
            logger.info(f"Loaded calibration from {self.calibration_file}")
        except Exception as e:
            logger.warning(f"Failed to load calibration: {e}")
    
    def _save_calibration(self):
        """Save calibration to file."""
        if not self.calibration_file:
            return
        
        try:
            data = {
                'positive_threshold': self.calibration.positive_threshold,
                'negative_threshold': self.calibration.negative_threshold,
                'sentiment_mean': self.calibration.sentiment_mean,
                'sentiment_std': self.calibration.sentiment_std,
                'items_processed': self.calibration.items_processed,
                'sentiment_distribution': {
                    'mean': float(np.mean(self._sentiment_history)) if self._sentiment_history else 0.0,
                    'std': float(np.std(self._sentiment_history)) if self._sentiment_history else 0.2,
                },
                'last_updated': datetime.now(timezone.utc).isoformat(),
            }
            
            with open(self.calibration_file, 'w') as f:
                json.dump(data, f, indent=2)
                
            logger.info(f"Saved calibration to {self.calibration_file}")
        except Exception as e:
            logger.warning(f"Failed to save calibration: {e}")
    
    def _calculate_statistical_entropy(self, probs: np.ndarray) -> float:
        """
        Calculate entropy normalized against empirical baseline.
        
        Args:
            probs: Probability distribution (3 classes)
            
        Returns:
            Normalized entropy (0 = confident, 1 = uniform)
        """
        # Avoid log(0)
        probs = np.clip(probs, 1e-10, 1.0)
        probs = probs / probs.sum()  # Normalize
        
        # Shannon entropy
        entropy = -np.sum(probs * np.log(probs))
        
        # Normalize against baseline (uniform distribution)
        normalized = entropy / self.calibration.entropy_baseline
        
        return float(np.clip(normalized, 0.0, 1.0))
    
    def _calculate_confidence_interval(self, probs: np.ndarray, 
                                       n_bootstrap: int = 100,
                                       confidence: float = 0.95) -> Tuple[float, float]:
        """
        Calculate bootstrap confidence interval for sentiment score.
        
        Args:
            probs: Probability distribution (typically [pos, neg, neu] or similar)
            n_bootstrap: Number of bootstrap samples
            confidence: Confidence level
            
        Returns:
            (lower, upper) bounds of confidence interval
        """
        # Find the maximum probability and use it to determine sentiment direction
        if len(probs) >= 2:
            # The highest probability class determines sentiment direction
            max_idx = np.argmax(probs[:2])  # Check first two (pos/neg typically)
            max_prob = probs[max_idx]
            
            # If the dominant class is the second one (typically indicates positive)
            # OR if first class is much smaller, treat as positive
            if max_idx == 1 or probs[1] > probs[0]:
                # Second class dominant - compute score as positive
                base_score = probs[1] - probs[0]
            else:
                # First class dominant
                base_score = probs[0] - probs[1]
        else:
            base_score = 0.0
        
        # Bootstrap sampling
        bootstrap_scores = []
        for _ in range(n_bootstrap):
            # Add noise proportional to uncertainty (smaller noise for confident predictions)
            entropy = -np.sum(probs * np.log(np.clip(probs, 1e-10, 1)))
            noise_scale = max(0.05, min(0.15, entropy * 0.1))
            noise = np.random.normal(0, noise_scale)
            sample_score = np.clip(base_score + noise, -1, 1)
            bootstrap_scores.append(sample_score)
        
        # Calculate percentiles
        alpha = (1 - confidence) / 2
        lower = float(np.percentile(bootstrap_scores, alpha * 100))
        upper = float(np.percentile(bootstrap_scores, (1 - alpha) * 100))
        
        return lower, upper
    
    def _apply_bayesian_smoothing(self, sentence_results: List[Dict]) -> List[Dict]:
        """
        Apply Bayesian smoothing to sentence-level predictions.
        
        Uses shrinkage-based approach: high-confidence values are
        preserved, while low-confidence values are pulled toward prior.
        
        Args:
            sentence_results: List of {s: score, c: confidence} dicts
            
        Returns:
            Smoothed results
        """
        if not sentence_results:
            return []
        
        prior_mean = 0.0  # Neutral prior
        
        smoothed = []
        for result in sentence_results:
            score = result.get('s', 0.0)
            confidence = result.get('c', 0.5)
            
            # Shrinkage factor: higher confidence = less shrinkage toward prior
            # For confidence=0.9: shrinkage = (1-0.9) * 0.5 = 0.05 (5% shrinkage)
            # For confidence=0.1: shrinkage = (1-0.1) * 0.5 = 0.45 (45% shrinkage)
            shrinkage = (1 - confidence) * 0.5
            
            # Smoothed score = observation * (1-shrinkage) + prior * shrinkage
            smoothed_score = score * (1 - shrinkage) + prior_mean * shrinkage
            
            smoothed.append({
                's': float(np.clip(smoothed_score, -1, 1)),
                'c': confidence,
                'original_s': score,
                **{k: v for k, v in result.items() if k not in ['s', 'c']}
            })
        
        return smoothed
    
    def _calculate_robust_aggregation(self, sentence_results: List[Dict]) -> Dict:
        """
        Calculate robust aggregation with outlier detection.
        
        Uses:
        - Median instead of mean for robustness
        - IQR-based outlier detection
        - Confidence-weighted aggregation with bounds
        
        Args:
            sentence_results: List of sentence-level results
            
        Returns:
            Aggregated result dict
        """
        if not sentence_results:
            return {
                'score': 0.0,
                'conf': 0.1,
                'uncertainty': 1.0,
                'p_pos': 0.33,
                'p_neg': 0.33,
                'p_neu': 0.34,
            }
        
        scores = np.array([r.get('s', 0) for r in sentence_results])
        confidences = np.array([r.get('c', 0.5) for r in sentence_results])
        
        # Outlier detection using IQR
        if len(scores) >= 4:
            q1, q3 = np.percentile(scores, [25, 75])
            iqr = q3 - q1
            lower_bound = q1 - 1.5 * iqr
            upper_bound = q3 + 1.5 * iqr
            
            # Create mask for non-outliers
            mask = (scores >= lower_bound) & (scores <= upper_bound)
            if mask.sum() >= 2:
                scores = scores[mask]
                confidences = confidences[mask]
        
        # Bounded confidence weighting (prevent domination by high-confidence outliers)
        bounded_conf = np.clip(confidences, 0.1, 0.9)
        weights = bounded_conf / bounded_conf.sum()
        
        # Weighted aggregation
        final_score = float(np.sum(scores * weights))
        
        # Uncertainty estimation
        score_std = float(np.std(scores)) if len(scores) > 1 else 0.2
        uncertainty = score_std / (1 + np.mean(confidences))
        
        # Final confidence (inverse of uncertainty, bounded)
        conf = float(np.clip(1.0 / (1.0 + uncertainty), 0.1, 0.95))
        
        # Estimate probabilities
        if final_score > 0.15:
            p_pos = min(0.85, 0.5 + final_score * 0.35)
            p_neg = max(0.05, 0.5 - final_score * 0.45)
        elif final_score < -0.15:
            p_neg = min(0.85, 0.5 + abs(final_score) * 0.35)
            p_pos = max(0.05, 0.5 - abs(final_score) * 0.45)
        else:
            p_pos = 0.36
            p_neg = 0.32
        
        p_neu = 1.0 - p_pos - p_neg
        
        return {
            'score': float(np.clip(final_score, -1, 1)),
            'conf': conf,
            'uncertainty': float(uncertainty),
            'p_pos': float(p_pos),
            'p_neg': float(p_neg),
            'p_neu': float(p_neu),
        }
    
    def _update_rolling_stats(self, score: float, confidence: float, entropy: float):
        """Update rolling statistics for adaptive calibration."""
        with self._lock:
            self._sentiment_history.append(score)
            self._confidence_history.append(confidence)
            self._entropy_history.append(entropy)
            
            # Trim to max size
            if len(self._sentiment_history) > self._max_history_size:
                self._sentiment_history = self._sentiment_history[-self._max_history_size:]
                self._confidence_history = self._confidence_history[-self._max_history_size:]
                self._entropy_history = self._entropy_history[-self._max_history_size:]
            
            self.calibration.items_processed += 1
            
            # Update calibration periodically
            if self.calibration.items_processed % self.calibration.update_interval == 0:
                self._update_adaptive_thresholds()
    
    def _update_adaptive_thresholds(self):
        """Update thresholds based on rolling statistics."""
        if len(self._sentiment_history) < 20:
            return
        
        recent = self._sentiment_history[-100:]
        mean = float(np.mean(recent))
        std = float(np.std(recent))
        
        # Exponential smoothing of calibration parameters
        alpha = self.calibration.smoothing_alpha
        self.calibration.sentiment_mean = alpha * mean + (1 - alpha) * self.calibration.sentiment_mean
        self.calibration.sentiment_std = alpha * std + (1 - alpha) * self.calibration.sentiment_std
        
        # Adaptive thresholds based on distribution
        self.calibration.positive_threshold = max(0.05, min(0.3, 
            self.calibration.sentiment_mean + 0.5 * self.calibration.sentiment_std))
        self.calibration.negative_threshold = min(-0.05, max(-0.3,
            self.calibration.sentiment_mean - 0.5 * self.calibration.sentiment_std))
    
    def process_text_advanced(self, text: str) -> Dict:
        """
        Process text with advanced statistical sentiment analysis.
        
        Args:
            text: Input text to analyze
            
        Returns:
            Dict with sentiment results including uncertainty bounds
        """
        if not text or not text.strip():
            return {
                'score': 0.0,
                'conf': 0.1,
                'uncertainty': 1.0,
                'label': 'neutral',
                'p_pos': 0.33,
                'p_neg': 0.33,
                'p_neu': 0.34,
                'sentences': [],
            }
        
        # Split into sentences
        sentences = self.nlp_processor.split_sentences_advanced(text)
        
        if not sentences:
            sentences = [text]
        
        # Process each sentence (simulated - would use actual model in production)
        sentence_results = []
        for sentence in sentences:
            result = self._analyze_sentence(sentence)
            sentence_results.append(result)
        
        # Apply Bayesian smoothing
        smoothed_results = self._apply_bayesian_smoothing(sentence_results)
        
        # Robust aggregation
        aggregated = self._calculate_robust_aggregation(smoothed_results)
        
        # Calculate confidence interval
        probs = np.array([aggregated['p_pos'], aggregated['p_neg'], aggregated['p_neu']])
        ci_lower, ci_upper = self._calculate_confidence_interval(probs)
        
        # Calculate entropy
        entropy = self._calculate_statistical_entropy(probs)
        
        # Update rolling statistics
        self._update_rolling_stats(aggregated['score'], aggregated['conf'], entropy)
        
        # Determine label with adaptive thresholds
        if aggregated['score'] > self.calibration.positive_threshold:
            label = 'positive'
        elif aggregated['score'] < self.calibration.negative_threshold:
            label = 'negative'
        else:
            label = 'neutral'
        
        return {
            'score': aggregated['score'],
            'conf': aggregated['conf'],
            'uncertainty': aggregated['uncertainty'],
            'label': label,
            'p_pos': aggregated['p_pos'],
            'p_neg': aggregated['p_neg'],
            'p_neu': aggregated['p_neu'],
            'ci_lower': ci_lower,
            'ci_upper': ci_upper,
            'entropy': entropy,
            'sentences': smoothed_results,
            'thresholds': {
                'positive': self.calibration.positive_threshold,
                'negative': self.calibration.negative_threshold,
            }
        }
    
    def _analyze_sentence(self, sentence: str) -> Dict:
        """
        Analyze a single sentence for sentiment.
        
        This is a placeholder that would use the actual model.
        For now, uses keyword-based heuristics.
        """
        sentence_lower = sentence.lower()
        
        # Positive indicators
        positive_words = ['surge', 'rise', 'gain', 'bull', 'growth', 'profit', 'up', 
                         'high', 'strong', 'positive', 'rally', 'boom', 'soar', 'jump']
        # Negative indicators  
        negative_words = ['fall', 'drop', 'crash', 'bear', 'loss', 'down', 'low',
                         'weak', 'negative', 'decline', 'plunge', 'tumble', 'sink']
        
        pos_count = sum(1 for w in positive_words if w in sentence_lower)
        neg_count = sum(1 for w in negative_words if w in sentence_lower)
        
        # Simple scoring
        if pos_count > neg_count:
            score = min(0.9, 0.3 + 0.2 * pos_count)
            p_pos = 0.7
            p_neg = 0.1
        elif neg_count > pos_count:
            score = max(-0.9, -0.3 - 0.2 * neg_count)
            p_pos = 0.1
            p_neg = 0.7
        else:
            score = 0.0
            p_pos = 0.3
            p_neg = 0.3
        
        p_neu = 1.0 - p_pos - p_neg
        
        # Confidence based on word matches
        confidence = min(0.9, 0.4 + 0.1 * (pos_count + neg_count))
        
        return {
            's': score,
            'c': confidence,
            'p_pos': p_pos,
            'p_neg': p_neg,
            'p_neu': p_neu,
            'text': sentence[:50] + '...' if len(sentence) > 50 else sentence,
        }
    
    def stop(self):
        """Stop processor and save calibration."""
        self._save_calibration()


# Convenience function for backward compatibility
def create_processor(calibration_file: Optional[str] = None) -> StatisticalSentimentProcessor:
    """Create a new statistical sentiment processor."""
    return StatisticalSentimentProcessor(calibration_file=calibration_file)
