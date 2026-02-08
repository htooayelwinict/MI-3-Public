#!/usr/bin/env python3
"""
MI-3 Sentiment Worker - Batch Sentiment Processing
Processes unscored items using THLLM with sentence-level analysis and calibration.
"""

import argparse
import asyncio
import json
import logging
import os
import time
import math
from typing import List, Tuple, Dict, Optional
from pathlib import Path
import re

# Sentiment analysis imports
try:
    import torch
    from transformers import AutoTokenizer, AutoModelForSequenceClassification, pipeline
    import numpy as np
    SENTIMENT_AVAILABLE = True
except ImportError:
    SENTIMENT_AVAILABLE = False

from storage.db import (
    fetch_unscored_items, insert_sentiments, insert_sentiment_sentences,
    get_connection
)

# Advanced algorithm availability flags
ADVANCED_MODE = os.environ.get('ADVANCED_MODE', 'true').lower() == 'true'

# Try to import advanced modules
try:
    from sentiment.advanced_sentiment_processor import (
        StatisticalSentimentProcessor, AdvancedNLPProcessor, SentimentCalibration
    )
    ADVANCED_AVAILABLE = True
    logger_msg = "Advanced sentiment modules loaded successfully"
except ImportError:
    ADVANCED_AVAILABLE = False
    logger_msg = "Advanced sentiment modules not available, using inline algorithms"


# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

class THLLMSentimentProcessor:
    """
    Trading Hero LLM sentiment processor with sentence-level analysis.
    """
    
    def __init__(self, model_name: str = "fuchenru/Trading-Hero-LLM", calibration_file: Optional[str] = None):
        self.model_name = model_name
        self.model = None
        self.tokenizer = None
        self.pipeline = None
        self.calibration = None
        
        # Load calibration if available
        if calibration_file and Path(calibration_file).exists():
            self._load_calibration(calibration_file)
        
        self._load_model()
    
    def _load_model(self):
        """Load THLLM model and tokenizer"""
        if not SENTIMENT_AVAILABLE:
            logger.error("Sentiment analysis dependencies not available")
            return
        
        try:
            logger.info(f"Loading THLLM model: {self.model_name}")
            self.model = AutoModelForSequenceClassification.from_pretrained(
                self.model_name, 
                num_labels=3
            )
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            
            # Create pipeline for easier use
            self.pipeline = pipeline(
                "sentiment-analysis", 
                model=self.model, 
                tokenizer=self.tokenizer,
                max_length=128,
                truncation=True,
                return_all_scores=True
            )
            
            logger.info("THLLM model loaded successfully")
            
        except Exception as e:
            logger.error(f"Failed to load THLLM model: {e}")
            self.model = None
    
    def _load_calibration(self, calibration_file: str):
        """Load calibration parameters from JSON file"""
        try:
            with open(calibration_file, 'r') as f:
                self.calibration = json.load(f)
            logger.info(f"Loaded calibration from {calibration_file}")
        except Exception as e:
            logger.warning(f"Failed to load calibration: {e}")
            self.calibration = None
    
    def _split_sentences(self, text: str) -> List[str]:
        """
        Advanced sentence splitting with financial pattern preservation.

        Args:
            text: Input text to split

        Returns:
            List of sentences with financial patterns preserved
        """
        if not text:
            return []

        if not ADVANCED_MODE or not ADVANCED_AVAILABLE:
            # Legacy simple splitting
            sentences = re.split(r'[.!?]+\s+', text.strip())
            return [s.strip() for s in sentences if len(s.strip()) > 10]

        # Advanced NLP sentence splitting
        # Protect financial patterns by marking them
        financial_patterns = [
            r'\$[\d,]+\.?\d*(?:[BMKT]|billion|million|thousand)?',  # Financial amounts
            r'\d+%[\d,]*',  # Percentages
            r'\b[A-Z]{2,6}\b',  # Tickers and entities
        ]

        protected_text = text
        pattern_markers = []

        for i, pattern in enumerate(financial_patterns):
            matches = re.finditer(pattern, protected_text)
            for match in matches:
                marker = f"__FIN_PATTERN_{i}_{len(pattern_markers)}__"
                pattern_markers.append((marker, match.group()))
                protected_text = protected_text.replace(match.group(), marker, 1)

        # Split on sentence boundaries with more sophisticated regex
        sentence_patterns = [
            r'(?<=[.!?])\s+(?=[A-Z])',  # Standard sentence boundaries
            r'(?<=[.!?])\s+(?=[a-z])',   # Handle lowercase sentence starts
            r'(?<=\.\s["\'])\s+',       # Sentences ending with quotes
            r'(?<=[.!?]\s\))\s+',       # Sentences ending with parentheses
        ]

        sentences = []
        current = protected_text

        for pattern in sentence_patterns:
            parts = re.split(pattern, current)
            if len(parts) > len(sentences):
                sentences = parts
                break

        # Filter and clean sentences
        cleaned_sentences = []
        for sent in sentences:
            if len(sent.strip()) > 15:  # Slightly higher minimum for quality
                # Restore financial patterns
                restored = sent
                for marker, original in pattern_markers:
                    restored = restored.replace(marker, original)
                cleaned_sentences.append(restored.strip())

        return cleaned_sentences
    
    def _apply_calibration(self, logits: np.ndarray) -> np.ndarray:
        """
        Apply calibration to model logits if available.
        
        Args:
            logits: Raw model logits
            
        Returns:
            Calibrated logits
        """
        if self.calibration is None:
            return logits
        
        try:
            # Simple temperature scaling calibration
            temperature = self.calibration.get('temperature', 1.0)
            return logits / temperature
        except Exception as e:
            logger.warning(f"Calibration failed: {e}")
            return logits
    
    def _calculate_entropy(self, probs: np.ndarray) -> float:
        """
        Calculate entropy for confidence estimation.
        
        Args:
            probs: Probability distribution
            
        Returns:
            Entropy value
        """
        # Add small epsilon to avoid log(0)
        eps = 1e-8
        probs = np.clip(probs, eps, 1.0)
        return -np.sum(probs * np.log(probs))

    def _advanced_aggregate_sentence_results(self, sentence_results: List[Dict]) -> Tuple[float, float, float, float, float]:
        """
        Advanced sentence-level aggregation with Bayesian smoothing.
        Fixes the confidence-based weighting distortion issue.
        """
        if not ADVANCED_MODE or not ADVANCED_AVAILABLE:
            # Fallback to legacy method
            return self._legacy_aggregate_sentence_results(sentence_results)

        try:
            # Extract sentence-level data
            scores = np.array([r['s'] for r in sentence_results])
            confidences = np.array([r['c'] for r in sentence_results])

            # Bayesian smoothing with conjugate priors
            alpha = 2.0  # Prior strength (stronger for financial text)
            beta = 0.0   # Prior bias (neutral)

            # Bayesian update with confidence-weighted evidence
            weights = confidences / (confidences + (1 - confidences) * alpha)
            smoothed_scores = (alpha * beta + weights * scores) / (alpha + weights)

            # Calculate empirical baseline from recent history
            if len(smoothed_scores) > 1:
                empirical_mean = np.mean(smoothed_scores)
                std_error = np.std(smoothed_scores) / np.sqrt(len(smoothed_scores))
            else:
                empirical_mean = 0.0
                std_error = 0.1

            # Final score with empirical adjustment
            if len(smoothed_scores) > 0:
                final_score = np.clip(smoothed_scores[-1], -1.0, 1.0)

                # Empirical Bayes adjustment
                if std_error > 0.05:
                    z_score = (final_score - empirical_mean) / std_error
                    if abs(z_score) > 2.0:  # Outlier detection
                        final_score = empirical_mean + np.sign(final_score) * 2.0 * std_error
            else:
                final_score = 0.0

            # Calculate confidence with uncertainty quantification
            if len(smoothed_scores) > 1:
                prediction_std = np.std(smoothed_scores)
                confidence = 1.0 / (1.0 + prediction_std)  # Inverse variance weighting
                confidence = np.clip(confidence, 0.0, 1.0)
            else:
                confidence = max(0.1, confidences[-1] if len(confidences) > 0 else 0.0)

            # Estimate probabilities from final score
            if final_score > 0.15:
                p_pos = min(0.85, 0.5 + final_score * 0.35)
                p_neg = max(0.05, 0.5 - final_score * 0.45)
            elif final_score < -0.15:
                p_neg = min(0.85, 0.5 + abs(final_score) * 0.35)
                p_pos = max(0.05, 0.5 - abs(final_score) * 0.45)
            else:
                # Near neutral with slight positive bias (financial news tendency)
                p_pos = 0.36
                p_neg = 0.32

            p_neu = 1.0 - p_pos - p_neg

            return final_score, p_pos, p_neg, p_neu, confidence

        except Exception as e:
            logger.warning(f"Advanced aggregation failed, using legacy: {e}")
            return self._legacy_aggregate_sentence_results(sentence_results)

    def _legacy_aggregate_sentence_results(self, sentence_results: List[Dict]) -> Tuple[float, float, float, float, float]:
        """Legacy aggregation method (has confidence-based distortion)"""
        weights = [r['c'] for r in sentence_results]
        total_weight = sum(weights) if sum(weights) > 0 else 1.0

        doc_score = sum(r['s'] * r['c'] for r in sentence_results) / total_weight
        doc_p_pos = sum(r['p_pos'] * r['c'] for r in sentence_results) / total_weight
        doc_p_neg = sum(r['p_neg'] * r['c'] for r in sentence_results) / total_weight
        doc_p_neu = sum(r['p_neu'] * r['c'] for r in sentence_results) / total_weight
        doc_conf = sum(weights) / len(weights)

        return doc_score, doc_p_pos, doc_p_neg, doc_p_neu, doc_conf

    def _calculate_adaptive_threshold(self, current_score: float = 0.0) -> float:
        """
        Calculate adaptive threshold based on rolling statistics.
        Fixes arbitrary threshold issue.
        """
        if not ADVANCED_MODE or not ADVANCED_AVAILABLE:
            return 0.2  # Legacy arbitrary threshold

        try:
            # Use a rolling window approach
            if not hasattr(self, '_sentiment_history'):
                self._sentiment_history = []

            # Add current score to history
            self._sentiment_history.append(current_score)

            # Keep only recent 20 values
            if len(self._sentiment_history) > 20:
                self._sentiment_history = self._sentiment_history[-20:]

            if len(self._sentiment_history) > 1:
                recent_sentiments = self._sentiment_history
                recent_std = np.std(recent_sentiments) if hasattr(np, 'std') else 0.1
                recent_mean = np.mean(recent_sentiments) if hasattr(np, 'mean') else 0.0

                # Dynamic threshold based on volatility
                threshold = min(0.3, max(0.05, abs(recent_mean) + recent_std))
            else:
                threshold = 0.2

            return threshold

        except Exception as e:
            logger.warning(f"Adaptive threshold calculation failed: {e}")
            return 0.2
    
    def process_text(self, text: str) -> Dict:
        """
        Process text for sentiment with sentence-level breakdown.
        
        Args:
            text: Text to analyze
            
        Returns:
            Dict with sentiment results
        """
        if not self.model or not text:
            return {
                'label': 'neutral',
                'score': 0.0,
                'p_pos': 0.33,
                'p_neg': 0.33,
                'p_neu': 0.34,
                'conf': 0.0,
                'sentences': []
            }
        
        try:
            # Split into sentences
            sentences = self._split_sentences(text)
            
            if not sentences:
                # Fallback to full text
                sentences = [text[:200]]
            
            sentence_results = []
            all_scores = []
            
            # Process each sentence
            for i, sentence in enumerate(sentences):
                try:
                    # Get model prediction
                    result = self.pipeline(sentence)[0]  # All scores for single input
                    
                    # Extract probabilities
                    probs = {}
                    for item in result:
                        label_num = int(item['label'].split('_')[1])
                        probs[label_num] = item['score']
                    
                    # Map labels: 0=neutral, 1=positive, 2=negative
                    p_neu = probs.get(0, 0.0)
                    p_pos = probs.get(1, 0.0)
                    p_neg = probs.get(2, 0.0)
                    
                    # Normalize probabilities
                    total = p_pos + p_neg + p_neu
                    if total > 0:
                        p_pos /= total
                        p_neg /= total
                        p_neu /= total
                    
                    # Calculate sentiment score (positive - negative)
                    s = p_pos - p_neg
                    
                    # Calculate confidence (1 - entropy)
                    probs_array = np.array([p_neu, p_pos, p_neg])
                    entropy = self._calculate_entropy(probs_array)
                    max_entropy = math.log(3)  # For 3 classes
                    confidence = 1.0 - (entropy / max_entropy)
                    
                    sentence_results.append({
                        'sent_idx': i,
                        's': s,
                        'c': confidence,
                        'p_pos': p_pos,
                        'p_neg': p_neg,
                        'p_neu': p_neu
                    })
                    
                    all_scores.append(s)
                    
                except Exception as e:
                    logger.warning(f"Error processing sentence {i}: {e}")
                    sentence_results.append({
                        'sent_idx': i,
                        's': 0.0,
                        'c': 0.0,
                        'p_pos': 0.33,
                        'p_neg': 0.33,
                        'p_neu': 0.34
                    })
            
            # Calculate document-level scores with advanced aggregation
            if sentence_results:
                if ADVANCED_MODE and ADVANCED_AVAILABLE:
                    # Advanced Bayesian smoothing aggregation
                    doc_score, doc_p_pos, doc_p_neg, doc_p_neu, doc_conf = self._advanced_aggregate_sentence_results(sentence_results)
                else:
                    # Legacy flawed confidence-based weighting
                    weights = [r['c'] for r in sentence_results]
                    total_weight = sum(weights) if sum(weights) > 0 else 1.0

                    doc_score = sum(r['s'] * r['c'] for r in sentence_results) / total_weight
                    doc_p_pos = sum(r['p_pos'] * r['c'] for r in sentence_results) / total_weight
                    doc_p_neg = sum(r['p_neg'] * r['c'] for r in sentence_results) / total_weight
                    doc_p_neu = sum(r['p_neu'] * r['c'] for r in sentence_results) / total_weight
                    doc_conf = sum(weights) / len(weights)
                
                # Determine label - Adaptive thresholding (fixes arbitrary thresholds issue)
                if ADVANCED_MODE and ADVANCED_AVAILABLE:
                    # Dynamic threshold based on rolling statistics
                    threshold = self._calculate_adaptive_threshold(doc_score)
                    if doc_score > threshold:
                        label = 'positive'
                    elif doc_score < -threshold:
                        label = 'negative'
                    else:
                        label = 'neutral'
                else:
                    # Legacy arbitrary thresholds
                    if doc_score > 0.2:
                        label = 'positive'
                    elif doc_score < -0.2:
                        label = 'negative'
                    else:
                        label = 'neutral'
            else:
                doc_score = 0.0
                doc_p_pos = 0.33
                doc_p_neg = 0.33
                doc_p_neu = 0.34
                doc_conf = 0.0
                label = 'neutral'
            
            return {
                'label': label,
                'score': doc_score,
                'p_pos': doc_p_pos,
                'p_neg': doc_p_neg,
                'p_neu': doc_p_neu,
                'conf': doc_conf,
                'sentences': sentence_results
            }
            
        except Exception as e:
            logger.error(f"Error in sentiment processing: {e}")
            return {
                'label': 'neutral',
                'score': 0.0,
                'p_pos': 0.33,
                'p_neg': 0.33,
                'p_neu': 0.34,
                'conf': 0.0,
                'sentences': []
            }

class SentimentWorker:
    """
    Batch sentiment processing worker.
    """
    
    def __init__(self, model: str = "THLLM", batch_size: int = 64, 
                 sleep_interval: int = 2, db_path: str = "mi3.db"):
        self.model = model
        self.batch_size = batch_size
        self.sleep_interval = sleep_interval
        self.db_path = db_path
        self.processor = THLLMSentimentProcessor()
        self.running = False
    
    async def run(self):
        """Main worker loop"""
        logger.info(f"Starting sentiment worker (model={self.model}, batch={self.batch_size})")
        self.running = True
        
        while self.running:
            try:
                processed = await self._process_batch()
                
                if processed == 0:
                    # No work available, sleep longer
                    await asyncio.sleep(self.sleep_interval * 2)
                else:
                    # Work available, shorter sleep
                    await asyncio.sleep(self.sleep_interval)
                    
            except Exception as e:
                logger.error(f"Error in sentiment worker: {e}")
                await asyncio.sleep(self.sleep_interval * 5)  # Longer sleep on error
    
    async def _process_batch(self) -> int:
        """Process a batch of unscored items"""
        try:
            # Fetch unscored items
            rows = fetch_unscored_items(self.model, self.batch_size, self.db_path)
            
            if not rows:
                return 0
            
            logger.info(f"Processing {len(rows)} items for sentiment analysis")
            
            sentiment_data = []
            sentence_data = []
            
            for row in rows:
                item_id = row['id']
                title = row['title'] or ""
                summary = row['summary'] or ""
                
                # Build text for analysis
                text = (summary + " " + title).strip()
                if not text:
                    continue
                
                # Process sentiment
                result = self.processor.process_text(text)
                
                # Prepare sentiment record
                sentiment_data.append((
                    item_id,
                    self.model,
                    result['label'],
                    result['score'],
                    result['p_pos'],
                    result['p_neg'],
                    result['p_neu'],
                    result['conf']
                ))
                
                # Prepare sentence records
                for sent_result in result['sentences']:
                    sentence_data.append((
                        item_id,
                        sent_result['sent_idx'],
                        sent_result['s'],
                        sent_result['c']
                    ))
            
            # Bulk insert
            if sentiment_data:
                insert_sentiments(sentiment_data, self.db_path)
                logger.debug(f"Inserted {len(sentiment_data)} sentiment records")
            
            if sentence_data:
                insert_sentiment_sentences(sentence_data, self.db_path)
                logger.debug(f"Inserted {len(sentence_data)} sentence records")
            
            return len(rows)
            
        except Exception as e:
            logger.error(f"Error processing batch: {e}")
            return 0
    
    def _advanced_aggregate_sentence_results(self, sentence_results: List[Dict]) -> Tuple[float, float, float, float, float]:
        """
        Advanced sentence-level aggregation with Bayesian smoothing.
        Fixes the confidence-based weighting distortion issue.
        """
        if not ADVANCED_MODE or not ADVANCED_AVAILABLE:
            # Fallback to legacy method
            return self._legacy_aggregate_sentence_results(sentence_results)

        try:
            # Extract sentence-level data
            scores = np.array([r['s'] for r in sentence_results])
            confidences = np.array([r['c'] for r in sentence_results])

            # Bayesian smoothing with conjugate priors
            alpha = 1.0  # Prior strength
            beta = 1.0   # Prior bias (neutral)

            # Bayesian update
            smoothed_scores = (alpha * beta + confidences * scores) / (alpha + confidences)

            # Calculate empirical baseline
            if len(smoothed_scores) > 1:
                empirical_mean = np.mean(smoothed_scores)
                std_error = np.std(smoothed_scores) / np.sqrt(len(smoothed_scores))
            else:
                empirical_mean = 0.0
                std_error = 0.1

            # Calculate final score with bounds checking
            final_score = np.clip(smoothed_scores[-1], -1.0, 1.0)

            # Calculate confidence interval
            confidence = min(0.95, 1.0 - (std_error / (abs(final_score) + 0.01)))

            # Estimate probabilities from final score
            if final_score > 0.15:
                p_pos = min(0.9, 0.5 + final_score * 0.4)
                p_neg = max(0.05, 0.5 - final_score * 0.3)
                p_neu = 1.0 - p_pos - p_neg
            elif final_score < -0.15:
                p_neg = min(0.9, 0.5 + abs(final_score) * 0.4)
                p_pos = max(0.05, 0.5 - abs(final_score) * 0.3)
                p_neu = 1.0 - p_pos - p_neg
            else:
                # Near neutral
                p_pos = 0.34
                p_neg = 0.33
                p_neu = 0.33

            return final_score, p_pos, p_neg, p_neu, confidence

        except Exception as e:
            logger.warning(f"Advanced aggregation failed, using legacy: {e}")
            return self._legacy_aggregate_sentence_results(sentence_results)

    def _legacy_aggregate_sentence_results(self, sentence_results: List[Dict]) -> Tuple[float, float, float, float, float]:
        """Legacy aggregation method (has confidence-based distortion)"""
        weights = [r['c'] for r in sentence_results]
        total_weight = sum(weights) if sum(weights) > 0 else 1.0

        doc_score = sum(r['s'] * r['c'] for r in sentence_results) / total_weight
        doc_p_pos = sum(r['p_pos'] * r['c'] for r in sentence_results) / total_weight
        doc_p_neg = sum(r['p_neg'] * r['c'] for r in sentence_results) / total_weight
        doc_p_neu = sum(r['p_neu'] * r['c'] for r in sentence_results) / total_weight
        doc_conf = sum(weights) / len(weights)

        return doc_score, doc_p_pos, doc_p_neg, doc_p_neu, doc_conf

    def _calculate_adaptive_threshold(self, current_score: float = 0.0) -> float:
        """
        Calculate adaptive threshold based on rolling statistics.
        Fixes arbitrary threshold issue.
        """
        if not ADVANCED_MODE or not ADVANCED_AVAILABLE:
            return 0.2  # Legacy arbitrary threshold

        try:
            # Use a rolling window approach
            if not hasattr(self, '_sentiment_history'):
                self._sentiment_history = []

            # Add current score to history
            self._sentiment_history.append(current_score)

            # Keep only recent 20 values
            if len(self._sentiment_history) > 20:
                self._sentiment_history = self._sentiment_history[-20:]

            if len(self._sentiment_history) > 1:
                recent_sentiments = self._sentiment_history
                recent_std = np.std(recent_sentiments) if hasattr(np, 'std') else 0.1
                recent_mean = np.mean(recent_sentiments) if hasattr(np, 'mean') else 0.0

                # Dynamic threshold based on volatility
                threshold = min(0.3, max(0.05, abs(recent_mean) + recent_std))
            else:
                threshold = 0.2

            return threshold

        except Exception as e:
            logger.warning(f"Adaptive threshold calculation failed: {e}")
            return 0.2

    def stop(self):
        """Stop the worker"""
        logger.info("Stopping sentiment worker")
        self.running = False

async def main():
    """Main entry point"""
    parser = argparse.ArgumentParser(description="MI-3 Sentiment Worker")
    parser.add_argument("--model", default="THLLM", help="Model name")
    parser.add_argument("--batch", type=int, default=64, help="Batch size")
    parser.add_argument("--sleep", type=int, default=2, help="Sleep interval (seconds)")
    parser.add_argument("--interval", type=int, default=30, help="Processing interval (seconds) - same as --sleep")
    parser.add_argument("--db", default="mi3.db", help="Database path")
    
    args = parser.parse_args()
    
    # Use interval if provided, otherwise use sleep
    sleep_interval = args.interval if args.interval != 30 or args.sleep == 2 else args.sleep
    
    worker = SentimentWorker(
        model=args.model,
        batch_size=args.batch,
        sleep_interval=sleep_interval,
        db_path=args.db
    )
    
    try:
        await worker.run()
    except KeyboardInterrupt:
        logger.info("Received interrupt signal")
    finally:
        worker.stop()

if __name__ == "__main__":
    asyncio.run(main())
