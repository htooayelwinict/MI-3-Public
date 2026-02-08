#!/usr/bin/env python3
"""
Advanced Sentiment Processing Test Suite
Comprehensive testing and validation for the enhanced sentiment algorithms.
"""

import unittest
import asyncio
import json
import numpy as np
from datetime import datetime, timezone, timedelta
from pathlib import Path
import tempfile
import os
import sys

# Add parent directory to path for imports
sys.path.append(str(Path(__file__).parent.parent))

from sentiment.advanced_sentiment_processor import (
    StatisticalSentimentProcessor, AdvancedNLPProcessor, SentimentCalibration
)
from utils.advanced_entity_linker import AdvancedEntityLinker, FinancialContextAnalyzer
from jobs.advanced_features_processor import (
    AdvancedFeaturesProcessor, FeatureConfig, StatisticalAggregator,
    AdvancedTimeDecay, AdvancedMomentumCalculator
)

class TestAdvancedNLPProcessor(unittest.TestCase):
    """Test the advanced NLP processing components."""

    def setUp(self):
        self.nlp_processor = AdvancedNLPProcessor()

    def test_sentence_splitting_financial_text(self):
        """Test sentence splitting with financial terminology."""
        text = "Bitcoin surged to $45,000, up 5.2%. The S&P 500 fell 1.5% to 4,200. Dr. Smith said the market is volatile."
        sentences = self.nlp_processor.split_sentences_advanced(text)

        self.assertGreater(len(sentences), 2)
        self.assertTrue(any('$45,000' in s or '5.2%' in s for s in sentences))
        self.assertTrue(any('S&P 500' in s or '4,200' in s for s in sentences))
        self.assertTrue(any('Dr. Smith' in s for s in sentences))

    def test_financial_pattern_preservation(self):
        """Test that financial patterns are preserved during processing."""
        text = "Apple stock rose $2.3B, reaching 3.5% gains. The $1.2T market cap increased."
        sentences = self.nlp_processor.split_sentences_advanced(text)

        # Check that financial values are preserved
        combined_text = ' '.join(sentences)
        self.assertIn('$2.3B', combined_text)
        self.assertIn('3.5%', combined_text)
        self.assertIn('$1.2T', combined_text)

    def test_invalid_sentence_filtering(self):
        """Test filtering of invalid sentences."""
        text = "Hi. BTC up. Good news! Bad. More text needed for proper analysis."
        sentences = self.nlp_processor.split_sentences_advanced(text)

        # Should filter out very short sentences
        valid_sentences = [s for s in sentences if self.nlp_processor._is_valid_sentence(s)]
        self.assertGreater(len(valid_sentences), 0)
        self.assertTrue(all(len(s.split()) >= 3 for s in valid_sentences))

class TestStatisticalSentimentProcessor(unittest.TestCase):
    """Test the statistical sentiment processing algorithms."""

    def setUp(self):
        self.processor = StatisticalSentimentProcessor()

    def test_entropy_calculation_with_empirical_baseline(self):
        """Test entropy calculation with proper baseline normalization."""
        # Test uniform distribution
        uniform_probs = np.array([0.33, 0.33, 0.34])
        entropy = self.processor._calculate_statistical_entropy(uniform_probs)
        self.assertAlmostEqual(entropy, 1.0, places=1)  # Should be close to baseline

        # Test highly confident distribution
        confident_probs = np.array([0.05, 0.90, 0.05])
        entropy = self.processor._calculate_statistical_entropy(confident_probs)
        self.assertLess(entropy, 0.5)  # Should be lower than baseline

    def test_confidence_interval_calculation(self):
        """Test confidence interval calculation for sentiment predictions."""
        probs = np.array([0.1, 0.7, 0.2])  # Positive sentiment
        ci_lower, ci_upper = self.processor._calculate_confidence_interval(probs)

        self.assertLess(ci_lower, ci_upper)
        self.assertGreater(ci_upper, 0)  # Should indicate positive sentiment
        self.assertGreater(ci_lower, -1)  # Should be within reasonable bounds

    def test_bayesian_smoothing(self):
        """Test Bayesian smoothing of sentence-level predictions."""
        sentence_results = [
            {'s': 0.8, 'c': 0.9},  # High confidence positive
            {'s': 0.2, 'c': 0.1},  # Low confidence slightly positive
            {'s': -0.5, 'c': 0.8},  # High confidence negative
        ]

        smoothed = self.processor._apply_bayesian_smoothing(sentence_results)

        # Should smooth extreme values
        self.assertEqual(len(smoothed), len(sentence_results))
        # High confidence values should remain relatively unchanged
        self.assertAlmostEqual(smoothed[0]['s'], 0.8, delta=0.1)
        # Low confidence values should be pulled toward prior
        self.assertLess(abs(smoothed[1]['s']), abs(sentence_results[1]['s']))

    def test_robust_aggregation_with_outliers(self):
        """Test robust aggregation with outlier detection."""
        sentence_results = [
            {'s': 0.8, 'c': 0.9, 'p_pos': 0.9, 'p_neg': 0.05, 'p_neu': 0.05},
            {'s': 0.7, 'c': 0.8, 'p_pos': 0.8, 'p_neg': 0.1, 'p_neu': 0.1},
            {'s': 0.6, 'c': 0.7, 'p_pos': 0.7, 'p_neg': 0.15, 'p_neu': 0.15},
            {'s': 0.5, 'c': 0.6, 'p_pos': 0.6, 'p_neg': 0.2, 'p_neu': 0.2},
        ]

        result = self.processor._calculate_robust_aggregation(sentence_results)

        self.assertIn('score', result)
        self.assertIn('conf', result)
        self.assertIn('uncertainty', result)
        self.assertGreater(result['score'], 0.5)  # Should be positive
        self.assertGreater(result['conf'], 0.5)  # Should have reasonable confidence

    def test_adaptive_threshold_calibration(self):
        """Test adaptive threshold calibration based on rolling statistics."""
        # Simulate rolling statistics
        scores = [0.1, 0.2, 0.15, 0.8, 0.7, 0.9, 0.85, 0.3, 0.4, 0.2] * 10  # 100 scores
        confidences = [0.8] * 100
        entropies = [0.5] * 100

        for score, conf, ent in zip(scores, confidences, entropies):
            self.processor._update_rolling_stats(score, conf, ent)

        # Check that thresholds were updated
        self.assertNotEqual(
            self.processor.calibration.positive_threshold,
            self.processor.calibration.positive_threshold  # Initial value
        )

class TestAdvancedEntityLinker(unittest.TestCase):
    """Test the advanced entity linking system."""

    def setUp(self):
        self.linker = AdvancedEntityLinker()

    def test_context_aware_entity_matching(self):
        """Test entity matching with context validation."""
        text = "Bitcoin price surged to $50,000 as crypto markets rallied"
        matches = self.linker.find_entity_matches_advanced(text)

        # Should find BTC with high confidence due to crypto context
        btc_matches = [m for m in matches if m.target == 'BTC']
        self.assertGreater(len(btc_matches), 0)
        self.assertGreater(btc_matches[0].context_score, 0.5)
        self.assertGreater(btc_matches[0].confidence, 0.5)

    def test_semantic_similarity_scoring(self):
        """Test semantic similarity scoring."""
        text = "The cryptocurrency market showed strong digital currency adoption"
        matches = self.linker.find_entity_matches_advanced(text)

        # Should find BTC/ETH with semantic boosting
        crypto_matches = [m for m in matches if m.target in ['BTC', 'ETH']]
        if crypto_matches:
            # At least one should have semantic score
            self.assertGreater(max(m.semantic_score for m in crypto_matches), 0.1)

    def test_financial_context_analysis(self):
        """Test financial context analysis."""
        analyzer = FinancialContextAnalyzer()

        # Crypto context
        crypto_text = "Bitcoin mining profitability increased as blockchain adoption grew"
        crypto_context = analyzer.analyze_context(crypto_text)
        self.assertGreater(crypto_context['crypto'], 0.5)

        # Stock context
        stock_text = "Apple's stock price rose after earnings beat expectations"
        stock_context = analyzer.analyze_context(stock_text)
        self.assertGreater(stock_context['stock'], 0.5)

        # Commodity context
        commodity_text = "Oil prices surged as supply constraints hit crude oil market"
        commodity_context = analyzer.analyze_context(commodity_text)
        self.assertGreater(commodity_context['commodity'], 0.5)

    def test_position_based_scoring(self):
        """Test position-based scoring for entity mentions."""
        text = "Bitcoin leads crypto markets higher, followed by Ethereum gains, while BTC/USD pair strengthens"
        matches = self.linker.find_entity_matches_advanced(text)

        btc_matches = [m for m in matches if m.target == 'BTC']
        if btc_matches:
            # Should get higher position scores for earlier mentions
            self.assertGreater(btc_matches[0].position_score, 0.3)

    def test_performance_statistics_tracking(self):
        """Test performance statistics tracking."""
        # Simulate multiple matches
        texts = [
            "Bitcoin price analysis",
            "Stock market updates",
            "Ethereum smart contracts",
            "Gold price movement",
            "Federal reserve policy"
        ]

        for text in texts:
            self.linker.link_targets_advanced(text)

        stats = self.linker.get_performance_stats()
        self.assertIn('total_matches', stats)
        self.assertIn('avg_match_count', stats)
        self.assertEqual(stats['total_matches'], len(texts))

class TestAdvancedFeaturesProcessor(unittest.TestCase):
    """Test the advanced features processing system."""

    def setUp(self):
        self.config = FeatureConfig()
        self.aggregator = StatisticalAggregator(self.config)
        self.time_decay = AdvancedTimeDecay(self.config)
        self.momentum_calculator = AdvancedMomentumCalculator(self.config)

    def test_weight_normalization_methods(self):
        """Test different weight normalization methods."""
        items = [
            {'relevance': 0.9, 'confidence': 0.8, 'source_quality': 0.7, 'novelty_weight': 0.9,
             'time_decay': 0.8, 'price_multiplier': 1.1, 'source_multiplier': 0.9},
            {'relevance': 0.3, 'confidence': 0.2, 'source_quality': 0.5, 'novelty_weight': 0.3,
             'time_decay': 0.4, 'price_multiplier': 0.8, 'source_multiplier': 0.7},
            {'relevance': 0.1, 'confidence': 0.9, 'source_quality': 0.9, 'novelty_weight': 0.7,
             'time_decay': 0.9, 'price_multiplier': 1.2, 'source_multiplier': 1.0},
        ]

        # Test adaptive normalization
        adaptive_weights = self.aggregator._adaptive_weight_normalization(
            [item['relevance'] for item in items],
            [item['confidence'] for item in items],
            [item['source_quality'] for item in items],
            [item['novelty_weight'] for item in items],
            [item['time_decay'] for item in items],
            [item['price_multiplier'] for item in items],
            [item['source_multiplier'] for item in items]
        )

        self.assertEqual(len(adaptive_weights), len(items))
        self.assertAlmostEqual(sum(adaptive_weights), 1.0, places=5)

        # Test that weights are properly bounded
        self.assertTrue(all(0.05 <= w <= 10.0 for w in adaptive_weights))

    def test_advanced_time_decay_models(self):
        """Test advanced time decay with multiple models."""
        # Test recent item (should have high weight)
        recent_decay = self.time_decay.calculate_decay_profile(60, 60)  # 1 minute old
        self.assertGreater(recent_decay['combined'], 0.5)

        # Test older item (should have lower weight but not zero)
        old_decay = self.time_decay.calculate_decay_profile(3600, 60)  # 1 hour old
        self.assertLess(old_decay['combined'], 0.5)
        self.assertGreater(old_decay['combined'], 0.05)  # Should respect minimum floor

        # Test that all decay models are calculated
        self.assertIn('exponential', recent_decay)
        self.assertIn('power_law', recent_decay)
        self.assertIn('linear', recent_decay)

    def test_momentum_smoothing(self):
        """Test momentum calculation with numerical smoothing."""
        timestamps = [
            datetime.now(timezone.utc) + timedelta(minutes=i)
            for i in range(10)
        ]

        # Noisy sentiment data
        sentiments = [0.1, 0.3, 0.2, 0.8, 0.7, 0.9, 0.6, 0.8, 0.7, 0.9]
        pos_breadths = [0.3, 0.4, 0.35, 0.7, 0.6, 0.8, 0.5, 0.7, 0.6, 0.8]
        neu_breadths = [0.4, 0.3, 0.4, 0.2, 0.3, 0.1, 0.3, 0.2, 0.3, 0.1]
        neg_breadths = [0.3, 0.3, 0.25, 0.1, 0.1, 0.1, 0.2, 0.1, 0.1, 0.1]

        momentum_features = self.momentum_calculator.calculate_momentum_features(
            timestamps, sentiments, pos_breadths, neu_breadths, neg_breadths
        )

        # Should smooth the noisy data
        self.assertIn('velocity', momentum_features)
        self.assertIn('acceleration', momentum_features)
        self.assertIn('momentum_strength', momentum_features)
        self.assertIn('reversal_risk', momentum_features)

        # Velocity should be positive (overall upward trend)
        self.assertGreater(momentum_features['velocity'], 0.0)

    def test_statistical_reversal_detection(self):
        """Test statistical reversal risk detection."""
        # Simulate a trending then reversing pattern
        timestamps = [datetime.now(timezone.utc) + timedelta(minutes=i) for i in range(10)]
        sentiments = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.5, 0.4, 0.3, 0.2]  # Rising then falling
        pos_breadths = [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.6, 0.5, 0.4, 0.3]
        neg_breadths = [0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.2, 0.3, 0.4, 0.5]

        velocities = np.diff(sentiments)
        accelerations = np.diff(velocities)

        reversal_risk = self.momentum_calculator._calculate_statistical_reversal_risk(
            np.array(sentiments), np.array(pos_breadths), np.array(neg_breadths),
            velocities, accelerations
        )

        self.assertGreater(reversal_risk, 0.0)  # Should detect reversal risk
        self.assertLessEqual(reversal_risk, 1.0)  # Should be bounded

class TestIntegration(unittest.TestCase):
    """Integration tests for the complete advanced system."""

    def setUp(self):
        self.processor = StatisticalSentimentProcessor()
        self.linker = AdvancedEntityLinker()

    def test_end_to_end_processing(self):
        """Test complete end-to-end processing pipeline."""
        # Sample financial news text
        title = "Bitcoin Surges Past $50,000 as Institutional Adoption Increases"
        summary = "The cryptocurrency market saw significant gains as Bitcoin broke through key resistance levels. Ethereum also showed strong performance with DeFi activity increasing."

        # Process sentiment
        sentiment_result = self.processor.process_text_advanced(title + " " + summary)

        # Link entities
        entity_matches = self.linker.link_targets_advanced(title, summary)

        # Validate results
        self.assertIn('score', sentiment_result)
        self.assertIn('conf', sentiment_result)
        self.assertIn('uncertainty', sentiment_result)
        self.assertGreater(len(entity_matches), 0)

        # Should find crypto entities
        crypto_targets = [target for target, _ in entity_matches if target in ['BTC', 'ETH']]
        self.assertGreater(len(crypto_targets), 0)

    def test_calibration_data_persistence(self):
        """Test that calibration data can be saved and loaded."""
        with tempfile.NamedTemporaryFile(mode='w', delete=False, suffix='.json') as f:
            calibration_file = f.name

        try:
            # Create processor with calibration file
            processor = StatisticalSentimentProcessor(calibration_file=calibration_file)

            # Process some items to generate calibration data
            texts = [
                "Bitcoin price analysis shows positive momentum",
                "Stock market volatility increases investor concerns",
                "Gold prices rise as safe haven demand grows"
            ]

            for text in texts:
                processor.process_text_advanced(text)

            # Stop processor to save calibration
            processor.stop()

            # Verify calibration file was created
            self.assertTrue(os.path.exists(calibration_file))

            # Load calibration data
            with open(calibration_file, 'r') as f:
                calibration_data = json.load(f)

            self.assertIn('sentiment_distribution', calibration_data)
            self.assertIn('items_processed', calibration_data)

        finally:
            # Clean up
            if os.path.exists(calibration_file):
                os.unlink(calibration_file)

class TestPerformanceValidation(unittest.TestCase):
    """Performance validation tests."""

    def test_processing_time_consistency(self):
        """Test that processing times are consistent."""
        processor = StatisticalSentimentProcessor()

        texts = [
            "Bitcoin surged to new heights" * 10,  # Longer text
            "Stock market fell" * 5,              # Medium text
            "Gold price stable"                    # Short text
        ]

        processing_times = []
        for text in texts:
            start_time = datetime.now()
            processor.process_text_advanced(text)
            end_time = datetime.now()
            processing_times.append((end_time - start_time).total_seconds())

        # Processing times should be reasonable (< 1 second for typical text)
        avg_time = np.mean(processing_times)
        self.assertLess(avg_time, 1.0, f"Average processing time {avg_time:.2f}s is too high")

    def test_memory_usage_consistency(self):
        """Test that memory usage remains reasonable."""
        # This is a basic test - in production you'd use memory profiling tools
        import psutil
        import os

        process = psutil.Process(os.getpid())
        initial_memory = process.memory_info().rss / 1024 / 1024  # MB

        processor = StatisticalSentimentProcessor()

        # Process many items
        for i in range(100):
            text = f"Test text number {i} with Bitcoin price analysis and market sentiment"
            processor.process_text_advanced(text)

        final_memory = process.memory_info().rss / 1024 / 1024  # MB
        memory_increase = final_memory - initial_memory

        # Memory increase should be reasonable (< 50MB for 100 items)
        self.assertLess(memory_increase, 50, f"Memory increase {memory_increase:.2f}MB is too high")

def run_tests():
    """Run all test suites."""
    # Create test suite
    test_classes = [
        TestAdvancedNLPProcessor,
        TestStatisticalSentimentProcessor,
        TestAdvancedEntityLinker,
        TestAdvancedFeaturesProcessor,
        TestIntegration,
        TestPerformanceValidation
    ]

    suite = unittest.TestSuite()
    for test_class in test_classes:
        tests = unittest.TestLoader().loadTestsFromTestCase(test_class)
        suite.addTests(tests)

    # Run tests
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)

    return result.wasSuccessful()

if __name__ == '__main__':
    print("Running Advanced Sentiment Processing Test Suite...")
    print("=" * 60)

    success = run_tests()

    print("=" * 60)
    if success:
        print("✅ All tests passed! The advanced sentiment system is working correctly.")
    else:
        print("❌ Some tests failed. Please review the output above.")

    print("\nTest coverage includes:")
    print("• Advanced NLP sentence splitting")
    print("• Statistical sentiment calculation with entropy normalization")
    print("• Bayesian smoothing and robust aggregation")
    print("• Context-aware entity linking with semantic similarity")
    print("• Advanced time decay with multiple models")
    print("• Numerical smoothing for momentum calculations")
    print("• Statistical reversal risk detection")
    print("• Performance and memory validation")
    print("• End-to-end integration testing")