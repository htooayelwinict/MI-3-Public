#!/usr/bin/env python3
"""
MI-3 Advanced Entity Linker
Context-aware financial entity recognition with semantic similarity scoring.

This module provides:
- Financial context validation (crypto, stock, commodity, forex)
- Semantic similarity scoring for entity disambiguation
- Position-based scoring for mention importance
- Statistical performance tracking
"""

import logging
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple

logger = logging.getLogger(__name__)


@dataclass 
class EntityMatch:
    """Represents a matched entity with scoring details."""
    target: str
    phrase: str
    base_score: float
    context_score: float
    semantic_score: float
    position_score: float
    confidence: float
    position: int = 0
    
    @property
    def total_score(self) -> float:
        """Combined score from all factors."""
        return (
            self.base_score * 0.3 +
            self.context_score * 0.3 +
            self.semantic_score * 0.2 +
            self.position_score * 0.2
        ) * self.confidence


# Financial entity aliases
ENTITY_ALIASES = {
    "BTC": {"bitcoin", "btc", "xbt", "bitcoin network", "bitcoin price", "crypto bitcoin"},
    "ETH": {"ethereum", "eth", "ether", "ethereum network"},
    "DXY": {"dollar index", "dxy", "usd index", "us dollar index", "dollar strength"},
    "SPX": {"s&p 500", "s&p500", "spx", "sp500", "s&p index"},
    "GOLD": {"gold", "xau", "gold price", "gold spot", "precious metal gold"},
    "OIL": {"oil", "crude oil", "wti", "brent", "petroleum"},
    "EUR": {"euro", "eur", "eurusd", "european currency"},
    "JPY": {"yen", "jpy", "japanese yen", "usdjpy"},
    "GBP": {"pound", "gbp", "sterling", "british pound"},
    "TREASURY": {"treasury", "treasuries", "bonds", "t-bills", "gov bonds"},
    "FED": {"federal reserve", "fed", "fomc", "fed policy", "monetary policy"},
    "INFLATION": {"inflation", "cpi", "consumer price", "price index"},
}


class FinancialContextAnalyzer:
    """Analyze financial context for entity validation."""
    
    def __init__(self):
        self.context_patterns = {
            'crypto': {
                'patterns': [
                    r'\b(?:BTC|ETH|XRP|ADA|SOL|DOGE|crypto|blockchain|mining|wallet)\b',
                    r'\b(?:cryptocurrency|digital currency|token|coin|defi)\b',
                ],
                'weight': 1.0,
            },
            'stock': {
                'patterns': [
                    r'\b(?:stock|equity|share|NASDAQ|NYSE|earnings|dividend)\b',
                    r'\b(?:market cap|IPO|merger|acquisition|quarterly)\b',
                ],
                'weight': 1.0,
            },
            'commodity': {
                'patterns': [
                    r'\b(?:gold|silver|oil|gas|copper|commodity|futures)\b',
                    r'\b(?:precious metal|crude|brent|WTI|mining|production)\b',
                ],
                'weight': 1.0,
            },
            'forex': {
                'patterns': [
                    r'\b(?:forex|FX|currency|exchange rate|pip|spread)\b',
                    r'\b(?:central bank|interest rate|EUR|USD|GBP|JPY)\b',
                ],
                'weight': 1.0,
            },
        }
        
        # Compile patterns
        self._compiled = {}
        for ctx, data in self.context_patterns.items():
            self._compiled[ctx] = [re.compile(p, re.IGNORECASE) for p in data['patterns']]
    
    def analyze_context(self, text: str) -> Dict[str, float]:
        """
        Analyze text for financial context types.
        
        Args:
            text: Text to analyze
            
        Returns:
            Dict mapping context type to confidence (0-1)
        """
        results = {}
        
        for ctx, patterns in self._compiled.items():
            matches = 0
            for pattern in patterns:
                matches += len(pattern.findall(text))
            
            # More sensitive scoring: 0.3 base + 0.3 per match (capped at 1.0)
            score = min(1.0, 0.3 + matches * 0.3)
            results[ctx] = score
        
        return results


class AdvancedEntityLinker:
    """
    Advanced entity linker with context-aware matching.
    
    Features:
    - Context validation for financial domains
    - Semantic similarity scoring
    - Position-based importance weighting
    - Performance statistics tracking
    """
    
    def __init__(self, custom_aliases: Optional[Dict[str, Set[str]]] = None):
        self.aliases = {**ENTITY_ALIASES}
        if custom_aliases:
            for target, new_aliases in custom_aliases.items():
                if target in self.aliases:
                    self.aliases[target].update(new_aliases)
                else:
                    self.aliases[target] = new_aliases
        
        self.context_analyzer = FinancialContextAnalyzer()
        
        # Compile alias patterns
        self._alias_patterns = {}
        for target, aliases in self.aliases.items():
            patterns = [re.compile(rf'\b{re.escape(a)}\b', re.IGNORECASE) for a in aliases]
            self._alias_patterns[target] = patterns
        
        # Performance tracking
        self._stats = {
            'total_matches': 0,
            'match_counts': [],
            'targets_matched': {},
        }
        
        # Target to context mapping
        self._target_contexts = {
            'BTC': 'crypto', 'ETH': 'crypto',
            'SPX': 'stock', 'NASDAQ': 'stock',
            'GOLD': 'commodity', 'OIL': 'commodity',
            'EUR': 'forex', 'JPY': 'forex', 'GBP': 'forex',
            'DXY': 'forex', 'FED': 'forex',
            'TREASURY': 'stock', 'INFLATION': 'forex',
        }
    
    def find_entity_matches_advanced(self, text: str) -> List[EntityMatch]:
        """
        Find entities with advanced scoring.
        
        Args:
            text: Text to search
            
        Returns:
            List of EntityMatch objects
        """
        if not text:
            return []
        
        # Analyze context
        context_scores = self.context_analyzer.analyze_context(text)
        
        matches = []
        text_lower = text.lower()
        text_length = len(text)
        
        for target, patterns in self._alias_patterns.items():
            for pattern in patterns:
                for match in pattern.finditer(text):
                    # Base score from alias specificity
                    phrase = match.group()
                    base_score = min(1.0, len(phrase) / 10)  # Longer = more specific
                    
                    # Context score
                    target_context = self._target_contexts.get(target, 'stock')
                    context_score = context_scores.get(target_context, 0.3)
                    
                    # Semantic score (presence of related terms)
                    semantic_score = self._calculate_semantic_score(text_lower, target)
                    
                    # Position score (earlier mentions are more important)
                    position = match.start()
                    position_score = 1.0 - (position / max(1, text_length))
                    
                    # Overall confidence
                    confidence = (base_score + context_score + semantic_score) / 3
                    
                    matches.append(EntityMatch(
                        target=target,
                        phrase=phrase,
                        base_score=base_score,
                        context_score=context_score,
                        semantic_score=semantic_score,
                        position_score=position_score,
                        confidence=confidence,
                        position=position,
                    ))
        
        # Deduplicate by target, keeping highest scoring
        best_matches = {}
        for match in matches:
            if match.target not in best_matches or match.total_score > best_matches[match.target].total_score:
                best_matches[match.target] = match
        
        return list(best_matches.values())
    
    def _calculate_semantic_score(self, text: str, target: str) -> float:
        """Calculate semantic similarity score."""
        # Semantic term associations
        semantic_terms = {
            'BTC': ['blockchain', 'mining', 'halving', 'satoshi', 'wallet', 'hodl'],
            'ETH': ['smart contract', 'defi', 'gas', 'staking', 'nft'],
            'GOLD': ['safe haven', 'bullion', 'precious', 'reserve', 'hedge'],
            'OIL': ['barrel', 'opec', 'refinery', 'energy', 'production'],
            'SPX': ['wall street', 'dow', 'nasdaq', 'stocks', 'equities'],
            'DXY': ['dollar', 'greenback', 'fed', 'treasury', 'rates'],
        }
        
        terms = semantic_terms.get(target, [])
        if not terms:
            return 0.2
        
        matches = sum(1 for term in terms if term in text)
        return min(1.0, 0.2 + matches * 0.2)
    
    def link_targets_advanced(self, title: str, summary: str = "") -> List[Tuple[str, float]]:
        """
        Link text to financial targets with scores.
        
        Args:
            title: News title
            summary: News summary/description
            
        Returns:
            List of (target, score) tuples sorted by score
        """
        combined_text = f"{title} {summary}"
        matches = self.find_entity_matches_advanced(combined_text)
        
        # Update stats
        self._stats['total_matches'] += 1
        self._stats['match_counts'].append(len(matches))
        for match in matches:
            self._stats['targets_matched'][match.target] = \
                self._stats['targets_matched'].get(match.target, 0) + 1
        
        # Return sorted by score
        results = [(m.target, m.total_score) for m in matches]
        return sorted(results, key=lambda x: x[1], reverse=True)
    
    def get_performance_stats(self) -> Dict:
        """Get performance statistics."""
        match_counts = self._stats['match_counts']
        return {
            'total_matches': self._stats['total_matches'],
            'avg_match_count': sum(match_counts) / max(1, len(match_counts)),
            'targets_matched': dict(self._stats['targets_matched']),
        }
    
    def add_custom_alias(self, target: str, aliases: Set[str]):
        """Add custom aliases for a target."""
        if target in self.aliases:
            self.aliases[target].update(aliases)
        else:
            self.aliases[target] = aliases
        
        # Recompile patterns
        patterns = [re.compile(rf'\b{re.escape(a)}\b', re.IGNORECASE) for a in self.aliases[target]]
        self._alias_patterns[target] = patterns


# Convenience function
def create_linker() -> AdvancedEntityLinker:
    """Create a new advanced entity linker."""
    return AdvancedEntityLinker()
