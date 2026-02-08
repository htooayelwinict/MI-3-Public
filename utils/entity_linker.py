#!/usr/bin/env python3
"""
MI-3 Entity Linker - Financial Target Recognition
Maps news content to financial entities/targets using rule-based matching.
"""

import re
from typing import List, Tuple, Dict, Set, Optional
import logging
import os

# Advanced algorithm availability flags
ADVANCED_MODE = os.environ.get('ADVANCED_MODE', 'true').lower() == 'true'

# Try to import advanced entity linker module
try:
    from utils.advanced_entity_linker import (
        AdvancedEntityLinker as AdvancedEntityLinkerModule,
        EntityMatch, FinancialContextAnalyzer
    )
    ADVANCED_AVAILABLE = True
except ImportError:
    ADVANCED_AVAILABLE = False

logger = logging.getLogger(__name__)


# Extensible aliases dictionary for financial targets
ALIASES = {
    "BTC": {
        "bitcoin", "btc", "xbt", "bitcoin network", "bitcoin price",
        "cryptocurrency bitcoin", "crypto bitcoin", "digital currency bitcoin"
    },
    "DXY": {
        "dxy", "usd index", "us dollar index", "dollar index", "dxy index",
        "u.s. dollar index", "dollar strength", "greenback index"
    },
    "SPX": {
        "s&p", "spx", "s&p 500", "sp500", "s and p", "standard and poor",
        "s&p500", "sp 500", "s & p 500"
    },
    "ETH": {
        "ethereum", "eth", "ether", "ethereum network", "ethereum price",
        "ethereum blockchain"
    },
    "GOLD": {
        "gold", "gold price", "xau", "precious metal", "gold futures",
        "spot gold", "gold market"
    },
    "OIL": {
        "oil", "crude oil", "wti", "brent", "petroleum", "oil price",
        "crude", "oil futures", "energy commodity"
    },
    "USD": {
        "dollar", "usd", "us dollar", "greenback", "american dollar",
        "u.s. dollar", "united states dollar"
    },
    "EUR": {
        "euro", "eur", "european", "eurozone", "european currency",
        "single currency"
    },
    "JPY": {
        "yen", "jpy", "japanese yen", "japan yen", "japanese currency"
    },
    "GBP": {
        "pound", "gbp", "sterling", "british pound", "uk pound",
        "pound sterling", "great britain pound"
    },
    "TREASURY": {
        "treasury", "treasuries", "bonds", "government bonds", "t-bills",
        "treasury bills", "treasury notes", "government debt", "sovereign debt"
    },
    "FED": {
        "federal reserve", "fed", "fomc", "central bank", "fed policy",
        "monetary policy", "federal open market committee"
    },
    "INFLATION": {
        "inflation", "cpi", "consumer price index", "price index",
        "inflationary", "deflation", "disinflation"
    }
}

# Financial indicators and contexts for advanced validation
FINANCIAL_INDICATORS = {
    'crypto': {
        'patterns': [
            r'\b(?:BTC|ETH|XRP|ADA|SOL|DOGE|DOT|AVAX|MATIC|LINK|UNI|AAVE|COMP|YFI|SUSHI|CRV)\b',
            r'\b(?:bitcoin|ethereum|ripple|cardano|solana|dogecoin|polkadot|avalanche|polygon|chainlink|uniswap|aave|compound|yearn|sushi|curve)\b',
            r'\$[A-Z]{2,6}\b',  # Tickers with $
        ],
        'contexts': [
            r'(?:crypto|cryptocurrency|digital asset|blockchain|DeFi|NFT)',
            r'(?:wallet|exchange|trading|investing|mining|staking)',
            r'(?:bullish|bearish|HODL|FUD|FOMO|moon|rekt)',
        ]
    },
    'stock': {
        'patterns': [
            r'\b(?:AAPL|MSFT|GOOGL|AMZN|TSLA|META|NVDA|JPM|JNJ|V|PG|UNH|HD|MA|BAC|PFE|CSCO|DIS|NFLX|INTC|KO)\b',
            r'\b(?:Apple|Microsoft|Google|Amazon|Tesla|Meta|NVIDIA|JPMorgan|Johnson & Johnson|Visa|Procter & Gamble|UnitedHealth|Home Depot|Mastercard|Bank of America|Pfizer|Cisco|Disney|Netflix|Intel|Coca-Cola)\b',
        ],
        'contexts': [
            r'(?:stock|equity|share|market|NASDAQ|NYSE|S&P|Dow Jones)',
            r'(?:dividend|earnings|revenue|profit|IPO|merger|acquisition)',
            r'(?:bull market|bear market|wall street|investors)',
        ]
    },
    'commodity': {
        'patterns': [
            r'\b(?:gold|silver|oil|gas|copper|platinum|palladium|wheat|corn|soybeans|coffee|sugar|cotton)\b',
            r'\b(?:XAU|XAG|WTI|Brent)\b',
        ],
        'contexts': [
            r'(?:commodity|futures|spot price|supply|demand|inflation)',
            r'(?:precious metals|energy metals|agricultural|soft commodities)',
            r'(?:OPEC|production|inventory|consumption|trading)',
        ]
    },
    'forex': {
        'patterns': [
            r'\b(?:USD|EUR|GBP|JPY|CHF|CAD|AUD|NZD|CNY|SEK|NOK|DKK)\b',
            r'\b(?:dollar|euro|pound|yen|franc|loonie|aussie|kiwi)\b',
        ],
        'contexts': [
            r'(?:forex|FX|currency|exchange rate|central bank|interest rate)',
            r'(?:pip|spread|leverage|carry trade|intervention)',
            r'(?:Federal Reserve|ECB|Bank of England|Bank of Japan)',
        ]
    }
}

# Financial terms for semantic validation
FINANCIAL_TERMS = {
    'movement': ['rise', 'fall', 'jump', 'drop', 'surge', 'plunge', 'climb', 'decline', 'gain', 'loss', 'increase', 'decrease'],
    'magnitude': ['percent', 'percentage', 'points', 'basis points', 'pips', 'dollars', 'cents', 'billion', 'million', 'thousand'],
    'sentiment': ['bullish', 'bearish', 'optimistic', 'pessimistic', 'positive', 'negative', 'favorable', 'unfavorable'],
    'analysis': ['forecast', 'prediction', 'outlook', 'projection', 'estimate', 'target', 'guidance', 'expectation'],
    'action': ['buy', 'sell', 'hold', 'recommend', 'upgrade', 'downgrade', 'initiate', 'maintain'],
}

def validate_financial_context(text: str, entity: str, entity_type: str) -> Dict[str, any]:
    """
    Validate if the entity appears in a genuine financial context.
    Fixes overly generous entity matching without context.

    Args:
        text: Full text containing the entity
        entity: The entity to validate
        entity_type: Type of entity (crypto, stock, commodity, forex)

    Returns:
        Dictionary with validation results
    """
    if not ADVANCED_MODE or not ADVANCED_AVAILABLE:
        # Legacy always returns true (overly generous)
        return {'valid': True, 'confidence': 0.8, 'factors': ['legacy_method']}

    try:
        validation_factors = []
        confidence_score = 0.0

        # 1. Pattern matching
        if entity_type in FINANCIAL_INDICATORS:
            patterns = FINANCIAL_INDICATORS[entity_type]['patterns']
            pattern_matches = 0
            for pattern in patterns:
                if re.search(pattern, entity, re.IGNORECASE):
                    pattern_matches += 1

            if pattern_matches > 0:
                confidence_score += 0.3
                validation_factors.append('pattern_match')

        # 2. Context validation
        text_lower = text.lower()
        if entity_type in FINANCIAL_INDICATORS:
            contexts = FINANCIAL_INDICATORS[entity_type]['contexts']
            context_matches = 0
            for context in contexts:
                if re.search(context, text_lower):
                    context_matches += 1

            if context_matches > 0:
                confidence_score += 0.4 * min(1.0, context_matches / 2.0)
                validation_factors.append('financial_context')

        # 3. Semantic validation with financial terms
        financial_term_count = 0
        for category, terms in FINANCIAL_TERMS.items():
            term_matches = sum(1 for term in terms if term in text_lower)
            financial_term_count += term_matches

        if financial_term_count >= 2:  # Need at least 2 financial terms
            confidence_score += 0.2 * min(1.0, financial_term_count / 5.0)
            validation_factors.append('financial_terms')

        # 4. Position-based validation
        entity_position = text.lower().find(entity.lower())
        if entity_position >= 0:
            # Check surrounding context (within 50 characters)
            start_pos = max(0, entity_position - 50)
            end_pos = min(len(text), entity_position + len(entity) + 50)
            surrounding_text = text[start_pos:end_pos].lower()

            nearby_financial_terms = sum(1 for term in FINANCIAL_TERMS['movement'] + FINANCIAL_TERMS['magnitude'] if term in surrounding_text)
            if nearby_financial_terms > 0:
                confidence_score += 0.1
                validation_factors.append('proximity_validation')

        # Determine validity
        is_valid = confidence_score >= 0.5

        return {
            'valid': is_valid,
            'confidence': min(1.0, confidence_score),
            'factors': validation_factors,
            'entity_type': entity_type,
            'financial_term_count': financial_term_count
        }

    except Exception as e:
        logger.warning(f"Financial context validation failed: {e}")
        return {'valid': True, 'confidence': 0.3, 'factors': ['validation_error']}

def preprocess_text(text: str) -> str:
    """
    Preprocess text for entity matching.
    
    Args:
        text: Input text to preprocess
        
    Returns:
        Cleaned and normalized text
    """
    if not text:
        return ""
    
    # Convert to lowercase for case-insensitive matching
    text = text.lower()
    
    # Remove extra whitespace and normalize
    text = re.sub(r'\s+', ' ', text).strip()
    
    # Handle common abbreviations and symbols
    text = re.sub(r'\$', 'dollar ', text)
    text = re.sub(r'%', ' percent', text)
    text = re.sub(r'&', ' and ', text)
    
    return text

def find_entity_matches(text: str) -> Dict[str, Tuple[float, List[str]]]:
    """
    Find entity matches in text with scores and matched phrases.
    
    Args:
        text: Text to search for entities
        
    Returns:
        Dict mapping target -> (max_score, matched_phrases)
    """
    processed_text = preprocess_text(text)
    matches = {}
    
    for target, aliases in ALIASES.items():
        matched_phrases = []
        max_score = 0.0
        
        for alias in aliases:
            # Use word boundaries for exact matching
            pattern = r'\b' + re.escape(alias) + r'\b'
            
            if re.search(pattern, processed_text):
                matched_phrases.append(alias)
                
                # Calculate score based on specificity and length
                base_score = 1.0
                
                # Longer, more specific phrases get higher scores
                if len(alias.split()) > 1:
                    base_score += 0.2
                
                # Exact target name matches get highest score
                if alias.lower() == target.lower():
                    base_score = 1.0
                elif target.lower() in alias.lower():
                    base_score = 0.9
                else:
                    base_score = 0.8
                
                max_score = max(max_score, base_score)
        
        if matched_phrases:
            matches[target] = (max_score, matched_phrases)
    
    return matches

def link_targets(title: str, summary: str = "") -> List[Tuple[str, float]]:
    """
    Link news content to financial targets/entities with advanced validation.

    Args:
        title: News item title
        summary: News item summary/description

    Returns:
        List of (target, score) tuples sorted by score descending
    """
    if not title:
        return []

    # Combine title and summary for matching
    combined_text = title
    if summary:
        combined_text += " " + summary

    # Find matches
    matches = find_entity_matches(combined_text)

    # Convert to list of tuples with advanced validation
    results = []
    for target, (score, phrases) in matches.items():
        # Apply advanced validation if available
        if ADVANCED_MODE and ADVANCED_AVAILABLE:
            # Determine entity type for validation
            entity_type = classify_target_type(target)

            # Validate financial context
            validation_result = validate_financial_context(combined_text, target, entity_type)

            # Only include if validation passes
            if validation_result['valid']:
                # Adjust score based on validation confidence
                adjusted_score = score * validation_result['confidence']
                results.append((target, min(1.0, adjusted_score)))
                logger.debug(f"Validated {target} (score: {adjusted_score:.2f}, confidence: {validation_result['confidence']:.2f}) via phrases: {phrases}")
            else:
                logger.debug(f"Filtered out {target} - failed financial context validation")
        else:
            # Legacy approach (no validation)
            results.append((target, score))
            logger.debug(f"Found {target} (score: {score:.2f}) via phrases: {phrases}")

    # Sort by score descending
    results.sort(key=lambda x: x[1], reverse=True)

    return results

def add_custom_aliases(target: str, aliases: Set[str]) -> None:
    """
    Add custom aliases for a target.
    
    Args:
        target: Target name (e.g., "BTC")
        aliases: Set of alias strings to add
    """
    if target not in ALIASES:
        ALIASES[target] = set()
    
    ALIASES[target].update(aliases)
    logger.info(f"Added {len(aliases)} aliases for {target}")

def get_all_targets() -> List[str]:
    """
    Get list of all available targets.
    
    Returns:
        Sorted list of target names
    """
    return sorted(ALIASES.keys())

def get_target_aliases(target: str) -> Set[str]:
    """
    Get aliases for a specific target.
    
    Args:
        target: Target name
        
    Returns:
        Set of aliases or empty set if target not found
    """
    return ALIASES.get(target, set())

def validate_targets(targets: List[str]) -> List[str]:
    """
    Validate and filter target list.
    
    Args:
        targets: List of target names to validate
        
    Returns:
        List of valid targets
    """
    valid_targets = []
    for target in targets:
        if target in ALIASES:
            valid_targets.append(target)
        else:
            logger.warning(f"Unknown target: {target}")
    
    return valid_targets

# Convenience functions for specific target types
def is_crypto_target(target: str) -> bool:
    """Check if target is cryptocurrency-related."""
    crypto_targets = {"BTC", "ETH"}
    return target in crypto_targets

def is_forex_target(target: str) -> bool:
    """Check if target is forex-related."""
    forex_targets = {"DXY", "USD", "EUR", "JPY", "GBP"}
    return target in forex_targets

def is_equity_target(target: str) -> bool:
    """Check if target is equity-related."""
    equity_targets = {"SPX"}
    return target in equity_targets

def is_commodity_target(target: str) -> bool:
    """Check if target is commodity-related."""
    commodity_targets = {"GOLD", "OIL"}
    return target in commodity_targets

def classify_target_type(target: str) -> str:
    """
    Classify target by type.
    
    Args:
        target: Target name
        
    Returns:
        Target type string
    """
    if is_crypto_target(target):
        return "crypto"
    elif is_forex_target(target):
        return "forex"
    elif is_equity_target(target):
        return "equity"
    elif is_commodity_target(target):
        return "commodity"
    elif target in {"TREASURY", "FED", "INFLATION"}:
        return "macro"
    else:
        return "other"