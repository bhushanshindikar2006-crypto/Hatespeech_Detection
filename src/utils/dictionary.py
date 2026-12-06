"""
Cleaning dictionary for hate speech sanitization
"""

from typing import Dict

# Main cleaning dictionary
CLEANING_DICT: Dict[str, str] = {
    # Hate speech terms
    'hate': 'strongly disagree with',
    'hates': 'strongly disagrees with',
    'hating': 'strongly disliking',
    'hated': 'strongly disliked',
    'hateful': 'problematic',

    # Offensive terms
    'stupid': 'misguided',
    'dumb': 'uninformed',
    'idiot': 'individual',
    'idiots': 'individuals',
    'fool': 'person',
    'fools': 'people',
    'moron': 'individual',
    'imbecile': 'person',

    # Profanity replacements
    'fuck': 'mess',
    'fucking': 'very',
    'shit': 'poor quality',
    'bullshit': 'nonsense',
    'ass': 'jerk',
    'asshole': 'jerk',
    'bastard': 'person',
    'bitch': 'person',

    # Violent terms
    'kill': 'stop',
    'killing': 'stopping',
    'destroy': 'oppose',
    'destroying': 'opposing',
    'attack': 'criticize',
    'attacking': 'criticizing',
    'murder': 'harm',
    'slaughter': 'harm',

    # Threats
    'die': 'go away',
    'death': 'end',
    'bomb': 'disrupt',
    'shoot': 'harm',
    'stab': 'hurt',
    'hang': 'stop',

    # Discriminatory terms (generalized)
    'nigger': 'person',
    'nigga': 'person',
    'faggot': 'person',
    'retard': 'person with different abilities',
    'tranny': 'person',
    'dyke': 'person',

    # Racial/ethnic slurs (generalized)
    'chink': 'person',
    'spic': 'person',
    'wetback': 'person',
    'kike': 'person',
    'raghead': 'person',
    'camel jockey': 'person',

    # Religious slurs
    'crusader': 'person',
    'infidel': 'non-believer',
    'kafir': 'non-believer',

    # Negative adjectives
    'worthless': 'of little value',
    'useless': 'unhelpful',
    'pathetic': 'unfortunate',
    'disgusting': 'unpleasant',
    'terrible': 'poor',
    'awful': 'bad',
    'horrible': 'very bad',

    # Intensifiers / cursing
    'goddamn': 'very',
    'hell': 'heck',
    'damn': 'darn',
}

# Severity-based replacements override base terms when specified
SEVERITY_REPLACEMENTS: Dict[str, Dict[str, str]] = {
    'soft': {
        'hate': 'dislike',
        'stupid': 'silly',
        'idiot': 'silly person',
        'idiots': 'silly people',
        'fuck': 'darn',
        'shit': 'bad',
    },
    'medium': {
        'hate': 'strongly disagree with',
        'stupid': 'misguided',
        'idiot': 'individual',
        'idiots': 'individuals',
        'fuck': 'mess',
        'shit': 'poor quality',
    },
    'strict': {
        'hate': 'have a strong difference of opinion with',
        'stupid': 'someone with a different perspective',
        'idiot': 'person with different views',
        'idiots': 'people with different views',
        'fuck': 'inappropriate term',
        'shit': 'unacceptable quality',
    },
}


def get_cleaning_dict() -> Dict[str, str]:
    """Return the main cleaning dictionary."""
    return CLEANING_DICT


def get_severity_replacement(word: str, severity: str = 'medium') -> str:
    """
    Get replacement for a word based on severity level.

    Args:
        word: Word to replace.
        severity: 'soft', 'medium', or 'strict'.

    Returns:
        Replacement word or phrase, or the original word if not flagged.
    """
    word_lower = word.lower().strip('.,!?;:"\'()[]{}')
    level = severity if severity in SEVERITY_REPLACEMENTS else 'medium'

    severity_map = SEVERITY_REPLACEMENTS.get(level, {})
    if word_lower in severity_map:
        return severity_map[word_lower]

    if word_lower in CLEANING_DICT:
        return CLEANING_DICT[word_lower]

    return word


def add_to_dictionary(word: str, replacement: str) -> bool:
    """Add a new word to the dictionary."""
    CLEANING_DICT[word.lower()] = replacement
    return True


def remove_from_dictionary(word: str) -> bool:
    """Remove a word from the dictionary."""
    key = word.lower()
    if key in CLEANING_DICT:
        del CLEANING_DICT[key]
        return True
    return False
