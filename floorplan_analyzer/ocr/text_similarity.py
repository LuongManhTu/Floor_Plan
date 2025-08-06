"""
Text similarity functions for Japanese text
"""
import Levenshtein
import pykakasi


def phonetic_similarity(word1, word2):
    """
    Calculate phonetic similarity between two Japanese words
    
    Args:
        word1: First word
        word2: Second word
        
    Returns:
        Similarity score between 0 and 1
    """
    kakasi = pykakasi.kakasi()
    kakasi.setMode("H", "a")  # Hiragana -> Alphabet
    kakasi.setMode("K", "a")  # Katakana -> Alphabet
    kakasi.setMode("J", "a")  # Kanji -> Alphabet
    kakasi.setMode("r", "Hepburn")  # Convert to Hepburn romanization
    conv = kakasi.getConverter()
    
    romaji1 = conv.do(word1)
    romaji2 = conv.do(word2)
    
    return 1 - (Levenshtein.distance(romaji1, romaji2) / max(len(romaji1), len(romaji2)))


def hybrid_distance(word1, word2):
    """
    Calculate hybrid distance between two Japanese words using both Levenshtein distance and phonetic similarity
    
    Args:
        word1: First word
        word2: Second word
        
    Returns:
        Distance score (lower is more similar)
    """
    lev_dist = Levenshtein.distance(word1, word2)
    phonetic_sim = phonetic_similarity(word1, word2)
    
    # Combine the two methods with adjustable weights
    score = lev_dist * 0.6 + (1 - phonetic_sim) * 0.4
    return score


def find_closest_word(input_word, word_list):
    """
    Find the closest word in a list to the input word
    
    Args:
        input_word: Input word to compare
        word_list: List of words to search
        
    Returns:
        Closest matching word
    """
    closest_word = min(word_list, key=lambda w: hybrid_distance(input_word, w))
    return closest_word 