"""
URL Authority-based boosting system for RAG queries
"""
from typing import Dict, List, Set, Pattern
import re
from enum import Enum
from langchain_core.documents import Document

class QueryIntent(Enum):
    EXHIBITION = "exhibition"
    PERSON = "person"
    LOCATION = "location"
    PRICING = "pricing"
    EVENT = "event"
    HISTORICAL = "historical"
    GENERAL = "general"

class URLAuthority:
    """Maps query intents to authoritative URL patterns and provides boosting scores"""
    
    def __init__(self):
        # Define authoritative URL patterns for different query types
        self.authority_patterns = {
            QueryIntent.EXHIBITION: [
                r".*\/actualites\/expositions.*",
                r".*\/expositions.*",
            ],
            QueryIntent.PERSON: {
                "marie-antoinette": [
                    r".*\/grands-personnages\/marie-antoinette.*",
                    r".*marie-antoinette.*",
                ],
                "louis-xiv": [
                    r".*\/grands-personnages\/louis-xiv.*",
                    r".*louis-xiv.*",
                ],
                "louis-xvi": [
                    r".*\/grands-personnages\/louis-xvi.*",
                    r".*louis-xvi.*",
                ]
            },
            QueryIntent.LOCATION: [
                r".*\/decouvrir\/domaine\/.*",
                r".*\/galerie-des-glaces.*",
                r".*\/trianon.*",
                r".*\/jardins.*",
            ],
            QueryIntent.PRICING: [
                r".*\/tarifs.*",
                r".*\/billeterie.*",
                r".*\/prix.*",
            ],
            QueryIntent.EVENT: [
                r".*\/actualites\/evenements.*",
                r".*\/grandes-eaux.*",
                r".*\/concerts.*",
                r".*\/spectacles.*",
            ],
            QueryIntent.HISTORICAL: [
                r".*\/histoire.*",
                r".*\/collections.*",
                r".*\/grands-personnages.*",
            ]
        }
        
        # Compile regex patterns for efficiency
        self._compiled_patterns = {}
        for intent, patterns in self.authority_patterns.items():
            if isinstance(patterns, dict):  # Person-specific patterns
                self._compiled_patterns[intent] = {}
                for person, person_patterns in patterns.items():
                    self._compiled_patterns[intent][person] = [
                        re.compile(pattern, re.IGNORECASE) for pattern in person_patterns
                    ]
            else:  # General patterns
                self._compiled_patterns[intent] = [
                    re.compile(pattern, re.IGNORECASE) for pattern in patterns
                ]

    def get_url_authority_score(self, url: str, query_intent: QueryIntent, 
                              query_text: str = "") -> float:
        """
        Calculate authority score for a URL based on query intent and content
        Returns score between 0.0 and 1.0
        """
        if query_intent not in self._compiled_patterns:
            return 0.0
            
        patterns = self._compiled_patterns[query_intent]
        
        # Handle person-specific patterns
        if isinstance(patterns, dict):
            query_lower = query_text.lower()
            max_score = 0.0
            
            for person, person_patterns in patterns.items():
                if person.replace("-", " ") in query_lower or person in query_lower:
                    for pattern in person_patterns:
                        if pattern.search(url):
                            # Higher score for more specific matches
                            if "grands-personnages" in url and person in url:
                                max_score = max(max_score, 1.0)
                            elif person in url:
                                max_score = max(max_score, 0.8)
                            else:
                                max_score = max(max_score, 0.6)
            return max_score
        
        # Handle general patterns
        else:
            for pattern in patterns:
                if pattern.search(url):
                    # Score based on specificity
                    if len(url.split('/')) > 5:  # More specific URLs get higher scores
                        return 1.0
                    elif len(url.split('/')) > 4:
                        return 0.8
                    else:
                        return 0.6
        
        return 0.0

    def detect_query_intent(self, query: str) -> QueryIntent:
        """Detect the primary intent of a query"""
        query_lower = query.lower()
        
        # Exhibition keywords
        if any(word in query_lower for word in [
            "exposition", "expositions", "expo", "exposition en cours", "exposition actuelle"
        ]):
            return QueryIntent.EXHIBITION
        
        # Person keywords  
        if any(person in query_lower for person in [
            "marie-antoinette", "marie antoinette", "louis xiv", "louis xvi", 
            "louis 14", "louis 16", "roi soleil"
        ]):
            return QueryIntent.PERSON
        
        # Location keywords
        if any(word in query_lower for word in [
            "galerie des glaces", "trianon", "jardins", "où se trouve", "où est",
            "comment accéder", "situé", "emplacement"
        ]):
            return QueryIntent.LOCATION
        
        # Pricing keywords
        if any(word in query_lower for word in [
            "tarif", "prix", "coût", "billet", "combien", "gratuit", "réduction"
        ]):
            return QueryIntent.PRICING
        
        # Event keywords
        if any(word in query_lower for word in [
            "concert", "événement", "spectacle", "grandes eaux", "quand"
        ]):
            return QueryIntent.EVENT
        
        # Historical keywords
        if any(word in query_lower for word in [
            "histoire", "collection", "qui était", "que savez-vous"
        ]):
            return QueryIntent.HISTORICAL
        
        return QueryIntent.GENERAL

    def boost_documents_by_authority(self, documents: List[Document], 
                                   query_intent: QueryIntent, 
                                   query_text: str,
                                   base_scores: List[float] = None) -> List[tuple]:
        """
        Boost document scores based on URL authority
        Returns list of (document, boosted_score) tuples
        """
        if base_scores is None:
            base_scores = [1.0] * len(documents)
        
        boosted_results = []
        
        for doc, base_score in zip(documents, base_scores):
            url = doc.metadata.get('url', '')
            authority_score = self.get_url_authority_score(url, query_intent, query_text)
            
            # Combine base semantic score with authority score
            # Authority gets significant weight for matching patterns
            if authority_score > 0.8:  # High authority
                combined_score = base_score * 0.3 + authority_score * 0.7
            elif authority_score > 0.5:  # Medium authority  
                combined_score = base_score * 0.6 + authority_score * 0.4
            else:  # Low/no authority
                combined_score = base_score * 0.9 + authority_score * 0.1
            
            boosted_results.append((doc, combined_score))
        
        # Sort by boosted score
        boosted_results.sort(key=lambda x: x[1], reverse=True)
        return boosted_results