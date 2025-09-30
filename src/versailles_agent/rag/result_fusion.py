from typing import List, Dict, Any, Optional
from dataclasses import dataclass
import math
from collections import defaultdict
from langchain_core.documents import Document
from .content_classifier import ContentType

@dataclass
class ScoredDocument:
    document: Document
    score: float
    source_retriever: str
    content_type: ContentType
    priority_weight: float = 1.0

class ResultFusion:
    def __init__(self):
        # Priority weights for different content types based on user needs
        self.content_priorities = {
            ContentType.EVENT: 1.0,
            ContentType.TICKET_PRICING: 1.0, 
            ContentType.GUIDED_VISIT: 1.0,
            ContentType.PALACE_LOCATION: 0.8,
            ContentType.GARDEN_LOCATION: 0.8,
            ContentType.HISTORICAL_PERSON: 0.6,
            ContentType.COLLECTION: 0.6,
            ContentType.GENERAL_CULTURAL: 0.4,
            ContentType.PRACTICAL_INFO: 0.7
        }
        
        # Boost scores for time-sensitive information
        self.temporal_boost = {
            ContentType.EVENT: 1.2,  # Events are time-sensitive
            ContentType.TICKET_PRICING: 1.1,  # Prices may change
            ContentType.GUIDED_VISIT: 1.1  # Availability changes
        }
    
    def fuse_results(self, 
                    retriever_results: Dict[str, List[Document]], 
                    query_intent: str,
                    max_results: int = 10) -> List[Document]:
        """
        Fuse results from multiple retrievers with intelligent ranking
        """
        scored_docs = []
        
        # Score documents from each retriever
        for retriever_name, documents in retriever_results.items():
            for i, doc in enumerate(documents):
                score = self._calculate_document_score(doc, i, retriever_name, query_intent)
                
                # Get content type from classification
                classification = doc.metadata.get("classification")
                if classification:
                    content_type = classification.content_type
                    priority_weight = self.content_priorities.get(content_type, 0.5)
                    
                    # Apply temporal boost if applicable
                    temporal_multiplier = self.temporal_boost.get(content_type, 1.0)
                    score *= temporal_multiplier
                else:
                    content_type = ContentType.GENERAL_CULTURAL
                    priority_weight = 0.5
                
                scored_doc = ScoredDocument(
                    document=doc,
                    score=score,
                    source_retriever=retriever_name,
                    content_type=content_type,
                    priority_weight=priority_weight
                )
                scored_docs.append(scored_doc)
        
        # Remove duplicates while keeping highest scored version
        deduplicated = self._deduplicate_documents(scored_docs)
        
        # Apply intent-based boosting
        boosted = self._apply_intent_boosting(deduplicated, query_intent)
        
        # Diversify results to ensure variety
        diversified = self._diversify_results(boosted, max_results)
        
        # Sort by final score and return documents
        final_docs = sorted(diversified, key=lambda x: x.score * x.priority_weight, reverse=True)
        
        return [scored_doc.document for scored_doc in final_docs[:max_results]]
    
    def _calculate_document_score(self, doc: Document, position: int, 
                                retriever_name: str, query_intent: str) -> float:
        """Calculate base score for a document"""
        
        # Start with position-based score (higher position = lower score)
        position_score = 1.0 / (position + 1)
        
        # Get retriever relevance score if available
        retriever_score = doc.metadata.get("relevance_score", 0.5)
        
        # Get classification confidence
        classification = doc.metadata.get("classification")
        classification_confidence = classification.confidence if classification else 0.5
        
        # Combine scores
        base_score = (position_score * 0.3 + 
                     retriever_score * 0.4 + 
                     classification_confidence * 0.3)
        
        # Boost for exact retriever match with intent
        if self._retriever_matches_intent(retriever_name, query_intent):
            base_score *= 1.3
        
        return base_score
    
    def _retriever_matches_intent(self, retriever_name: str, query_intent: str) -> bool:
        """Check if retriever type matches query intent"""
        matches = {
            "event": ["event"],
            "pricing": ["pricing"], 
            "visit": ["visit"],
            "location": ["location"],
            "historical": ["historical"],
            "general": ["general"]
        }
        return retriever_name in matches.get(query_intent, [])
    
    def _deduplicate_documents(self, scored_docs: List[ScoredDocument]) -> List[ScoredDocument]:
        """Remove duplicate documents, keeping the highest scored version"""
        
        # Group by URL (primary key for deduplication)
        url_groups = defaultdict(list)
        for scored_doc in scored_docs:
            url = scored_doc.document.metadata.get("url", "")
            url_groups[url].append(scored_doc)
        
        deduplicated = []
        for url, docs in url_groups.items():
            if len(docs) == 1:
                deduplicated.extend(docs)
            else:
                # Keep the highest scored document
                best_doc = max(docs, key=lambda x: x.score)
                deduplicated.append(best_doc)
        
        return deduplicated
    
    def _apply_intent_boosting(self, scored_docs: List[ScoredDocument], 
                              query_intent: str) -> List[ScoredDocument]:
        """Apply boosting based on query intent and content type alignment"""
        
        intent_content_boosts = {
            "event": {
                ContentType.EVENT: 1.5,
                ContentType.TICKET_PRICING: 1.2,  # Often asked together
                ContentType.GUIDED_VISIT: 1.1
            },
            "pricing": {
                ContentType.TICKET_PRICING: 1.5,
                ContentType.EVENT: 1.2,
                ContentType.GUIDED_VISIT: 1.2
            },
            "visit": {
                ContentType.GUIDED_VISIT: 1.5,
                ContentType.TICKET_PRICING: 1.3,
                ContentType.PALACE_LOCATION: 1.2,
                ContentType.GARDEN_LOCATION: 1.2
            },
            "location": {
                ContentType.PALACE_LOCATION: 1.5,
                ContentType.GARDEN_LOCATION: 1.5,
                ContentType.PRACTICAL_INFO: 1.2
            },
            "historical": {
                ContentType.HISTORICAL_PERSON: 1.5,
                ContentType.COLLECTION: 1.3,
                ContentType.PALACE_LOCATION: 1.1,
                ContentType.GARDEN_LOCATION: 1.1
            }
        }
        
        boosts = intent_content_boosts.get(query_intent, {})
        
        for scored_doc in scored_docs:
            boost = boosts.get(scored_doc.content_type, 1.0)
            scored_doc.score *= boost
        
        return scored_docs
    
    def _diversify_results(self, scored_docs: List[ScoredDocument], 
                          max_results: int) -> List[ScoredDocument]:
        """Ensure diversity in content types for better user experience"""
        
        # Sort by score initially
        sorted_docs = sorted(scored_docs, key=lambda x: x.score * x.priority_weight, reverse=True)
        
        # Track content type distribution
        content_type_counts = defaultdict(int)
        diversified = []
        
        # First pass: include top documents while maintaining diversity
        for doc in sorted_docs:
            content_type = doc.content_type
            
            # Allow more high-priority content types
            max_per_type = self._get_max_per_content_type(content_type, max_results)
            
            if content_type_counts[content_type] < max_per_type:
                diversified.append(doc)
                content_type_counts[content_type] += 1
                
                if len(diversified) >= max_results:
                    break
        
        # Second pass: fill remaining slots with best available docs
        remaining_slots = max_results - len(diversified)
        if remaining_slots > 0:
            remaining_docs = [doc for doc in sorted_docs if doc not in diversified]
            diversified.extend(remaining_docs[:remaining_slots])
        
        return diversified
    
    def _get_max_per_content_type(self, content_type: ContentType, total_results: int) -> int:
        """Get maximum number of documents allowed per content type"""
        
        # High priority types can dominate results
        if content_type in [ContentType.EVENT, ContentType.TICKET_PRICING, ContentType.GUIDED_VISIT]:
            return max(total_results // 2, 3)
        
        # Medium priority types are limited
        elif content_type in [ContentType.PALACE_LOCATION, ContentType.GARDEN_LOCATION, ContentType.PRACTICAL_INFO]:
            return max(total_results // 3, 2)
        
        # Low priority types are further limited
        else:
            return max(total_results // 4, 1)

class AdaptiveFusion(ResultFusion):
    """Enhanced fusion that adapts to user feedback and query patterns"""
    
    def __init__(self):
        super().__init__()
        self.user_preferences = {}  # Could be populated from user interaction data
        self.query_patterns = defaultdict(int)  # Track query frequency
    
    def fuse_with_adaptation(self, retriever_results: Dict[str, List[Document]], 
                           query_intent: str, user_id: Optional[str] = None,
                           max_results: int = 10) -> List[Document]:
        """Fuse results with user preference adaptation"""
        
        # Update query patterns
        self.query_patterns[query_intent] += 1
        
        # Get user preferences if available
        user_prefs = self.user_preferences.get(user_id, {}) if user_id else {}
        
        # Adjust content priorities based on user preferences
        adjusted_priorities = self.content_priorities.copy()
        for content_type, pref_score in user_prefs.items():
            if content_type in adjusted_priorities:
                adjusted_priorities[content_type] *= pref_score
        
        # Temporarily update priorities
        original_priorities = self.content_priorities
        self.content_priorities = adjusted_priorities
        
        try:
            results = self.fuse_results(retriever_results, query_intent, max_results)
        finally:
            self.content_priorities = original_priorities
        
        return results