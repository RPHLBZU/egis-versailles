"""
Hybrid retrieval system combining semantic similarity with URL authority
"""
from typing import List, Dict, Any, Optional, Tuple
import os
import logging
from langchain_core.documents import Document
from langchain_community.vectorstores import FAISS
from langchain_mistralai import MistralAIEmbeddings
from .url_authority import URLAuthority, QueryIntent

class HybridRetriever:
    """
    Advanced retriever that combines:
    1. Classic vector similarity search
    2. URL authority-based boosting  
    3. Content type filtering
    4. Multi-stage retrieval
    """
    
    def __init__(self, vectorstore: FAISS, embeddings: MistralAIEmbeddings):
        self.vectorstore = vectorstore
        self.embeddings = embeddings
        self.url_authority = URLAuthority()
        
    def retrieve_hybrid(self, 
                       query: str, 
                       k: int = 10,
                       authority_boost: bool = True,
                       diversity_filter: bool = True) -> List[Document]:
        """
        Main hybrid retrieval method
        """
        
        # Step 1: Detect query intent
        query_intent = self.url_authority.detect_query_intent(query)
        
        # Step 2: Get more candidates using classic vector search
        candidate_k = min(k * 3, 100)  # Get 3x more candidates for filtering
        semantic_results = self._semantic_search(query, candidate_k)
        if os.getenv("RAG_DEBUG", "0") in ("1", "true", "True"):
            logging.info("HybridRetriever: semantic_results=%d for query='%s'", len(semantic_results), query)
        
        # Step 3: Apply URL authority boosting
        if authority_boost:
            boosted_results = self.url_authority.boost_documents_by_authority(
                [doc for doc, _ in semantic_results],
                query_intent,
                query,
                [score for _, score in semantic_results]
            )
        else:
            boosted_results = [(doc, score) for doc, score in semantic_results]
        if os.getenv("RAG_DEBUG", "0") in ("1", "true", "True"):
            logging.info("HybridRetriever: boosted_results=%d", len(boosted_results))
        
        # Step 4: Apply diversity filtering to avoid too many results from same URL
        if diversity_filter:
            filtered_results = self._apply_diversity_filter(boosted_results)
        else:
            filtered_results = boosted_results
        if os.getenv("RAG_DEBUG", "0") in ("1", "true", "True"):
            logging.info("HybridRetriever: filtered_results=%d", len(filtered_results))
        
        # Step 5: Return top k results
        final_results = [doc for doc, _ in filtered_results[:k]]
        
        # Step 6: Enrich with query metadata
        for doc in final_results:
            doc.metadata['query_intent'] = query_intent.value
            doc.metadata['hybrid_retrieval'] = True
        
        return final_results
    
    def _semantic_search(self, query: str, k: int) -> List[Tuple[Document, float]]:
        """Perform classic vector similarity search"""
        try:
            # Use similarity_search_with_score for getting similarity scores
            results_with_scores = self.vectorstore.similarity_search_with_score(query, k=k)
            
            # Convert similarity distances to scores (higher is better)
            # FAISS returns L2 distances, so smaller distance = higher similarity
            max_distance = max(score for _, score in results_with_scores) if results_with_scores else 1.0
            
            semantic_results = []
            for doc, distance in results_with_scores:
                # Convert distance to similarity score (0-1, higher is better)
                similarity_score = max(0, (max_distance - distance) / max_distance) if max_distance > 0 else 1.0
                semantic_results.append((doc, similarity_score))
            
            return semantic_results
        except Exception as e:
            print(f"Error in semantic search: {e}")
            # Fallback to regular similarity search
            results = self.vectorstore.similarity_search(query, k=k)
            return [(doc, 1.0) for doc in results]
    
    def _apply_diversity_filter(self, results: List[Tuple[Document, float]], 
                               max_per_url: int = 3) -> List[Tuple[Document, float]]:
        """
        Apply diversity filtering to avoid too many results from the same base URL
        """
        url_counts = {}
        filtered_results = []
        
        for doc, score in results:
            url = doc.metadata.get('url', '')
            base_url = self._get_base_url(url)
            
            if url_counts.get(base_url, 0) < max_per_url:
                filtered_results.append((doc, score))
                url_counts[base_url] = url_counts.get(base_url, 0) + 1
            
        return filtered_results
    
    def _get_base_url(self, url: str) -> str:
        """Extract base URL for diversity filtering"""
        if not url:
            return "unknown"
        
        # Remove query parameters and fragments
        base_url = url.split('?')[0].split('#')[0]
        
        # Group similar URLs (e.g., different pages about same topic)
        url_parts = base_url.split('/')
        if len(url_parts) > 4:
            # Keep domain + first 2 path segments for grouping
            return '/'.join(url_parts[:5])
        
        return base_url
    
    def retrieve_authority_first(self, 
                                query: str, 
                                k: int = 10) -> List[Document]:
        """
        Authority-first retrieval: prioritize authoritative sources, 
        then fill with semantic matches
        """
        
        query_intent = self.url_authority.detect_query_intent(query)
        
        # Get larger candidate set
        candidates = self._semantic_search(query, k * 4)
        
        # Separate high-authority and regular results
        high_authority = []
        regular_results = []
        
        for doc, score in candidates:
            url = doc.metadata.get('url', '')
            authority_score = self.url_authority.get_url_authority_score(
                url, query_intent, query
            )
            
            if authority_score > 0.7:  # High authority threshold
                high_authority.append((doc, score * (1 + authority_score)))
            else:
                regular_results.append((doc, score))
        
        # Sort each group by score
        high_authority.sort(key=lambda x: x[1], reverse=True)
        regular_results.sort(key=lambda x: x[1], reverse=True)
        
        # Combine: authority first, then regular to fill up to k
        final_results = []
        
        # Add high-authority results first
        authority_count = min(len(high_authority), k)
        final_results.extend([doc for doc, _ in high_authority[:authority_count]])
        
        # Fill remaining slots with regular results
        remaining_slots = k - authority_count
        if remaining_slots > 0:
            # Avoid duplicates
            used_urls = {doc.metadata.get('url', '') for doc in final_results}
            for doc, _ in regular_results:
                if len(final_results) >= k:
                    break
                if doc.metadata.get('url', '') not in used_urls:
                    final_results.append(doc)
                    used_urls.add(doc.metadata.get('url', ''))
        
        # Add metadata
        for doc in final_results:
            doc.metadata['query_intent'] = query_intent.value
            doc.metadata['retrieval_method'] = 'authority_first'
        
        return final_results
    
    def get_retrieval_stats(self, results: List[Document]) -> Dict[str, Any]:
        """Get statistics about retrieval results"""
        
        url_distribution = {}
        authority_distribution = {}
        
        for doc in results:
            url = doc.metadata.get('url', 'unknown')
            base_url = self._get_base_url(url)
            url_distribution[base_url] = url_distribution.get(base_url, 0) + 1
            
            # Check authority level
            query_intent = QueryIntent(doc.metadata.get('query_intent', 'general'))
            authority_score = self.url_authority.get_url_authority_score(
                url, query_intent, ""
            )
            
            if authority_score > 0.8:
                level = 'high_authority'
            elif authority_score > 0.5:
                level = 'medium_authority'  
            else:
                level = 'low_authority'
                
            authority_distribution[level] = authority_distribution.get(level, 0) + 1
        
        return {
            'total_results': len(results),
            'url_distribution': url_distribution,
            'authority_distribution': authority_distribution
        }