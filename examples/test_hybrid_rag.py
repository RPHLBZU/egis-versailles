#!/usr/bin/env python3
"""
Test script comparing original agentic RAG with enhanced hybrid RAG system
"""

import os
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from versailles_agent.rag import AgenticRAGSystem

def test_retrieval_methods():
    """Test and compare different retrieval methods"""
    
    # Initialize the system
    enhanced_index_path = "data/index/faiss_enhanced"
    
    if not Path(enhanced_index_path).exists():
        print("Enhanced index not found. Please run 'make demo' first to create it.")
        return
    
    print("Loading AgenticRAG system...")
    rag_system = AgenticRAGSystem(index_path=enhanced_index_path)
    
    # Test queries that should benefit from URL authority boosting
    test_queries = [
        {
            "query": "Quelles sont les expositions en cours au château de Versailles ?",
            "description": "Current exhibitions query - should prioritize /actualites/expositions URLs"
        },
        {
            "query": "Qui était Marie-Antoinette ?",
            "description": "Marie-Antoinette query - should prioritize /grands-personnages/marie-antoinette URLs"  
        },
        {
            "query": "Combien coûte un billet d'entrée ?",
            "description": "Pricing query - should prioritize pricing-related URLs"
        },
        {
            "query": "Où se trouve la Galerie des Glaces ?",
            "description": "Location query - should prioritize domain/chateau URLs"
        }
    ]
    
    for i, test_case in enumerate(test_queries, 1):
        query = test_case["query"]
        description = test_case["description"]
        
        print(f"\n{'='*80}")
        print(f"TEST {i}: {description}")
        print(f"Query: {query}")
        print(f"{'='*80}")
        
        # Compare different retrieval methods
        comparison = rag_system.get_retrieval_comparison(query, k=5)
        
        for method_name, method_results in comparison.items():
            print(f"\n--- {method_name.upper()} METHOD ---")
            
            if 'error' in method_results:
                print(f"Error: {method_results['error']}")
                continue
            
            results = method_results['results']
            print(f"Retrieved {len(results)} results")
            
            if 'stats' in method_results:
                stats = method_results['stats']
                print(f"Authority distribution: {stats.get('authority_distribution', {})}")
                print(f"URL distribution: {list(stats.get('url_distribution', {}).keys())[:3]}...")
            
            # Show top 3 results with URLs
            for j, doc in enumerate(results[:3], 1):
                url = doc.metadata.get('url', 'No URL')
                content_preview = doc.page_content[:150] + "..." if len(doc.page_content) > 150 else doc.page_content
                query_intent = doc.metadata.get('query_intent', 'unknown')
                
                print(f"\n  {j}. [{query_intent}] {url}")
                print(f"     {content_preview}")

def test_specific_authority_cases():
    """Test specific cases where URL authority should make a big difference"""
    
    enhanced_index_path = "data/index/faiss_enhanced" 
    rag_system = AgenticRAGSystem(index_path=enhanced_index_path)
    
    print(f"\n{'='*80}")
    print("TESTING SPECIFIC AUTHORITY CASES")
    print(f"{'='*80}")
    
    # Test authority-first vs regular retrieval
    queries_to_test = [
        "Marie-Antoinette reine de France",
        "expositions temporaires Versailles 2024",  
        "tarifs étudiants château de Versailles"
    ]
    
    for query in queries_to_test:
        print(f"\n--- Testing: {query} ---")
        
        print("\n1. REGULAR HYBRID RETRIEVAL:")
        hybrid_results = rag_system.retrieve_hybrid(query, k=3)
        for i, doc in enumerate(hybrid_results, 1):
            url = doc.metadata.get('url', 'No URL')
            print(f"   {i}. {url}")
        
        print("\n2. AUTHORITY-FIRST RETRIEVAL:")
        authority_results = rag_system.retrieve_authority_first(query, k=3)
        for i, doc in enumerate(authority_results, 1):
            url = doc.metadata.get('url', 'No URL')
            print(f"   {i}. {url}")

def analyze_url_patterns():
    """Analyze what URLs are in the index"""
    
    enhanced_index_path = "data/index/faiss_enhanced"
    rag_system = AgenticRAGSystem(index_path=enhanced_index_path)
    
    print(f"\n{'='*80}")
    print("ANALYZING URL PATTERNS IN INDEX")  
    print(f"{'='*80}")
    
    # Get sample of documents to analyze URL patterns
    sample_results = rag_system.vectorstore.similarity_search("Versailles", k=100)
    
    url_patterns = {}
    for doc in sample_results:
        url = doc.metadata.get('url', 'No URL')
        if url != 'No URL':
            # Extract URL pattern
            parts = url.replace('https://www.chateauversailles.fr', '').split('/')
            if len(parts) >= 2:
                pattern = '/'.join(parts[:3])  # First 2 path segments
                url_patterns[pattern] = url_patterns.get(pattern, 0) + 1
    
    print("Most common URL patterns:")
    sorted_patterns = sorted(url_patterns.items(), key=lambda x: x[1], reverse=True)
    for pattern, count in sorted_patterns[:15]:
        print(f"  {pattern}: {count} documents")

def main():
    try:
        # Test retrieval methods comparison
        test_retrieval_methods()
        
        # Test specific authority cases
        test_specific_authority_cases()
        
        # Analyze URL patterns
        analyze_url_patterns()
        
    except Exception as e:
        print(f"Error: {e}")
        print("Make sure MISTRAL_API_KEY is set and enhanced index exists")
        return 1
    
    return 0

if __name__ == "__main__":
    exit(main())