#!/usr/bin/env python3
"""
Demo script showing how to use the Agentic RAG system for Versailles
"""

import os
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from versailles_agent.rag import AgenticRAGSystem, create_enhanced_index

def demo_queries():
    """Demonstrate different types of queries"""
    return [
        # Event queries
        "Quelles sont les expositions en cours au château de Versailles ?",
        "Y a-t-il des concerts ce mois-ci ?",
        "Quand ont lieu les Grandes Eaux Musicales ?",
        
        # Pricing queries  
        "Combien coûte un billet d'entrée ?",
        "Quel est le tarif pour les étudiants ?",
        "Y a-t-il des réductions disponibles ?",
        
        # Visit queries
        "Comment réserver une visite guidée ?",
        "Quelles sont les visites guidées disponibles ?",
        "Combien de temps dure une visite du château ?",
        
        # Location queries
        "Où se trouve la Galerie des Glaces ?",
        "Comment accéder au domaine de Trianon ?",
        "Où sont situés les jardins à la française ?",
        
        # Historical queries
        "Qui était Marie-Antoinette ?",
        "Que savez-vous sur Louis XIV ?",
        "Quelles sont les collections du château ?"
    ]

def main():
    try:
        # Check if enhanced index exists, create if not
        enhanced_index_path = "data/index/faiss_enhanced"
        
        if not Path(enhanced_index_path).exists():
            print("Enhanced index not found, creating...")
            rag_system = create_enhanced_index()
        else:
            print("Loading existing enhanced index...")
            rag_system = AgenticRAGSystem(index_path=enhanced_index_path)
        
        # Show system stats
        stats = rag_system.get_system_stats()
        print(f"\n=== System Statistics ===")
        print(f"Total documents: {stats['total_documents']}")
        print(f"Available retrievers: {', '.join(stats['available_retrievers'])}")
        print(f"Content distribution: {stats['content_type_distribution']}")
        
        # Demo queries
        queries = demo_queries()
        
        print(f"\n=== Demo Queries ===")
        for i, query in enumerate(queries, 1):
            print(f"\n--- Query {i} ---")
            print(f"Q: {query}")
            
            # Retrieve with agentic system
            results = rag_system.retrieve(query, k=3, use_llm_routing=True)
            
            print(f"Retrieved {len(results)} results:")
            
            for j, doc in enumerate(results, 1):
                intent = doc.metadata.get("query_intent", "unknown")
                content_type = doc.metadata.get("content_type", "unknown") 
                source = doc.metadata.get("retriever_source", "unknown")
                preview = doc.metadata.get("content_preview", doc.page_content[:100])
                
                print(f"  {j}. [{intent}|{content_type}|{source}] {preview}...")
                
                # Show extracted structured info if available
                if "event_info" in doc.metadata and doc.metadata["event_info"]:
                    print(f"     Event info: {doc.metadata['event_info']}")
                if "pricing_info" in doc.metadata and doc.metadata["pricing_info"]:
                    print(f"     Pricing info: {doc.metadata['pricing_info']}")
        
        # Interactive mode
        print(f"\n=== Interactive Mode ===")
        print("Enter your questions about Versailles (type 'quit' to exit):")
        
        while True:
            user_query = input("\nYour question: ").strip()
            if user_query.lower() in ['quit', 'exit', 'q']:
                break
                
            if not user_query:
                continue
            
            results = rag_system.retrieve(user_query, k=5, use_llm_routing=True)
            
            print(f"\nFound {len(results)} relevant results:")
            for i, doc in enumerate(results, 1):
                intent = doc.metadata.get("query_intent", "general")
                content_type = doc.metadata.get("content_type", "general")
                url = doc.metadata.get("url", "")
                preview = doc.metadata.get("content_preview", doc.page_content[:200])
                
                print(f"\n{i}. [{intent}|{content_type}]")
                print(f"   {preview}")
                if url:
                    print(f"   Source: {url}")
    
    except Exception as e:
        print(f"Error: {e}")
        print("Make sure MISTRAL_API_KEY is set and data files exist")
        return 1
    
    return 0

if __name__ == "__main__":
    exit(main())