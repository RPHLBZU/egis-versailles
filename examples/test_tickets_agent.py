#!/usr/bin/env python3
"""
Test script for the Tickets Agent
"""

import os
import sys
from pathlib import Path
from dotenv import load_dotenv

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from versailles_agent.rag.agentic_rag import AgenticRAGSystem
from versailles_agent.agents.specialized_agents import TicketsAgent
from versailles_agent.agents.base_agent import QueryIntent
from langchain_mistralai import ChatMistralAI

# Load environment
load_dotenv()

def test_tickets_agent():
    """Test the Tickets Agent independently"""
    
    print("🎫 Testing Tickets Agent")
    print("=" * 50)
    
    try:
        # Initialize RAG system with enhanced index
        print("Loading RAG system...")
        rag_system = AgenticRAGSystem(index_path="data/index/faiss_enhanced")
        
        # Initialize LLM
        api_key = os.getenv("MISTRAL_API_KEY")
        chat_model = os.getenv("MISTRAL_CHAT_MODEL", "mistral-large-latest")
        llm = ChatMistralAI(model=chat_model, api_key=api_key)
        
        # Create tickets agent
        tickets_agent = TicketsAgent(llm, rag_system)
        
        print(f"✅ Tickets Agent initialized: {tickets_agent.name}")
        print(f"Supported intents: {[i.value for i in tickets_agent.supported_intents]}")
        print(f"Keywords: {tickets_agent.keywords[:5]}...")  # Show first 5 keywords
        
        # Test queries
        test_queries = [
            ("Combien coûte l'entrée au château ?", QueryIntent.PRICING),
            ("Tarifs billets Versailles", QueryIntent.TICKETS), 
            ("Y a-t-il des réductions pour les étudiants ?", QueryIntent.GENERAL),
            ("Prix exposition Marie-Antoinette", QueryIntent.GENERAL),
            ("Marie-Antoinette était une reine", QueryIntent.HISTORY)  # Should have low confidence
        ]
        
        print("\n🧪 Testing query confidence...")
        print("-" * 30)
        
        for query, intent in test_queries:
            confidence = tickets_agent.can_handle_query(query, intent)
            print(f"Query: '{query[:40]}...'")
            print(f"Intent: {intent.value}")
            print(f"Confidence: {confidence:.2f}")
            print()
        
        # Process a real query
        print("🔍 Processing real query...")
        print("-" * 30)
        
        test_query = "Combien coûte l'entrée au château de Versailles ?"
        intent = QueryIntent.PRICING
        
        print(f"Query: {test_query}")
        print(f"Intent: {intent.value}")
        print("\nProcessing...")
        
        response = tickets_agent.process_query(test_query, intent)
        
        print(f"\n✅ Response received!")
        print(f"Success: {response.success}")
        print(f"Confidence: {response.confidence:.2f}")
        print(f"Processing time: {response.processing_time:.2f}s")
        print(f"Sources found: {len(response.sources)}")
        
        print("\n📝 Response content:")
        print("-" * 20)
        print(response.content)
        
        if response.sources:
            print(f"\n📚 Top sources:")
            for i, doc in enumerate(response.sources[:3], 1):
                url = doc.metadata.get('url', 'No URL')
                content_preview = doc.page_content[:100].replace('\n', ' ')
                print(f"{i}. {url}")
                print(f"   Preview: {content_preview}...")
        
        print(f"\n🔧 Metadata: {response.metadata}")
        
        return True
        
    except Exception as e:
        print(f"❌ Error testing tickets agent: {e}")
        import traceback
        traceback.print_exc()
        return False


if __name__ == "__main__":
    success = test_tickets_agent()
    if success:
        print("\n🎉 Tickets Agent test completed successfully!")
    else:
        print("\n❌ Tickets Agent test failed!")
        sys.exit(1)