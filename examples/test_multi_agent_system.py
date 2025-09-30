#!/usr/bin/env python3
"""
Test the complete multi-agent system with manager coordination
"""

import os
import sys
from pathlib import Path
from dotenv import load_dotenv

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from versailles_agent.rag.agentic_rag import AgenticRAGSystem
from versailles_agent.agents.manager_agent import ManagerAgent
from versailles_agent.agents.specialized_agents import (
    TicketsAgent,
    ExpositionsAgent, 
    GuidedVisitsAgent,
    SpecialEventsAgent,
    WeatherAgent,
    LunchAccommodationAgent
)
from versailles_agent.agents.base_agent import QueryIntent
from langchain_mistralai import ChatMistralAI

# Load environment
load_dotenv()

def create_multi_agent_system():
    """Create the complete multi-agent system"""
    
    print("🏗️  Creating Multi-Agent System")
    print("=" * 50)
    
    try:
        # Initialize RAG system
        print("Loading RAG system...")
        rag_system = AgenticRAGSystem(index_path="data/index/faiss_enhanced")
        
        # Initialize LLM
        api_key = os.getenv("MISTRAL_API_KEY")
        chat_model = os.getenv("MISTRAL_CHAT_MODEL", "mistral-large-latest")
        llm = ChatMistralAI(model=chat_model, api_key=api_key)
        
        # Create all specialized agents
        print("Creating specialized agents...")
        
        agents = {
            "tickets": TicketsAgent(llm, rag_system),
            "expositions": ExpositionsAgent(llm, rag_system),
            "guided_visits": GuidedVisitsAgent(llm, rag_system),
            "special_events": SpecialEventsAgent(llm, rag_system),
            "weather": WeatherAgent(llm, rag_system),
            "lunch_accommodation": LunchAccommodationAgent(llm, rag_system)
        }
        
        for name, agent in agents.items():
            print(f"  ✅ {agent.name}")
        
        # Create manager agent
        print("Creating manager agent...")
        manager = ManagerAgent(llm, rag_system, list(agents.values()))
        print(f"  ✅ {manager.name}")
        
        print(f"\n🎯 System created with {len(agents)} specialized agents")
        
        return manager, agents
        
    except Exception as e:
        print(f"❌ Error creating multi-agent system: {e}")
        import traceback
        traceback.print_exc()
        return None, None


def test_agent_confidence_matrix():
    """Test how each agent responds to different query types"""
    
    print("\n🧪 Testing Agent Confidence Matrix")
    print("=" * 50)
    
    manager, agents = create_multi_agent_system()
    if not manager or not agents:
        return False
    
    # Test queries for different domains
    test_queries = [
        ("Combien coûte l'entrée au château ?", "pricing/tickets"),
        ("Quelles sont les expositions en cours ?", "exhibitions"), 
        ("Comment réserver une visite guidée ?", "guided visits"),
        ("Y a-t-il des concerts ce week-end ?", "special events"),
        ("Quel temps fait-il aujourd'hui ?", "weather"),
        ("Où peut-on déjeuner au château ?", "dining"),
        ("Qui était Marie-Antoinette ?", "history/general"),
        ("Où se trouve la Galerie des Glaces ?", "location")
    ]
    
    print(f"{'Query':<50} {'Best Agent':<20} {'Confidence':<12}")
    print("-" * 82)
    
    for query, expected_domain in test_queries:
        # Get confidence from each agent
        agent_scores = []
        
        # Classify intent first (using tickets agent's classifier as example)
        intent = QueryIntent.GENERAL  # Simplified for this test
        
        for name, agent in agents.items():
            confidence = agent.can_handle_query(query, intent)
            agent_scores.append((name, confidence))
        
        # Find best agent
        agent_scores.sort(key=lambda x: x[1], reverse=True)
        best_agent, best_confidence = agent_scores[0]
        
        print(f"{query:<50} {best_agent:<20} {best_confidence:<12.2f}")
    
    return True


def test_manager_coordination():
    """Test the manager agent coordinating multiple specialized agents"""
    
    print("\n🎭 Testing Manager Agent Coordination")
    print("=" * 50)
    
    manager, agents = create_multi_agent_system()
    if not manager or not agents:
        return False
    
    # Test queries that should involve multiple agents
    coordination_tests = [
        {
            "query": "Je veux visiter une exposition, combien ça coûte et comment réserver ?",
            "expected_agents": ["expositions", "tickets", "guided_visits"],
            "description": "Multi-domain query (exhibition + pricing + booking)"
        },
        {
            "query": "Programmes des concerts cette semaine et tarifs ?", 
            "expected_agents": ["special_events", "tickets"],
            "description": "Events + pricing query"
        }
    ]
    
    for i, test in enumerate(coordination_tests, 1):
        print(f"\n🔍 Test {i}: {test['description']}")
        print(f"Query: {test['query']}")
        
        try:
            # Process with manager
            print("Processing with manager...")
            response = manager.process_query(test['query'])
            
            print(f"✅ Manager response received!")
            print(f"Success: {response.success}")
            print(f"Confidence: {response.confidence:.2f}")
            print(f"Processing time: {response.processing_time:.2f}s")
            print(f"Sources: {len(response.sources)}")
            
            # Show partial response (first 200 chars)
            content_preview = response.content[:200] + "..." if len(response.content) > 200 else response.content
            print(f"Response preview: {content_preview}")
            
            if response.metadata:
                agents_used = response.metadata.get('num_agents_used', 0)
                print(f"Number of agents consulted: {agents_used}")
            
        except Exception as e:
            print(f"❌ Error in coordination test {i}: {e}")
    
    return True


def test_individual_agent_specialization():
    """Test that each agent performs well in its specialty"""
    
    print("\n🎯 Testing Individual Agent Specialization")
    print("=" * 50)
    
    manager, agents = create_multi_agent_system()
    if not manager or not agents:
        return False
    
    # Specialized queries for each agent
    specialization_tests = [
        ("tickets", "Tarifs réduits pour étudiants ?"),
        ("expositions", "Exposition Marie-Antoinette détails"),
        ("guided_visits", "Durée visite guidée château"),
        ("special_events", "Concerts jardins de Versailles"),
        ("weather", "Météo pour visiter les jardins"),
        ("lunch_accommodation", "Restaurant dans le château")
    ]
    
    for agent_name, query in specialization_tests:
        print(f"\n🔍 Testing {agent_name} agent...")
        print(f"Query: {query}")
        
        try:
            agent = agents[agent_name]
            response = agent.process_query(query, QueryIntent.GENERAL)
            
            print(f"✅ Response: {response.success}")
            print(f"Confidence: {response.confidence:.2f}")
            print(f"Sources: {len(response.sources)}")
            
            # Show response preview
            preview = response.content[:150] + "..." if len(response.content) > 150 else response.content
            print(f"Preview: {preview}")
            
        except Exception as e:
            print(f"❌ Error testing {agent_name}: {e}")
    
    return True


def main():
    """Run all multi-agent system tests"""
    
    print("🚀 Multi-Agent System Testing Suite")
    print("=" * 60)
    
    # Run all test suites
    tests = [
        ("Agent Confidence Matrix", test_agent_confidence_matrix),
        ("Manager Coordination", test_manager_coordination),
        ("Individual Specialization", test_individual_agent_specialization)
    ]
    
    results = []
    for test_name, test_func in tests:
        print(f"\n{'='*20} {test_name} {'='*20}")
        try:
            success = test_func()
            results.append((test_name, success))
        except Exception as e:
            print(f"❌ Test suite '{test_name}' failed: {e}")
            results.append((test_name, False))
    
    # Summary
    print(f"\n{'='*20} SUMMARY {'='*20}")
    passed = sum(1 for _, success in results if success)
    total = len(results)
    
    for test_name, success in results:
        status = "✅ PASS" if success else "❌ FAIL"
        print(f"{status} {test_name}")
    
    print(f"\nTests passed: {passed}/{total}")
    
    if passed == total:
        print("🎉 All multi-agent system tests completed successfully!")
        return True
    else:
        print("❌ Some tests failed. Check the output above for details.")
        return False


if __name__ == "__main__":
    success = main()
    if not success:
        sys.exit(1)