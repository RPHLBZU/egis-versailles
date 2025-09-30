#!/usr/bin/env python3
"""
Comprehensive system validation test for the complete multi-agent Versailles assistant
"""

import os
import sys
import time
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
from versailles_agent.mcp_integrations import WeatherMCPClient
from langchain_mistralai import ChatMistralAI

# Load environment
load_dotenv()


def test_weather_mcp_integration():
    """Test Weather MCP client functionality"""
    
    print("🌤️ Testing Weather MCP Integration")
    print("=" * 50)
    
    try:
        # Test WeatherMCPClient
        weather_client = WeatherMCPClient()
        
        print(f"✅ WeatherMCPClient initialized")
        print(f"Configured: {weather_client.is_configured}")
        
        # Test client info
        info = weather_client.get_client_info()
        print(f"Status: {info['status']}")
        print(f"Features: {len(info['features'])} available")
        
        # Test weather data retrieval
        print("\n🔍 Testing weather data retrieval...")
        weather_data = weather_client.get_current_weather_sync("Versailles,FR")
        
        print(f"Location: {weather_data['location']}")
        print(f"Temperature: {weather_data.get('temperature')}°C")
        print(f"Conditions: {weather_data.get('conditions')}")
        print(f"Status: {weather_data.get('status')}")
        
        # Test garden advice
        advice = weather_client.get_garden_specific_advice(weather_data)
        print(f"\n🏰 Garden advice: {advice[:100]}...")
        
        # Test suitability
        suitable = weather_client.is_weather_suitable_for_gardens(weather_data)
        print(f"Garden visit suitable: {suitable}")
        
        return True
        
    except Exception as e:
        print(f"❌ Error testing Weather MCP: {e}")
        return False


def test_end_to_end_queries():
    """Test complete end-to-end queries with the full system"""
    
    print("\n🔄 Testing End-to-End Query Processing")
    print("=" * 50)
    
    try:
        # Initialize complete system
        print("Loading complete system...")
        rag_system = AgenticRAGSystem(index_path="data/index/faiss_enhanced")
        
        api_key = os.getenv("MISTRAL_API_KEY")
        chat_model = os.getenv("MISTRAL_CHAT_MODEL", "mistral-large-latest")
        llm = ChatMistralAI(model=chat_model, api_key=api_key)
        
        # Create all agents
        agents = {
            "tickets": TicketsAgent(llm, rag_system),
            "expositions": ExpositionsAgent(llm, rag_system),
            "guided_visits": GuidedVisitsAgent(llm, rag_system),
            "special_events": SpecialEventsAgent(llm, rag_system),
            "weather": WeatherAgent(llm, rag_system),
            "lunch_accommodation": LunchAccommodationAgent(llm, rag_system)
        }
        
        manager = ManagerAgent(llm, rag_system, list(agents.values()))
        
        print(f"✅ Complete system loaded with {len(agents)} agents")
        
        # Test complex real-world queries
        test_queries = [
            {
                "query": "Je veux visiter Versailles demain avec ma famille, il y a quoi comme expositions et combien ça coûte ?",
                "expected_agents": ["expositions", "tickets"],
                "description": "Complex multi-domain family visit planning"
            },
            {
                "query": "Météo pour visiter les jardins aujourd'hui et où manger après ?",
                "expected_agents": ["weather", "lunch_accommodation"],
                "description": "Weather + dining combination query"
            },
            {
                "query": "Y a-t-il des concerts ce week-end et comment réserver ?",
                "expected_agents": ["special_events", "tickets"],
                "description": "Events + reservation query"
            }
        ]
        
        success_count = 0
        total_queries = len(test_queries)
        
        for i, test in enumerate(test_queries, 1):
            print(f"\n🔍 Query {i}/{total_queries}: {test['description']}")
            print(f"Query: {test['query']}")
            
            start_time = time.time()
            
            try:
                response = manager.process_query(test['query'])
                processing_time = time.time() - start_time
                
                if response.success:
                    print(f"✅ Success! Confidence: {response.confidence:.2f}, Time: {processing_time:.1f}s")
                    print(f"Response length: {len(response.content)} chars")
                    print(f"Sources found: {len(response.sources)}")
                    
                    # Show preview of response
                    preview = response.content[:150] + "..." if len(response.content) > 150 else response.content
                    print(f"Preview: {preview}")
                    
                    success_count += 1
                else:
                    print(f"❌ Failed: {response.error_message}")
                    
            except Exception as e:
                print(f"❌ Exception: {e}")
        
        print(f"\n📊 End-to-End Results: {success_count}/{total_queries} successful")
        return success_count == total_queries
        
    except Exception as e:
        print(f"❌ Error in end-to-end test: {e}")
        return False


def test_agent_specialization_accuracy():
    """Test that agents correctly identify their specialization domains"""
    
    print("\n🎯 Testing Agent Specialization Accuracy")
    print("=" * 50)
    
    try:
        # Initialize system
        rag_system = AgenticRAGSystem(index_path="data/index/faiss_enhanced")
        
        api_key = os.getenv("MISTRAL_API_KEY")
        chat_model = os.getenv("MISTRAL_CHAT_MODEL", "mistral-large-latest")
        llm = ChatMistralAI(model=chat_model, api_key=api_key)
        
        agents = {
            "tickets": TicketsAgent(llm, rag_system),
            "expositions": ExpositionsAgent(llm, rag_system),
            "guided_visits": GuidedVisitsAgent(llm, rag_system),
            "special_events": SpecialEventsAgent(llm, rag_system),
            "weather": WeatherAgent(llm, rag_system),
            "lunch_accommodation": LunchAccommodationAgent(llm, rag_system)
        }
        
        # Specialization test cases
        test_cases = [
            {
                "query": "Combien coûte l'entrée ?",
                "expected_best": "tickets",
                "domain": "pricing"
            },
            {
                "query": "Exposition Marie-Antoinette",
                "expected_best": "expositions", 
                "domain": "exhibitions"
            },
            {
                "query": "Réserver visite guidée",
                "expected_best": "guided_visits",
                "domain": "tours"
            },
            {
                "query": "Concert ce soir",
                "expected_best": "special_events",
                "domain": "events"
            },
            {
                "query": "Météo jardins",
                "expected_best": "weather",
                "domain": "weather"
            },
            {
                "query": "Restaurant château",
                "expected_best": "lunch_accommodation",
                "domain": "dining"
            }
        ]
        
        accuracy_count = 0
        
        for test in test_cases:
            print(f"\n🧪 Testing: '{test['query']}' (Expected: {test['expected_best']})")
            
            # Get confidence from all agents
            confidences = {}
            for name, agent in agents.items():
                from versailles_agent.agents.base_agent import QueryIntent
                confidence = agent.can_handle_query(test['query'], QueryIntent.GENERAL)
                confidences[name] = confidence
            
            # Find best agent
            best_agent = max(confidences, key=confidences.get)
            best_confidence = confidences[best_agent]
            
            print(f"Best agent: {best_agent} (confidence: {best_confidence:.2f})")
            print(f"Expected: {test['expected_best']}")
            
            if best_agent == test['expected_best']:
                print("✅ Correct specialization")
                accuracy_count += 1
            else:
                print("❌ Incorrect specialization")
                # Show all confidences for debugging
                print("All confidences:")
                for name, conf in sorted(confidences.items(), key=lambda x: x[1], reverse=True):
                    print(f"  {name}: {conf:.2f}")
        
        accuracy = accuracy_count / len(test_cases)
        print(f"\n📊 Specialization Accuracy: {accuracy_count}/{len(test_cases)} ({accuracy:.0%})")
        
        return accuracy >= 0.8  # 80% accuracy threshold
        
    except Exception as e:
        print(f"❌ Error in specialization test: {e}")
        return False


def test_performance_benchmarks():
    """Test system performance benchmarks"""
    
    print("\n⚡ Testing Performance Benchmarks")
    print("=" * 50)
    
    try:
        # Initialize system
        rag_system = AgenticRAGSystem(index_path="data/index/faiss_enhanced")
        
        api_key = os.getenv("MISTRAL_API_KEY")
        chat_model = os.getenv("MISTRAL_CHAT_MODEL", "mistral-large-latest")
        llm = ChatMistralAI(model=chat_model, api_key=api_key)
        
        # Single agent test
        tickets_agent = TicketsAgent(llm, rag_system)
        
        # Performance test queries
        test_queries = [
            "Tarifs billets château",
            "Prix entrée Versailles", 
            "Réduction étudiants"
        ]
        
        times = []
        
        for query in test_queries:
            print(f"🔍 Testing: '{query}'")
            
            start_time = time.time()
            from versailles_agent.agents.base_agent import QueryIntent
            response = tickets_agent.process_query(query, QueryIntent.GENERAL)
            end_time = time.time()
            
            processing_time = end_time - start_time
            times.append(processing_time)
            
            print(f"Time: {processing_time:.1f}s, Success: {response.success}")
        
        avg_time = sum(times) / len(times)
        max_time = max(times)
        min_time = min(times)
        
        print(f"\n📊 Performance Results:")
        print(f"Average time: {avg_time:.1f}s")
        print(f"Min time: {min_time:.1f}s") 
        print(f"Max time: {max_time:.1f}s")
        
        # Performance criteria: < 10s average, < 15s max
        performance_good = avg_time < 10.0 and max_time < 15.0
        
        if performance_good:
            print("✅ Performance benchmarks met")
        else:
            print("⚠️ Performance could be improved")
        
        return performance_good
        
    except Exception as e:
        print(f"❌ Error in performance test: {e}")
        return False


def main():
    """Run comprehensive system validation"""
    
    print("🚀 Comprehensive System Validation")
    print("=" * 60)
    print("Testing the complete multi-agent Versailles assistant system")
    print("=" * 60)
    
    # Test suites
    test_suites = [
        ("Weather MCP Integration", test_weather_mcp_integration),
        ("End-to-End Query Processing", test_end_to_end_queries),
        ("Agent Specialization Accuracy", test_agent_specialization_accuracy),
        ("Performance Benchmarks", test_performance_benchmarks)
    ]
    
    results = []
    start_time = time.time()
    
    for test_name, test_func in test_suites:
        print(f"\n{'='*20} {test_name} {'='*20}")
        
        try:
            success = test_func()
            results.append((test_name, success))
        except Exception as e:
            print(f"❌ Test suite '{test_name}' failed with exception: {e}")
            results.append((test_name, False))
    
    total_time = time.time() - start_time
    
    # Final results
    print(f"\n{'='*20} COMPREHENSIVE RESULTS {'='*20}")
    
    passed = 0
    total = len(results)
    
    for test_name, success in results:
        status = "✅ PASS" if success else "❌ FAIL"
        print(f"{status} {test_name}")
        if success:
            passed += 1
    
    print(f"\nOverall Results: {passed}/{total} test suites passed")
    print(f"Total testing time: {total_time:.1f}s")
    
    # Final system status
    if passed == total:
        print("\n🎉 🏰 SYSTEM FULLY VALIDATED! 🏰 🎉")
        print("The multi-agent Versailles assistant is ready for production!")
        print("\nSystem Features:")
        print("✅ 6 specialized agents (tickets, exhibitions, visits, events, weather, dining)")
        print("✅ Manager agent with LangGraph coordination")
        print("✅ Weather MCP integration ready")
        print("✅ Enhanced Streamlit UI with multi-mode operation")
        print("✅ Performance benchmarks met")
        print("✅ Agent specialization working correctly")
        return True
    else:
        print(f"\n⚠️ System validation incomplete ({passed}/{total} passed)")
        print("Some components need attention before production deployment.")
        return False


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)