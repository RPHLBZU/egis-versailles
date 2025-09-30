#!/usr/bin/env python3
"""
Test OpenWeather API integration with the Weather Agent
"""

import os
import sys
import asyncio
from pathlib import Path
from dotenv import load_dotenv

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from versailles_agent.mcp_integrations import WeatherMCPClient
from versailles_agent.rag.agentic_rag import AgenticRAGSystem
from versailles_agent.agents.specialized_agents import WeatherAgent
from versailles_agent.agents.base_agent import QueryIntent
from langchain_mistralai import ChatMistralAI

# Load environment
load_dotenv()


def test_weather_mcp_client():
    """Test the WeatherMCPClient with different configurations"""
    
    print("🌤️ Testing OpenWeather Integration")
    print("=" * 50)
    
    # Test 1: Check current configuration
    weather_client = WeatherMCPClient()
    
    client_info = weather_client.get_client_info()
    print("📋 Current Configuration:")
    print(f"   Configured: {client_info['configured']}")
    print(f"   API Key Available: {client_info['api_key_available']}")
    print(f"   Status: {client_info['status']}")
    print(f"   Base Location: {weather_client.base_location}")
    
    # Test 2: Get weather data (mock or live)
    print(f"\n🔍 Testing Weather Data Retrieval...")
    weather_data = weather_client.get_current_weather_sync("Versailles,FR")
    
    print(f"📍 Location: {weather_data['location']}")
    print(f"🌡️ Temperature: {weather_data.get('temperature')}°C")
    print(f"☁️ Conditions: {weather_data.get('conditions')}")
    print(f"💨 Wind: {weather_data.get('wind_speed')} km/h")
    print(f"📊 Status: {weather_data.get('status')}")
    
    if weather_data.get('status') == 'live_data':
        print("✅ Live data from OpenWeather API!")
        print(f"💧 Humidity: {weather_data.get('humidity')}%")
        print(f"📊 Pressure: {weather_data.get('pressure')} hPa")
        print(f"🌡️ Feels like: {weather_data.get('feels_like')}°C")
    else:
        print("🔧 Using mock data (no valid API key)")
    
    # Test 3: Garden-specific advice
    print(f"\n🏰 Garden-Specific Advice:")
    suitable = weather_client.is_weather_suitable_for_gardens(weather_data)
    print(f"Garden visit suitable: {'✅ Yes' if suitable else '❌ No'}")
    
    if weather_data.get('recommendations'):
        print("\n💡 Recommendations:")
        for i, rec in enumerate(weather_data['recommendations'][:3], 1):
            print(f"   {i}. {rec}")
    
    return weather_client.is_configured


def test_weather_agent_integration():
    """Test the complete WeatherAgent with RAG system"""
    
    print(f"\n🤖 Testing Weather Agent Integration")
    print("=" * 50)
    
    try:
        # Initialize RAG system
        print("Loading RAG system...")
        rag_system = AgenticRAGSystem(index_path="data/index/faiss_enhanced")
        
        # Initialize LLM
        api_key = os.getenv("MISTRAL_API_KEY")
        chat_model = os.getenv("MISTRAL_CHAT_MODEL", "mistral-large-latest")
        llm = ChatMistralAI(model=chat_model, api_key=api_key)
        
        # Create weather agent
        weather_agent = WeatherAgent(llm, rag_system)
        
        print(f"✅ WeatherAgent initialized: {weather_agent.name}")
        
        # Test weather queries
        test_queries = [
            "Quel temps fait-il pour visiter les jardins ?",
            "Météo aujourd'hui à Versailles",
            "Dois-je prendre un parapluie ?"
        ]
        
        for query in test_queries:
            print(f"\n🔍 Query: '{query}'")
            
            try:
                response = weather_agent.process_query(query, QueryIntent.WEATHER)
                
                print(f"✅ Success: {response.success}")
                print(f"🎯 Confidence: {response.confidence:.2f}")
                print(f"⏱️ Processing time: {response.processing_time:.1f}s")
                
                # Show response preview
                preview = response.content[:200] + "..." if len(response.content) > 200 else response.content
                print(f"📝 Response preview:\n{preview}")
                
            except Exception as e:
                print(f"❌ Error: {e}")
        
        return True
        
    except Exception as e:
        print(f"❌ Error initializing weather agent: {e}")
        return False


def show_api_key_setup_instructions():
    """Show instructions for setting up OpenWeather API key"""
    
    print(f"\n🔧 OpenWeather API Setup Instructions")
    print("=" * 50)
    print("To enable live weather data:")
    print()
    print("1. 🌐 Visit: https://openweathermap.org/api")
    print("2. 📝 Sign up for a free account")
    print("3. 🔑 Generate your API key")
    print("4. ✏️  Edit your .env file:")
    print("   Replace: OPENWEATHER_API_KEY=your_openweather_api_key_here")
    print("   With:    OPENWEATHER_API_KEY=your_actual_api_key")
    print()
    print("5. 🔄 Restart your application")
    print()
    print("💡 Free tier includes:")
    print("   • Current weather data")
    print("   • 1,000 calls/day")
    print("   • 60 calls/minute")
    print("   • Perfect for Versailles weather integration!")
    print()
    
    # Show current .env status
    current_key = os.getenv("OPENWEATHER_API_KEY")
    if not current_key or current_key == "your_openweather_api_key_here":
        print("🔴 Status: No valid API key configured")
        print("📂 Edit file: .env")
    else:
        print("🟡 Status: API key found (validation needed)")
        masked_key = current_key[:8] + "..." + current_key[-4:] if len(current_key) > 12 else "***"
        print(f"🔑 Key: {masked_key}")


async def test_api_connection(api_key: str):
    """Test direct API connection"""
    
    print(f"\n🔌 Testing API Connection")
    print("=" * 30)
    
    if not api_key or api_key == "your_openweather_api_key_here":
        print("❌ No valid API key provided")
        return False
    
    try:
        import aiohttp
        
        url = "http://api.openweathermap.org/data/2.5/weather"
        params = {
            "q": "Versailles,FR",
            "appid": api_key,
            "units": "metric",
            "lang": "fr"
        }
        
        async with aiohttp.ClientSession() as session:
            async with session.get(url, params=params) as response:
                if response.status == 200:
                    data = await response.json()
                    print(f"✅ API Connection successful!")
                    print(f"📍 Location: {data['name']}, {data['sys']['country']}")
                    print(f"🌡️ Temperature: {data['main']['temp']}°C")
                    print(f"☁️ Conditions: {data['weather'][0]['description']}")
                    return True
                else:
                    error_text = await response.text()
                    print(f"❌ API Error {response.status}: {error_text}")
                    return False
                    
    except Exception as e:
        print(f"❌ Connection error: {e}")
        return False


def main():
    """Main test function"""
    
    print("🚀 OpenWeather Integration Test Suite")
    print("=" * 60)
    
    # Test 1: MCP Client
    is_configured = test_weather_mcp_client()
    
    # Test 2: Agent Integration
    agent_success = test_weather_agent_integration()
    
    # Test 3: Direct API (if configured)
    api_key = os.getenv("OPENWEATHER_API_KEY")
    if is_configured and api_key and api_key != "your_openweather_api_key_here":
        print(f"\n🧪 Running Direct API Test...")
        api_success = asyncio.run(test_api_connection(api_key))
    else:
        api_success = None
    
    # Show setup instructions if needed
    if not is_configured:
        show_api_key_setup_instructions()
    
    # Summary
    print(f"\n📊 Test Results Summary")
    print("=" * 30)
    print(f"🔧 MCP Client: {'✅ Configured' if is_configured else '🔧 Mock mode'}")
    print(f"🤖 Weather Agent: {'✅ Working' if agent_success else '❌ Error'}")
    if api_success is not None:
        print(f"🌐 API Connection: {'✅ Success' if api_success else '❌ Failed'}")
    
    if is_configured and agent_success:
        print(f"\n🎉 Weather integration is ready!")
        print(f"🌤️ Users can now get real-time weather for Versailles visits!")
    else:
        print(f"\n⚙️ Weather integration in mock mode")
        print(f"💡 Configure API key for live weather data")


if __name__ == "__main__":
    main()