"""
Weather MCP client for getting real-time weather data
"""

import os
import asyncio
import aiohttp
from typing import Dict, Any, Optional
import requests
import json


class WeatherMCPClient:
    """
    Client for interfacing with OpenWeather MCP server
    
    This class provides a bridge to get real-time weather data
    for Versailles and surrounding areas.
    """
    
    def __init__(self, api_key: Optional[str] = None):
        self.api_key = api_key or os.getenv("OPENWEATHER_API_KEY")
        self.base_location = "Versailles,FR"
        self.base_url = "http://api.openweathermap.org/data/2.5"
        self.is_configured = bool(self.api_key) and self.api_key != "your_openweather_api_key_here"
        
        if not self.is_configured:
            if not self.api_key or self.api_key == "your_openweather_api_key_here":
                print("⚠️  WeatherMCPClient: No valid API key found. Using mock weather data.")
                print("   💡 Get a free API key at: https://openweathermap.org/api")
            else:
                print("⚠️  WeatherMCPClient: API key found but validation needed.")
    
    async def get_current_weather(self, location: str = None) -> Dict[str, Any]:
        """
        Get current weather for specified location (defaults to Versailles)
        
        Args:
            location: Location string (e.g., "Versailles,FR")
            
        Returns:
            Dict containing weather data or error information
        """
        
        if not self.is_configured:
            return self._get_mock_weather_data(location or self.base_location)
        
        try:
            location = location or self.base_location
            
            # Call OpenWeather API
            url = f"{self.base_url}/weather"
            params = {
                "q": location,
                "appid": self.api_key,
                "units": "metric",  # Celsius
                "lang": "fr"  # French descriptions
            }
            
            async with aiohttp.ClientSession() as session:
                async with session.get(url, params=params) as response:
                    if response.status == 200:
                        data = await response.json()
                        return self._parse_openweather_response(data)
                    else:
                        error_data = await response.text()
                        return {
                            "location": location,
                            "status": "api_error",
                            "error": f"HTTP {response.status}: {error_data}",
                            "message": "Erreur lors de l'accès à l'API météo"
                        }
            
        except Exception as e:
            return {
                "location": location or self.base_location,
                "status": "error",
                "error": str(e),
                "message": "Erreur lors de la récupération des données météo"
            }
    
    def get_current_weather_sync(self, location: str = None) -> Dict[str, Any]:
        """Synchronous method to get current weather without relying on asyncio state"""
        location = location or self.base_location
        if not self.is_configured:
            return self._get_mock_weather_data(location)
        try:
            url = f"{self.base_url}/weather"
            params = {
                "q": location,
                "appid": self.api_key,
                "units": "metric",
                "lang": "fr",
            }
            try:
                print(f"[OpenWeather] request_params={{'url': '{url}', 'params': {{'q': '{location}', 'units': 'metric', 'lang': 'fr'}}}}")
            except Exception:
                pass
            resp = requests.get(url, params=params, timeout=8)
            if resp.status_code == 200:
                data = resp.json()
                parsed = self._parse_openweather_response(data)
                try:
                    preview = {
                        "status": parsed.get("status"),
                        "temperature": parsed.get("temperature"),
                        "conditions": parsed.get("conditions"),
                        "wind_speed": parsed.get("wind_speed"),
                    }
                    print(f"[OpenWeather] parsed_output={preview}")
                except Exception:
                    pass
                return parsed
            return {
                "location": location,
                "status": "api_error",
                "error": f"HTTP {resp.status_code}: {resp.text}",
                "message": "Erreur lors de l'accès à l'API météo",
            }
        except Exception as e:
            return {
                "location": location,
                "status": "error",
                "error": str(e),
                "message": "Erreur lors de la récupération des données météo",
            }
    
    def _parse_openweather_response(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """Parse OpenWeather API response into our standard format"""
        
        try:
            main = data.get("main", {})
            weather = data.get("weather", [{}])[0]
            wind = data.get("wind", {})
            
            # Extract key weather info
            temperature = round(main.get("temp", 0))
            feels_like = round(main.get("feels_like", 0))
            humidity = main.get("humidity", 0)
            pressure = main.get("pressure", 0)
            
            wind_speed = round(wind.get("speed", 0) * 3.6)  # m/s to km/h
            wind_direction = wind.get("deg", 0)
            
            conditions = weather.get("description", "").capitalize()
            weather_id = weather.get("id", 0)
            
            # Generate garden-specific recommendations
            recommendations = self._generate_recommendations(
                temperature, conditions, wind_speed, humidity, weather_id
            )
            
            return {
                "location": f"{data.get('name', 'Versailles')}, {data.get('sys', {}).get('country', 'FR')}",
                "status": "live_data",
                "message": "Données météo en temps réel d'OpenWeather",
                "temperature": temperature,
                "feels_like": feels_like,
                "conditions": conditions,
                "humidity": humidity,
                "pressure": pressure,
                "wind_speed": wind_speed,
                "wind_direction": wind_direction,
                "weather_id": weather_id,
                "recommendations": recommendations,
                "raw_data": data  # Keep original for debugging
            }
            
        except Exception as e:
            return {
                "location": "Versailles, FR",
                "status": "parse_error",
                "error": str(e),
                "message": "Erreur lors de l'analyse des données météo"
            }
    
    def _generate_recommendations(self, temp: float, conditions: str, wind_speed: float, 
                                humidity: float, weather_id: int) -> list:
        """Generate specific recommendations based on weather conditions"""
        
        recommendations = []
        conditions_lower = conditions.lower()
        
        # Temperature recommendations
        if temp < 0:
            recommendations.append("🥶 Températures glaciales - Habillez-vous très chaudement!")
            recommendations.append("❄️ Les jardins sont magnifiques sous la neige")
        elif temp < 5:
            recommendations.append("🧥 Temps froid - Prévoyez manteau, gants et bonnet")
            recommendations.append("🏰 Parfait pour visiter l'intérieur du château")
        elif temp < 15:
            recommendations.append("🧥 Temps frais - Une veste chaude est recommandée")
            recommendations.append("🌿 Idéal pour une promenade tranquille dans les jardins")
        elif temp < 25:
            recommendations.append("👌 Température parfaite pour visiter Versailles!")
            recommendations.append("📸 Excellentes conditions pour les photos extérieures")
        elif temp < 30:
            recommendations.append("☀️ Temps chaud - Pensez à vous hydrater régulièrement")
            recommendations.append("🌳 Profitez de l'ombre des bosquets dans les jardins")
        else:
            recommendations.append("🔥 Très chaud - Visitez tôt le matin ou en fin d'après-midi")
            recommendations.append("💧 Hydratation essentielle, recherchez les zones ombragées")
        
        # Weather-specific recommendations
        if weather_id < 300:  # Thunderstorm
            recommendations.append("⛈️ Orages - Restez à l'intérieur du château")
            recommendations.append("🏰 Parfait pour découvrir les appartements royaux")
        elif weather_id < 600:  # Rain
            recommendations.append("🌧️ Pluie - Parapluie indispensable")
            recommendations.append("🏛️ Les galeries couvertes restent accessibles")
        elif weather_id < 700:  # Snow
            recommendations.append("❄️ Neige - Attention aux sols glissants")
            recommendations.append("✨ Versailles sous la neige est magique!")
        elif weather_id < 800:  # Atmosphere (fog, etc.)
            recommendations.append("🌫️ Brume/brouillard - Visibilité réduite dans les jardins")
            recommendations.append("👑 Concentrez-vous sur la visite du château")
        elif weather_id == 800:  # Clear sky
            recommendations.append("☀️ Ciel dégagé - Conditions parfaites!")
            recommendations.append("🌅 Ne manquez pas les jardins et le Grand Trianon")
        else:  # Clouds
            recommendations.append("☁️ Nuageux - Très bonnes conditions de visite")
            recommendations.append("📷 Lumière douce, idéale pour la photographie")
        
        # Wind recommendations
        if wind_speed > 30:
            recommendations.append("💨 Vent fort - Attention dans les jardins ouverts")
        
        # Humidity recommendations
        if humidity > 85:
            recommendations.append("💧 Humidité élevée - Prévoyez des vêtements respirants")
        
        return recommendations
    
    def _get_mock_weather_data(self, location: str) -> Dict[str, Any]:
        """Generate mock weather data for testing"""
        
        return {
            "location": location,
            "status": "mock_data",
            "message": "Données météo simulées - Intégration MCP en cours",
            "temperature": 16,
            "conditions": "Nuageux avec éclaircies", 
            "humidity": 70,
            "wind_speed": 8,
            "recommendations": [
                "Consultez la météo locale avant votre visite",
                "Les jardins sont ouverts par tous temps",
                "Pensez à un parapluie si nécessaire",
                "Idéal pour une visite du château (intérieur)"
            ],
            "garden_advice": "Conditions correctes pour une promenade dans les jardins",
            "clothing_advice": "Vêtements de mi-saison recommandés"
        }
    
    async def get_forecast(self, location: str = None, days: int = 3) -> Dict[str, Any]:
        """
        Get weather forecast for the next few days
        
        Args:
            location: Location string
            days: Number of days to forecast (1-5)
            
        Returns:
            Dict containing forecast data
        """
        
        if not self.is_configured:
            return self._get_mock_forecast_data(location or self.base_location, days)
        
        # TODO: Implement actual MCP forecast call
        return self._get_mock_forecast_data(location or self.base_location, days)

    def get_forecast_sync(self, location: str = None, days: int = 3) -> Dict[str, Any]:
        """Synchronous wrapper for get_forecast"""
        try:
            loop = asyncio.get_event_loop()
            if loop.is_running():
                # In real async context, caller should await; fall back to mock
                return self._get_mock_forecast_data(location or self.base_location, days)
            else:
                return asyncio.run(self.get_forecast(location, days))
        except RuntimeError:
            return asyncio.run(self.get_forecast(location, days))
    
    def _get_mock_forecast_data(self, location: str, days: int) -> Dict[str, Any]:
        """Generate mock forecast data"""
        
        from datetime import date, timedelta
        forecast_days = []
        conditions = ["Ensoleillé", "Nuageux", "Pluie légère", "Partiellement nuageux"]
        
        for i in range(days):
            day_date = date.today() + timedelta(days=i+1)
            forecast_days.append({
                "day": f"J+{i+1}",
                "date": day_date.isoformat(),
                "temperature_max": 18 + (i % 3),
                "temperature_min": 12 + (i % 2), 
                "conditions": conditions[i % len(conditions)],
                "precipitation_chance": 20 + (i * 15) % 60,
                "garden_recommendation": "Favorable" if i % 2 == 0 else "Correct"
            })
        
        return {
            "location": location,
            "status": "mock_forecast",
            "days": forecast_days,
            "general_advice": "Prévisions simulées - Consultez un service météo officiel"
        }
    
    def get_garden_specific_advice(self, weather_data: Dict[str, Any]) -> str:
        """
        Generate garden-specific advice based on weather conditions
        
        Args:
            weather_data: Weather data from get_current_weather()
            
        Returns:
            String with garden-specific recommendations
        """
        
        temp = weather_data.get("temperature", 15)
        conditions = weather_data.get("conditions", "").lower()
        humidity = weather_data.get("humidity", 50)
        
        advice_parts = []
        
        # Temperature advice
        if temp < 5:
            advice_parts.append("🥶 Températures froides - Les jardins restent magnifiques en hiver, habillez-vous chaudement!")
        elif temp < 15:
            advice_parts.append("🧥 Températures fraîches - Prévoyez une veste pour votre promenade dans les jardins.")
        elif temp < 25:
            advice_parts.append("👌 Températures idéales pour visiter les jardins et se promener.")
        else:
            advice_parts.append("☀️ Températures chaudes - Parfait pour les jardins, pensez à vous hydrater!")
        
        # Conditions advice
        if "pluie" in conditions or "rain" in conditions:
            advice_parts.append("🌧️ Temps pluvieux - Les jardins ont un charme particulier sous la pluie, mais prévoyez un parapluie.")
        elif "soleil" in conditions or "sunny" in conditions:
            advice_parts.append("☀️ Temps ensoleillé - Parfait pour photographier les jardins et profiter des fontaines!")
        elif "nuage" in conditions or "cloud" in conditions:
            advice_parts.append("☁️ Temps nuageux - Conditions correctes pour une visite, lumière douce pour les photos.")
        
        # Humidity advice  
        if humidity > 80:
            advice_parts.append("💨 Humidité élevée - L'air peut être lourd, prenez votre temps pour la promenade.")
        
        return " ".join(advice_parts)
    
    def is_weather_suitable_for_gardens(self, weather_data: Dict[str, Any]) -> bool:
        """
        Determine if weather conditions are suitable for garden visits
        
        Args:
            weather_data: Weather data from get_current_weather()
            
        Returns:
            Boolean indicating if conditions are suitable
        """
        
        temp = weather_data.get("temperature", 15)
        conditions = weather_data.get("conditions", "").lower()
        wind_speed = weather_data.get("wind_speed", 0)
        
        # Basic suitability criteria
        temp_ok = -5 <= temp <= 35  # Extreme temperatures not ideal
        conditions_ok = "orage" not in conditions and "thunderstorm" not in conditions
        wind_ok = wind_speed < 50  # Not too windy
        
        return temp_ok and conditions_ok and wind_ok
    
    def get_client_info(self) -> Dict[str, Any]:
        """Get information about the MCP client configuration"""
        
        return {
            "configured": self.is_configured,
            "api_key_available": bool(self.api_key),
            "base_location": self.base_location,
            "status": "ready_for_mcp_integration" if self.is_configured else "mock_mode",
            "features": [
                "Current weather",
                "Weather forecast (3-5 days)",
                "Garden-specific advice",
                "Visit suitability assessment"
            ]
        }