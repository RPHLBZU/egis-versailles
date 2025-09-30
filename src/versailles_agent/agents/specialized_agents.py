"""
Specialized agents for different aspects of Versailles visitor assistance
"""

import time
import re
from datetime import datetime, date, timedelta
from typing import List, Dict, Any, Optional

from langchain_core.documents import Document
from langchain_mistralai import ChatMistralAI

from .base_agent import RAGAgent, AgentType, QueryIntent, AgentResponse
from versailles_agent.utils.retry import invoke_with_retry


class TicketsAgent(RAGAgent):
    """
    Specialized agent for ticket-related queries (pricing, purchase, reservations)
    """
    
    def __init__(self, llm: ChatMistralAI, rag_system):
        super().__init__(AgentType.TICKETS, llm, rag_system, "Tickets Specialist")
        
        self.supported_intents = [
            QueryIntent.TICKETS,
            QueryIntent.PRICING,
            QueryIntent.GENERAL
        ]
        
        self.keywords = [
            "billet", "ticket", "tarif", "prix", "coût", "entrée", "réservation",
            "réserver", "acheter", "achat", "gratuit", "payant", "euro", "€",
            "plein tarif", "réduit", "enfant", "étudiant", "groupe", "famille",
            "abonnement", "pass", "visite libre", "audioguide"
        ]
        
        # URL patterns that indicate ticket/pricing content
        self.url_patterns = [
            "/billets", "/tarifs", "/ticket", "/pricing", "/reservation",
            "/achat", "/buy", "/purchase"
        ]
    
    def can_handle_query(self, query: str, intent: QueryIntent) -> float:
        """Determine confidence for handling ticket-related queries"""
        
        base_confidence = 0.0
        
        # High confidence for ticket-related intents
        if intent in [QueryIntent.TICKETS, QueryIntent.PRICING]:
            base_confidence = 0.9
        elif intent == QueryIntent.GENERAL:
            # Check for keywords in general queries
            keyword_confidence = self._calculate_keyword_confidence(query)
            if keyword_confidence > 0.3:
                base_confidence = 0.7
            elif keyword_confidence > 0.0:
                base_confidence = 0.4
        
        return min(base_confidence, 1.0)
    
    def process_query(self, 
                     query: str, 
                     intent: QueryIntent,
                     context: Dict[str, Any] = None) -> AgentResponse:
        """Process ticket-related queries"""
        
        start_time = time.time()
        
        try:
            # Define retrieval filters for ticket content
            filters = {
                "url_patterns": self.url_patterns,
                "content_type": ["pricing", "event", "general"],
                "required_keywords": ["tarif", "prix", "billet", "euro", "gratuit"]
            }
            
            # Retrieve relevant documents
            documents = self.retrieve_documents(query, k=8, filters=filters)
            
            if not documents:
                # Fallback: search without strict filters
                documents = self.retrieve_documents(query, k=5)
            
            # Extract structured pricing information
            pricing_info = self._extract_pricing_info(documents)
            
            # Generate specialized response
            response_content = self.generate_response(
                query, documents, self.get_system_prompt()
            )
            
            # Enhance response with structured pricing data
            if pricing_info:
                response_content = self._enhance_response_with_pricing(
                    response_content, pricing_info
                )
            
            confidence = self.can_handle_query(query, intent)
            processing_time = time.time() - start_time
            
            return self._create_response(
                content=response_content,
                confidence=confidence,
                sources=documents,
                metadata={
                    "agent_type": "tickets",
                    "pricing_info": pricing_info,
                    "num_documents": len(documents),
                    "filters_applied": filters
                },
                processing_time=processing_time,
                success=True
            )
            
        except Exception as e:
            processing_time = time.time() - start_time
            return self._create_response(
                content=f"Désolé, je n'ai pas pu traiter votre demande sur les billets: {str(e)}",
                confidence=0.0,
                processing_time=processing_time,
                success=False,
                error_message=str(e)
            )
    
    def _extract_pricing_info(self, documents: List[Document]) -> Dict[str, Any]:
        """Extract structured pricing information from documents"""
        pricing_info = {
            "prices": [],
            "free_options": [],
            "discounts": [],
            "special_offers": []
        }
        
        for doc in documents:
            content = doc.page_content.lower()
            
            # Look for price patterns
            import re
            
            # Pattern for prices like "12€", "15 euros", "20,50€"
            price_patterns = [
                r'(\d+(?:,\d+)?)\s*[€euros]',
                r'(\d+(?:,\d+)?)\s*euros?',
                r'€\s*(\d+(?:,\d+)?)'
            ]
            
            for pattern in price_patterns:
                matches = re.findall(pattern, content)
                for match in matches:
                    try:
                        price = float(match.replace(',', '.'))
                        pricing_info["prices"].append(price)
                    except ValueError:
                        pass
            
            # Look for free options
            free_keywords = ["gratuit", "free", "sans frais", "gratuité"]
            if any(keyword in content for keyword in free_keywords):
                pricing_info["free_options"].append(doc.metadata.get("url", ""))
            
            # Look for discounts
            discount_keywords = ["réduit", "réduction", "discount", "tarif préférentiel"]
            if any(keyword in content for keyword in discount_keywords):
                pricing_info["discounts"].append(doc.metadata.get("url", ""))
        
        # Remove duplicates and sort prices
        pricing_info["prices"] = sorted(list(set(pricing_info["prices"])))
        
        return pricing_info
    
    def _enhance_response_with_pricing(self, 
                                     response: str, 
                                     pricing_info: Dict[str, Any]) -> str:
        """Enhance response with structured pricing information"""
        
        enhancements = []
        
        if pricing_info["prices"]:
            min_price = min(pricing_info["prices"])
            max_price = max(pricing_info["prices"])
            
            if min_price == max_price:
                enhancements.append(f"\n\n💰 **Prix**: {min_price}€")
            else:
                enhancements.append(f"\n\n💰 **Gamme de prix**: {min_price}€ - {max_price}€")
        
        if pricing_info["free_options"]:
            enhancements.append("\n\n✅ **Options gratuites disponibles**")
        
        if pricing_info["discounts"]:
            enhancements.append("\n\n🎫 **Tarifs réduits disponibles**")
        
        return response + "".join(enhancements)
    
    def get_system_prompt(self) -> str:
        """Get system prompt for tickets agent"""
        return """Vous êtes un spécialiste des billets et tarifs du Château de Versailles.

Votre expertise couvre:
- Prix des billets d'entrée (château, jardins, expositions)
- Tarifs réduits et gratuités
- Options de réservation et d'achat
- Pass et abonnements
- Visites libres vs guidées
- Audioguides et services additionnels

Fournissez des informations précises et actuelles sur les tarifs.
Mentionnez toujours les options de réduction disponibles.
Indiquez clairement les modalités d'achat et de réservation.

Répondez en français de manière claire et structurée."""


class ExpositionsAgent(RAGAgent):
    """
    Specialized agent for exhibitions and temporary displays
    """
    
    def __init__(self, llm: ChatMistralAI, rag_system):
        super().__init__(AgentType.EXPOSITIONS, llm, rag_system, "Exhibitions Specialist")
        
        self.supported_intents = [
            QueryIntent.EXPOSITIONS,
            QueryIntent.EVENTS,
            QueryIntent.GENERAL
        ]
        
        self.keywords = [
            "exposition", "expo", "exhibition", "temporaire", "permanent",
            "oeuvre", "artiste", "peinture", "sculpture", "collection",
            "musée", "galerie", "salle", "présentation", "vernissage",
            "commissaire", "catalogue", "visite exposition"
        ]
        
        self.url_patterns = [
            "/expositions", "/expo", "/exhibition", "/actualites/expositions",
            "/collections", "/oeuvres", "/galeries"
        ]
    
    def can_handle_query(self, query: str, intent: QueryIntent) -> float:
        """Determine confidence for handling exhibition queries"""
        
        base_confidence = 0.0
        query_lower = query.lower()
        
        if intent == QueryIntent.EXPOSITIONS:
            base_confidence = 0.95
        elif intent == QueryIntent.EVENTS:
            # Check if it's exhibition-related event
            if "exposition" in query_lower or "expo" in query_lower:
                base_confidence = 0.8
            else:
                base_confidence = 0.3
        elif intent == QueryIntent.GENERAL:
            keyword_confidence = self._calculate_keyword_confidence(query)
            # Look for explicit exhibition keywords in query
            if any(kw in query_lower for kw in ["exposition", "expo", "exhibition", "marie-antoinette", "oeuvre", "artiste"]):
                base_confidence = 0.7
            elif keyword_confidence > 0.2:
                base_confidence = 0.6
        
        return min(base_confidence, 1.0)
    
    def process_query(self, 
                     query: str, 
                     intent: QueryIntent,
                     context: Dict[str, Any] = None) -> AgentResponse:
        """Process exhibition-related queries"""
        
        start_time = time.time()
        
        try:
            # Filters for exhibition content
            filters = {
                "url_patterns": self.url_patterns,
                "content_type": ["event", "general", "historical"],
                "required_keywords": ["exposition", "expo", "oeuvre", "collection"]
            }
            
            documents = self.retrieve_documents(query, k=8, filters=filters)
            
            if not documents:
                # Broader search
                documents = self.retrieve_documents(query, k=5)
            
            # Extract exhibition information
            exhibition_info = self._extract_exhibition_info(documents)
            
            response_content = self.generate_response(
                query, documents, self.get_system_prompt()
            )
            
            # Enhance with structured exhibition data
            if exhibition_info:
                response_content = self._enhance_response_with_exhibition_info(
                    response_content, exhibition_info
                )
            
            confidence = self.can_handle_query(query, intent)
            processing_time = time.time() - start_time
            
            return self._create_response(
                content=response_content,
                confidence=confidence,
                sources=documents,
                metadata={
                    "agent_type": "expositions",
                    "exhibition_info": exhibition_info,
                    "num_documents": len(documents)
                },
                processing_time=processing_time,
                success=True
            )
            
        except Exception as e:
            processing_time = time.time() - start_time
            
            return self._create_response(
                content=f"Désolé, je n'ai pas pu traiter votre demande sur les expositions: {str(e)}",
                confidence=0.0,
                processing_time=processing_time,
                success=False,
                error_message=str(e)
            )
    
    def _extract_exhibition_info(self, documents: List[Document]) -> Dict[str, Any]:
        """Extract structured exhibition information"""
        info = {
            "current_exhibitions": [],
            "upcoming_exhibitions": [],
            "dates": [],
            "locations": []
        }
        
        for doc in documents:
            content = doc.page_content
            url = doc.metadata.get("url", "")
            
            # Look for date patterns
            import re
            date_patterns = [
                r'(\d{1,2})\s+(janvier|février|mars|avril|mai|juin|juillet|août|septembre|octobre|novembre|décembre)\s+(\d{4})',
                r'(\d{1,2})/(\d{1,2})/(\d{4})',
                r'du\s+(\d{1,2})\s+(\w+)\s+au\s+(\d{1,2})\s+(\w+)'
            ]
            
            for pattern in date_patterns:
                matches = re.findall(pattern, content)
                if matches:
                    info["dates"].extend(matches)
            
            # Extract location information
            location_keywords = ["galerie", "salle", "appartements", "château", "jardins"]
            for keyword in location_keywords:
                if keyword in content.lower():
                    info["locations"].append(keyword)
        
        return info
    
    def _enhance_response_with_exhibition_info(self, 
                                             response: str, 
                                             exhibition_info: Dict[str, Any]) -> str:
        """Enhance response with exhibition details"""
        
        enhancements = []
        
        if exhibition_info["dates"]:
            enhancements.append("\n\n📅 **Dates importantes trouvées dans la documentation**")
        
        if exhibition_info["locations"]:
            unique_locations = list(set(exhibition_info["locations"]))
            enhancements.append(f"\n\n📍 **Lieux**: {', '.join(unique_locations)}")
        
        return response + "".join(enhancements)
    
    def get_system_prompt(self) -> str:
        """Get system prompt for exhibitions agent"""
        return """Vous êtes un spécialiste des expositions du Château de Versailles.

Votre expertise couvre:
- Expositions temporaires et permanentes
- Collections et œuvres d'art
- Artistes et commissaires d'exposition
- Dates, horaires et lieux des expositions
- Parcours de visite et recommandations
- Histoire des collections royales

Fournissez des informations détaillées et culturellement riches.
Mentionnez toujours les dates et lieux quand disponibles.
Proposez des contextes historiques et artistiques pertinents.

Répondez en français avec un ton expert mais accessible."""


class GuidedVisitsAgent(RAGAgent):
    """
    Specialized agent for guided tours and visit planning
    """
    
    def __init__(self, llm: ChatMistralAI, rag_system):
        super().__init__(AgentType.GUIDED_VISITS, llm, rag_system, "Guided Visits Specialist")
        
        self.supported_intents = [
            QueryIntent.VISITS,
            QueryIntent.GENERAL
        ]
        
        self.keywords = [
            "visite guidée", "guide", "tour", "parcours", "circuit", 
            "réservation visite", "conférencier", "groupe", "privé",
            "durée", "horaire", "rdv", "rendez-vous", "itinéraire",
            "audioguide", "application", "plan", "carte"
        ]
        
        self.url_patterns = [
            "/visites", "/visit", "/tour", "/guided", "/parcours",
            "/reservation-visite", "/audioguide"
        ]
    
    def can_handle_query(self, query: str, intent: QueryIntent) -> float:
        """Determine confidence for handling visit-related queries"""
        
        query_lower = query.lower()
        
        if intent == QueryIntent.VISITS:
            return 0.95
        
        if intent == QueryIntent.GENERAL:
            # Look for explicit visit keywords
            if any(kw in query_lower for kw in ["visite guidée", "guide", "réserver", "réservation", "tour", "parcours"]):
                return 0.75
            
            keyword_confidence = self._calculate_keyword_confidence(query)
            if keyword_confidence > 0.3:
                return 0.7
            elif keyword_confidence > 0.0:
                return 0.4
        
        return 0.0
    
    def process_query(self, 
                     query: str, 
                     intent: QueryIntent,
                     context: Dict[str, Any] = None) -> AgentResponse:
        """Process guided visit queries"""
        
        start_time = time.time()
        
        try:
            filters = {
                "url_patterns": self.url_patterns,
                "required_keywords": ["visite", "guide", "parcours", "tour"]
            }
            
            documents = self.retrieve_documents(query, k=6, filters=filters)
            
            if not documents:
                documents = self.retrieve_documents(query, k=5)
            
            response_content = self.generate_response(
                query, documents, self.get_system_prompt()
            )
            
            confidence = self.can_handle_query(query, intent)
            processing_time = time.time() - start_time
            
            return self._create_response(
                content=response_content,
                confidence=confidence,
                sources=documents,
                metadata={"agent_type": "guided_visits"},
                processing_time=processing_time,
                success=True
            )
            
        except Exception as e:
            processing_time = time.time() - start_time
            return self._create_response(
                content=f"Désolé, je n'ai pas pu traiter votre demande sur les visites guidées: {str(e)}",
                confidence=0.0,
                processing_time=processing_time,
                success=False,
                error_message=str(e)
            )
    
    def get_system_prompt(self) -> str:
        """Get system prompt for guided visits agent"""
        return """Vous êtes un spécialiste des visites guidées du Château de Versailles.

Votre expertise couvre:
- Types de visites guidées (groupe, privée, thématique)
- Réservations et modalités pratiques
- Parcours et itinéraires recommandés
- Durées et horaires des visites
- Audioguides et outils d'aide à la visite
- Conseils pour optimiser sa visite

Fournissez des informations pratiques et des conseils personnalisés.
Mentionnez toujours les modalités de réservation.
Adaptez vos recommandations au profil du visiteur si possible.

Répondez en français de manière claire et utile."""


class SpecialEventsAgent(RAGAgent):
    """
    Specialized agent for special events, concerts, and shows
    """
    
    def __init__(self, llm: ChatMistralAI, rag_system):
        super().__init__(AgentType.SPECIAL_EVENTS, llm, rag_system, "Special Events Specialist")
        
        self.supported_intents = [
            QueryIntent.EVENTS,
            QueryIntent.GENERAL
        ]
        
        self.keywords = [
            "événement", "event", "spectacle", "concert", "show", 
            "soirée", "fête", "célébration", "festival", "représentation",
            "théâtre", "musique", "danse", "opéra", "ballet",
            "programmation", "agenda", "calendrier"
        ]
        
        self.url_patterns = [
            "/evenements", "/events", "/spectacles", "/concerts",
            "/programmation", "/actualites", "/agenda"
        ]
    
    def can_handle_query(self, query: str, intent: QueryIntent) -> float:
        """Determine confidence for handling special events queries"""
        
        query_lower = query.lower()
        
        if intent == QueryIntent.EVENTS:
            # Check if it's NOT exhibition-related
            if "exposition" not in query_lower and "expo" not in query_lower:
                return 0.9
            else:
                return 0.2  # Lower confidence for exhibition events
        
        if intent == QueryIntent.GENERAL:
            # Look for explicit event keywords
            if any(kw in query_lower for kw in ["concert", "spectacle", "événement", "show", "soirée"]):
                return 0.75
            
            keyword_confidence = self._calculate_keyword_confidence(query)
            if keyword_confidence > 0.2:
                return 0.6
        
        return 0.0
    
    def process_query(self, 
                     query: str, 
                     intent: QueryIntent,
                     context: Dict[str, Any] = None) -> AgentResponse:
        """Process special events queries"""
        
        start_time = time.time()
        
        try:
            filters = {
                "url_patterns": self.url_patterns,
                "content_type": ["event"],
                "required_keywords": ["événement", "spectacle", "concert"]
            }
            
            documents = self.retrieve_documents(query, k=6, filters=filters)
            
            if not documents:
                documents = self.retrieve_documents(query, k=5)
            
            response_content = self.generate_response(
                query, documents, self.get_system_prompt()
            )
            
            confidence = self.can_handle_query(query, intent)
            processing_time = time.time() - start_time
            
            return self._create_response(
                content=response_content,
                confidence=confidence,
                sources=documents,
                metadata={"agent_type": "special_events"},
                processing_time=processing_time,
                success=True
            )
            
        except Exception as e:
            processing_time = time.time() - start_time
            return self._create_response(
                content=f"Désolé, je n'ai pas pu traiter votre demande sur les événements: {str(e)}",
                confidence=0.0,
                processing_time=processing_time,
                success=False,
                error_message=str(e)
            )
    
    def get_system_prompt(self) -> str:
        """Get system prompt for special events agent"""
        return """Vous êtes un spécialiste des événements spéciaux du Château de Versailles.

Votre expertise couvre:
- Spectacles et représentations (théâtre, danse, musique)
- Concerts et récitals
- Événements saisonniers et festivaux
- Soirées spéciales et célébrations
- Programmation culturelle
- Modalités de réservation pour les spectacles

Fournissez des informations détaillées sur la programmation.
Mentionnez toujours les dates, horaires et modalités de réservation.
Transmettez l'aspect magique et culturel des événements.

Répondez en français avec enthousiasme et précision."""


class WeatherAgent(RAGAgent):
    """
    Specialized agent for weather information using MCP server
    """
    
    def __init__(self, llm: ChatMistralAI, rag_system, weather_mcp=None):
        super().__init__(AgentType.WEATHER, llm, rag_system, "Weather Specialist")
        
        # Initialize MCP client if not provided
        if weather_mcp is None:
            from ..mcp_integrations import WeatherMCPClient
            self.weather_mcp = WeatherMCPClient()
        else:
            self.weather_mcp = weather_mcp
        
        self.supported_intents = [
            QueryIntent.WEATHER,
            QueryIntent.GENERAL
        ]
        
        self.keywords = [
            "météo", "meteo", "weather", "temps", "température", "temperature", "pluie", "soleil",
            "nuage", "vent", "orage", "prévision", "prevision", "climat", "saison",
            "jardins", "extérieur", "exterieur", "parapluie", "vêtements", "vetements"
        ]
    
    def can_handle_query(self, query: str, intent: QueryIntent) -> float:
        """Determine confidence for handling weather queries"""
        
        query_lower = query.lower()
        
        if intent == QueryIntent.WEATHER:
            return 0.98
        
        if intent == QueryIntent.GENERAL:
            # Look for explicit weather keywords
            if any(kw in query_lower for kw in [
                "météo", "meteo", "weather", "temps", "pluie", "soleil", "vent", "température", "temperature"
            ]):
                return 0.8
            
            keyword_confidence = self._calculate_keyword_confidence(query)
            if keyword_confidence > 0.1:
                return 0.7
        
        return 0.0
    
    def process_query(self, 
                     query: str, 
                     intent: QueryIntent,
                     context: Dict[str, Any] = None) -> AgentResponse:
        """Process weather-related queries"""
        
        start_time = time.time()
        
        weather_data: Dict[str, Any] = {}
        # Diagnostics: input query
        try:
            print(f"[WeatherAgent] input_query={query}")
        except Exception:
            pass
        # Try to parse a specific date from the query
        target_date = self._extract_target_date(query)
        
        if target_date:
            today = date.today()
            days_ahead = (target_date - today).days
            
            if days_ahead <= 0:
                # Use current weather for today or past dates
                weather_data = self._get_weather_data()
                documents = self.retrieve_documents(
                    "jardins Versailles météo conseils extérieur", k=3
                )
                response_content = self._generate_weather_response(
                    query, weather_data, documents
                )
            elif 1 <= days_ahead <= 5:
                # Use short-term forecast
                forecast = self.weather_mcp.get_forecast_sync("Versailles,FR", days=max(5, days_ahead))
                day_entry = None
                for d in forecast.get("days", []):
                    if d.get("date") == target_date.isoformat():
                        day_entry = d
                        break
                if not day_entry and forecast.get("days"):
                    # Fallback: pick closest available
                    day_entry = forecast["days"][min(days_ahead - 1, len(forecast["days"]) - 1)]
                try:
                    print(f"[WeatherAgent] target_date={target_date.isoformat()} days_ahead={days_ahead} matched_day={day_entry.get('date') if day_entry else None}")
                except Exception:
                    pass
                documents = self.retrieve_documents(
                    "jardins Versailles météo conseils extérieur", k=3
                )
                # Provide a minimal structure for metadata even in forecast path
                weather_data = {
                    "location": forecast.get("location", "Versailles, France"),
                    "status": "forecast",
                    "target_date": target_date.isoformat(),
                }
                response_content = self._generate_forecast_response(query, target_date, forecast.get("location", "Versailles,FR"), day_entry, forecast)
            else:
                # Date too far for reliable forecast
                documents = self.retrieve_documents(
                    "jardins Versailles météo conseils extérieur saison automne octobre", k=3
                )
                # Minimal metadata so downstream always has something
                weather_data = {
                    "location": "Versailles, France",
                    "status": "no_forecast_available",
                    "target_date": target_date.isoformat(),
                }
                response_content = (
                    f"📅 {self._format_date_fr(target_date)}\n"
                    "Les prévisions détaillées ne sont généralement fiables que sur 5 jours environ. "
                    "Je vous recommande de vérifier la météo quelques jours avant votre visite.\n\n"
                    "En attendant, préparez des vêtements adaptés à la saison et prévoyez une option en intérieur au château en cas d'intempéries."
                )
        else:
            # Get current weather data (default behavior)
            weather_data = self._get_weather_data()
            documents = self.retrieve_documents(
                "jardins Versailles météo conseils extérieur", k=3
            )
            response_content = self._generate_weather_response(
                query, weather_data, documents
            )
        
        confidence = self.can_handle_query(query, intent)
        processing_time = time.time() - start_time
        
        # Diagnostics: output preview
        try:
            preview = (response_content or "")[:240].replace("\n", " ")
            print(f"[WeatherAgent] output_preview={preview} ...")
        except Exception:
            pass

        return self._create_response(
            content=response_content,
            confidence=confidence,
            sources=documents,
            metadata={
                "agent_type": "weather",
                "weather_data": weather_data
            },
            processing_time=processing_time,
            success=True
        )
            

    
    def _get_weather_data(self) -> Dict[str, Any]:
        """Get weather data via MCP client"""
        try:
            return self.weather_mcp.get_current_weather_sync("Versailles,FR")
        except Exception as e:
            return {
                "location": "Versailles, France",
                "status": "error",
                "message": f"Erreur MCP: {str(e)}"
            }
    
    def _extract_target_date(self, query: str) -> Optional[date]:
        """Extract a target date from a French query if present."""
        q = query.lower()
        today = date.today()
        
        # Relative keywords
        if "aujourd" in q:
            return today
        if "demain" in q:
            return today + timedelta(days=1)
        if "après-demain" in q or "apres-demain" in q:
            return today + timedelta(days=2)
        
        # Absolute formats: dd/mm/yyyy or dd-mm-yyyy
        m = re.search(r"\b(\d{1,2})[\/-](\d{1,2})[\/-](\d{2,4})\b", q)
        if m:
            d, mth, y = int(m.group(1)), int(m.group(2)), int(m.group(3))
            if y < 100:
                y = 2000 + y
            try:
                return date(y, mth, d)
            except ValueError:
                pass
        
        # French month names
        months = {
            "janvier": 1, "février": 2, "fevrier": 2, "mars": 3, "avril": 4, "mai": 5,
            "juin": 6, "juillet": 7, "août": 8, "aout": 8, "septembre": 9,
            "octobre": 10, "novembre": 11, "décembre": 12, "decembre": 12
        }
        # Patterns: "3 octobre 2025" or "le 3 octobre 2025"
        m = re.search(r"\b(?:le\s+)?(\d{1,2})\s+(janvier|février|fevrier|mars|avril|mai|juin|juillet|août|aout|septembre|octobre|novembre|décembre|decembre)(?:\s+(\d{4}))?\b", q)
        if m:
            d = int(m.group(1))
            month_name = m.group(2)
            y_str = m.group(3)
            y = today.year if not y_str else int(y_str)
            mth = months.get(month_name, 0)
            if mth:
                try:
                    candidate = date(y, mth, d)
                    # If year omitted and date is in the past, assume next year
                    if not y_str and candidate < today:
                        candidate = date(y + 1, mth, d)
                    return candidate
                except ValueError:
                    pass
        
        return None
    
    def _format_date_fr(self, d: date) -> str:
        """Format a date as a French human-readable string."""
        days = ["lundi", "mardi", "mercredi", "jeudi", "vendredi", "samedi", "dimanche"]
        months = ["janvier", "février", "mars", "avril", "mai", "juin", "juillet", "août", "septembre", "octobre", "novembre", "décembre"]
        weekday = days[d.weekday()]
        month = months[d.month - 1]
        return f"{weekday} {d.day} {month} {d.year}"
    
    def _generate_forecast_response(self, 
                                   query: str,
                                   target_date: date,
                                   location: str,
                                   day_entry: Optional[Dict[str, Any]],
                                   forecast: Dict[str, Any]) -> str:
        """Generate a forecast response for a specific date."""
        header = f"📍 {location}\n📅 {self._format_date_fr(target_date)}\n"
        if not day_entry:
            return header + "Aucune donnée de prévision précise n'est disponible pour cette date."
        
        temp_min = day_entry.get("temperature_min")
        temp_max = day_entry.get("temperature_max")
        conditions = day_entry.get("conditions")
        precip = day_entry.get("precipitation_chance")
        garden_rec = day_entry.get("garden_recommendation")
        
        body = (
            f"🌡️ Températures: min {temp_min}°C, max {temp_max}°C\n"
            f"☁️ Conditions: {conditions}\n"
            f"🌧️ Risque de précipitations: {precip}%\n"
        )
        if garden_rec:
            body += f"🏰 Jardins: {garden_rec}\n"
        
        footer = "\n🔎 Conseil: vérifiez la météo la veille pour confirmation."
        return header + body + footer
    
    def _generate_weather_response(self, 
                                  query: str, 
                                  weather_data: Dict[str, Any],
                                  documents: List[Document]) -> str:
        """Generate weather-aware response"""
        
        status = weather_data.get("status")
        
        if status in ["live_data", "mock_data"]:
            # Format for both live API data and mock data
            base_response = f"📍 {weather_data['location']}\n"
            base_response += f"🌡️ Température: {weather_data.get('temperature')}°C"
            
            # Add "feels like" if available (live data)
            if weather_data.get('feels_like') and weather_data['feels_like'] != weather_data.get('temperature'):
                base_response += f" (ressenti {weather_data['feels_like']}°C)"
            base_response += "\n"
            
            base_response += f"☁️ Conditions: {weather_data.get('conditions')}\n"
            base_response += f"💨 Vent: {weather_data.get('wind_speed')} km/h\n"
            
            # Add humidity and pressure for live data
            if weather_data.get('humidity'):
                base_response += f"💧 Humidité: {weather_data.get('humidity')}%\n"
            if weather_data.get('pressure'):
                base_response += f"📊 Pression: {weather_data.get('pressure')} hPa\n"
            
            base_response += "\n🏰 **Conseils pour votre visite:**\n"
            
            # Add garden-specific advice (for mock data) or recommendations (for live data)
            if weather_data.get("recommendations"):
                for rec in weather_data["recommendations"]:
                    base_response += f"• {rec}\n"
            else:
                # Fallback to generic garden advice
                garden_advice = self.weather_mcp.get_garden_specific_advice(weather_data)
                base_response += f"{garden_advice}\n"
            
            # Add data source indicator
            if status == "live_data":
                base_response += "\n📡 *Données en temps réel d'OpenWeather*"
            else:
                base_response += "\n🔧 *Données simulées - Configurez votre clé API OpenWeather pour des données en temps réel*"
            
        elif status == "api_error":
            base_response = f"❌ Erreur API météo: {weather_data.get('error', 'Erreur inconnue')}\n"
            base_response += "🔧 Vérifiez votre clé API OpenWeather\n"
            base_response += "💡 Vous pouvez obtenir une clé gratuite sur https://openweathermap.org/api"
            
        elif status == "error":
            base_response = f"❌ {weather_data.get('message', 'Erreur météo')}\n"
            
        else:
            base_response = f"Météo actuelle à {weather_data['location']} :"
        
        # Add general outdoor advice from documents
        if documents:
            context_parts = []
            for doc in documents[:2]:
                content = doc.page_content[:300]
                context_parts.append(content)
            
            advice_prompt = f"""Basé sur ces informations sur les jardins de Versailles, donnez des conseils météo:

{chr(10).join(context_parts)}

Question: {query}

Conseil:"""
            
            try:
                response = invoke_with_retry(self.llm, advice_prompt)
                advice = response.content.strip()
                return f"{base_response}\n\n{advice}"
            except:
                pass
        
        return base_response + "\n\n🌤️ Consultez la météo locale avant votre visite des jardins."
    
    def get_system_prompt(self) -> str:
        """Get system prompt for weather agent"""
        return """Vous êtes un spécialiste météo pour les visites du Château de Versailles.

Votre expertise couvre:
- Conditions météorologiques actuelles et prévisions
- Impact de la météo sur la visite (jardins, extérieurs)
- Conseils vestimentaires selon le temps
- Meilleures périodes pour visiter selon la saison
- Alternatives en cas de mauvais temps

Fournissez des conseils pratiques adaptés à la météo.
Recommandez des équipements ou vêtements appropriés.
Suggérez des alternatives intérieures si nécessaire.

Répondez en français de manière utile et préventive."""


class LunchAccommodationAgent(RAGAgent):
    """
    Specialized agent for dining and accommodation information
    """
    
    def __init__(self, llm: ChatMistralAI, rag_system):
        super().__init__(AgentType.LUNCH_ACCOMMODATION, llm, rag_system, "Dining & Accommodation Specialist")
        
        self.supported_intents = [
            QueryIntent.DINING,
            QueryIntent.ACCOMMODATION,
            QueryIntent.GENERAL
        ]
        
        self.keywords = [
            # Dining
            "restaurant", "café", "déjeuner", "dîner", "manger", "repas",
            "cuisine", "menu", "réservation restaurant", "boire", "snack",
            "pique-nique", "sandwich", "boisson",
            # Accommodation
            "hôtel", "hotel", "hébergement", "dormir", "nuit", "chambre",
            "bed and breakfast", "gîte", "location", "booking", "proche",
            "séjour", "week-end"
        ]
        
        self.url_patterns = [
            "/restaurant", "/dining", "/cafe", "/hotel", "/hebergement",
            "/accommodation", "/ou-manger", "/ou-dormir"
        ]
    
    def can_handle_query(self, query: str, intent: QueryIntent) -> float:
        """Determine confidence for handling dining/accommodation queries"""
        
        query_lower = query.lower()
        
        if intent in [QueryIntent.DINING, QueryIntent.ACCOMMODATION]:
            return 0.95
        
        if intent == QueryIntent.GENERAL:
            # Look for explicit dining/accommodation keywords
            dining_keywords = ["restaurant", "manger", "déjeuner", "café", "repas", "dîner"]
            accommodation_keywords = ["hôtel", "hotel", "dormir", "hébergement", "chambre"]
            
            if any(kw in query_lower for kw in dining_keywords + accommodation_keywords):
                return 0.8
            
            keyword_confidence = self._calculate_keyword_confidence(query)
            if keyword_confidence > 0.2:
                return 0.6
        
        return 0.0
    
    def process_query(self, 
                     query: str, 
                     intent: QueryIntent,
                     context: Dict[str, Any] = None) -> AgentResponse:
        """Process dining and accommodation queries"""
        
        start_time = time.time()
        
        try:
            # Determine if it's dining or accommodation focused
            is_dining = any(keyword in query.lower() for keyword in 
                          ["restaurant", "manger", "déjeuner", "café", "repas"])
            
            if is_dining:
                filters = {
                    "url_patterns": ["/restaurant", "/cafe", "/dining"],
                    "required_keywords": ["restaurant", "café", "manger", "repas"]
                }
            else:  # accommodation
                filters = {
                    "url_patterns": ["/hotel", "/hebergement"],
                    "required_keywords": ["hôtel", "hébergement", "chambre"]
                }
            
            documents = self.retrieve_documents(query, k=6, filters=filters)
            
            if not documents:
                # Broader search for general dining/accommodation advice
                search_terms = "restaurant café hôtel hébergement Versailles"
                documents = self.retrieve_documents(search_terms, k=5)
            
            response_content = self.generate_response(
                query, documents, self.get_system_prompt()
            )
            
            confidence = self.can_handle_query(query, intent)
            processing_time = time.time() - start_time
            
            return self._create_response(
                content=response_content,
                confidence=confidence,
                sources=documents,
                metadata={
                    "agent_type": "lunch_accommodation",
                    "focus": "dining" if is_dining else "accommodation"
                },
                processing_time=processing_time,
                success=True
            )
            
        except Exception as e:
            processing_time = time.time() - start_time
            return self._create_response(
                content=f"Désolé, je n'ai pas pu traiter votre demande sur la restauration/hébergement: {str(e)}",
                confidence=0.0,
                processing_time=processing_time,
                success=False,
                error_message=str(e)
            )
    
    def get_system_prompt(self) -> str:
        """Get system prompt for dining and accommodation agent"""
        return """Vous êtes un spécialiste de la restauration et de l'hébergement pour les visiteurs du Château de Versailles.

Votre expertise couvre:
- Restaurants et cafés sur le domaine et à proximité
- Options de restauration selon le budget et les goûts
- Réservations et horaires des restaurants
- Hébergement près du château (hôtels, B&B, locations)
- Conseils pour séjours courts ou longs
- Transport entre hébergement et château

Fournissez des recommandations personnalisées et pratiques.
Mentionnez toujours les modalités de réservation.
Adaptez vos suggestions au budget et aux préférences.

Répondez en français avec des conseils utiles et gourmands."""