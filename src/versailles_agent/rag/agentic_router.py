from typing import List, Dict, Any, Tuple
import os
import re
from langchain_mistralai import ChatMistralAI
from langchain_core.documents import Document
from .specialized_retrievers import (
    EventRetriever, PricingRetriever, GuidedVisitRetriever, 
    LocationRetriever, HistoricalRetriever, GeneralRetriever,
    SpecializedRetriever
)
from .content_classifier import ContentType
from versailles_agent.utils.retry import invoke_with_retry

class QueryType:
    EVENT_INQUIRY = "event"
    PRICING_INQUIRY = "pricing" 
    VISIT_INQUIRY = "visit"
    LOCATION_INQUIRY = "location"
    HISTORICAL_INQUIRY = "historical"
    GENERAL_INQUIRY = "general"

class AgenticRouter:
    def __init__(self, retrievers: Dict[str, SpecializedRetriever], llm: ChatMistralAI = None):
        self.retrievers = retrievers
        self.llm = llm or ChatMistralAI(model=os.getenv("MISTRAL_CHAT_MODEL", "mistral-large-latest"))
        
        # Intent classification patterns
        self.intent_patterns = {
            QueryType.EVENT_INQUIRY: [
                r"(quand|quels?)\s+(spectacles?|concerts?|expositions?|événements?)",
                r"(programme|programmation|agenda|calendrier)",
                r"(exposition|spectacle|concert|ballet|opéra)\s+(en cours|à venir|du mois)",
                r"que se passe.{1,10}(ce mois|cette semaine|aujourd'hui|demain)",
                r"(grandes eaux|jardins musicaux|nocturne)"
            ],
            QueryType.PRICING_INQUIRY: [
                r"(combien|prix|tarif|coût|coûte)",
                r"(gratuit|payant|euros?|€)",
                r"(billet|entrée|ticket)",
                r"(réduction|abonnement|tarif réduit)",
                r"(billetterie|réserver)"
            ],
            QueryType.VISIT_INQUIRY: [
                r"visite\s+(guidée|commentée|accompagnée)",
                r"(guide|conférencier|accompagnateur)",
                r"(réservation|réserver)\s+.{0,10}visite",
                r"(durée|combien de temps)\s+.{0,10}visite",
                r"visite\s+(en groupe|privée)"
            ],
            QueryType.LOCATION_INQUIRY: [
                r"(où|où se trouve|localiser|situer|emplacement)",
                r"(comment aller|accès|chemin|itinéraire)",
                r"(appartement|salon|galerie|chambre)\s+(de|du)",
                r"(jardin|bosquet|trianon|orangerie)",
                r"(plan|carte|localisation)"
            ],
            QueryType.HISTORICAL_INQUIRY: [
                r"(Louis XIV|Louis XV|Louis XVI|Marie.Antoinette)",
                r"(histoire|historique|époque|période|règne)",
                r"(qui était|biographie|vie de)",
                r"(collection|œuvre|tableau|sculpture)",
                r"(architecte|artiste|peintre|sculpteur)",
                r"(XVIIe|XVIIIe|17ème|18ème)\s+siècle"
            ]
        }
    
    def classify_query_intent(self, query: str) -> Tuple[str, float]:
        query_lower = query.lower()
        intent_scores = {}
        
        for intent, patterns in self.intent_patterns.items():
            score = 0
            for pattern in patterns:
                matches = len(re.findall(pattern, query_lower, re.IGNORECASE))
                score += matches
            intent_scores[intent] = score
        
        # If no patterns match, check for specific keywords
        if max(intent_scores.values()) == 0:
            # Event keywords
            event_keywords = ["exposition", "spectacle", "concert", "programmation", "événement"]
            if any(keyword in query_lower for keyword in event_keywords):
                intent_scores[QueryType.EVENT_INQUIRY] = 1
            
            # Pricing keywords  
            pricing_keywords = ["prix", "tarif", "euro", "gratuit", "billet"]
            if any(keyword in query_lower for keyword in pricing_keywords):
                intent_scores[QueryType.PRICING_INQUIRY] = 1
        
        best_intent = max(intent_scores, key=intent_scores.get)
        confidence = intent_scores[best_intent] / max(sum(intent_scores.values()), 1)
        
        # If confidence is too low, default to general
        if confidence < 0.3:
            return QueryType.GENERAL_INQUIRY, 0.5
            
        return best_intent, confidence
    
    def route_query(self, query: str, k: int = 5) -> List[Document]:
        intent, confidence = self.classify_query_intent(query)
        
        # Select appropriate retrievers based on intent
        selected_retrievers = self._select_retrievers(intent, confidence)
        
        # Get results from selected retrievers
        all_results = []
        for retriever_name, retriever in selected_retrievers.items():
            results = retriever.retrieve(query, k=k)
            # Add source metadata
            for doc in results:
                doc.metadata["retriever_source"] = retriever_name
                doc.metadata["query_intent"] = intent
                doc.metadata["intent_confidence"] = confidence
            all_results.extend(results)
        
        return all_results
    
    def _select_retrievers(self, intent: str, confidence: float) -> Dict[str, SpecializedRetriever]:
        selected = {}
        
        if intent == QueryType.EVENT_INQUIRY:
            if "event" in self.retrievers:
                selected["event"] = self.retrievers["event"]
            if confidence < 0.7 and "general" in self.retrievers:  # Add fallback
                selected["general"] = self.retrievers["general"]
                
        elif intent == QueryType.PRICING_INQUIRY:
            if "pricing" in self.retrievers:
                selected["pricing"] = self.retrievers["pricing"]
            if confidence < 0.7 and "general" in self.retrievers:
                selected["general"] = self.retrievers["general"]
                
        elif intent == QueryType.VISIT_INQUIRY:
            if "visit" in self.retrievers:
                selected["visit"] = self.retrievers["visit"]
            if "pricing" in self.retrievers:  # Often related to pricing
                selected["pricing"] = self.retrievers["pricing"]
                
        elif intent == QueryType.LOCATION_INQUIRY:
            if "location" in self.retrievers:
                selected["location"] = self.retrievers["location"]
            if "general" in self.retrievers:
                selected["general"] = self.retrievers["general"]
                
        elif intent == QueryType.HISTORICAL_INQUIRY:
            if "historical" in self.retrievers:
                selected["historical"] = self.retrievers["historical"]
            if confidence < 0.6 and "general" in self.retrievers:
                selected["general"] = self.retrievers["general"]
                
        else:  # GENERAL_INQUIRY or fallback
            if "general" in self.retrievers:
                selected["general"] = self.retrievers["general"]
            # For general queries, also include other retrievers with lower priority
            if confidence < 0.4:
                selected.update({k: v for k, v in self.retrievers.items() 
                               if k != "general"})
        
        return selected
    
    def enhanced_route_with_llm(self, query: str, k: int = 5) -> List[Document]:
        """Use LLM to enhance query routing when confidence is low"""
        intent, confidence = self.classify_query_intent(query)
        
        if confidence < 0.5:
            # Use LLM to clarify intent
            clarification_prompt = f"""
            Analyze this user query about Château de Versailles and classify its intent:
            
            Query: "{query}"
            
            Possible intents:
            - event: Questions about exhibitions, concerts, shows, programming
            - pricing: Questions about ticket prices, costs, fees
            - visit: Questions about guided tours, visit logistics
            - location: Questions about where things are located
            - historical: Questions about history, people, collections
            - general: General questions or mixed topics
            
            Return only the intent category (one word).
            """
            
            try:
                llm_response = invoke_with_retry(self.llm, clarification_prompt)
                llm_intent = llm_response.content.strip().lower()
                if llm_intent in [QueryType.EVENT_INQUIRY, QueryType.PRICING_INQUIRY, 
                                QueryType.VISIT_INQUIRY, QueryType.LOCATION_INQUIRY,
                                QueryType.HISTORICAL_INQUIRY, QueryType.GENERAL_INQUIRY]:
                    intent = llm_intent
                    confidence = 0.8  # High confidence from LLM
            except Exception as e:
                print(f"LLM routing failed: {e}, using pattern-based routing")
        
        return self.route_query(query, k)

class RouterFactory:
    @staticmethod
    def create_router(vectorstore, embeddings, llm=None) -> AgenticRouter:
        """Factory method to create router with all specialized retrievers"""
        
        retrievers = {
            "event": EventRetriever(vectorstore, embeddings),
            "pricing": PricingRetriever(vectorstore, embeddings), 
            "visit": GuidedVisitRetriever(vectorstore, embeddings),
            "location": LocationRetriever(vectorstore, embeddings),
            "historical": HistoricalRetriever(vectorstore, embeddings),
            "general": GeneralRetriever(vectorstore, embeddings)
        }
        
        return AgenticRouter(retrievers, llm)