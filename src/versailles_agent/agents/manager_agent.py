"""
Manager agent that coordinates between specialized agents
"""

import time
import os
import logging
from typing import List, Dict, Any, Optional

from langgraph.graph import StateGraph, END
from langchain_mistralai import ChatMistralAI

from .base_agent import (
    BaseAgent, 
    RAGAgent,
    AgentType, 
    QueryIntent, 
    AgentState, 
    AgentResponse
)
from versailles_agent.utils.retry import invoke_with_retry, RetryConfig


class IntentClassifier:
    """Classify user queries into intents"""
    
    def __init__(self, llm: ChatMistralAI):
        self.logger = logging.getLogger(__name__)
        # Optionally use a lighter/different model for classification to avoid tier limits
        model_override = os.getenv("MISTRAL_CLASSIFIER_MODEL")
        api_key = os.getenv("MISTRAL_API_KEY")
        # Allow disabling LLM classification entirely via env flag
        self.disabled = str(os.getenv("DISABLE_LLM_CLASSIFICATION", "")).lower() in ("1", "true", "yes") or \
                        str(os.getenv("MISTRAL_CLASSIFIER_DISABLED", "")).lower() in ("1", "true", "yes")
        if model_override and api_key:
            try:
                self.llm = ChatMistralAI(model=model_override, api_key=api_key)
            except Exception:
                self.llm = llm
        else:
            self.llm = llm
        # Simple keyword fallback if LLM is unavailable
        self._fallback_keywords = {
            QueryIntent.TICKETS: ["billet", "ticket", "entrée", "billetterie"],
            QueryIntent.PRICING: ["prix", "tarif", "coût", "coûte", "€", "euros"],
            QueryIntent.EXPOSITIONS: ["exposition", "expositions"],
            QueryIntent.EVENTS: ["événement", "événements", "spectacle", "concert", "programme"],
            QueryIntent.VISITS: ["visite", "guidée", "parcours", "réservation"],
            QueryIntent.WEATHER: ["météo", "meteo", "pluie", "temps", "ensoleillé"],
            QueryIntent.DINING: ["restaurant", "café", "manger", "déjeuner", "dîner"],
            QueryIntent.ACCOMMODATION: ["hôtel", "hébergement", "séjour"],
            QueryIntent.LOCATION: ["où", "localisation", "plan", "carte", "où se trouve"],
            QueryIntent.HISTORY: ["histoire", "historique", "Louis XIV", "Marie-Antoinette"],
        }

    def _pattern_fallback(self, query: str) -> QueryIntent:
        q = query.lower()
        for intent, words in self._fallback_keywords.items():
            if any(w.lower() in q for w in words):
                return intent
        return QueryIntent.GENERAL
        
    def classify_intent(self, query: str) -> QueryIntent:
        """
        Classify the user's query intent using LLM
        
        Args:
            query: User's query text
            
        Returns:
            QueryIntent: Classified intent
        """
        
        classification_prompt = f"""Vous êtes un expert en classification des demandes des visiteurs du Château de Versailles.

Classifiez cette question dans une des catégories suivantes:

CATÉGORIES:
- tickets: Questions sur les billets, tarifs, prix d'entrée
- expositions: Questions sur les expositions en cours ou à venir
- events: Questions sur les événements spéciaux, spectacles, concerts
- visits: Questions sur les visites guidées, parcours, réservations
- weather: Questions sur la météo, conditions climatiques
- dining: Questions sur restaurants, cafés, où manger
- accommodation: Questions sur hébergement, hôtels proche
- location: Questions sur localisation, comment se rendre, où se trouve
- history: Questions sur l'histoire, personnages historiques
- general: Questions générales qui ne rentrent pas dans les autres catégories

QUESTION: {query}

RÉPONSE (un seul mot de la liste ci-dessus):"""

        # Short-circuit if LLM classification is disabled
        if self.disabled:
            return self._pattern_fallback(query)

        try:
            # Keep retries low for classification to reduce latency when capacity is hit
            retry_cfg = RetryConfig(max_retries=1, initial_delay_seconds=0.8, backoff_multiplier=2.0, max_delay_seconds=2.0)
            response = invoke_with_retry(self.llm, classification_prompt, retry_config=retry_cfg)
            intent_str = response.content.strip().lower()
            
            # Map response to QueryIntent enum
            intent_mapping = {
                "tickets": QueryIntent.TICKETS,
                "pricing": QueryIntent.PRICING, 
                "expositions": QueryIntent.EXPOSITIONS,
                "events": QueryIntent.EVENTS,
                "visits": QueryIntent.VISITS,
                "weather": QueryIntent.WEATHER,
                "météo": QueryIntent.WEATHER,
                "meteo": QueryIntent.WEATHER,
                "dining": QueryIntent.DINING,
                "accommodation": QueryIntent.ACCOMMODATION,
                "location": QueryIntent.LOCATION,
                "history": QueryIntent.HISTORY,
                "general": QueryIntent.GENERAL
            }
            
            return intent_mapping.get(intent_str, QueryIntent.GENERAL)
            
        except Exception as e:
            # Quietly fallback to keyword-based classification to avoid noisy logs in production
            self.logger.debug("Intent classification via LLM failed; using keyword fallback", exc_info=e)
            return self._pattern_fallback(query)


class ManagerAgent(RAGAgent):
    """
    Central manager agent that coordinates specialized agents
    """
    
    def __init__(self, 
                 llm: ChatMistralAI,
                 rag_system,
                 specialized_agents: List[BaseAgent] = None):
        super().__init__(AgentType.MANAGER, llm, rag_system, "Manager Agent")
        
        self.logger = logging.getLogger(__name__)
        self.specialized_agents = specialized_agents or []
        self.intent_classifier = IntentClassifier(llm)
        self.complexity_classifier = ComplexityClassifier(llm)
        self.visitor_info_extractor = VisitorInfoExtractor()
        self.supported_intents = list(QueryIntent)  # Manager supports all intents
        
        # Build LangGraph workflow
        self.workflow = self._build_workflow()
        
    def add_agent(self, agent: BaseAgent):
        """Add a specialized agent to the system"""
        self.specialized_agents.append(agent)
        
    def _build_workflow(self) -> StateGraph:
        """Build the LangGraph workflow for agent coordination"""
        
        workflow = StateGraph(AgentState)
        
        # Define workflow nodes
        workflow.add_node("classify_intent", self._classify_intent_node)
        workflow.add_node("select_agents", self._select_agents_node)
        workflow.add_node("process_with_agents", self._process_with_agents_node)
        workflow.add_node("synthesize_response", self._synthesize_response_node)
        
        # Define workflow edges
        workflow.set_entry_point("classify_intent")
        workflow.add_edge("classify_intent", "select_agents")
        workflow.add_edge("select_agents", "process_with_agents")
        workflow.add_edge("process_with_agents", "synthesize_response")
        workflow.add_edge("synthesize_response", END)
        
        return workflow.compile()
    
    def _classify_intent_node(self, state: AgentState) -> AgentState:
        """LangGraph node: Classify query intent"""
        intent = self.intent_classifier.classify_intent(state["query"])
        state["intent"] = intent
        return state
    
    def _select_agents_node(self, state: AgentState) -> AgentState:
        """LangGraph node: Select appropriate agents for the query"""
        query = state["query"]
        intent = state["intent"]
        
        # Get confidence scores from all agents
        agent_scores = []
        for agent in self.specialized_agents:
            confidence = agent.can_handle_query(query, intent)
            if confidence > 0.0:  # Only include agents with some confidence
                agent_scores.append((agent, confidence))
        
        # Sort by confidence and take top agents
        agent_scores.sort(key=lambda x: x[1], reverse=True)
        
        # Store selected agents in context
        if "selected_agents" not in state["context"]:
            state["context"]["selected_agents"] = []
        
        # Take top 3 agents or all if less than 3
        max_agents = min(3, len(agent_scores))
        for agent, confidence in agent_scores[:max_agents]:
            state["context"]["selected_agents"].append({
                "agent": agent,
                "confidence": confidence
            })
        
        return state
    
    def _process_with_agents_node(self, state: AgentState) -> AgentState:
        """LangGraph node: Process query with selected agents"""
        query = state["query"]
        intent = state["intent"]
        context = state["context"]
        
        selected_agents = context.get("selected_agents", [])
        
        agent_responses = []
        for agent_info in selected_agents:
            agent = agent_info["agent"]
            
            try:
                start_time = time.time()
                response = agent.process_query(query, intent, context)
                response.processing_time = time.time() - start_time
                agent_responses.append(response)
                
            except Exception as e:
                # Create error response
                error_response = agent._create_response(
                    content=f"Error processing query with {agent.name}",
                    confidence=0.0,
                    processing_time=time.time() - start_time,
                    success=False,
                    error_message=str(e)
                )
                agent_responses.append(error_response)
        
        state["agent_responses"] = agent_responses
        return state
    
    def _synthesize_response_node(self, state: AgentState) -> AgentState:
        """LangGraph node: Synthesize final response from agent outputs"""
        agent_responses = state["agent_responses"]
        query = state["query"]
        
        if not agent_responses:
            try:
                answer = self.rag_system.generate_answer(query, retrieval_method="hybrid", k=5)
                state["final_response"] = answer
            except Exception:
                state["final_response"] = "Je n'ai pas pu trouver d'informations pertinentes pour répondre à votre question."
            return state
        
        # Get the best response(s)
        successful_responses = [r for r in agent_responses if r.success]
        
        if not successful_responses:
            try:
                answer = self.rag_system.generate_answer(query, retrieval_method="hybrid", k=5)
                state["final_response"] = answer
            except Exception:
                state["final_response"] = "Désolé, une erreur s'est produite lors du traitement de votre demande."
            return state
        
        # Sort by confidence
        successful_responses.sort(key=lambda r: r.confidence, reverse=True)
        
        # If we have multiple good responses, synthesize them
        if len(successful_responses) > 1 and successful_responses[0].confidence < 0.8:
            final_response = self._synthesize_multiple_responses(
                query, successful_responses
            )
        else:
            # Use the single best response
            final_response = successful_responses[0].content
        
        # If final response is a generic no-info message, try direct RAG answer
        generic_markers = [
            "Je n'ai pas pu trouver d'informations pertinentes",
            "Je n'ai pas trouvé d'informations pertinentes",
        ]
        if any(marker in final_response for marker in generic_markers):
            try:
                answer = self.rag_system.generate_answer(query, retrieval_method="hybrid", k=5)
                final_response = answer
            except Exception:
                pass

        state["final_response"] = final_response
        return state
    
    def _synthesize_multiple_responses(self, 
                                     query: str, 
                                     responses: List[AgentResponse]) -> str:
        """Synthesize multiple agent responses into a coherent answer"""
        
        # Combine content from top responses
        combined_content = []
        for i, response in enumerate(responses[:2], 1):  # Top 2 responses
            agent_name = response.agent_type.value.replace('_', ' ').title()
            combined_content.append(f"**{agent_name}**: {response.content}")
        
        synthesis_prompt = f"""Vous êtes un assistant expert du Château de Versailles.

Plusieurs spécialistes ont répondu à cette question. Synthétisez leurs réponses en une seule réponse cohérente et naturelle en français.

QUESTION: {query}

RÉPONSES DES SPÉCIALISTES:
{chr(10).join(combined_content)}

SYNTHÈSE (réponse unique et naturelle):"""

        try:
            response = invoke_with_retry(self.llm, synthesis_prompt)
            return response.content.strip()
        except Exception:
            # Fallback to best response
            return responses[0].content
    
    def can_handle_query(self, query: str, intent: QueryIntent) -> float:
        """Manager can handle any query by delegating"""
        return 1.0  # Manager can always handle queries through delegation
    
    def process_query(self, 
                     query: str, 
                     intent: QueryIntent = None,
                     context: Dict[str, Any] = None) -> AgentResponse:
        """
        Process query through the multi-agent workflow
        
        Args:
            query: User's query
            intent: Optional pre-classified intent
            context: Additional context
            
        Returns:
            AgentResponse with synthesized result
        """
        
        start_time = time.time()
        
        # Determine intent if not provided
        detected_intent = intent or QueryIntent.GENERAL
        # Assess complexity and extract visitor info
        complexity = self.complexity_classifier.classify_complexity(query)
        visitor_info = self.visitor_info_extractor.extract(query)

        # FAST PATH: simple queries that do not involve tickets/pricing/visits
        if complexity == "simple" and detected_intent not in (QueryIntent.TICKETS, QueryIntent.PRICING, QueryIntent.VISITS):
            try:
                # Prefer the best single agent if confidently applicable
                best_agent: Optional[BaseAgent] = None
                best_confidence: float = 0.0
                for agent in self.specialized_agents:
                    conf = agent.can_handle_query(query, detected_intent)
                    if conf > best_confidence:
                        best_confidence = conf
                        best_agent = agent

                summarized_content: Optional[str] = None
                if best_agent and best_confidence >= 0.7:
                    single_response = best_agent.process_query(query, detected_intent, context or {})
                    summarized_content = self._synthesize_simple_answer(query, single_response.content)
                    return self._create_response(
                        content=summarized_content,
                        confidence=single_response.confidence,
                        sources=single_response.sources,
                        metadata={
                            "intent": detected_intent.value,
                            "fast_path": True,
                            "agent": best_agent.agent_type.value,
                            "visitor_info": visitor_info,
                        },
                        processing_time=time.time() - start_time,
                        success=True,
                    )

                # Otherwise, answer quickly via RAG with low k
                try:
                    quick_answer = self.rag_system.generate_answer(query, retrieval_method="hybrid", k=3)
                except Exception:
                    quick_answer = "Je n'ai pas pu trouver d'informations pertinentes pour répondre à votre question."
                summarized_content = self._synthesize_simple_answer(query, quick_answer)

                return self._create_response(
                    content=summarized_content,
                    confidence=best_confidence,
                    sources=[],
                    metadata={
                        "intent": detected_intent.value,
                        "fast_path": True,
                        "agent": best_agent.agent_type.value if best_agent else None,
                        "visitor_info": visitor_info,
                    },
                    processing_time=time.time() - start_time,
                    success=True,
                )
            except Exception as e:
                processing_time = time.time() - start_time
                self.logger.exception("Error in fast-path processing: %s", str(e))
                return self._create_response(
                    content="Une erreur s'est produite lors du traitement de votre demande.",
                    confidence=0.0,
                    processing_time=processing_time,
                    success=False,
                    error_message=str(e),
                )

        # Initialize state for multi-agent workflow
        initial_state: AgentState = {
            "query": query,
            "intent": detected_intent,
            "context": {**(context or {}), "visitor_info": visitor_info, "complexity": complexity},
            "agent_responses": [],
            "final_response": None,
            "user_id": context.get("user_id") if context else None,
            "session_id": context.get("session_id") if context else None
        }
        
        try:
            # Run the workflow
            final_state = self.workflow.invoke(initial_state)
            
            # Collect all sources from agent responses
            all_sources = []
            for response in final_state["agent_responses"]:
                all_sources.extend(response.sources)
            
            # Calculate overall confidence safely even if no agent succeeded
            if final_state["agent_responses"]:
                successful_confidences = [r.confidence for r in final_state["agent_responses"] if r.success]
                max_confidence = max(successful_confidences) if successful_confidences else 0.0
            else:
                max_confidence = 0.0
            
            processing_time = time.time() - start_time
            
            # Complex path: synthesize a full plan if needed
            final_content = final_state["final_response"]
            try:
                if (final_state.get("context", {}).get("complexity") == "complex") or (
                    final_state.get("intent") in (QueryIntent.TICKETS, QueryIntent.PRICING, QueryIntent.VISITS)
                ):
                    final_content = self._synthesize_full_plan(
                        query=query,
                        intent=final_state["intent"],
                        agent_responses=final_state.get("agent_responses", []),
                        visitor_info=final_state.get("context", {}).get("visitor_info", {}),
                    )
            except Exception:
                pass

            return self._create_response(
                content=final_content,
                confidence=max_confidence,
                sources=all_sources,
                metadata={
                    "intent": final_state["intent"].value,
                    "num_agents_used": len(final_state["agent_responses"]),
                    "workflow_state": "completed"
                },
                processing_time=processing_time,
                success=True
            )
            
        except Exception as e:
            processing_time = time.time() - start_time
            self.logger.exception("Error processing query: %s", str(e))
            return self._create_response(
                content="Une erreur s'est produite lors du traitement de votre demande.",
                confidence=0.0,
                processing_time=processing_time,
                success=False,
                error_message=str(e)
            )
    
    def get_system_prompt(self) -> str:
        """Get system prompt for the manager agent"""
        return """Vous êtes le gestionnaire principal d'un système d'agents spécialisés pour le Château de Versailles.

Votre rôle est de:
1. Coordonner les agents spécialisés
2. Synthétiser leurs réponses
3. Fournir des réponses cohérentes et complètes

Répondez toujours en français de manière naturelle et professionnelle."""
    
    def get_agent_statistics(self) -> Dict[str, Any]:
        """Get statistics about the multi-agent system"""
        return {
            "total_agents": len(self.specialized_agents),
            "agent_types": [agent.agent_type.value for agent in self.specialized_agents],
            "supported_intents": [intent.value for intent in QueryIntent],
            "workflow_nodes": len(self.workflow.nodes) if hasattr(self.workflow, 'nodes') else 0
        }


# --- New helpers for complexity and visitor info ---

class ComplexityClassifier:
    """Classify whether a query is simple or complex (planning/tickets)."""

    def __init__(self, llm: ChatMistralAI):
        self.llm = llm

        # Keyword heuristics as a fallback
        self.complex_markers = [
            "billet", "ticket", "tarif", "prix", "acheter", "réserver", "reservation",
            "itinéraire", "parcours", "planning", "programme", "demi-journée", "demi journee",
            "week-end", "weekend", "deux jours", "2 jours", "famille", "enfants", "budget",
            "photo", "photospot", "hôtel", "hotel", "hébergement", "groupe",
        ]
        self.simple_markers = [
            # Day/time/affluence and opening hours style queries
            "quel jour", "quelle journée", "quelle journee", "quand venir", "when should i come",
            "affluence", "moins de monde", "crowd", "busy day", "quiet day",
            "horaire", "horaires", "ouverture", "fermé", "ferme", "open hours", "opening times",
        ]

    def classify_complexity(self, query: str) -> str:
        q = query.lower()
        # If a simple marker appears and no complex marker, treat as simple
        if any(m in q for m in self.simple_markers) and not any(m in q for m in self.complex_markers):
            return "simple"
        if any(marker in q for marker in self.complex_markers):
            return "complex"
        # Very short questions are likely simple
        if len(q.split()) <= 8:
            return "simple"
        # Default: let LLM decide lightly, but be conservative
        try:
            prompt = (
                "Vous devez répondre par un seul mot: simple ou complex.\n"
                "Question: " + query + "\nRéponse:"
            )
            resp = invoke_with_retry(self.llm, prompt)
            ans = (resp.content or "").strip().lower()
            return "complex" if "complex" in ans else "simple"
        except Exception:
            return "simple"


class VisitorInfoExtractor:
    """Extract simple structured visitor info: counts, ages, budget, time."""

    def extract(self, query: str) -> Dict[str, Any]:
        info: Dict[str, Any] = {
            "num_visitors": None,
            "num_adults": None,
            "num_children": None,
            "children_ages": [],
            "budget_eur": None,
            "days": None,
            "time_window": None,  # e.g., "demi-journée", "week-end"
            "outdoor_preference": None,
        }

        q = query.lower()

        # Detect half-day / weekend / days count
        if "demi-journ" in q or "demi journ" in q:
            info["time_window"] = "demi-journée"
            info["days"] = 0.5
        if "week-end" in q or "weekend" in q:
            info["time_window"] = "week-end"
            info["days"] = 2
        import re
        m_days = re.search(r"(\d+)\s*(jour|jours|day|days)", q)
        if m_days:
            try:
                info["days"] = float(m_days.group(1))
            except Exception:
                pass

        # Extract ages like 7, 10, 13 ans
        ages = re.findall(r"(\d{1,2})\s*ans", q)
        try:
            info["children_ages"] = [int(a) for a in ages if int(a) <= 17]
            if info["children_ages"]:
                info["num_children"] = len(info["children_ages"])
        except Exception:
            pass

        # Extract budget amounts "50€", "200 euros"
        m_prices = re.findall(r"(\d+(?:,\d+)?)\s*[€euro]", q)
        if m_prices:
            try:
                info["budget_eur"] = float(m_prices[0].replace(",", "."))
            except Exception:
                pass

        # Roughly infer visitor count from mentions like "2 enfants", "3 adultes"
        m_children = re.search(r"(\d+)\s*(enfant|enfants)", q)
        if m_children:
            try:
                info["num_children"] = int(m_children.group(1))
            except Exception:
                pass
        m_adults = re.search(r"(\d+)\s*(adulte|adultes|personne|personnes|adults)", q)
        if m_adults:
            try:
                info["num_adults"] = int(m_adults.group(1))
            except Exception:
                pass
        if info.get("num_adults") is not None or info.get("num_children") is not None:
            info["num_visitors"] = (info.get("num_adults") or 0) + (info.get("num_children") or 0)

        # Outdoor preference
        if any(w in q for w in ["dehors", "extérieur", "exterieur", "jardins", "plein air"]):
            info["outdoor_preference"] = True

        return info

    
    
def _format_plan_sections(visitor_info: Dict[str, Any]) -> str:
    """Create a French instruction block for required plan sections."""
    details = []
    if visitor_info.get("num_visitors"):
        details.append(f"- Nombre de visiteurs: {visitor_info['num_visitors']}")
    if visitor_info.get("num_children"):
        details.append(f"- Enfants: {visitor_info['num_children']} (âges: {', '.join(map(str, visitor_info.get('children_ages', [])))})")
    if visitor_info.get("budget_eur"):
        details.append(f"- Budget indicatif: {visitor_info['budget_eur']}€")
    if visitor_info.get("days"):
        details.append(f"- Durée: {visitor_info['days']} jour(s)")
    if visitor_info.get("time_window"):
        details.append(f"- Fenêtre: {visitor_info['time_window']}")
    if visitor_info.get("outdoor_preference"):
        details.append("- Préférence: activités en extérieur")
    lines = "\n".join(details)
    return (
        "STRUCTURE DEMANDÉE:\n"
        "1) Itinéraire suggéré (horaires, ordre des visites)\n"
        "2) Billets recommandés + prix (par profil)\n"
        "3) Visite guidée (options, réservation)\n"
        "4) Programme famille (adapté aux enfants)\n"
        "5) Options déjeuner (selon budget)\n"
        "6) Spots photo\n"
        "7) Hébergements suggérés\n\n"
        + ("Contexte visiteurs:\n" + lines + "\n\n" if lines else "")
        + "Contraintes: Réponse unique, claire, actionnable, en français."
    )


def _combine_agent_snippets(responses: List[AgentResponse]) -> str:
    parts = []
    for r in responses[:3]:
        try:
            agent_name = r.agent_type.value.replace('_', ' ').title()
        except Exception:
            agent_name = "Agent"
        parts.append(f"[{agent_name}] {r.content}")
    return "\n\n".join(parts)


def _truncate(text: str, limit: int = 12000) -> str:
    if text and len(text) > limit:
        return text[:limit]
    return text


def _safe_join_sources(responses: List[AgentResponse]) -> List[Any]:
    all_sources: List[Any] = []
    for r in responses:
        try:
            all_sources.extend(r.sources)
        except Exception:
            pass
    return all_sources


def _is_tickets_like(intent: QueryIntent) -> bool:
    return intent in (QueryIntent.TICKETS, QueryIntent.PRICING, QueryIntent.VISITS)


# Extend ManagerAgent with full-plan synthesis
def _manager_full_plan(self: ManagerAgent,
                       query: str,
                       intent: QueryIntent,
                       agent_responses: List[AgentResponse],
                       visitor_info: Dict[str, Any]) -> str:
    sections = _format_plan_sections(visitor_info)
    snippets = _combine_agent_snippets(agent_responses)
    synthesis_prompt = f"""Vous êtes un expert du Château de Versailles.

Question du visiteur:
{query}

{sections}

Consolidez les informations suivantes de spécialistes si utiles:
{_truncate(snippets, 9000)}

RÉPONSE (texte unique structuré):"""
    try:
        response = invoke_with_retry(self.llm, synthesis_prompt)
        return (response.content or "").strip()
    except Exception:
        # Fallback to best single response
        if agent_responses:
            ok = [r for r in agent_responses if r.success]
            if ok:
                return ok[0].content
            return agent_responses[0].content
        # Last resort: direct RAG
        try:
            return self.rag_system.generate_answer(query, retrieval_method="hybrid", k=6)
        except Exception:
            return "Je prépare un plan de visite détaillé, mais je ne parviens pas à récupérer toutes les informations nécessaires pour le moment."


# Bind as method on ManagerAgent
setattr(ManagerAgent, "_synthesize_full_plan", _manager_full_plan)


# Short, justified answer for simple queries
def _manager_simple_answer(self: ManagerAgent, query: str, base_answer: str) -> str:
    # Try to pull 1-3 relevant snippets from RAG to ground the justification
    snippets = []
    doc_texts = []
    try:
        doc_candidates = self.rag_system.retrieve_hybrid(
            query + " horaires affluence jardins Versailles Grandes Eaux gratuit semaine billet horodaté", k=3
        )
        if not doc_candidates:
            doc_candidates = self.rag_system.retrieve_hybrid(query, k=3)
        if not doc_candidates:
            doc_candidates = self.rag_system.retrieve_bm25(query + " jardins horaires gratuit Grandes Eaux billet horodaté", k=3)
        for d in doc_candidates[:3]:
            raw = (d.page_content or "")
            text = raw[:240].replace("\n", " ")
            src = d.metadata.get("url") or d.metadata.get("source") or "source officielle"
            snippets.append(f"Extrait: {text}\nSource: {src}")
            doc_texts.append(raw.lower())
    except Exception:
        pass

    docs_block = ("\n\nDOCS:\n" + "\n\n".join(snippets)) if snippets else ""

    # Optional: lightweight 5-day weather outlook to inform the justification
    weather_line = ""
    try:
        weather_agent = None
        for a in self.specialized_agents:
            try:
                if a.agent_type.value == "weather":
                    weather_agent = a
                    break
            except Exception:
                continue
        if weather_agent and hasattr(weather_agent, "weather_mcp"):
            forecast = weather_agent.weather_mcp.get_forecast_sync("Versailles,FR", days=5)
            best_day = None
            best_score = -1
            for d in forecast.get("days", [])[:5]:
                score = 0.0
                cond = str(d.get("conditions", "")).lower()
                if any(w in cond for w in ["sun", "clear", "ensoleille", "ensoleillé", "partly"]):
                    score += 2.0
                if "rain" in cond or "pluie" in cond:
                    score -= 2.0
                precip = d.get("precipitation_chance")
                if isinstance(precip, (int, float)):
                    score += max(0.0, 50.0 - float(precip)) / 50.0
                tmax = d.get("temperature_max")
                if isinstance(tmax, (int, float)) and 14.0 <= float(tmax) <= 26.0:
                    score += 0.5
                if best_day is None or score > best_score:
                    best_day, best_score = d, score
            if best_day and best_day.get("date"):
                weather_line = f"Météo: {best_day.get('date')} semble la plus favorable (conditions: {best_day.get('conditions')})."
    except Exception:
        pass

    # Build a concise main answer (2 sentences max) via LLM, but compose reasons explicitly
    summary_prompt = (
        "En 1 à 2 phrases, réponds directement en français à la question suivante sans listes ni titres.\n"
        "Question: " + query + "\n"
        "Contexte: " + (base_answer or "") + "\n\nRéponse:"
    )
    try:
        resp = invoke_with_retry(self.llm, summary_prompt)
        main_answer = (resp.content or "").strip()
    except Exception:
        text = (base_answer or "").strip()
        sentences = text.split('.')
        main_answer = '.'.join(sentences[:2]).strip() or text[:240]

    # Compose justification reasons deterministically
    reasons: List[str] = []
    reasons.append("semaine moins fréquentée que le week-end")
    if weather_line:
        reasons.append(weather_line.replace("Météo: ", "météo: "))
    else:
        reasons.append("vérifier la météo la veille pour profiter des jardins")

    # Extract one concise fact from docs if available
    doc_fact: Optional[str] = None
    for t in doc_texts:
        if ("gratuit" in t or "gratuite" in t or "gratuites" in t) and ("jardin" in t or "jardins" in t):
            doc_fact = "jardins gratuits en semaine hors Grandes Eaux (selon période)"
            break
        if "horodat" in t and "billet" in t:
            doc_fact = "billet horodaté recommandé pour l'entrée du château"
            break
        if "grandes eaux" in t:
            doc_fact = "jours de Grandes Eaux: jardins payants et plus d'affluence"
            break
        if "horaire" in t or "horaires" in t:
            doc_fact = "horaires variables: vérifier avant la visite"
            break
    if doc_fact:
        reasons.append(doc_fact)

    justification = "Pourquoi : " + "; ".join(reasons) + "."
    return (main_answer.rstrip('.') + ".\n\n" + justification)


setattr(ManagerAgent, "_synthesize_simple_answer", _manager_simple_answer)