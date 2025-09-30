"""
Base agent architecture for the Versailles multi-agent system
"""

from abc import ABC, abstractmethod
from typing import Dict, Any, List, Optional, TypedDict
from dataclasses import dataclass
from enum import Enum
import time
import unicodedata

from langchain_core.documents import Document
from langchain_mistralai import ChatMistralAI
from pydantic import BaseModel
from versailles_agent.utils.retry import invoke_with_retry


class AgentType(Enum):
    """Available agent types"""
    MANAGER = "manager"
    TICKETS = "tickets"
    EXPOSITIONS = "expositions"
    GUIDED_VISITS = "guided_visits"
    SPECIAL_EVENTS = "special_events"
    WEATHER = "weather"
    LUNCH_ACCOMMODATION = "lunch_accommodation"


class QueryIntent(Enum):
    """Query intent classification"""
    GENERAL = "general"
    TICKETS = "tickets"
    PRICING = "pricing"
    EXPOSITIONS = "expositions"
    EVENTS = "events"
    VISITS = "visits"
    WEATHER = "weather"
    DINING = "dining"
    ACCOMMODATION = "accommodation"
    LOCATION = "location"
    HISTORY = "history"


@dataclass
class AgentResponse:
    """Standardized response from any agent"""
    agent_type: AgentType
    content: str
    confidence: float
    sources: List[Document]
    metadata: Dict[str, Any]
    processing_time: float
    success: bool = True
    error_message: Optional[str] = None


class AgentState(TypedDict):
    """Shared state between agents in LangGraph workflow"""
    query: str
    intent: QueryIntent
    context: Dict[str, Any]
    agent_responses: List[AgentResponse]
    final_response: Optional[str]
    user_id: Optional[str]
    session_id: Optional[str]


class BaseAgent(ABC):
    """
    Base class for all specialized agents in the Versailles system
    """
    
    def __init__(self, 
                 agent_type: AgentType,
                 llm: ChatMistralAI,
                 name: Optional[str] = None):
        self.agent_type = agent_type
        self.llm = llm
        self.name = name or agent_type.value
        self.supported_intents: List[QueryIntent] = []
        self.keywords: List[str] = []
        
    @abstractmethod
    def can_handle_query(self, query: str, intent: QueryIntent) -> float:
        """
        Determine if this agent can handle the given query
        
        Returns:
            float: Confidence score (0.0 to 1.0) that this agent can handle the query
        """
        pass
    
    @abstractmethod
    def process_query(self, 
                     query: str, 
                     intent: QueryIntent,
                     context: Dict[str, Any] = None) -> AgentResponse:
        """
        Process the query and return a response
        
        Args:
            query: User's query
            intent: Classified intent of the query
            context: Additional context information
            
        Returns:
            AgentResponse: Standardized response with results
        """
        pass
    
    def _create_response(self,
                        content: str,
                        confidence: float,
                        sources: List[Document] = None,
                        metadata: Dict[str, Any] = None,
                        processing_time: float = 0.0,
                        success: bool = True,
                        error_message: Optional[str] = None) -> AgentResponse:
        """Helper to create standardized responses"""
        
        return AgentResponse(
            agent_type=self.agent_type,
            content=content,
            confidence=confidence,
            sources=sources or [],
            metadata=metadata or {},
            processing_time=processing_time,
            success=success,
            error_message=error_message
        )
    
    def _extract_keywords(self, text: str) -> List[str]:
        """Extract relevant keywords from text for this agent"""
        text_lower = text.lower()
        
        # Normalize accents for accent-insensitive matching
        def _strip_accents(value: str) -> str:
            normalized = unicodedata.normalize('NFD', value)
            return ''.join(ch for ch in normalized if unicodedata.category(ch) != 'Mn')
        
        text_norm = _strip_accents(text_lower)
        found_keywords = []
        
        for keyword in self.keywords:
            keyword_lower = keyword.lower()
            if keyword_lower in text_lower:
                found_keywords.append(keyword)
                continue
            # Fallback: accent-insensitive match
            if _strip_accents(keyword_lower) in text_norm:
                found_keywords.append(keyword)
                
        return found_keywords
    
    def _calculate_keyword_confidence(self, query: str) -> float:
        """Calculate confidence based on keyword matches"""
        if not self.keywords:
            return 0.0
            
        found_keywords = self._extract_keywords(query)
        return len(found_keywords) / len(self.keywords)
    
    def get_agent_info(self) -> Dict[str, Any]:
        """Get information about this agent"""
        return {
            "name": self.name,
            "type": self.agent_type.value,
            "supported_intents": [intent.value for intent in self.supported_intents],
            "keywords": self.keywords
        }
    
    @abstractmethod
    def get_system_prompt(self) -> str:
        """Get the system prompt for this agent"""
        pass


class RAGAgent(BaseAgent):
    """
    Base class for agents that use RAG (Retrieval-Augmented Generation)
    """
    
    def __init__(self,
                 agent_type: AgentType,
                 llm: ChatMistralAI,
                 rag_system,  # AgenticRAGSystem
                 name: Optional[str] = None):
        super().__init__(agent_type, llm, name)
        self.rag_system = rag_system
        
    def retrieve_documents(self,
                          query: str,
                          k: int = 5,
                          filters: Dict[str, Any] = None) -> List[Document]:
        """
        Retrieve relevant documents using the RAG system
        
        Args:
            query: Query to search for
            k: Number of documents to retrieve
            filters: Additional filters to apply
            
        Returns:
            List of relevant documents
        """
        try:
            # Use hybrid retrieval by default for better results
            documents = self.rag_system.retrieve_hybrid(
                query=query,
                k=k,
                authority_boost=True,
                diversity_filter=True
            )
            
            # Apply agent-specific filters if provided
            if filters:
                documents = self._apply_filters(documents, filters)
                
            return documents
            
        except Exception as e:
            print(f"Error retrieving documents in {self.name}: {e}")
            return []
    
    def _apply_filters(self, 
                      documents: List[Document], 
                      filters: Dict[str, Any]) -> List[Document]:
        """Apply agent-specific filters to documents"""
        filtered_docs = []
        
        for doc in documents:
            include_doc = True
            
            # Content type filter
            if "content_type" in filters:
                doc_content_type = doc.metadata.get("content_type", "")
                if doc_content_type not in filters["content_type"]:
                    include_doc = False
            
            # URL pattern filter
            if "url_patterns" in filters and include_doc:
                doc_url = doc.metadata.get("url", "")
                pattern_match = any(pattern in doc_url for pattern in filters["url_patterns"])
                if not pattern_match:
                    include_doc = False
            
            # Keyword filter
            if "required_keywords" in filters and include_doc:
                doc_content = doc.page_content.lower()
                keyword_match = any(keyword.lower() in doc_content 
                                  for keyword in filters["required_keywords"])
                if not keyword_match:
                    include_doc = False
                    
            if include_doc:
                filtered_docs.append(doc)
                
        return filtered_docs
    
    def generate_response(self,
                         query: str,
                         documents: List[Document],
                         system_prompt: str = None) -> str:
        """
        Generate a response using LLM and retrieved documents
        
        Args:
            query: User's original query
            documents: Retrieved relevant documents
            system_prompt: Custom system prompt for this response
            
        Returns:
            Generated response string
        """
        if not documents:
            return "Je n'ai pas trouvé d'informations pertinentes pour répondre à votre question."
        
        # Prepare context from documents
        context_parts = []
        for i, doc in enumerate(documents[:3], 1):  # Use top 3 documents
            content = doc.page_content[:500]  # Limit content length
            url = doc.metadata.get('url', '')
            context_parts.append(f"Source {i}: {content}")
        
        context = "\n\n".join(context_parts)
        
        # Use provided system prompt or get default
        system_prompt = system_prompt or self.get_system_prompt()
        
        # Create full prompt
        full_prompt = f"""{system_prompt}

CONTEXTE:
{context}

QUESTION: {query}

RÉPONSE:"""

        try:
            # Generate response using LLM with retry/backoff
            response = invoke_with_retry(self.llm, full_prompt)
            answer = response.content if hasattr(response, 'content') else str(response)
            return answer.strip()
            
        except Exception as e:
            return f"Erreur lors de la génération de la réponse: {str(e)}"