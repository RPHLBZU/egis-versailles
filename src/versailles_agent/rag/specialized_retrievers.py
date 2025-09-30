from abc import ABC, abstractmethod
from typing import List, Dict, Any, Optional
import numpy as np
from langchain_core.documents import Document
from langchain_community.vectorstores import FAISS
from langchain_mistralai import MistralAIEmbeddings
from .content_classifier import ContentType, ContentClassifier, classify_documents

class SpecializedRetriever(ABC):
    def __init__(self, vectorstore: FAISS, embeddings: MistralAIEmbeddings):
        self.vectorstore = vectorstore
        self.embeddings = embeddings
    
    @abstractmethod
    def retrieve(self, query: str, k: int = 5) -> List[Document]:
        pass
    
    @abstractmethod
    def get_content_types(self) -> List[ContentType]:
        pass

class EventRetriever(SpecializedRetriever):
    def get_content_types(self) -> List[ContentType]:
        return [ContentType.EVENT]
    
    def retrieve(self, query: str, k: int = 5) -> List[Document]:
        # Enhance query with event-specific terms
        enhanced_query = f"{query} exposition spectacle concert programmation événement horaire date"
        
        # Get candidates
        candidates = self.vectorstore.similarity_search(enhanced_query, k=k*2)
        
        # Filter and rank for event content
        event_docs = []
        classifier = ContentClassifier()
        
        for doc in candidates:
            classification = classifier.classify_content(doc)
            if classification.content_type == ContentType.EVENT:
                # Add classification metadata to document
                doc.metadata["classification"] = classification
                doc.metadata["relevance_score"] = classification.confidence
                event_docs.append(doc)
        
        # Sort by confidence and return top k
        event_docs.sort(key=lambda x: x.metadata.get("relevance_score", 0), reverse=True)
        return event_docs[:k]

class PricingRetriever(SpecializedRetriever):
    def get_content_types(self) -> List[ContentType]:
        return [ContentType.TICKET_PRICING]
    
    def retrieve(self, query: str, k: int = 5) -> List[Document]:
        enhanced_query = f"{query} tarif prix billet euros gratuit réduction abonnement"
        
        candidates = self.vectorstore.similarity_search(enhanced_query, k=k*2)
        
        pricing_docs = []
        classifier = ContentClassifier()
        
        for doc in candidates:
            classification = classifier.classify_content(doc)
            if classification.content_type == ContentType.TICKET_PRICING:
                doc.metadata["classification"] = classification
                # Boost score if actual prices are found
                if "prices" in classification.metadata:
                    doc.metadata["relevance_score"] = classification.confidence * 1.5
                else:
                    doc.metadata["relevance_score"] = classification.confidence
                pricing_docs.append(doc)
        
        pricing_docs.sort(key=lambda x: x.metadata.get("relevance_score", 0), reverse=True)
        return pricing_docs[:k]

class GuidedVisitRetriever(SpecializedRetriever):
    def get_content_types(self) -> List[ContentType]:
        return [ContentType.GUIDED_VISIT]
    
    def retrieve(self, query: str, k: int = 5) -> List[Document]:
        enhanced_query = f"{query} visite guidée conférencier guide groupe réservation"
        
        candidates = self.vectorstore.similarity_search(enhanced_query, k=k*2)
        
        visit_docs = []
        classifier = ContentClassifier()
        
        for doc in candidates:
            classification = classifier.classify_content(doc)
            if classification.content_type == ContentType.GUIDED_VISIT:
                doc.metadata["classification"] = classification
                doc.metadata["relevance_score"] = classification.confidence
                visit_docs.append(doc)
        
        visit_docs.sort(key=lambda x: x.metadata.get("relevance_score", 0), reverse=True)
        return visit_docs[:k]

class LocationRetriever(SpecializedRetriever):
    def get_content_types(self) -> List[ContentType]:
        return [ContentType.PALACE_LOCATION, ContentType.GARDEN_LOCATION]
    
    def retrieve(self, query: str, k: int = 5) -> List[Document]:
        enhanced_query = f"{query} château appartement salon galerie jardin bosquet trianon"
        
        candidates = self.vectorstore.similarity_search(enhanced_query, k=k*2)
        
        location_docs = []
        classifier = ContentClassifier()
        
        for doc in candidates:
            classification = classifier.classify_content(doc)
            if classification.content_type in [ContentType.PALACE_LOCATION, ContentType.GARDEN_LOCATION]:
                doc.metadata["classification"] = classification
                doc.metadata["relevance_score"] = classification.confidence
                location_docs.append(doc)
        
        location_docs.sort(key=lambda x: x.metadata.get("relevance_score", 0), reverse=True)
        return location_docs[:k]

class HistoricalRetriever(SpecializedRetriever):
    def get_content_types(self) -> List[ContentType]:
        return [ContentType.HISTORICAL_PERSON, ContentType.COLLECTION]
    
    def retrieve(self, query: str, k: int = 5) -> List[Document]:
        enhanced_query = f"{query} Louis XIV XV XVI Marie-Antoinette roi reine histoire collection œuvre"
        
        candidates = self.vectorstore.similarity_search(enhanced_query, k=k*2)
        
        historical_docs = []
        classifier = ContentClassifier()
        
        for doc in candidates:
            classification = classifier.classify_content(doc)
            if classification.content_type in [ContentType.HISTORICAL_PERSON, ContentType.COLLECTION]:
                doc.metadata["classification"] = classification
                doc.metadata["relevance_score"] = classification.confidence
                historical_docs.append(doc)
        
        historical_docs.sort(key=lambda x: x.metadata.get("relevance_score", 0), reverse=True)
        return historical_docs[:k]

class GeneralRetriever(SpecializedRetriever):
    def get_content_types(self) -> List[ContentType]:
        return [ContentType.GENERAL_CULTURAL, ContentType.PRACTICAL_INFO]
    
    def retrieve(self, query: str, k: int = 5) -> List[Document]:
        # For general queries, use standard similarity search
        candidates = self.vectorstore.similarity_search(query, k=k)
        
        for doc in candidates:
            classifier = ContentClassifier()
            classification = classifier.classify_content(doc)
            doc.metadata["classification"] = classification
            doc.metadata["relevance_score"] = classification.confidence
        
        return candidates