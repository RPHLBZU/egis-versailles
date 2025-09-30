import os
import logging
import pickle
from pathlib import Path
from typing import List, Dict, Any, Optional
from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_community.vectorstores import FAISS
from langchain_mistralai import MistralAIEmbeddings, ChatMistralAI
from .agentic_router import RouterFactory
from .result_fusion import AdaptiveFusion
from .content_classifier import ContentClassifier, classify_documents
from .hybrid_retriever import HybridRetriever
from .web_retriever import WebRetriever
from versailles_agent.utils.retry import invoke_with_retry
from rank_bm25 import BM25Okapi

# Load environment variables from .env file
load_dotenv()

class AgenticRAGSystem:
    """
    Advanced agentic RAG system optimized for Versailles content retrieval
    """

    def __init__(self,
                 index_path: str = "data/index/faiss",
                 model_name: str = "mistral-embed",
                 api_key: Optional[str] = None,
                 enable_web: bool = True):

        self.api_key = api_key or os.getenv("MISTRAL_API_KEY")
        if not self.api_key:
            raise ValueError("MISTRAL_API_KEY not found in environment variables")

        # Initialize embeddings and LLM
        self.embeddings = MistralAIEmbeddings(model=model_name, api_key=self.api_key)
        chat_model = os.getenv("MISTRAL_CHAT_MODEL", "mistral-large-latest")
        self.llm = ChatMistralAI(model=chat_model, api_key=self.api_key)

        # Surface helpful warning if HF_TOKEN is missing
        if not os.getenv("HF_TOKEN"):
            print("Warning: HF_TOKEN not set; falling back to dummy tokenizer for embeddings batch sizing.")

        # Load vector store with fallback to enhanced index if needed
        try:
            self.vectorstore = FAISS.load_local(index_path, self.embeddings, allow_dangerous_deserialization=True)
        except Exception:
            logging.exception("FAISS load_local failed for %s; trying fallback", index_path)
            # Try fallback path
            fallback_path = "data/index/faiss_enhanced"
            self.vectorstore = FAISS.load_local(fallback_path, self.embeddings, allow_dangerous_deserialization=True)
            index_path = fallback_path

        # Initialize components
        self.router = RouterFactory.create_router(self.vectorstore, self.embeddings, self.llm)
        self.fusion = AdaptiveFusion()
        self.classifier = ContentClassifier()
        self.hybrid_retriever = HybridRetriever(self.vectorstore, self.embeddings)
        self.web_retriever = WebRetriever(tavily_api_key=os.getenv("TAVILY_API_KEY")) if enable_web else None

        # Optional BM25 fallback (prebuilt alongside FAISS index)
        self.bm25: Optional[BM25Okapi] = None
        self.bm25_docs: Optional[List[Document]] = None
        try:
            bm25_dir = Path(index_path)
            tokens_path = bm25_dir / "bm25_tokens.pkl"
            docs_path = bm25_dir / "docs.pkl"
            if tokens_path.exists() and docs_path.exists():
                with open(tokens_path, "rb") as f:
                    tokenized_corpus = pickle.load(f)
                with open(docs_path, "rb") as f:
                    self.bm25_docs = pickle.load(f)
                self.bm25 = BM25Okapi(tokenized_corpus)
                logging.info("BM25 fallback loaded (%d docs)", len(self.bm25_docs or []))
        except Exception:
            # Safe to continue without BM25
            self.bm25 = None
            self.bm25_docs = None

        # If index is empty, try fallback enhanced index
        try:
            if getattr(self.vectorstore.index, 'ntotal', 0) == 0:
                fallback_path = "data/index/faiss_enhanced"
                if os.path.exists(fallback_path):
                    self.vectorstore = FAISS.load_local(fallback_path, self.embeddings, allow_dangerous_deserialization=True)
        except Exception:
            pass

        print(f"AgenticRAG initialized with {getattr(self.vectorstore.index, 'ntotal', 0)} documents")

    def retrieve(self,
                query: str,
                k: int = 10,
                use_llm_routing: bool = True,
                user_id: Optional[str] = None) -> List[Document]:
        """
        Main retrieval method with agentic routing and result fusion
        """

        # Route query to appropriate specialized retrievers
        try:
            if use_llm_routing:
                raw_results = self.router.enhanced_route_with_llm(query, k=k*2)  # Get more candidates
            else:
                raw_results = self.router.route_query(query, k=k*2)
        except Exception:
            logging.exception("Agentic routing failed; using BM25 fallback. query=%s", query)
            # Fallback to BM25 only
            return self.retrieve_bm25(query, k)

        # Group results by retriever source
        retriever_results = {}
        for doc in raw_results:
            source = doc.metadata.get("retriever_source", "unknown")
            if source not in retriever_results:
                retriever_results[source] = []
            retriever_results[source].append(doc)

        # Get query intent for fusion
        query_intent = doc.metadata.get("query_intent", "general") if raw_results else "general"

        # Fuse and rank results
        if user_id:
            final_results = self.fusion.fuse_with_adaptation(
                retriever_results, query_intent, user_id, k
            )
        else:
            final_results = self.fusion.fuse_results(retriever_results, query_intent, k)

        # Enrich results with additional metadata
        enriched_results = self._enrich_results(final_results, query, query_intent)

        return enriched_results

    def retrieve_bm25(self, query: str, k: int = 10) -> List[Document]:
        """Fallback retrieval using BM25 if available."""
        try:
            if not (self.bm25 and self.bm25_docs):
                logging.debug("BM25 fallback not available")
                return []
            tokens = query.lower().split()
            scores = self.bm25.get_scores(tokens)
            # Pair docs with scores and sort
            scored = list(zip(self.bm25_docs, scores))
            scored.sort(key=lambda x: x[1], reverse=True)
            return [doc for doc, _ in scored[:k]]
        except Exception:
            return []

    def _enrich_results(self, results: List[Document], query: str, intent: str) -> List[Document]:
        """Add query-specific metadata and context to results"""

        for doc in results:
            # Add query context
            doc.metadata["original_query"] = query
            doc.metadata["query_intent"] = intent

            # Add content summary for better presentation
            content_preview = doc.page_content[:200] + "..." if len(doc.page_content) > 200 else doc.page_content
            doc.metadata["content_preview"] = content_preview

            # Extract and highlight key information based on intent
            if intent == "event":
                doc.metadata["event_info"] = self._extract_event_info(doc)
            elif intent == "pricing":
                doc.metadata["pricing_info"] = self._extract_pricing_info(doc)
            elif intent == "visit":
                doc.metadata["visit_info"] = self._extract_visit_info(doc)

        return results

    def _extract_event_info(self, doc: Document) -> Dict[str, Any]:
        """Extract structured event information"""
        info = {}
        classification = doc.metadata.get("classification")

        if classification and hasattr(classification, 'metadata'):
            class_metadata = classification.metadata
            info["dates"] = class_metadata.get("dates", [])
            info["times"] = class_metadata.get("times", [])

        return info

    def _extract_pricing_info(self, doc: Document) -> Dict[str, Any]:
        """Extract structured pricing information"""
        info = {}
        classification = doc.metadata.get("classification")

        if classification and hasattr(classification, 'metadata'):
            class_metadata = classification.metadata
            info["prices"] = class_metadata.get("prices", [])
            info["free"] = class_metadata.get("free", False)
            info["discount_available"] = class_metadata.get("discount_available", False)

        return info

    def _extract_visit_info(self, doc: Document) -> Dict[str, Any]:
        """Extract structured visit information"""
        info = {}
        # Could be enhanced with more sophisticated extraction
        content = doc.page_content.lower()

        if "réservation" in content:
            info["reservation_required"] = True
        if "durée" in content:
            info["duration_mentioned"] = True

        return info

    def get_system_stats(self) -> Dict[str, Any]:
        """Get statistics about the RAG system"""

        # Analyze document distribution by content type
        all_docs = []
        for i in range(min(1000, self.vectorstore.index.ntotal)):  # Sample for efficiency
            try:
                # This is a simplified way to get documents - in practice you'd need better sampling
                sample_doc = Document(page_content="sample", metadata={"index": i})
                all_docs.append(sample_doc)
            except Exception:
                break

        if all_docs:
            classified = classify_documents(all_docs[:100])  # Classify sample
            content_distribution = {}
            for _, classification in classified:
                content_type = classification.content_type.value
                content_distribution[content_type] = content_distribution.get(content_type, 0) + 1
        else:
            content_distribution = {}

        return {
            "total_documents": self.vectorstore.index.ntotal,
            "content_type_distribution": content_distribution,
            "available_retrievers": list(self.router.retrievers.keys()),
            "query_patterns": dict(self.fusion.query_patterns) if hasattr(self.fusion, 'query_patterns') else {}
        }

    def update_user_preferences(self, user_id: str, feedback: Dict[str, float]):
        """Update user preferences based on feedback"""
        if hasattr(self.fusion, 'user_preferences'):
            if user_id not in self.fusion.user_preferences:
                self.fusion.user_preferences[user_id] = {}

            for content_type, score in feedback.items():
                self.fusion.user_preferences[user_id][content_type] = score

    def retrieve_hybrid(self, 
                       query: str, 
                       k: int = 10,
                       authority_boost: bool = True,
                       diversity_filter: bool = True) -> List[Document]:
        """
        Enhanced retrieval using hybrid approach with URL authority boosting
        
        This method combines:
        1. Classic vector similarity search
        2. URL authority-based boosting for known high-quality sources
        3. Diversity filtering to avoid too many results from same URL
        
        Args:
            query: The search query
            k: Number of results to return
            authority_boost: Whether to boost results from authoritative URLs
            diversity_filter: Whether to apply diversity filtering
            
        Returns:
            List of Documents with enhanced metadata
        """
        # Use hybrid retriever
        results = self.hybrid_retriever.retrieve_hybrid(
            query, k, authority_boost, diversity_filter
        )
        
        # Apply existing enrichment
        query_intent = results[0].metadata.get('query_intent', 'general') if results else 'general'
        enriched_results = self._enrich_results(results, query, query_intent)
        
        return enriched_results

    def retrieve_authority_first(self, 
                               query: str, 
                               k: int = 10) -> List[Document]:
        """
        Authority-first retrieval: prioritize authoritative sources for the query
        
        This is particularly useful for queries where we know there are 
        specific authoritative pages (e.g., exhibitions, specific persons)
        
        Args:
            query: The search query
            k: Number of results to return
            
        Returns:
            List of Documents prioritizing authoritative sources
        """
        # Use authority-first retrieval
        results = self.hybrid_retriever.retrieve_authority_first(query, k)
        
        # Apply existing enrichment  
        query_intent = results[0].metadata.get('query_intent', 'general') if results else 'general'
        enriched_results = self._enrich_results(results, query, query_intent)
        
        return enriched_results

    def get_retrieval_comparison(self, query: str, k: int = 10) -> Dict[str, Any]:
        """
        Compare different retrieval methods for analysis
        
        Returns:
            Dict with results from different retrieval methods
        """
        comparison = {}
        
        # Original agentic method
        try:
            original_results = self.retrieve(query, k, use_llm_routing=True)
            comparison['agentic'] = {
                'results': original_results,
                'count': len(original_results)
            }
        except Exception as e:
            comparison['agentic'] = {'error': str(e)}
        
        # Hybrid method
        try:
            hybrid_results = self.retrieve_hybrid(query, k)
            comparison['hybrid'] = {
                'results': hybrid_results,
                'count': len(hybrid_results),
                'stats': self.hybrid_retriever.get_retrieval_stats(hybrid_results)
            }
        except Exception as e:
            comparison['hybrid'] = {'error': str(e)}
        
        # Authority-first method
        try:
            authority_results = self.retrieve_authority_first(query, k)
            comparison['authority_first'] = {
                'results': authority_results,
                'count': len(authority_results),
                'stats': self.hybrid_retriever.get_retrieval_stats(authority_results)
            }
        except Exception as e:
            comparison['authority_first'] = {'error': str(e)}
        
        return comparison

    def generate_answer(self, 
                       query: str, 
                       retrieval_method: str = "hybrid", 
                       k: int = 5,
                       include_web: bool = False) -> str:
        """
        Generate a natural language answer based on retrieved documents
        
        Args:
            query: The user's question
            retrieval_method: "agentic", "hybrid", or "authority_first"
            k: Number of documents to retrieve
            
        Returns:
            Generated answer string
        """
        
        # Retrieve relevant documents
        try:
            if retrieval_method == "agentic":
                documents = self.retrieve(query, k, use_llm_routing=True)
            elif retrieval_method == "hybrid":
                documents = self.retrieve_hybrid(query, k)
            elif retrieval_method == "authority_first":
                documents = self.retrieve_authority_first(query, k)
            else:
                documents = self.retrieve_hybrid(query, k)  # default
        except Exception:
            logging.exception("RAG generate_answer retrieval failed; trying BM25")
            documents = []
        
        # Optionally augment with web results
        if include_web and self.web_retriever is not None:
            try:
                web_docs = self.web_retriever.search(query)
                documents = (documents or []) + web_docs[:2]
            except Exception:
                pass

        # If empty, try BM25 fallback
        if not documents:
            documents = self.retrieve_bm25(query, k)
        if not documents:
            return "Je n'ai pas trouvé d'informations pertinentes pour répondre à votre question."
        
        # Prepare context from retrieved documents
        context_parts = []
        for i, doc in enumerate(documents[:3], 1):  # Use top 3 documents
            content = doc.page_content[:500]  # Limit content length
            context_parts.append(f"Source {i}: {content}")
        
        context = "\n\n".join(context_parts)
        
        # Create prompt for answer generation
        prompt = f"""Vous êtes un assistant spécialisé dans les informations sur le Château de Versailles.
        
Basé sur les informations suivantes, répondez à la question de manière précise et naturelle en français.
Si les informations ne permettent pas de répondre complètement, dites-le clairement.

CONTEXTE:
{context}

QUESTION: {query}

RÉPONSE:"""

        try:
            # Generate answer using LLM with retry/backoff
            response = invoke_with_retry(self.llm, prompt)
            answer = response.content if hasattr(response, 'content') else str(response)
            return answer.strip()
            
        except Exception as e:
            logging.exception("RAG answer generation failed")
            return f"Erreur lors de la génération de la réponse: {str(e)}"

def create_enhanced_index(data_path: str = "data/clean/pages.jsonl",
                         output_path: str = "data/index/faiss_enhanced",
                         api_key: Optional[str] = None) -> AgenticRAGSystem:
    """
    Create enhanced index with content classification
    """
    import json
    from pathlib import Path
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    api_key = api_key or os.getenv("MISTRAL_API_KEY")
    if not api_key:
        raise ValueError("MISTRAL_API_KEY not found")

    # Load documents
    docs = []
    for line in Path(data_path).read_text(encoding="utf-8").splitlines():
        data = json.loads(line)
        if data.get("clean_text", "").strip():
            meta = {
                "url": data["url"],
                "pdf": data["pdf_path"],
                "raw": data["raw_html_path"],
                "lang": "fr"
            }
            docs.append(Document(page_content=data["clean_text"], metadata=meta))

    print(f"Loaded {len(docs)} documents")

    # Split documents
    splitter = RecursiveCharacterTextSplitter(chunk_size=1200, chunk_overlap=180)
    splits = splitter.split_documents(docs)
    print(f"Split into {len(splits)} chunks")

    # Classify content
    print("Classifying content...")
    classified_splits = classify_documents(splits)

    # Enrich metadata with classifications
    for doc, classification in classified_splits:
        doc.metadata["content_type"] = classification.content_type.value
        doc.metadata["classification_confidence"] = classification.confidence
        doc.metadata["extracted_metadata"] = classification.metadata
        doc.metadata["keywords"] = classification.keywords

    # Create embeddings and index (use safe wrapper to surface real errors)
    from .data_folder_index import safe_embed_texts
    texts = [doc.page_content for doc, _ in classified_splits]
    metadatas = [doc.metadata for doc, _ in classified_splits]
    vectors = safe_embed_texts(texts, model="mistral-embed", api_key=api_key)
    vectorstore = FAISS.from_embeddings(list(zip(texts, vectors)), embeddings=None, metadatas=metadatas)

    # Save enhanced index
    os.makedirs(output_path, exist_ok=True)
    vectorstore.save_local(output_path)

    print(f"Enhanced index created with {len(classified_splits)} classified documents")

    # Return configured system
    return AgenticRAGSystem(index_path=output_path, api_key=api_key)
