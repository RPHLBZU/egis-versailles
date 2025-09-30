import streamlit as st
from dotenv import load_dotenv
import sys
from pathlib import Path

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from versailles_agent.rag import AgenticRAGSystem, create_enhanced_index

def display_results(results, method_name=""):
    """Display retrieval results in a consistent format"""
    for i, doc in enumerate(results, 1):
        # Create expander title with method info if in comparison mode
        title_suffix = f" [{method_name}]" if method_name and method_name != "agentic" else ""
        expander_title = f"Result {i} - {doc.metadata.get('query_intent', 'general').title()} Information{title_suffix}"
        
        with st.expander(expander_title):
            # Show metadata
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.markdown(f"**Type:** `{doc.metadata.get('content_type', 'general')}`")
            with col2:
                st.markdown(f"**Source:** `{doc.metadata.get('retriever_source', 'unknown')}`")
            with col3:
                if 'classification' in doc.metadata:
                    confidence = doc.metadata['classification'].confidence
                    st.markdown(f"**Confidence:** `{confidence:.2f}`")
            with col4:
                # Show retrieval method if available
                if doc.metadata.get('retrieval_method'):
                    st.markdown(f"**Method:** `{doc.metadata['retrieval_method']}`")
                elif doc.metadata.get('hybrid_retrieval'):
                    st.markdown(f"**Method:** `hybrid`")
            
            # Show content
            st.markdown("**Content:**")
            preview = doc.metadata.get('content_preview', doc.page_content[:500])
            st.write(preview)
            
            # Show extracted structured info
            if doc.metadata.get('event_info'):
                st.markdown("**📅 Event Details:**")
                event_info = doc.metadata['event_info']
                if event_info.get('dates'):
                    st.write(f"Dates: {event_info['dates']}")
                if event_info.get('times'):
                    st.write(f"Times: {event_info['times']}")
            
            if doc.metadata.get('pricing_info'):
                st.markdown("**💰 Pricing Details:**")
                pricing_info = doc.metadata['pricing_info']
                if pricing_info.get('prices'):
                    st.write(f"Prices: {pricing_info['prices']} €")
                if pricing_info.get('free'):
                    st.write("✅ Free admission available")
                if pricing_info.get('discount_available'):
                    st.write("🎫 Discounts available")
            
            # Source URL with authority indication
            if doc.metadata.get('url'):
                url = doc.metadata['url']
                # Show authority level if available
                authority_indicator = ""
                if hasattr(doc, '_authority_score') or 'authority_score' in doc.metadata:
                    score = getattr(doc, '_authority_score', doc.metadata.get('authority_score', 0))
                    if score > 0.8:
                        authority_indicator = " 🟢 High Authority"
                    elif score > 0.5:
                        authority_indicator = " 🟡 Medium Authority"
                    elif score > 0:
                        authority_indicator = " 🔴 Low Authority"
                
                st.markdown(f"**Source:** [{url}]({url}){authority_indicator}")

@st.cache_resource
def load_rag_system():
    """Load the agentic RAG system with caching"""
    try:
        enhanced_index_path = "data/index/faiss_enhanced"
        
        if not Path(enhanced_index_path).exists():
            st.info("Creating enhanced RAG index... This may take a few minutes.")
            with st.spinner("Building agentic RAG system..."):
                rag_system = create_enhanced_index()
            st.success("Enhanced RAG system created!")
        else:
            with st.spinner("Loading agentic RAG system..."):
                rag_system = AgenticRAGSystem(index_path=enhanced_index_path)
        
        return rag_system
    except Exception as e:
        st.error(f"Error loading RAG system: {e}")
        return None

def main():
    load_dotenv()
    st.set_page_config(page_title="Versailles Planner", page_icon="👑", layout="wide")
    
    st.title("🏰 Château de Versailles - Agentic Assistant")
    st.markdown("Get intelligent answers about events, tickets, visits, locations, and history")
    
    # Load RAG system
    rag_system = load_rag_system()
    
    if rag_system is None:
        st.error("Unable to load the RAG system. Please check your configuration.")
        return
    
    # Show system stats in sidebar
    with st.sidebar:
        st.header("📊 System Info")
        try:
            stats = rag_system.get_system_stats()
            st.metric("Documents", stats['total_documents'])
            st.write("**Available Retrievers:**")
            for retriever in stats['available_retrievers']:
                st.write(f"• {retriever}")
            
            if stats.get('content_type_distribution'):
                st.write("**Content Distribution:**")
                for content_type, count in stats['content_type_distribution'].items():
                    st.write(f"• {content_type}: {count}")
        except Exception as e:
            st.error(f"Error loading stats: {e}")
        
        # Analysis mode toggle
        analysis_mode = st.checkbox("🔍 Analysis Mode", help="Compare different retrieval methods")
        
        # Answer generation toggle
        generate_answer = st.checkbox("💬 Generate Answers", value=True, help="Generate natural language answers")
        
        # Analysis tools when in analysis mode
        if analysis_mode:
            st.markdown("---")
            st.header("🔍 Analysis Tools")
            
            # Quick test queries for comparison
            st.write("**Quick Test Queries:**")
            test_queries = [
                "Quelles sont les expositions en cours ?",
                "Qui était Marie-Antoinette ?", 
                "Combien coûte l'entrée ?",
                "Où se trouve la Galerie des Glaces ?"
            ]
            
            for test_query in test_queries:
                if st.button(f"🧪 {test_query[:30]}...", key=f"test_{hash(test_query)}"):
                    st.session_state.query = test_query
            
            # URL pattern info
            with st.expander("🔗 URL Authority Patterns"):
                st.markdown("""
                **High Authority URLs:**
                • `/actualites/expositions` - Exhibitions
                • `/grands-personnages/marie-antoinette` - Marie-Antoinette
                • `/billets-tarifs` - Pricing
                • `/domaine/chateau/galerie-glaces` - Hall of Mirrors
                
                **Authority Boosting:**
                • 🟢 High (0.8+): Exact matches
                • 🟡 Medium (0.5+): Partial matches  
                • 🔴 Low (0.1+): General relevance
                """)
    
    # Main chat interface
    st.header("💬 Ask about Versailles")
    
    # Example queries
    st.markdown("**Try these examples:**")
    col1, col2 = st.columns(2)
    
    with col1:
        if st.button("🎭 Current exhibitions"):
            st.session_state.query = "Quelles sont les expositions en cours ?"
        if st.button("🎟️ Ticket prices"):
            st.session_state.query = "Combien coûte l'entrée au château ?"
        if st.button("🚶 Guided tours"):
            st.session_state.query = "Comment réserver une visite guidée ?"
    
    with col2:
        if st.button("📍 Hall of Mirrors location"):
            st.session_state.query = "Où se trouve la Galerie des Glaces ?"
        if st.button("👑 About Marie-Antoinette"):
            st.session_state.query = "Qui était Marie-Antoinette ?"
        if st.button("🌸 Gardens information"):
            st.session_state.query = "Informations sur les jardins de Versailles"
    
    # Retrieval method selection (only in analysis mode)
    retrieval_method = "agentic"  # default
    if analysis_mode:
        st.subheader("🔬 Retrieval Method Comparison")
        method_option = st.radio(
            "Choose retrieval method:",
            ["Compare All Methods", "Agentic (Original)", "Hybrid", "Authority-First"],
            help="Select which retrieval method(s) to use"
        )
        
        if method_option == "Compare All Methods":
            retrieval_method = "compare"
        elif method_option == "Agentic (Original)":
            retrieval_method = "agentic"
        elif method_option == "Hybrid":
            retrieval_method = "hybrid"
        elif method_option == "Authority-First":
            retrieval_method = "authority_first"
    
    # Query input
    query = st.text_input(
        "Your question:",
        value=st.session_state.get('query', ''),
        placeholder="Ask about events, prices, visits, locations, history..."
    )
    
    # Clear the session state query after displaying it
    if 'query' in st.session_state:
        del st.session_state.query
    
    if query:
        with st.spinner("Searching for relevant information..."):
            try:
                if retrieval_method == "compare":
                    # Compare all methods
                    comparison = rag_system.get_retrieval_comparison(query, k=5)
                    
                    for method_name, method_data in comparison.items():
                        if 'error' in method_data:
                            st.error(f"Error in {method_name}: {method_data['error']}")
                            continue
                        
                        results = method_data['results']
                        st.subheader(f"🔍 {method_name.replace('_', ' ').title()} Method")
                        
                        # Generate answer for this method if enabled
                        if generate_answer:
                            with st.spinner(f"Generating answer using {method_name} method..."):
                                answer = rag_system.generate_answer(query, method_name, k=5)
                                st.info(f"**Answer ({method_name}):** {answer}")
                        
                        # Show method stats if available
                        if 'stats' in method_data:
                            stats = method_data['stats']
                            col1, col2 = st.columns(2)
                            with col1:
                                st.metric("Results", len(results))
                            with col2:
                                authority_dist = stats.get('authority_distribution', {})
                                high_auth = authority_dist.get('high_authority', 0)
                                st.metric("High Authority", high_auth)
                        
                        # Display results
                        display_results(results, method_name)
                        st.markdown("---")
                        
                else:
                    # Single method
                    if retrieval_method == "agentic":
                        method_display_name = "Agentic"
                    elif retrieval_method == "hybrid":
                        method_display_name = "Hybrid"  
                    elif retrieval_method == "authority_first":
                        method_display_name = "Authority-First"
                    
                    # Generate answer if enabled
                    if generate_answer:
                        with st.spinner(f"Generating answer using {method_display_name} method..."):
                            answer = rag_system.generate_answer(query, retrieval_method, k=5)
                            st.success("**🤖 Answer:**")
                            st.info(answer)
                            st.markdown("---")
                    
                    # Get and display results for reference
                    if retrieval_method == "agentic":
                        results = rag_system.retrieve(query, k=5, use_llm_routing=True)
                    elif retrieval_method == "hybrid":
                        results = rag_system.retrieve_hybrid(query, k=5)
                    elif retrieval_method == "authority_first":
                        results = rag_system.retrieve_authority_first(query, k=5)
                    
                    if not generate_answer:
                        st.success(f"Found {len(results)} relevant results using {method_display_name} method")
                    else:
                        st.write(f"**📚 Sources ({len(results)} documents using {method_display_name} method):**")
                    
                    display_results(results, method_display_name.lower())
                    
            except Exception as e:
                st.error(f"Error processing query: {e}")
    
    # Footer with method explanations
    st.markdown("---")
    if analysis_mode:
        st.markdown("### 🔬 Retrieval Method Explanations")
        
        with st.expander("📖 Method Descriptions", expanded=False):
            st.markdown("""
            **Agentic (Original)**: Uses specialized retrievers with LLM routing and result fusion
            
            **Hybrid**: Combines semantic search with URL authority boosting and diversity filtering
            
            **Authority-First**: Prioritizes results from authoritative URLs specific to the query type
            
            **Compare All**: Shows results from all methods side-by-side for analysis
            """)
    
    st.markdown("*Powered by Enhanced Agentic RAG - Intelligent content classification, URL authority boosting, and hybrid retrieval*")

if __name__ == "__main__":
    main()
