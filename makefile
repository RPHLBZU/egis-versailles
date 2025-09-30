.PHONY: ingest app app-multiagent api fmt lint precommit test fetch demo

ingest:
	uv run python -m versailles_agent.ingest.sitemap_fr

# Removed: old index command (agentic RAG builds index automatically)

app:
	uv run streamlit run src/versailles_agent/apps/streamlit/App.py

app-multiagent:
	uv run streamlit run src/versailles_agent/apps/streamlit/MultiAgentApp.py

api:
	uv run uvicorn versailles_agent.apps.api.server:app --host 0.0.0.0 --port 8000 --reload

fmt:
	uv run black .

lint:
	uv run ruff check .

precommit:
	uv run pre-commit install

test:
	uv run pytest -q tests


# HTTP-based content fetcher
fetch:
	uv run python -m versailles_agent.ingest.simple_fetch

# Demo the agentic RAG system
demo:
	uv run python examples/agentic_rag_demo.py

# Test hybrid RAG system comparison
test-hybrid:
	uv run python examples/test_hybrid_rag.py
