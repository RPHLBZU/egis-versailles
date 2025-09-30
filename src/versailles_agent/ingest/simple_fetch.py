#!/usr/bin/env python3
"""HTTP-based content fetcher for Versailles website."""

import json
import os
from pathlib import Path
from typing import Set
from urllib.parse import urljoin, urlparse

import pandas as pd
import requests
import trafilatura
from bs4 import BeautifulSoup
from dotenv import load_dotenv

DATA_DIR = Path("data")
RAW_DIR = DATA_DIR / "raw"
CLEAN_DIR = DATA_DIR / "clean"

def _ensure_dirs():
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    CLEAN_DIR.mkdir(parents=True, exist_ok=True)

def safe_name(url: str) -> str:
    return (
        url.replace("https://", "")
        .replace("http://", "")
        .replace("/", "_")
        .replace("?", "_")
        .replace("&", "_")
        .replace("=", "_")
    )[:200]

def already_fetched_urls(pages_path: Path) -> Set[str]:
    """Scan pages.jsonl if present, return URLs we've already processed."""
    done: Set[str] = set()
    if pages_path.exists():
        with pages_path.open("r", encoding="utf-8") as f:
            for line in f:
                try:
                    rec = json.loads(line)
                    u = rec.get("url")
                    if u:
                        done.add(u)
                except json.JSONDecodeError:
                    continue
    return done

def fetch_one(url: str) -> dict:
    """Fetch a single URL using simple HTTP requests."""
    print(f"Fetching {url}...", flush=True)
    
    try:
        # Make HTTP request with a reasonable timeout
        headers = {
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36'
        }
        response = requests.get(url, headers=headers, timeout=30)
        response.raise_for_status()
        html = response.text
        
        # Save raw HTML
        raw_path = RAW_DIR / f"{safe_name(url)}.html"
        raw_path.write_text(html, encoding="utf-8")
        
        # Extract clean text using trafilatura
        cleaned = trafilatura.extract(html, include_links=False, include_tables=False) or ""
        
        # If trafilatura fails, try BeautifulSoup as fallback
        if not cleaned.strip():
            soup = BeautifulSoup(html, 'html.parser')
            # Remove script and style elements
            for script in soup(["script", "style"]):
                script.extract()
            cleaned = soup.get_text(separator=' ', strip=True)
        
        rec = {
            "url": url,
            "pdf_path": "",  # No PDF support in simple version
            "raw_html_path": str(raw_path),
            "clean_text": cleaned,
        }
        
        # Append to JSONL file
        with (CLEAN_DIR / "pages.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        
        return rec
        
    except Exception as e:
        print(f"Error fetching {url}: {e}", flush=True)
        return {
            "url": url,
            "pdf_path": "",
            "raw_html_path": "",
            "clean_text": "",
            "error": str(e)
        }

def main():
    load_dotenv()
    _ensure_dirs()
    
    # Read URLs from parquet file
    df = pd.read_parquet("data/urls.parquet")
    all_urls = [u for u in df["url"].tolist() if u.startswith("https://www.chateauversailles.fr")]
    
    # Limit for testing
    limit = int(os.environ.get("FETCH_LIMIT", "40"))
    subset = all_urls[:limit]
    
    # Skip already fetched URLs
    done = already_fetched_urls(CLEAN_DIR / "pages.jsonl")
    remaining = [u for u in subset if u not in done]
    
    if not remaining:
        print("[info] Nothing to fetch (all URLs already processed)")
        return
    
    print(f"Starting simple HTTP fetch for {len(remaining)} URLs...")
    
    for i, url in enumerate(remaining, start=1):
        print(f"[{i}/{len(remaining)}] {url}")
        try:
            fetch_one(url)
            print(f"[ok] {url}")
        except Exception as e:
            print(f"[error] {url}: {e}")
    
    print("Done.")

if __name__ == "__main__":
    main()