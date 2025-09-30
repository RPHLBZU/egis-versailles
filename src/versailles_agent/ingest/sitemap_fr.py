import os
import urllib.parse
import pandas as pd
import requests
from bs4 import BeautifulSoup
from dotenv import load_dotenv

BASE = "https://www.chateauversailles.fr/plan-du-site"
ALLOW_HOSTS = {"www.chateauversailles.fr", "chateauversailles.fr"}

def main():
    load_dotenv()
    os.makedirs("data", exist_ok=True)
    html = requests.get(BASE, timeout=30).text
    soup = BeautifulSoup(html, "html.parser")
    urls = set()
    for a in soup.select("a[href]"):
        u = urllib.parse.urljoin(BASE, a["href"])
        host = urllib.parse.urlparse(u).hostname or ""
        if any(h in host for h in ALLOW_HOSTS):
            urls.add(u.split("#")[0])
    df = pd.DataFrame(sorted(urls), columns=["url"])
    df.to_parquet("data/urls.parquet", index=False)
    print(f"Saved {len(df)} urls to data/urls.parquet")

if __name__ == "__main__":
    main()
