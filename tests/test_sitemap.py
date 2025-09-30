from versailles_agent.ingest import sitemap_fr

def test_sitemap_runs(tmp_path, monkeypatch):
    # Just ensures function runs without crashing
    monkeypatch.setattr(sitemap_fr, "BASE", "https://www.chateauversailles.fr/plan-du-site")
    sitemap_fr.main()
