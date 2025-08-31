from __future__ import annotations
import requests
from typing import Dict, List


def fetch_names_for_mids(mids: List[str]) -> Dict[str, str]:
    if not mids:
        return {}
    # Chunk to avoid huge queries
    endpoint = "https://query.wikidata.org/sparql"
    headers = {"Accept": "application/sparql-results+json", "User-Agent": "kgpc/0.1 (research)"}
    out: Dict[str, str] = {}
    B = 100
    for i in range(0, len(mids), B):
        batch = mids[i:i+B]
        values = " ".join(f'"{m}"' for m in batch)
        q = f"""
        SELECT ?mid ?itemLabel WHERE {{
          VALUES ?mid {{ {values} }}
          ?item wdt:P646 ?mid .
          SERVICE wikibase:label {{ bd:serviceParam wikibase:language "en". }}
        }}
        """
        r = requests.get(endpoint, params={"query": q}, headers=headers, timeout=60)
        r.raise_for_status()
        data = r.json()
        for b in data.get("results", {}).get("bindings", []):
            mid = b["mid"]["value"]
            label = b["itemLabel"]["value"]
            out[mid] = label
    return out

