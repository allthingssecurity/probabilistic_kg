from __future__ import annotations
import json
import os
import re
from typing import Dict, List, Tuple, Optional
from .fb_wikidata import fetch_names_for_mids


def build_wn18rr_labels(ds_dir: str) -> Dict:
    try:
        import nltk
        from nltk.corpus import wordnet as wn
    except Exception as e:
        raise RuntimeError("nltk not installed. pip install nltk") from e
    # Ensure wordnet is available
    try:
        wn.ensure_loaded()
    except LookupError:
        import nltk, ssl
        try:
            _ctx = ssl._create_unverified_context  # type: ignore[attr-defined]
            ssl._create_default_https_context = _ctx  # type: ignore
        except Exception:
            pass
        nltk.download("wordnet", quiet=True)
        wn.ensure_loaded()

    # Collect all entities from dataset files
    ents: set[str] = set()
    rels: set[str] = set()
    for split in ("train", "valid", "test"):
        path = os.path.join(ds_dir, f"{split}.txt")
        if not os.path.exists(path):
            continue
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) != 3:
                    parts = line.strip().split("\t")
                    if len(parts) != 3:
                        continue
                h, r, t = parts
                ents.add(h)
                ents.add(t)
                rels.add(r)

    # Map entities to best-effort human labels via WordNet offsets
    def label_for_entity(e: str) -> Tuple[str, List[str], Optional[str]]:
        # WN18RR entities often look like 8-digit offsets (e.g., 00521641)
        # Try all POS to find a synset, then extract lemma names
        lemmas: List[str] = []
        label = e
        pos_found: Optional[str] = None
        try:
            off = int(e)
            for pos in ("n", "v", "a", "r", "s"):
                try:
                    syn = wn.synset_from_pos_and_offset(pos, off)
                    if syn:
                        lemmas = [l.replace('_', ' ') for l in syn.lemma_names()]
                        label = f"{lemmas[0]} ({pos}.{off})" if lemmas else f"{pos}.{off}"
                        pos_found = pos
                        break
                except Exception:
                    continue
        except ValueError:
            # Not a pure offset; leave as-is
            pass
        return label, lemmas, pos_found

    ent_labels: Dict[str, Dict] = {}
    for e in ents:
        lbl, lems, pos = label_for_entity(e)
        ent_labels[e] = {"label": lbl, "lemmas": lems, "pos": pos}

    # Relation labels: drop leading underscore and replace underscores with spaces
    rel_labels: Dict[str, str] = {}
    for r in rels:
        rr = r
        if rr.startswith("_"):
            rr = rr[1:]
        rel_labels[r] = rr.replace("_", " ")

    # Build reverse maps for quick lookup
    lemma_to_ent: Dict[str, List[str]] = {}
    for e, info in ent_labels.items():
        for lemma in info.get("lemmas", []):
            lemma_to_ent.setdefault(lemma.lower(), []).append(e)

    rel_text_to_rel: Dict[str, str] = {}
    for r, pretty in rel_labels.items():
        rel_text_to_rel[pretty.lower()] = r

    return {
        "entity_labels": ent_labels,
        "relation_labels": rel_labels,
        "lemma_to_entity": lemma_to_ent,
        "reltext_to_relation": rel_text_to_rel,
    }


def save_labels(path: str, data: Dict) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def load_labels(path: str) -> Dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def parse_nl_query_to_triple(query: str, labels: Dict) -> Optional[Tuple[str, str, str]]:
    # Pattern: Is <subj> <relation> of <obj>?
    q = query.strip().rstrip("?")
    m = re.match(r"(?i)is\s+(.+?)\s+(?:a\s+|an\s+)?([a-zA-Z_\s]+?)\s+of\s+(.+)$", q)
    if not m:
        # Try simple: subj relation obj
        parts = q.split()
        if len(parts) >= 3:
            subj = parts[0]
            reltxt = " ".join(parts[1:-1])
            obj = parts[-1]
            cand = _resolve(subj, reltxt, obj, labels)
            return cand
        return None
    subj, reltxt, obj = m.group(1).strip(), m.group(2).strip(), m.group(3).strip()
    return _resolve(subj, reltxt, obj, labels)


def _resolve(subj_text: str, rel_text: str, obj_text: str, labels: Dict) -> Optional[Tuple[str, str, str]]:
    # Resolve relation
    rel = labels.get("reltext_to_relation", {}).get(rel_text.lower())
    if not rel and rel_text.startswith("_"):
        rel = rel_text
    if not rel:
        return None
    # Resolve entities via lemma match (fallback to exact id)
    def ent_id(name: str) -> Optional[str]:
        if name in labels.get("entity_labels", {}):
            return name
        lem = name.lower().replace("_", " ")
        cands = labels.get("lemma_to_entity", {}).get(lem) or []
        # Prefer noun synsets when available
        if cands:
            for e in cands:
                if labels.get("entity_labels", {}).get(e, {}).get("pos") == "n":
                    return e
            return cands[0]
        return None

    h = ent_id(subj_text)
    t = ent_id(obj_text)
    if not h or not t:
        return None
    return (h, rel, t)


# FB15k-237 helpers
def build_fb15k_labels(ds_dir: str, fetch_entities: bool = True) -> Dict:
    """Builds a simple relation prettifier for FB15k-237.
    - relation: '/a/b.c/d' -> 'a b c d' (spaces)
    - entities remain MIDs; we don't attempt to resolve them.
    """
    rels: set[str] = set()
    ents: set[str] = set()
    for split in ("train", "valid", "test"):
        path = os.path.join(ds_dir, f"{split}.txt")
        if not os.path.exists(path):
            continue
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) != 3:
                    parts = line.strip().split("\t")
                    if len(parts) != 3:
                        continue
                h, r, t = parts
                rels.add(r)
                ents.add(h)
                ents.add(t)
    def pretty(r: str) -> str:
        x = r.strip('/').replace('.', ' ')
        return ' '.join([p for p in x.split('/') if p])
    rel_to_pretty = {r: pretty(r) for r in rels}
    def norm(s: str) -> str:
        return " ".join(s.lower().split())
    pretty_to_rel = {norm(v): k for k, v in rel_to_pretty.items()}
    data: Dict = {
        "relation_labels": rel_to_pretty,
        "reltext_to_relation": pretty_to_rel,
    }
    if fetch_entities:
        try:
            names = fetch_names_for_mids(list(ents))
        except Exception:
            names = {}
        ent_labels = {mid: {"label": names.get(mid, mid)} for mid in ents}
        name_to_mid: Dict[str, List[str]] = {}
        for mid, info in ent_labels.items():
            nm = info["label"].lower()
            name_to_mid.setdefault(nm, []).append(mid)
        data["entity_labels"] = ent_labels
        data["name_to_entity"] = name_to_mid
    return data


def parse_fb_nl_query(query: str, labels: Dict) -> Optional[Tuple[str, str, str]]:
    """Parse 'Is <subj> <pretty relation> of <obj>?' by scanning known relations.
    Robust to spaces in subject and object.
    """
    q = query.strip().rstrip('?').strip()
    ql = q.lower()
    relmap = labels.get("reltext_to_relation", {})
    # Try to find a relation phrase that appears as ' <rel> of '
    rel_found = None
    start = end = -1
    for pretty, rel in sorted(relmap.items(), key=lambda kv: -len(kv[0])):
        pat = f" {pretty} of "
        idx = ql.find(pat)
        if idx != -1:
            rel_found = rel
            start = idx
            end = idx + len(pat)
            break
    if not rel_found:
        # Try common synonyms for relations with direction hints
        SYN = [
            ("capital", "/location/country/capital", True),  # X capital of Y -> (Y, r, X)
            ("capital city", "/location/country/capital", True),
            ("genre", "/music/artist/genre", False),  # X genre of Y -> (X, r, Y) likely needs tweaking per prompt
            ("place of birth", "/people/person/place_of_birth", False),
        ]
        for phrase, rel, reverse in SYN:
            pat = f" {phrase} of "
            idx = ql.find(pat)
            if idx != -1:
                rel_found = rel
                start = idx
                end = idx + len(pat)
                # subject/object per reverse flag
                subj_text = q[:start].strip()
                if subj_text.lower().startswith('is '):
                    subj_text = subj_text[3:].strip()
                obj_text = q[end:].strip()
                def mid_or_name(x: str) -> Optional[str]:
                    if x.startswith("/m/"):
                        return x
                    nm = x.lower()
                    c = labels.get("name_to_entity", {}).get(nm)
                    return c[0] if c else None
                h_raw = mid_or_name(subj_text)
                t_raw = mid_or_name(obj_text)
                if not h_raw or not t_raw:
                    return None
                if reverse:
                    return (t_raw, rel, h_raw)
                else:
                    return (h_raw, rel, t_raw)
        return None
    subj_text = q[:start].strip()
    # Drop leading 'is'
    if subj_text.lower().startswith('is '):
        subj_text = subj_text[3:].strip()
    obj_text = q[end:].strip()
    rel = rel_found
    def mid_or_name(x: str) -> Optional[str]:
        if x.startswith("/m/"):
            return x
        nm = x.lower()
        c = labels.get("name_to_entity", {}).get(nm)
        return c[0] if c else None
    h = mid_or_name(subj_text)
    t = mid_or_name(obj_text)
    if not h or not t:
        return None
    return h, rel, t
