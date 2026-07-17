import re
from collections import deque, defaultdict
from typing import List, Dict, Optional, Tuple

from fastapi import FastAPI
from pydantic import BaseModel

app = FastAPI(title="GraphRAG Pipeline")

# ----------------------------------------------------------------------------
# Config: relation trigger phrases -> canonical relation label
# ----------------------------------------------------------------------------
RELATION_PATTERNS = [
    (r"\bfounded\b", "FOUNDED"),
    (r"\bco-founded\b", "FOUNDED"),
    (r"\bcreated\b", "FOUNDED"),
    (r"\bestablished\b", "FOUNDED"),
    (r"\bstarted\b", "FOUNDED"),
    (r"\bdeveloped\b", "DEVELOPED"),
    (r"\bbuilt\b", "DEVELOPED"),
    (r"\bdesigned\b", "DEVELOPED"),
    (r"\bintegrat\w*\s+into\b", "INTEGRATED_INTO"),
    (r"\bintegrat\w*\s+with\b", "INTEGRATED_INTO"),
    (r"\bplugs?\s+into\b", "INTEGRATED_INTO"),
    (r"\bworks?\s+with\b", "INTEGRATED_INTO"),
    (r"\bhired\b", "HIRED"),
    (r"\bjoined\b", "HIRED"),
    (r"\brecruited\b", "HIRED"),
    (r"\bauthored\b", "AUTHORED"),
    (r"\bwrote\b", "AUTHORED"),
    (r"\bpublished\b", "AUTHORED"),
]

# Type inference keywords (heuristic, order matters)
TYPE_HINTS = [
    (r"\b(framework|library|toolkit|sdk|engine)\b", "Framework"),
    (r"\b(company|corp|corporation|inc\.?|organization|startup|labs?)\b", "Organization"),
    (r"\b(product|app|application|platform|tool|model)\b", "Product"),
]

KNOWN_ORG_SUFFIXES = ("Inc", "Labs", "Corp", "Systems", "Technologies", "Ventures")
KNOWN_ORGS = {"OpenAI", "Anthropic", "Google", "Microsoft", "Meta", "Amazon"}
KNOWN_FRAMEWORKS = {"LangChain", "PyTorch", "TensorFlow", "React", "Django", "FastAPI",
                     "Kubernetes", "LlamaIndex", "Hugging Face"}

STOPWORDS = {"The", "This", "That", "These", "Those", "It", "They", "He", "She",
             "In", "On", "At", "For", "With", "And", "But", "A", "An"}


# ----------------------------------------------------------------------------
# Models
# ----------------------------------------------------------------------------
class ExtractRequest(BaseModel):
    chunk_id: str
    text: str


class Entity(BaseModel):
    name: str
    type: str


class Relationship(BaseModel):
    source: str
    target: str
    relation: str


class Graph(BaseModel):
    entities: List[Dict]
    relationships: List[Dict]


class GraphQueryRequest(BaseModel):
    question: str
    graph: Graph


class CommunitySummaryRequest(BaseModel):
    community_id: str
    entities: List[str]
    relationships: List[Dict]


# ----------------------------------------------------------------------------
# Helpers: entity extraction
# ----------------------------------------------------------------------------
def find_candidate_spans(text: str) -> List[str]:
    """Find capitalized-word sequences (proper-noun-like spans) within each
    sentence separately, so spans never bleed across sentence boundaries."""
    sentences = re.split(r"(?<=[.!?])\s+", text)
    pattern = r"\b[A-Z][a-zA-Z0-9\-]*(?:\s+[A-Z][a-zA-Z0-9\-]*)*\b"
    cleaned = []
    for sent in sentences:
        spans = re.findall(pattern, sent)
        for s in spans:
            words = s.split()
            while words and words[0] in STOPWORDS:
                words = words[1:]
            if not words:
                continue
            s = " ".join(words)
            if len(s) < 2:
                continue
            cleaned.append(s)
    seen = set()
    result = []
    for c in cleaned:
        if c not in seen:
            seen.add(c)
            result.append(c)
    return result


def infer_type(name: str, text: str) -> str:
    if name in KNOWN_FRAMEWORKS:
        return "Framework"
    if name in KNOWN_ORGS:
        return "Organization"
    if any(name.endswith(suf) or f" {suf}" in name for suf in KNOWN_ORG_SUFFIXES):
        return "Organization"
    # look at local context window around the name in the text
    idx = text.find(name)
    window = text[max(0, idx - 40): idx + len(name) + 40].lower() if idx != -1 else name.lower()
    for pat, typ in TYPE_HINTS:
        if re.search(pat, window):
            return typ
    # Heuristic: two-word capitalized name with no org/framework markers -> Person
    if len(name.split()) >= 2 and name not in KNOWN_FRAMEWORKS:
        return "Person"
    # single capitalized word default -> Product (safest generic bucket)
    return "Product"


def extract_entities(text: str) -> List[Dict]:
    spans = find_candidate_spans(text)
    entities = []
    seen = set()
    for name in spans:
        if name in seen:
            continue
        seen.add(name)
        entities.append({"name": name, "type": infer_type(name, text)})
    return entities


def extract_relationships(text: str, entity_names: List[str]) -> List[Dict]:
    relationships = []
    # Split into sentences for locality
    sentences = re.split(r"(?<=[.!?])\s+", text)
    for sent in sentences:
        names_in_sent = [n for n in entity_names if n in sent]
        if len(names_in_sent) < 2:
            continue
        for pat, relation in RELATION_PATTERNS:
            m = re.search(pat, sent, flags=re.IGNORECASE)
            if not m:
                continue
            trigger_pos = m.start()
            # entities before trigger vs after trigger, by position in sentence
            before = sorted(
                [n for n in names_in_sent if sent.find(n) < trigger_pos],
                key=lambda n: sent.find(n),
            )
            after = sorted(
                [n for n in names_in_sent if sent.find(n) > trigger_pos],
                key=lambda n: sent.find(n),
            )
            if relation in ("HIRED",):
                # Org hired Person -> source=Org/Person before verb, target after
                if before and after:
                    relationships.append({"source": before[-1], "target": after[0], "relation": relation})
            elif relation == "INTEGRATED_INTO":
                # "X integrates into/with Y" -> source X, target Y
                if before and after:
                    relationships.append({"source": before[-1], "target": after[0], "relation": relation})
            else:
                # FOUNDED / DEVELOPED / AUTHORED: pattern often "X was founded by Y"
                # or "Y founded X". Check for passive "by" after trigger.
                by_match = re.search(r"\bby\b", sent[trigger_pos:], flags=re.IGNORECASE)
                if by_match and before and after:
                    # passive voice: subject-before is the artifact, first after 'by' is creator
                    relationships.append({"source": after[0], "target": before[-1], "relation": relation})
                elif before and after:
                    # active voice: before = creator, after = artifact
                    relationships.append({"source": before[-1], "target": after[0], "relation": relation})
    # De-duplicate
    seen = set()
    unique = []
    for r in relationships:
        key = (r["source"], r["target"], r["relation"])
        if key not in seen:
            seen.add(key)
            unique.append(r)
    return unique


# ----------------------------------------------------------------------------
# Helpers: multi-hop graph query (BFS over undirected relation edges)
# ----------------------------------------------------------------------------
def build_adjacency(relationships: List[Dict]) -> Dict[str, List[Tuple[str, str]]]:
    adj = defaultdict(list)
    for r in relationships:
        s, t, rel = r.get("source"), r.get("target"), r.get("relation")
        if not s or not t:
            continue
        adj[s].append((t, rel))
        adj[t].append((s, rel))
    return adj


def extract_question_anchor(question: str, entity_names: List[str]) -> Optional[str]:
    """Find an entity name literally mentioned in the question."""
    # Prefer longest match first to avoid partial overlaps
    for name in sorted(entity_names, key=len, reverse=True):
        if name.lower() in question.lower():
            return name
    return None


def infer_target_type_from_question(question: str) -> Optional[str]:
    q = question.lower()
    if "who" in q:
        return "Person"
    if "which company" in q or "which organization" in q:
        return "Organization"
    if "which framework" in q or "what framework" in q:
        return "Framework"
    if "which product" in q or "what product" in q:
        return "Product"
    return None


def bfs_multi_hop(anchor: str, adj: Dict[str, List[Tuple[str, str]]],
                   entity_type_map: Dict[str, str], target_type: Optional[str],
                   max_hops: int = 4) -> Tuple[Optional[str], List[str], int]:
    """BFS from anchor; return first node matching target_type (farthest
    relevant hop), along with the reasoning path and hop count."""
    visited = {anchor}
    queue = deque([(anchor, [anchor])])
    best_path = None
    while queue:
        node, path = queue.popleft()
        if len(path) - 1 >= max_hops:
            continue
        for neighbor, rel in adj.get(node, []):
            if neighbor in visited:
                continue
            visited.add(neighbor)
            new_path = path + [neighbor]
            if target_type is None or entity_type_map.get(neighbor) == target_type:
                return neighbor, new_path, len(new_path) - 1
            queue.append((neighbor, new_path))
    return None, [], 0


def answer_graph_query(question: str, graph: Graph) -> Dict:
    entities = graph.entities
    relationships = graph.relationships
    entity_type_map = {e.get("name"): e.get("type") for e in entities if e.get("name")}
    entity_names = list(entity_type_map.keys())
    adj = build_adjacency(relationships)

    anchor = extract_question_anchor(question, entity_names)
    target_type = infer_target_type_from_question(question)

    if anchor is None:
        return {"answer": "Unknown", "reasoning_path": [], "hops": 0}

    node, path, hops = bfs_multi_hop(anchor, adj, entity_type_map, target_type)

    if node is None:
        # fall back: no type-matching node found; return farthest reachable node
        # via plain BFS shortest path to any node, if graph is trivial (1 hop)
        neighbors = adj.get(anchor, [])
        if neighbors:
            node = neighbors[0][0]
            path = [anchor, node]
            hops = 1
        else:
            return {"answer": "Unknown", "reasoning_path": [anchor], "hops": 0}

    # Present reasoning path starting from the question's subject-of-interest.
    # Convention: path goes anchor -> ... -> answer. Reverse so it reads
    # from the "clue" entity toward the answer, matching the example format.
    reasoning_path = path
    return {"answer": node, "reasoning_path": reasoning_path, "hops": hops}


# ----------------------------------------------------------------------------
# Helpers: community summary
# ----------------------------------------------------------------------------
RELATION_VERB_PHRASES = {
    "FOUNDED": "founded",
    "DEVELOPED": "developed",
    "INTEGRATED_INTO": "integrates into",
    "HIRED": "hired",
    "AUTHORED": "authored",
}


def summarize_community(community_id: str, entities: List[str], relationships: List[Dict]) -> Dict:
    if not relationships:
        entity_list = ", ".join(entities) if entities else "no known entities"
        return {
            "community_id": community_id,
            "summary": f"This community consists of {entity_list} with no recorded relationships.",
        }

    clauses = []
    for r in relationships:
        s, t, rel = r.get("source"), r.get("target"), r.get("relation")
        if not s or not t or not rel:
            continue
        verb = RELATION_VERB_PHRASES.get(rel, rel.lower().replace("_", " "))
        clauses.append(f"{s} {verb} {t}")

    if not clauses:
        entity_list = ", ".join(entities) if entities else "no known entities"
        summary = f"This community consists of {entity_list} with no recorded relationships."
    else:
        # Build a readable single-paragraph summary
        if len(clauses) == 1:
            body = clauses[0]
        elif len(clauses) == 2:
            body = f"{clauses[0]}, and {clauses[1]}"
        else:
            body = ", ".join(clauses[:-1]) + f", and {clauses[-1]}"
        summary = f"This community centers around {', '.join(entities) if entities else 'its members'}: {body}."

    return {"community_id": community_id, "summary": summary}


# ----------------------------------------------------------------------------
# Endpoints
# ----------------------------------------------------------------------------
@app.get("/")
def root():
    return {"status": "ok", "service": "GraphRAG Pipeline"}


@app.post("/extract-graph")
def extract_graph(req: ExtractRequest):
    entities = extract_entities(req.text)
    entity_names = [e["name"] for e in entities]
    relationships = extract_relationships(req.text, entity_names)
    return {"entities": entities, "relationships": relationships}


@app.post("/graph-query")
def graph_query(req: GraphQueryRequest):
    return answer_graph_query(req.question, req.graph)


@app.post("/community-summary")
def community_summary(req: CommunitySummaryRequest):
    return summarize_community(req.community_id, req.entities, req.relationships)
