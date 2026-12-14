import argparse
import base64
import json
import logging
import os
import re
import sys
import time
from collections import Counter
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from langchain.prompts import PromptTemplate
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def _load_dotenv() -> None:
    """Load key=value pairs from a local .env file if present."""
    env_path = os.path.join(BASE_DIR, ".env")
    if not os.path.exists(env_path):
        return
    with open(env_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, val = line.split("=", 1)
            key = key.strip()
            val = val.strip().strip('"').strip("'")
            if key and key not in os.environ:
                os.environ[key] = val


_load_dotenv()
DATA_DIR = os.path.join(BASE_DIR, "data")
DB_DIR = os.path.join(BASE_DIR, "lawbuddy_db")
BANNER_PATH = os.path.join(BASE_DIR, "images", "banner.png")
CATALOG_PATH = os.path.join(DB_DIR, "curated_catalog.json")
CENTROIDS_PATH = os.path.join(DB_DIR, "category_centroids.npz")
EVAL_REPORT_PATH = os.path.join(DB_DIR, "eval_report.json")
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

DOMAIN_IPC = "Indian Penal Code"
DOMAIN_CONSTITUTION = "Constitutional Law"

CATEGORY_DEFINITIONS: Dict[str, Dict[str, Any]] = {
    "Union, Citizenship & Fundamental Rights": {
        "domain": DOMAIN_CONSTITUTION,
        "keywords": [
            "fundamental right", "fundamental rights", "equality", "article 14", "article 15",
            "article 16", "article 17", "article 19", "article 20", "article 21", "article 22",
            "article 23", "article 24", "article 25", "article 32", "habeas corpus", "mandamus",
            "certiorari", "quo warranto", "prohibition writ", "writ", "freedom of speech",
            "personal liberty", "right to life", "right to education", "citizenship",
            "untouchability", "double jeopardy", "self-incrimination", "preventive detention",
            "minority educational", "part i", "part ii", "part iii", "preamble", "union of states",
        ],
    },
    "Directive Principles & Fundamental Duties": {
        "domain": DOMAIN_CONSTITUTION,
        "keywords": [
            "directive principle", "dpsp", "fundamental dut", "article 36", "article 38",
            "article 39", "article 40", "article 44", "uniform civil code", "article 48",
            "article 50", "article 51", "article 51a", "panchayat", "living wage",
            "free legal aid", "part iv", "part iva", "welfare state",
        ],
    },
    "Union Executive, Parliament & Judiciary": {
        "domain": DOMAIN_CONSTITUTION,
        "keywords": [
            "president of india", "vice-president", "prime minister", "council of ministers",
            "attorney-general", "parliament", "lok sabha", "rajya sabha", "money bill",
            "ordinance", "supreme court", "chief justice of india", "original jurisdiction",
            "appellate jurisdiction", "special leave", "article 72", "pardon", "article 123",
            "article 124", "article 136", "article 141", "article 143", "comptroller",
            "auditor-general", "cag", "impeachment", "part v",
        ],
    },
    "State Government, High Courts & Local Bodies": {
        "domain": DOMAIN_CONSTITUTION,
        "keywords": [
            "governor", "chief minister", "state legislature", "legislative assembly",
            "legislative council", "high court", "article 213", "article 226", "article 227",
            "subordinate court", "district judge", "union territory", "delhi",
            "municipality", "municipalities", "cooperative societies", "scheduled areas",
            "tribal areas", "part vi", "part viii", "part ix", "part x",
        ],
    },
    "Federal Relations, Finance, Services & Elections": {
        "domain": DOMAIN_CONSTITUTION,
        "keywords": [
            "union list", "state list", "concurrent list", "seventh schedule", "article 246",
            "article 265", "consolidated fund", "gst council", "finance commission",
            "article 280", "inter-state", "freedom of trade", "article 300a", "right to property",
            "article 301", "civil service", "article 311", "public service commission", "upsc",
            "tribunal", "election commission", "article 324", "adult suffrage",
            "official language", "article 343", "scheduled castes", "scheduled tribes",
            "part xi", "part xii", "part xiii", "part xiv", "part xv", "part xvi", "part xvii",
        ],
    },
    "Emergency, Amendments & Constitutional Schedules": {
        "domain": DOMAIN_CONSTITUTION,
        "keywords": [
            "emergency", "proclamation of emergency", "national emergency", "president's rule",
            "financial emergency", "article 352", "article 356", "article 360",
            "amendment of the constitution", "article 368", "article 370", "article 371",
            "schedule", "first schedule", "second schedule", "third schedule", "fourth schedule",
            "fifth schedule", "sixth schedule", "eighth schedule", "tenth schedule",
            "anti-defection", "part xviii", "part xix", "part xx", "part xxi", "part xxii",
        ],
    },
    "Criminal Principles, Punishments & Exceptions": {
        "domain": DOMAIN_IPC,
        "keywords": [
            "common intention", "section 34", "punishment", "death sentence", "life imprisonment",
            "solitary confinement", "commutation", "general exception", "mistake of fact",
            "accident", "necessity", "insanity", "unsoundness of mind", "section 84",
            "intoxication", "consent", "private defence", "self defence", "section 96",
            "section 100", "abetment", "abettor", "criminal conspiracy", "section 120a",
            "section 120b", "extraterritorial", "jurisdiction", "fine", "community service",
        ],
    },
    "Offences Against State, Public Order & Justice": {
        "domain": DOMAIN_IPC,
        "keywords": [
            "waging war", "sedition", "section 124a", "sovereignty", "unlawful assembly",
            "rioting", "affray", "section 141", "section 144", "section 149", "common object",
            "public servant", "bribery", "gratification", "contempt of lawful authority",
            "false evidence", "perjury", "section 191", "fabrication", "screening offender",
            "section 201", "public nuisance", "rash driving", "negligent", "section 279",
            "section 295", "religion", "obscenity", "counterfeit", "coin", "election offence",
        ],
    },
    "Offences Against Human Body, Women & Children": {
        "domain": DOMAIN_IPC,
        "keywords": [
            "culpable homicide", "murder", "section 299", "section 300", "section 302",
            "section 304", "death by negligence", "section 304a", "dowry death", "section 304b",
            "suicide", "section 306", "attempt to murder", "section 307", "hurt",
            "grievous hurt", "section 319", "section 320", "section 323", "section 326",
            "acid attack", "wrongful restraint", "wrongful confinement", "criminal force",
            "assault", "kidnapping", "abduction", "section 359", "section 363", "rape",
            "section 375", "section 376", "outraging modesty", "section 354", "cruelty",
            "section 498a", "bigamy", "section 494", "miscarriage", "trafficking",
        ],
    },
    "Property, Documents, Defamation & Intimidation": {
        "domain": DOMAIN_IPC,
        "keywords": [
            "theft", "section 378", "section 379", "extortion", "section 383", "robbery",
            "section 390", "dacoity", "section 391", "section 395", "criminal misappropriation",
            "criminal breach of trust", "section 405", "section 406", "section 409",
            "stolen property", "cheating", "section 415", "section 420", "fraudulent",
            "mischief", "section 425", "criminal trespass", "house-trespass", "house-breaking",
            "forgery", "section 463", "false document", "property mark", "defamation",
            "section 499", "section 500", "criminal intimidation", "section 503", "section 506",
            "insult", "attempt to commit", "section 511",
        ],
    },
}


def _clean_text(text: str) -> str:
    """Normalize whitespace and drop noisy PDF/OCR divider lines."""
    lines = []
    for raw in text.splitlines():
        s = raw.strip()
        if not s:
            continue
        if re.match(r"^[_\\=\-]{5,}$", s):
            continue
        if s in {"## THE CONSTITUTION OF INDIA", "## THE CONSTITUTION OF  INDIA"}:
            continue
        if s.startswith("Ratanlal & Dhirajlal:") or s.startswith("Currency Date:") or s.startswith("© 2020 LexisNexis"):
            continue
        lines.append(re.sub(r"\s{2,}", " ", s))
    return "\n".join(lines)


def _roman_to_int(roman: str) -> int:
    values = {"I": 1, "V": 5, "X": 10, "L": 50, "C": 100}
    total = 0
    prev = 0
    for ch in reversed(roman.upper()):
        val = values.get(ch, 0)
        if val < prev:
            total -= val
        else:
            total += val
        prev = val
    return total


def _map_ipc_category(chapter_str: str, section_num: str) -> str:
    """Map an IPC 1860 chapter/section to one of the structured criminal law categories."""
    num_match = re.match(r"^(\d+)", section_num)
    sec_int = int(num_match.group(1)) if num_match else 0

    if sec_int:
        if sec_int <= 120 or (120 <= sec_int <= 120 and "120" in section_num):
            return "Criminal Principles, Punishments & Exceptions"
        if 121 <= sec_int <= 298:
            return "Offences Against State, Public Order & Justice"
        if 299 <= sec_int <= 377 or 493 <= sec_int <= 498:
            return "Offences Against Human Body, Women & Children"
        if 378 <= sec_int <= 492 or sec_int >= 499:
            return "Property, Documents, Defamation & Intimidation"

    m = re.search(r"CHAPTER\s+([IVXLC]+)", chapter_str, re.I)
    chap_num = _roman_to_int(m.group(1)) if m else 1
    if chap_num <= 5:
        return "Criminal Principles, Punishments & Exceptions"
    if chap_num <= 15:
        return "Offences Against State, Public Order & Justice"
    if chap_num in (16, 20):
        return "Offences Against Human Body, Women & Children"
    return "Property, Documents, Defamation & Intimidation"


def _map_bns_category(chapter_num: int) -> str:
    """Map a BNS / IPC 2023 chapter number to one of the structured criminal law categories."""
    if chapter_num <= 4:
        return "Criminal Principles, Punishments & Exceptions"
    if chapter_num in (5, 6):
        return "Offences Against Human Body, Women & Children"
    if 7 <= chapter_num <= 16:
        return "Offences Against State, Public Order & Justice"
    return "Property, Documents, Defamation & Intimidation"


def _map_constitution_category(part_label: str, article_num: str = "") -> str:
    """Map a Constitution Part or Article number to a structured Constitutional Law category."""
    upper = part_label.upper()
    if "SCHEDULE" in upper:
        return "Emergency, Amendments & Constitutional Schedules"

    m_art = re.match(r"^(\d+)", article_num or "")
    if m_art:
        art = int(m_art.group(1))
        if art <= 35:
            return "Union, Citizenship & Fundamental Rights"
        if art <= 51:
            return "Directive Principles & Fundamental Duties"
        if art <= 151:
            return "Union Executive, Parliament & Judiciary"
        if art <= 244:
            return "State Government, High Courts & Local Bodies"
        if art <= 351:
            return "Federal Relations, Finance, Services & Elections"
        return "Emergency, Amendments & Constitutional Schedules"

    if "PART IVA" in upper or "PART IV-A" in upper:
        return "Directive Principles & Fundamental Duties"
    m_part = re.search(r"PART\s+([IVXLC]+)", upper)
    part_num = _roman_to_int(m_part.group(1)) if m_part else 1
    if part_num <= 3:
        return "Union, Citizenship & Fundamental Rights"
    if part_num == 4:
        return "Directive Principles & Fundamental Duties"
    if part_num == 5:
        return "Union Executive, Parliament & Judiciary"
    if part_num <= 10:
        return "State Government, High Courts & Local Bodies"
    if part_num <= 17:
        return "Federal Relations, Finance, Services & Elections"
    return "Emergency, Amendments & Constitutional Schedules"


def _parse_ipc_law(path: str, splitter: RecursiveCharacterTextSplitter) -> List[Document]:
    """Parse ipc_law.txt into curated, categorized IPC 1860 section documents."""
    with open(path, encoding="utf-8", errors="replace") as f:
        lines = f.read().splitlines()

    docs: List[Document] = []
    current_chapter = "CHAPTER I INTRODUCTION"
    current_sec = "Preamble"
    current_title = "Introduction"
    buffer: List[str] = []

    def flush():
        if not buffer:
            return
        body = _clean_text("\n".join(buffer))
        if len(body) < 40:
            return
        # Cap excessive trailing case-citation footnotes while retaining statute + commentary
        body = body[:3600]
        category = _map_ipc_category(current_chapter, current_sec)
        citation = f"IPC Section {current_sec}" if current_sec != "Preamble" else "IPC Preamble"
        header = f"[{DOMAIN_IPC} | {category} | {citation}: {current_title}]\n"
        for idx, chunk in enumerate(splitter.split_text(body)):
            docs.append(
                Document(
                    page_content=header + chunk,
                    metadata={
                        "domain": DOMAIN_IPC,
                        "category": category,
                        "act": "IPC (1860)",
                        "citation": citation,
                        "title": current_title,
                        "chapter": current_chapter,
                        "chunk_index": idx,
                        "source": os.path.basename(path),
                    },
                )
            )

    for raw in lines:
        s = raw.strip()
        if re.match(r"^CHAPTER\s+[IVXLC]+", s):
            current_chapter = s
            continue
        sec_m = re.match(r"^\[s\s+([\dA-Za-z.]+)\]\s*(.*)$", s)
        if sec_m:
            flush()
            buffer = []
            current_sec = sec_m.group(1).strip()
            current_title = sec_m.group(2).strip().rstrip(".") or f"Section {current_sec}"
            continue
        buffer.append(raw)
    flush()
    return docs


def _parse_constitution(path: str, splitter: RecursiveCharacterTextSplitter) -> List[Document]:
    """Parse constitution_of_india.md (post-TOC) into categorized Constitutional Law documents."""
    with open(path, encoding="utf-8", errors="replace") as f:
        lines = f.read().splitlines()

    # Skip the Table of Contents and start from the Preamble / Part I body
    start_idx = 0
    for i, line in enumerate(lines):
        if i > 800 and re.match(r"^WE,\s+THE\s+PEOPLE\s+OF\s+INDIA", line.strip(), re.I):
            start_idx = max(0, i - 2)
            break
    if start_idx == 0:
        for i, line in enumerate(lines):
            if i > 800 and re.match(r"^##\s+PART\s+I\b", line.strip(), re.I):
                start_idx = i
                break

    docs: List[Document] = []
    current_part = "PREAMBLE"
    in_schedules = False
    current_article = "Preamble"
    current_title = "Preamble to the Constitution of India"
    buffer: List[str] = []

    def flush():
        if not buffer:
            return
        body = _clean_text("\n".join(buffer))
        if len(body) < 35:
            return
        category = _map_constitution_category(
            "SCHEDULE" if in_schedules else current_part,
            "" if in_schedules else current_article,
        )
        citation = current_article if in_schedules or current_article == "Preamble" else f"Article {current_article}"
        header = f"[{DOMAIN_CONSTITUTION} | {category} | {citation}: {current_title}]\n"
        for idx, chunk in enumerate(splitter.split_text(body)):
            docs.append(
                Document(
                    page_content=header + chunk,
                    metadata={
                        "domain": DOMAIN_CONSTITUTION,
                        "category": category,
                        "act": "Constitution of India",
                        "citation": citation,
                        "title": current_title,
                        "chapter": current_part,
                        "chunk_index": idx,
                        "source": os.path.basename(path),
                    },
                )
            )

    for raw in lines[start_idx:]:
        s = raw.strip()
        sched_m = re.match(
            r"^##\s+((?:FIRST|SECOND|THIRD|FOURTH|FIFTH|SIXTH|SEVENTH|EIGHTH|NINTH|TENTH|ELEVENTH|TWELFTH)\s+SCHEDULE)\b",
            s,
            re.I,
        )
        if sched_m:
            flush()
            buffer = []
            in_schedules = True
            current_part = sched_m.group(1).upper()
            current_article = current_part.title()
            current_title = current_part.title()
            buffer.append(raw)
            continue

        part_m = re.match(r"^##\s+(PART\s+[IVXLC]+[A-Z\-]*)\b", s, re.I)
        if part_m and not in_schedules:
            flush()
            buffer = []
            current_part = re.sub(r"\s+", " ", part_m.group(1).upper())
            buffer.append(raw)
            continue

        if not in_schedules:
            art_m = re.match(r"^(?:-\s*)?(?:\d+\s*\[)?\s*(\d+[A-Z]?)\.\s+([^.]{3,140}\.)\s*-", s)
            if art_m and not re.match(r"^\d+\.\s+(?:Subs\.|Ins\.|Omitted|The\s+words|Cl\.)", s):
                flush()
                buffer = []
                current_article = art_m.group(1).strip()
                current_title = art_m.group(2).strip().rstrip(".")
                buffer.append(raw)
                continue

        buffer.append(raw)
    flush()
    return docs


def _parse_bns_2023(path: str, splitter: RecursiveCharacterTextSplitter) -> List[Document]:
    """Parse bns_ipc_2023.md into structured Bharatiya Nyaya Sanhita (IPC 2023) documents."""
    with open(path, encoding="utf-8", errors="replace") as f:
        lines = f.read().splitlines()

    docs: List[Document] = []
    current_chapter = "CHAPTER I"
    current_chap_num = 1
    current_sec = "1"
    buffer: List[str] = []

    def flush():
        if not buffer:
            return
        body = _clean_text("\n".join(buffer))
        if len(body) < 40:
            return
        category = _map_bns_category(current_chap_num)
        citation = f"BNS (IPC 2023) Section {current_sec}"
        header = f"[{DOMAIN_IPC} | {category} | {citation} | {current_chapter}]\n"
        for idx, chunk in enumerate(splitter.split_text(body)):
            docs.append(
                Document(
                    page_content=header + chunk,
                    metadata={
                        "domain": DOMAIN_IPC,
                        "category": category,
                        "act": "BNS / IPC (2023)",
                        "citation": citation,
                        "title": current_chapter,
                        "chapter": current_chapter,
                        "chunk_index": idx,
                        "source": os.path.basename(path),
                    },
                )
            )

    for i, raw in enumerate(lines):
        if i < 60:
            continue
        s = raw.strip()
        chap_m = re.match(r"^##\s*CHAPTER\s*([IVXLC]+)", s, re.I)
        if chap_m:
            flush()
            buffer = []
            roman = chap_m.group(1).upper()
            current_chap_num = _roman_to_int(roman)
            current_chapter = f"CHAPTER {roman}"
            buffer.append(raw)
            continue

        sec_m = re.match(r"^-\s*(\d+)\.\s*(?:\(|[A-Z])", s)
        if sec_m:
            flush()
            buffer = []
            current_sec = sec_m.group(1)
            buffer.append(raw)
            continue

        buffer.append(raw)
    flush()
    return docs


def curate_legal_documents() -> List[Document]:
    """Load, curate, and categorize all legal datasets in data/."""
    splitter = RecursiveCharacterTextSplitter(chunk_size=1400, chunk_overlap=150)
    all_docs: List[Document] = []

    ipc_path = os.path.join(DATA_DIR, "ipc_law.txt")
    if os.path.exists(ipc_path):
        ipc_docs = _parse_ipc_law(ipc_path, splitter)
        logging.info("Curated %d documents from ipc_law.txt (IPC 1860).", len(ipc_docs))
        all_docs.extend(ipc_docs)

    const_path = os.path.join(DATA_DIR, "constitution_of_india.md")
    if os.path.exists(const_path):
        const_docs = _parse_constitution(const_path, splitter)
        logging.info("Curated %d documents from constitution_of_india.md.", len(const_docs))
        all_docs.extend(const_docs)

    bns_path = os.path.join(DATA_DIR, "bns_ipc_2023.md")
    if os.path.exists(bns_path):
        bns_docs = _parse_bns_2023(bns_path, splitter)
        logging.info("Curated %d documents from bns_ipc_2023.md (IPC 2023).", len(bns_docs))
        all_docs.extend(bns_docs)

    if not all_docs:
        raise RuntimeError(f"No legal source files found in {DATA_DIR}")
    return all_docs


def _normalize(vec: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(vec, axis=-1, keepdims=True)
    return vec / np.maximum(norm, 1e-12)


def build_knowledge_base() -> Dict[str, Any]:
    """Curate documents, build FAISS index, compute category centroids, and save catalog stats."""
    os.makedirs(DB_DIR, exist_ok=True)
    docs = curate_legal_documents()

    logging.info("Loading embedding model (%s)...", EMBEDDING_MODEL_NAME)
    embeddings_model = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL_NAME,
        encode_kwargs={"batch_size": 64, "normalize_embeddings": True},
    )

    texts = [d.page_content for d in docs]
    metadatas = [d.metadata for d in docs]

    logging.info("Computing embeddings for %d curated legal documents...", len(texts))
    batch_size = 256
    all_vectors: List[np.ndarray] = []
    for start in range(0, len(texts), batch_size):
        batch = texts[start : start + batch_size]
        batch_vecs = np.asarray(embeddings_model.embed_documents(batch), dtype=np.float32)
        all_vectors.append(batch_vecs)
        logging.info("Embedded %d / %d documents...", min(start + batch_size, len(texts)), len(texts))
    vectors = _normalize(np.vstack(all_vectors))

    logging.info("Building FAISS index...")
    text_embeddings = list(zip(texts, vectors.tolist()))
    faiss_db = FAISS.from_embeddings(
        text_embeddings=text_embeddings,
        embedding=embeddings_model,
        metadatas=metadatas,
    )
    faiss_db.save_local(DB_DIR)

    # Compute normalized centroid vector per category for fast semantic categorization
    centroid_names: List[str] = []
    centroid_matrix: List[np.ndarray] = []
    for cat in CATEGORY_DEFINITIONS:
        indices = [i for i, m in enumerate(metadatas) if m["category"] == cat]
        if indices:
            mean_vec = _normalize(vectors[indices].mean(axis=0, keepdims=True))[0]
            centroid_names.append(cat)
            centroid_matrix.append(mean_vec)

    np.savez(
        CENTROIDS_PATH,
        categories=np.array(centroid_names),
        centroids=np.vstack(centroid_matrix).astype(np.float32),
    )

    domain_counts = dict(Counter(m["domain"] for m in metadatas))
    category_counts = dict(Counter(m["category"] for m in metadatas))
    act_counts = dict(Counter(m["act"] for m in metadatas))
    catalog_summary = {
        "total_documents": len(docs),
        "domains": domain_counts,
        "acts": act_counts,
        "categories": category_counts,
        "embedding_model": EMBEDDING_MODEL_NAME,
    }
    with open(CATALOG_PATH, "w", encoding="utf-8") as f:
        json.dump(catalog_summary, f, indent=2)

    logging.info("Saved LawBuddy database to %s (%d documents).", DB_DIR, len(docs))
    return catalog_summary


def classify_query(
    query: str,
    embeddings_model: HuggingFaceEmbeddings,
    centroid_names: List[str],
    centroid_matrix: np.ndarray,
) -> Dict[str, Any]:
    """Classify a legal query into a domain and structured category using hybrid rule + semantic scoring."""
    q_lower = query.lower()
    scores: Dict[str, float] = {cat: 0.0 for cat in centroid_names}

    # 1. Semantic cosine similarity against category centroids
    q_vec = _normalize(np.asarray(embeddings_model.embed_query(query), dtype=np.float32))
    sims = centroid_matrix @ q_vec
    for idx, cat in enumerate(centroid_names):
        scores[cat] = float(sims[idx])

    # 2. Explicit citation & statutory domain signals
    art_match = re.search(r"\barticles?\s+(\d+[a-z]?)\b", q_lower)
    sec_match = re.search(r"\bsections?\s+(\d+[a-z]?)\b", q_lower)
    is_ipc_explicit = any(tok in q_lower for tok in ("ipc", "indian penal code", "bns", "bharatiya nyaya sanhita"))
    is_const_explicit = any(tok in q_lower for tok in ("constitution", "constitutional", "fundamental right", "writ", "parliament", "governor", "schedule"))

    if art_match:
        target_cat = _map_constitution_category("", art_match.group(1).upper())
        if target_cat in scores:
            scores[target_cat] += 0.35
    if sec_match:
        target_cat = _map_ipc_category("", sec_match.group(1))
        if target_cat in scores:
            scores[target_cat] += 0.35

    for cat, cfg in CATEGORY_DEFINITIONS.items():
        if cat not in scores:
            continue
        hits = sum(1 for kw in cfg["keywords"] if kw in q_lower)
        if hits:
            scores[cat] += min(0.32, 0.14 * hits)
        if is_ipc_explicit and cfg["domain"] == DOMAIN_IPC:
            scores[cat] += 0.12
        if is_const_explicit and cfg["domain"] == DOMAIN_CONSTITUTION:
            scores[cat] += 0.12

    ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    best_cat, best_score = ranked[0]
    second_score = ranked[1][1] if len(ranked) > 1 else 0.0
    margin = max(0.0, best_score - second_score)
    confidence = min(0.99, max(0.50, 0.65 + margin * 1.5))

    return {
        "domain": CATEGORY_DEFINITIONS[best_cat]["domain"],
        "category": best_cat,
        "confidence": round(confidence, 4),
        "ranked": ranked[:3],
    }


def load_lawbuddy_resources() -> Tuple[FAISS, HuggingFaceEmbeddings, List[str], np.ndarray, Dict[str, Any]]:
    """Load FAISS store, embedding model, category centroids, and catalog stats."""
    embeddings_model = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL_NAME,
        encode_kwargs={"normalize_embeddings": True},
    )
    db = FAISS.load_local(DB_DIR, embeddings_model, allow_dangerous_deserialization=True)
    npz = np.load(CENTROIDS_PATH, allow_pickle=False)
    centroid_names = [str(c) for c in npz["categories"].tolist()]
    centroid_matrix = npz["centroids"]
    with open(CATALOG_PATH, encoding="utf-8") as f:
        catalog = json.load(f)
    return db, embeddings_model, centroid_names, centroid_matrix, catalog


def categorized_retrieve(
    query: str,
    db: FAISS,
    embeddings_model: HuggingFaceEmbeddings,
    centroid_names: List[str],
    centroid_matrix: np.ndarray,
    selected_filter: str = "Auto-Detect (Smart Categorization)",
    k: int = 5,
) -> Dict[str, Any]:
    """Categorize the query and perform structured category-prioritized FAISS retrieval."""
    classification = classify_query(query, embeddings_model, centroid_names, centroid_matrix)

    if selected_filter == "Auto-Detect (Smart Categorization)":
        target_domain = classification["domain"]
        target_category = classification["category"]
        use_strict_filter = True
    elif selected_filter == "All Domains":
        target_domain = None
        target_category = None
        use_strict_filter = False
    elif selected_filter in (DOMAIN_IPC, DOMAIN_CONSTITUTION):
        target_domain = selected_filter
        target_category = None
        use_strict_filter = True
    else:
        target_domain = CATEGORY_DEFINITIONS[selected_filter]["domain"]
        target_category = selected_filter
        use_strict_filter = True

    # Fetch broader candidate pool and re-rank using structured domain/category signals
    raw_results = db.similarity_search_with_score(query, k=40)

    scored: List[Tuple[Document, float, float]] = []
    for doc, l2_dist in raw_results:
        sim = 1.0 / (1.0 + float(l2_dist))
        bonus = 0.0
        if use_strict_filter:
            if target_category and doc.metadata.get("category") == target_category:
                bonus += 0.18
            elif target_domain and doc.metadata.get("domain") == target_domain:
                bonus += 0.09
        scored.append((doc, sim + bonus, sim))

    scored.sort(key=lambda item: item[1], reverse=True)
    top_docs = scored[:k]
    return {
        "classification": classification,
        "target_domain": target_domain or "All Domains",
        "target_category": target_category or "All Categories",
        "results": top_docs,
    }


EVALUATION_BENCHMARK: List[Dict[str, Any]] = [
    {"query": "What is the punishment for murder under Section 302 IPC?", "domain": DOMAIN_IPC, "category": "Offences Against Human Body, Women & Children", "expected_terms": ["302", "murder", "death"]},
    {"query": "Explain culpable homicide not amounting to murder under Section 299 and 300 IPC.", "domain": DOMAIN_IPC, "category": "Offences Against Human Body, Women & Children", "expected_terms": ["299", "culpable homicide"]},
    {"query": "What constitutes theft under Section 378 of the Indian Penal Code?", "domain": DOMAIN_IPC, "category": "Property, Documents, Defamation & Intimidation", "expected_terms": ["378", "theft", "dishonestly"]},
    {"query": "Define cheating and dishonestly inducing delivery of property under Section 415 and 420.", "domain": DOMAIN_IPC, "category": "Property, Documents, Defamation & Intimidation", "expected_terms": ["415", "420", "cheating"]},
    {"query": "What is criminal breach of trust under Section 405 IPC?", "domain": DOMAIN_IPC, "category": "Property, Documents, Defamation & Intimidation", "expected_terms": ["405", "breach of trust", "entrusted"]},
    {"query": "Explain common intention under Section 34 IPC.", "domain": DOMAIN_IPC, "category": "Criminal Principles, Punishments & Exceptions", "expected_terms": ["34", "common intention"]},
    {"query": "What is the defence of unsoundness of mind or insanity under Section 84 IPC?", "domain": DOMAIN_IPC, "category": "Criminal Principles, Punishments & Exceptions", "expected_terms": ["84", "unsoundness of mind"]},
    {"query": "Explain the right of private defence of body and property under Sections 96 to 100.", "domain": DOMAIN_IPC, "category": "Criminal Principles, Punishments & Exceptions", "expected_terms": ["96", "private defence"]},
    {"query": "What is criminal conspiracy under Section 120A and 120B IPC?", "domain": DOMAIN_IPC, "category": "Criminal Principles, Punishments & Exceptions", "expected_terms": ["120a", "conspiracy"]},
    {"query": "Define unlawful assembly under Section 141 IPC.", "domain": DOMAIN_IPC, "category": "Offences Against State, Public Order & Justice", "expected_terms": ["141", "unlawful assembly"]},
    {"query": "What is giving false evidence or perjury under Section 191 IPC?", "domain": DOMAIN_IPC, "category": "Offences Against State, Public Order & Justice", "expected_terms": ["191", "false evidence"]},
    {"query": "Explain rash driving or riding on a public way under Section 279 IPC.", "domain": DOMAIN_IPC, "category": "Offences Against State, Public Order & Justice", "expected_terms": ["279", "public way"]},
    {"query": "What is kidnapping from lawful guardianship under Section 361 IPC?", "domain": DOMAIN_IPC, "category": "Offences Against Human Body, Women & Children", "expected_terms": ["361", "kidnapping"]},
    {"query": "Explain robbery and dacoity under Sections 390 and 391 IPC.", "domain": DOMAIN_IPC, "category": "Property, Documents, Defamation & Intimidation", "expected_terms": ["390", "391", "robbery", "dacoity"]},
    {"query": "What constitutes forgery under Section 463 IPC?", "domain": DOMAIN_IPC, "category": "Property, Documents, Defamation & Intimidation", "expected_terms": ["463", "forgery", "false document"]},
    {"query": "Define defamation and its exceptions under Section 499 IPC.", "domain": DOMAIN_IPC, "category": "Property, Documents, Defamation & Intimidation", "expected_terms": ["499", "defamation"]},
    {"query": "What is criminal intimidation under Section 503 IPC?", "domain": DOMAIN_IPC, "category": "Property, Documents, Defamation & Intimidation", "expected_terms": ["503", "intimidation"]},
    {"query": "What is cruelty by husband or relatives under Section 498A IPC?", "domain": DOMAIN_IPC, "category": "Offences Against Human Body, Women & Children", "expected_terms": ["498a", "cruelty"]},
    {"query": "Explain attempt to murder under Section 307 IPC.", "domain": DOMAIN_IPC, "category": "Offences Against Human Body, Women & Children", "expected_terms": ["307", "attempt to murder"]},
    {"query": "What is dowry death under Section 304B IPC?", "domain": DOMAIN_IPC, "category": "Offences Against Human Body, Women & Children", "expected_terms": ["304b", "dowry"]},
    {"query": "Explain equality before law under Article 14 of the Constitution of India.", "domain": DOMAIN_CONSTITUTION, "category": "Union, Citizenship & Fundamental Rights", "expected_terms": ["14", "equality before law"]},
    {"query": "What freedoms are guaranteed under Article 19 of the Indian Constitution?", "domain": DOMAIN_CONSTITUTION, "category": "Union, Citizenship & Fundamental Rights", "expected_terms": ["19", "freedom of speech"]},
    {"query": "Explain protection of life and personal liberty under Article 21.", "domain": DOMAIN_CONSTITUTION, "category": "Union, Citizenship & Fundamental Rights", "expected_terms": ["21", "personal liberty"]},
    {"query": "What is Article 21A right to education?", "domain": DOMAIN_CONSTITUTION, "category": "Union, Citizenship & Fundamental Rights", "expected_terms": ["21a", "education"]},
    {"query": "Explain constitutional remedies and writs under Article 32.", "domain": DOMAIN_CONSTITUTION, "category": "Union, Citizenship & Fundamental Rights", "expected_terms": ["32", "habeas corpus", "supreme court"]},
    {"query": "What is double jeopardy and protection against self-incrimination under Article 20?", "domain": DOMAIN_CONSTITUTION, "category": "Union, Citizenship & Fundamental Rights", "expected_terms": ["20", "offence"]},
    {"query": "What is Uniform Civil Code under Article 44 of the Directive Principles?", "domain": DOMAIN_CONSTITUTION, "category": "Directive Principles & Fundamental Duties", "expected_terms": ["44", "uniform civil code"]},
    {"query": "List the Fundamental Duties of citizens under Article 51A.", "domain": DOMAIN_CONSTITUTION, "category": "Directive Principles & Fundamental Duties", "expected_terms": ["51a", "fundamental duties"]},
    {"query": "Explain the separation of judiciary from executive under Article 50.", "domain": DOMAIN_CONSTITUTION, "category": "Directive Principles & Fundamental Duties", "expected_terms": ["50", "judiciary"]},
    {"query": "What is the President's power to grant pardons under Article 72?", "domain": DOMAIN_CONSTITUTION, "category": "Union Executive, Parliament & Judiciary", "expected_terms": ["72", "pardon", "president"]},
    {"query": "Explain the power of the President to promulgate Ordinances under Article 123.", "domain": DOMAIN_CONSTITUTION, "category": "Union Executive, Parliament & Judiciary", "expected_terms": ["123", "ordinance"]},
    {"query": "What is Special Leave to Appeal by the Supreme Court under Article 136?", "domain": DOMAIN_CONSTITUTION, "category": "Union Executive, Parliament & Judiciary", "expected_terms": ["136", "special leave"]},
    {"query": "Explain the power of High Courts to issue writs under Article 226.", "domain": DOMAIN_CONSTITUTION, "category": "State Government, High Courts & Local Bodies", "expected_terms": ["226", "high court", "writs"]},
    {"query": "What is the Governor's power to promulgate ordinances under Article 213?", "domain": DOMAIN_CONSTITUTION, "category": "State Government, High Courts & Local Bodies", "expected_terms": ["213", "governor", "ordinance"]},
    {"query": "Explain the distribution of legislative powers and Seventh Schedule under Article 246.", "domain": DOMAIN_CONSTITUTION, "category": "Federal Relations, Finance, Services & Elections", "expected_terms": ["246", "seventh schedule"]},
    {"query": "What is the role of the Finance Commission under Article 280?", "domain": DOMAIN_CONSTITUTION, "category": "Federal Relations, Finance, Services & Elections", "expected_terms": ["280", "finance commission"]},
    {"query": "Explain the Election Commission of India under Article 324.", "domain": DOMAIN_CONSTITUTION, "category": "Federal Relations, Finance, Services & Elections", "expected_terms": ["324", "elections"]},
    {"query": "What protection is given to civil servants under Article 311?", "domain": DOMAIN_CONSTITUTION, "category": "Federal Relations, Finance, Services & Elections", "expected_terms": ["311", "civil"]},
    {"query": "Explain Proclamation of National Emergency under Article 352.", "domain": DOMAIN_CONSTITUTION, "category": "Emergency, Amendments & Constitutional Schedules", "expected_terms": ["352", "emergency"]},
    {"query": "What is President's Rule in States under Article 356?", "domain": DOMAIN_CONSTITUTION, "category": "Emergency, Amendments & Constitutional Schedules", "expected_terms": ["356", "state"]},
    {"query": "How is the Constitution of India amended under Article 368?", "domain": DOMAIN_CONSTITUTION, "category": "Emergency, Amendments & Constitutional Schedules", "expected_terms": ["368", "amendment"]},
    {"query": "What is the right to property under Article 300A?", "domain": DOMAIN_CONSTITUTION, "category": "Federal Relations, Finance, Services & Elections", "expected_terms": ["300a", "property"]},
]


def evaluate_system() -> Dict[str, Any]:
    """Measure domain categorization, category routing, and Top-5 retrieval accuracy."""
    db, embeddings_model, centroid_names, centroid_matrix, catalog = load_lawbuddy_resources()
    domain_hits = 0
    category_hits = 0
    retrieval_hits = 0
    details = []

    for case in EVALUATION_BENCHMARK:
        out = categorized_retrieve(
            case["query"],
            db=db,
            embeddings_model=embeddings_model,
            centroid_names=centroid_names,
            centroid_matrix=centroid_matrix,
            k=5,
        )
        cls = out["classification"]
        domain_ok = cls["domain"] == case["domain"]
        cat_ok = cls["category"] == case["category"]
        combined_text = " ".join(doc.page_content.lower() for doc, _, _ in out["results"])
        ret_ok = any(term.lower() in combined_text for term in case["expected_terms"])

        domain_hits += int(domain_ok)
        category_hits += int(cat_ok)
        retrieval_hits += int(ret_ok)
        details.append(
            {
                "query": case["query"],
                "expected_domain": case["domain"],
                "predicted_domain": cls["domain"],
                "expected_category": case["category"],
                "predicted_category": cls["category"],
                "domain_ok": domain_ok,
                "category_ok": cat_ok,
                "retrieval_ok": ret_ok,
            }
        )

    total = len(EVALUATION_BENCHMARK)
    report = {
        "total_queries": total,
        "total_curated_documents": catalog["total_documents"],
        "domain_accuracy": round(domain_hits / total * 100, 2),
        "category_accuracy": round(category_hits / total * 100, 2),
        "top5_retrieval_accuracy": round(retrieval_hits / total * 100, 2),
        "details": details,
    }
    with open(EVAL_REPORT_PATH, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    return report


PROMPT_TEMPLATE = """You are LawBuddy, a legal research assistant specializing in the Indian Penal Code (IPC / BNS) and Indian Constitutional Law.
Use ONLY the retrieved legal context below to provide a structured, accurate, bullet-point answer. Cite the exact IPC Sections or Constitutional Articles mentioned in the context. If the context does not cover the question, state that clearly without fabricating provisions.

LEGAL DOMAIN & CATEGORY: {category_info}
CONTEXT:
{context}

CHAT HISTORY:
{chat_history}

QUESTION: {question}
ANSWER:"""


def _format_retrieval_only_answer(query: str, retrieval_output: Dict[str, Any]) -> str:
    """Format a structured legal answer directly from retrieved provisions when no LLM API key is used."""
    cls = retrieval_output["classification"]
    lines = [
        f"**Categorized Domain:** `{cls['domain']}` | **Category:** `{cls['category']}` *(Confidence: {cls['confidence']:.0%})*",
        "",
        f"Top retrieved provisions for: *{query}*",
        "",
    ]
    for idx, (doc, _, raw_sim) in enumerate(retrieval_output["results"], start=1):
        meta = doc.metadata
        body = doc.page_content.split("\n", 1)[1] if "\n" in doc.page_content else doc.page_content
        snippet = body[:550].strip().replace("\n", " ")
        if len(body) > 550:
            snippet += "..."
        lines.append(
            f"{idx}. **{meta.get('citation', 'Provision')}** *({meta.get('act', '')} — {meta.get('category', '')}, similarity: {raw_sim:.2f})*\n"
            f"   > {snippet}"
        )
    return "\n".join(lines)


def _generate_llm_answer(
    provider: str,
    model_name: str,
    api_key: str,
    base_url: str,
    query: str,
    retrieval_output: Dict[str, Any],
    chat_history: List[Dict[str, str]],
) -> str:
    """Generate a synthesized legal explanation using the selected LLM backend."""
    cls = retrieval_output["classification"]
    category_info = f"{cls['domain']} -> {cls['category']} (confidence: {cls['confidence']:.0%})"
    context_text = "\n\n---\n\n".join(
        f"[{doc.metadata.get('citation', '')} | {doc.metadata.get('act', '')}]\n{doc.page_content}"
        for doc, _, _ in retrieval_output["results"]
    )
    history_text = "\n".join(f"{m['role'].upper()}: {m['content'][:400]}" for m in chat_history[-4:])

    prompt = PromptTemplate(
        template=PROMPT_TEMPLATE,
        input_variables=["category_info", "context", "chat_history", "question"],
    ).format(
        category_info=category_info,
        context=context_text,
        chat_history=history_text or "None",
        question=query,
    )

    if provider == "Together AI":
        from langchain_together import Together

        llm = Together(model=model_name, temperature=0.3, max_tokens=1024, together_api_key=api_key)
        response = llm.invoke(prompt)
        return str(response).strip()

    from langchain_openai import ChatOpenAI

    kwargs: Dict[str, Any] = {
        "model": model_name,
        "temperature": 0.3,
        "max_tokens": 1024,
        "api_key": api_key or "not-needed",
    }
    if base_url.strip():
        kwargs["base_url"] = base_url.strip()
    llm = ChatOpenAI(**kwargs)
    msg = llm.invoke(prompt)
    return getattr(msg, "content", str(msg)).strip()


def _resolve_backend_llm() -> Tuple[str, str, str, str]:
    """Resolve LLM provider silently from environment variables without exposing keys in the UI."""
    groq_key = os.getenv("GROQ_API_KEY", "").strip()
    if groq_key:
        return ("OpenAI-Compatible", "openai/gpt-oss-120b", groq_key, "https://api.groq.com/openai/v1")

    together_key = os.getenv("TOGETHER_API_KEY", "").strip()
    if together_key:
        return ("Together AI", "mistralai/Mixtral-8x22B-Instruct-v0.1", together_key, "")

    openai_key = os.getenv("OPENAI_API_KEY", "").strip()
    if openai_key:
        return ("OpenAI-Compatible", "gpt-4o-mini", openai_key, "")

    return ("Retrieval-Only", "", "", "")


QUICK_TOPIC_PROMPTS: List[Tuple[str, str]] = [
    ("🚨 Harassment & Women's Safety", "What are the IPC provisions and punishments for harassment, outraging modesty of a woman (Section 354), and cruelty (Section 498A)?"),
    ("🏠 Property, Trespass & Rental Disputes", "Explain criminal trespass (Section 441 IPC), house-trespass, and constitutional protection of property under Article 300A."),
    ("🎓 School & Right to Education", "Explain the Right to Education under Article 21A of the Constitution of India and duties regarding child education."),
    ("💰 Theft, Robbery & Cheating", "Explain theft (Section 378 IPC), robbery (Section 390 IPC), and cheating (Section 420 IPC) with punishments."),
    ("⚖️ Sexual Offences & Rape Laws", "What are the legal provisions and punishments for rape and sexual assault under Sections 375 and 376 IPC / BNS?"),
    ("🛡️ Fundamental Rights & Writs", "Explain Articles 14, 19, 21, and writ remedies under Articles 32 and 226 of the Constitution of India."),
    ("🗣️ Defamation & Intimidation", "Define defamation (Section 499 IPC) and criminal intimidation (Section 503 IPC) along with exceptions."),
    ("🔍 Murder & Culpable Homicide", "Explain the distinction between culpable homicide (Section 299) and murder (Section 300 & 302 IPC)."),
]


def _get_banner_base64() -> str:
    """Return base64-encoded PNG data URI for translucent background blending."""
    if not os.path.exists(BANNER_PATH):
        return ""
    with open(BANNER_PATH, "rb") as f:
        return base64.b64encode(f.read()).decode("ascii")


def run_streamlit_app() -> None:
    """Launch the LawBuddy Streamlit web application."""
    import streamlit as st

    st.set_page_config(page_title="LawBuddy", page_icon="⚖️", layout="centered")

    banner_b64 = _get_banner_base64()

    st.markdown(
        """
        <style>
            #MainMenu {visibility: hidden;}
            footer {visibility: hidden;}
            .stApp {
                background: radial-gradient(circle at 50% 28%, #162a3d 0%, #0e1721 55%, #091018 100%);
            }
            .block-container {
                min-height: 78vh;
            }
            .lawbuddy-sticky-watermark {
                position: sticky;
                top: 38vh;
                height: 0;
                overflow: visible;
                z-index: 0;
                pointer-events: none;
                text-align: center;
                user-select: none;
            }
            .lawbuddy-watermark-inner {
                display: inline-block;
                padding: 1.2rem 2.2rem;
                background: radial-gradient(ellipse at center, rgba(75, 163, 255, 0.08) 0%, rgba(14, 23, 33, 0) 72%);
            }
            .lawbuddy-watermark-title {
                font-size: 4.1rem;
                font-weight: 800;
                letter-spacing: -0.02em;
                margin: 0;
                line-height: 1.05;
                color: rgba(215, 233, 255, 0.15);
                text-shadow: 0 0 28px rgba(75, 163, 255, 0.12);
            }
            .lawbuddy-watermark-sub {
                font-size: 0.92rem;
                font-weight: 500;
                letter-spacing: 0.14em;
                text-transform: uppercase;
                color: rgba(158, 203, 255, 0.14);
                margin-top: 0.35rem;
            }
            .sidebar-banner-wrap {
                margin-bottom: 0.75rem;
                border-radius: 12px;
                overflow: hidden;
                border: 1px solid rgba(75, 163, 255, 0.22);
                box-shadow: 0 4px 16px rgba(0, 0, 0, 0.28);
            }
            .sidebar-banner-wrap img {
                width: 100%;
                display: block;
                opacity: 0.92;
            }
            [data-testid="stSidebar"] {
                background: linear-gradient(180deg, rgba(16, 29, 43, 0.96) 0%, rgba(11, 20, 30, 0.98) 100%);
                border-right: 1px solid rgba(75, 163, 255, 0.16);
            }
            [data-testid="stSidebar"] .stButton > button {
                width: 100%;
                text-align: left;
                justify-content: flex-start;
                background: rgba(20, 36, 51, 0.65);
                border: 1px solid rgba(75, 163, 255, 0.22);
                border-radius: 10px;
                color: #e6eef8;
                padding: 0.45rem 0.75rem;
                font-size: 0.86rem;
                transition: all 0.2s ease;
            }
            [data-testid="stSidebar"] .stButton > button:hover {
                border-color: #4ba3ff;
                background: rgba(75, 163, 255, 0.16);
                transform: translateX(2px);
            }
            [data-testid="stChatMessage"] {
                position: relative;
                z-index: 2;
                background: rgba(17, 31, 46, 0.84);
                backdrop-filter: blur(8px);
                border: 1px solid rgba(75, 163, 255, 0.30);
                box-shadow: 0 6px 24px rgba(0, 0, 0, 0.36);
                border-radius: 14px;
                padding: 0.85rem 1rem;
                margin-bottom: 0.7rem;
            }
            [data-testid="stExpander"], .stButton, .stAlert {
                position: relative;
                z-index: 2;
            }
            .lawbuddy-pill {
                position: relative;
                z-index: 2;
                display: inline-block;
                padding: 0.26rem 0.85rem;
                margin: 0 auto 1rem auto;
                border-radius: 999px;
                font-size: 0.80rem;
                color: #9ecbff;
                background: rgba(20, 36, 51, 0.72);
                border: 1px solid rgba(75, 163, 255, 0.28);
                backdrop-filter: blur(6px);
            }
        </style>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        """
        <div class="lawbuddy-sticky-watermark">
            <div class="lawbuddy-watermark-inner">
                <div class="lawbuddy-watermark-title">⚖️ LawBuddy</div>
                <div class="lawbuddy-watermark-sub">AI Legal Guidance &amp; Research Assistant</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if not (os.path.exists(DB_DIR) and os.path.exists(CATALOG_PATH) and os.path.exists(CENTROIDS_PATH)):
        st.warning("LawBuddy structured knowledge base (`lawbuddy_db`) has not been built yet.")
        if st.button("Build LawBuddy Legal Database Now"):
            with st.spinner("Curating IPC, BNS, and Constitutional Law documents and building FAISS index..."):
                summary = build_knowledge_base()
            st.success(f"Built database with {summary['total_documents']} curated legal documents!")
            st.rerun()
        st.stop()

    @st.cache_resource
    def _cached_resources():
        return load_lawbuddy_resources()

    db, embeddings_model, centroid_names, centroid_matrix, catalog = _cached_resources()

    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "pending_query" not in st.session_state:
        st.session_state.pending_query = ""

    st.markdown(
        f'<div style="text-align:center;"><span class="lawbuddy-pill">'
        f'⚖️ {catalog["total_documents"]:,} Curated Provisions • IPC & Constitutional Law'
        f'</span></div>',
        unsafe_allow_html=True,
    )

    with st.sidebar:
        if banner_b64:
            st.markdown(
                f'<div class="sidebar-banner-wrap"><img src="data:image/png;base64,{banner_b64}" alt="LawBuddy"/></div>',
                unsafe_allow_html=True,
            )
        st.subheader("📂 Category Routing")
        filter_options = [
            "Auto-Detect (Smart Categorization)",
            "All Domains",
            DOMAIN_IPC,
            DOMAIN_CONSTITUTION,
        ] + list(CATEGORY_DEFINITIONS.keys())
        selected_filter = st.selectbox(
            "Filter Legal Domain / Category",
            filter_options,
            index=0,
            label_visibility="collapsed",
        )

        st.divider()
        st.subheader("⚡ Key Legal Topics")
        for label, sample_prompt in QUICK_TOPIC_PROMPTS:
            if st.button(label, key=f"topic_{label}"):
                st.session_state.pending_query = sample_prompt

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    if st.session_state.messages:
        if st.button("🗑️ Reset Chat"):
            st.session_state.messages = []
            st.rerun()

    chat_input_prompt = st.chat_input("Ask LawBuddy about the IPC, BNS 2023, or Constitution of India...")
    input_prompt = chat_input_prompt or st.session_state.pending_query
    if st.session_state.pending_query:
        st.session_state.pending_query = ""

    if input_prompt:
        with st.chat_message("user"):
            st.markdown(input_prompt)
        st.session_state.messages.append({"role": "user", "content": input_prompt})

        provider, model_name, api_key, base_url = _resolve_backend_llm()

        with st.chat_message("assistant"):
            with st.spinner("Categorizing & retrieving legal provisions..."):
                retrieval_out = categorized_retrieve(
                    input_prompt,
                    db=db,
                    embeddings_model=embeddings_model,
                    centroid_names=centroid_names,
                    centroid_matrix=centroid_matrix,
                    selected_filter=selected_filter,
                    k=5,
                )
                cls = retrieval_out["classification"]
                st.caption(
                    f"Category: **{cls['domain']} → {cls['category']}** "
                    f"(Confidence: {cls['confidence']:.0%})"
                )

                if provider == "Retrieval-Only":
                    answer = _format_retrieval_only_answer(input_prompt, retrieval_out)
                else:
                    try:
                        answer = _generate_llm_answer(
                            provider=provider,
                            model_name=model_name,
                            api_key=api_key,
                            base_url=base_url,
                            query=input_prompt,
                            retrieval_output=retrieval_out,
                            chat_history=st.session_state.messages[:-1],
                        )
                    except Exception:
                        answer = _format_retrieval_only_answer(input_prompt, retrieval_out)

                disclaimer = "⚠️ **_Legal Research Note: Verify primary statutory text before relying on any interpretation._**\n\n"
                placeholder = st.empty()
                streamed = disclaimer
                for idx in range(0, len(answer), 24):
                    streamed += answer[idx : idx + 24]
                    time.sleep(0.01)
                    placeholder.markdown(streamed + " |")
                placeholder.markdown(streamed)

                with st.expander("📚 Retrieved Legal Citations & Excerpts"):
                    for doc, _, raw_sim in retrieval_out["results"]:
                        m = doc.metadata
                        st.markdown(
                            f"**{m.get('citation', 'Provision')}** — *{m.get('act', '')}* "
                            f"(`{m.get('category', '')}`, similarity: `{raw_sim:.3f}`)"
                        )
                        st.text(doc.page_content[:900])

        st.session_state.messages.append({"role": "assistant", "content": disclaimer + answer})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="LawBuddy: Single-file Legal AI Assistant")
    parser.add_argument("--ingest", action="store_true", help="Curate datasets and build the FAISS + category index")
    parser.add_argument("--evaluate", action="store_true", help="Run the categorization and retrieval evaluation suite")
    args, unknown = parser.parse_known_args()

    if args.ingest:
        summary = build_knowledge_base()
        print(json.dumps(summary, indent=2))
    elif args.evaluate:
        report = evaluate_system()
        print(
            json.dumps(
                {k: v for k, v in report.items() if k != "details"},
                indent=2,
            )
        )
    else:
        run_streamlit_app()
