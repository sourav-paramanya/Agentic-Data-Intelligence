"""Flexible loader for optional app/knowledge_db (schema.json, glossary.json, entities.json)."""

import json
from functools import lru_cache
from pathlib import Path
from typing import Any

from app.core.logging import get_logger

logger = get_logger(__name__)


class KnowledgeDB:
    """Loads optional domain schema, glossary, and entity mappings from disk."""

    def __init__(self, knowledge_dir: str | Path) -> None:
        self._dir = Path(knowledge_dir)
        self.domains: dict[str, list[str]] = {}
        self.tables: dict[str, dict[str, Any]] = {}
        self.glossary_terms: list[dict[str, Any]] = []
        self.entities: dict[str, list[dict[str, Any]]] = {}
        self._loaded = False
        self._load()

    def _read_json(self, filename: str) -> Any:
        path = self._dir / filename
        if not path.is_file():
            return None
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception as exc:
            logger.warning("knowledge_db_load_failed", file=str(path), error=str(exc))
            return None

    def _load(self) -> None:
        if not self._dir.is_dir():
            return

        schema_data = self._read_json("schema.json")
        if isinstance(schema_data, dict):
            self.domains = schema_data.get("domains") or {}
            self.tables = schema_data.get("tables") or {}
            self._loaded = True

        glossary_data = self._read_json("glossary.json")
        if isinstance(glossary_data, dict):
            self.glossary_terms = glossary_data.get("terms") or []
            self._loaded = True

        entities_data = self._read_json("entities.json")
        if isinstance(entities_data, dict):
            self.entities = {
                k: v for k, v in entities_data.items() if isinstance(v, list)
            }
            self._loaded = True

        if self._loaded:
            logger.info(
                "knowledge_db_loaded",
                domains=len(self.domains),
                tables=len(self.tables),
                glossary_terms=len(self.glossary_terms),
                entity_groups=len(self.entities),
            )

    @property
    def is_available(self) -> bool:
        return self._loaded

    def get_domains_summary(self) -> str:
        if not self.domains:
            return ""
        lines = [f"- {dom}: {', '.join(tbls)}" for dom, tbls in self.domains.items()]
        return "\n".join(lines)

    def get_table_description(self, table_name: str) -> str | None:
        meta = self.tables.get(table_name)
        if not meta:
            return None
        domain = meta.get("domain", "")
        grain = meta.get("grain", "")
        desc = meta.get("description", "")
        prefix = f"[{domain}" + (f" | {grain}] " if grain else "] ") if domain else ""
        return f"{prefix}{desc}".strip()

    def get_table_knowledge(self, table_name: str) -> dict[str, Any] | None:
        return self.tables.get(table_name)

    def match_query_context(self, query: str, max_glossary: int = 4, max_entities: int = 8) -> str:
        """Return compact glossary definitions and entity IDs relevant to `query`."""
        if not self._loaded or not query.strip():
            return ""

        q_lower = query.lower()
        sections: list[str] = []

        if self.domains:
            sections.append("Database Domains:\n" + self.get_domains_summary())

        matched_terms: list[str] = []
        for term in self.glossary_terms:
            aliases = [str(a).lower() for a in (term.get("aliases") or [])]
            names = [str(term.get("name_en", "")).lower(), str(term.get("name_bn", "")).lower()]
            candidates = [c for c in (*aliases, *names) if len(c) >= 2]
            if any(c in q_lower for c in candidates):
                matched_terms.append(f"- {term.get('name_en')}: {term.get('en', '')}")
                if len(matched_terms) >= max_glossary:
                    break

        if matched_terms:
            sections.append("Relevant Glossary:\n" + "\n".join(matched_terms))

        matched_entities: list[str] = []
        for entity_type, items in self.entities.items():
            for item in items:
                aliases = [str(a).lower() for a in (item.get("aliases") or [])]
                names = [str(item.get("name", "")).lower(), str(item.get("name_bn", "")).lower()]
                candidates = [c for c in (*aliases, *names) if len(c) >= 2]
                if any(c in q_lower for c in candidates):
                    extra = {
                        k: v
                        for k, v in item.items()
                        if k not in ("aliases", "name_bn") and v is not None
                    }
                    matched_entities.append(f"- {entity_type}: {json.dumps(extra)}")
                    if len(matched_entities) >= max_entities:
                        break
            if len(matched_entities) >= max_entities:
                break

        if matched_entities:
            sections.append("Matched Entity IDs:\n" + "\n".join(matched_entities))

        return "\n\n".join(sections)


@lru_cache(maxsize=4)
def get_knowledge_db(knowledge_dir: str = "./app/knowledge_db") -> KnowledgeDB:
    """Return cached KnowledgeDB instance for the configured directory."""
    return KnowledgeDB(knowledge_dir)
