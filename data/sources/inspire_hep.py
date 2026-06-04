"""
inspire_hep.py — Fetch paper records from the INSPIRE-HEP REST API
(https://inspirehep.net/api/) and generate Q&A pairs from summaries.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import aiohttp
from tqdm.asyncio import tqdm_asyncio

logger = logging.getLogger(__name__)

INSPIRE_API_BASE = "https://inspirehep.net/api"
FIELDS = "id,titles,abstracts,keywords,publication_info,inspire_categories,citation_count"
PAGE_SIZE = 25
RETRY_DELAYS = [5, 15, 30]


def _infer_topic(record: Dict[str, Any]) -> str:
    """Infer HEP topic from INSPIRE record categories."""
    cats = [c.get("term", "").lower() for c in record.get("inspire_categories", [])]
    kw = " ".join(k.get("value", "") for k in record.get("keywords", [])).lower()

    if any("detector" in c or "instruments" in c for c in cats):
        return "detectors"
    if any("phenomenology" in c or "theory" in c for c in cats):
        return "theory"
    if any("experiment" in c or "collider" in c for c in cats):
        return "experimental_methods"
    if "mass" in kw or "momentum" in kw or "cross section" in kw:
        return "kinematics"
    if any(p in kw for p in ["quark", "lepton", "boson", "neutrino", "meson"]):
        return "particles"
    return "theory"


def _extract_qa_from_record(record: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Extract a single Q&A pair from an INSPIRE record.

    Args:
        record: INSPIRE-HEP API record dict.

    Returns:
        Q&A example dict or None if record is insufficient.
    """
    metadata = record.get("metadata", {})
    titles = metadata.get("titles", [])
    abstracts = metadata.get("abstracts", [])

    if not titles or not abstracts:
        return None

    title = titles[0].get("title", "").strip()
    abstract = abstracts[0].get("value", "").replace("\n", " ").strip()

    if len(title) < 10 or len(abstract) < 50:
        return None

    cite_count = metadata.get("citation_count", 0)
    keywords = [k.get("value", "") for k in metadata.get("keywords", [])][:5]
    kw_str = ", ".join(keywords) if keywords else "particle physics"

    question = (
        f"Explain the physics content and significance of this high-energy physics paper:\n"
        f"Title: {title}\n"
        f"Keywords: {kw_str}"
    )
    answer = abstract

    uid = hashlib.md5(f"inspire_{record.get('id', '')}{title}".encode()).hexdigest()[:12]

    return {
        "id": uid,
        "question": question,
        "answer": answer,
        "source": "inspire_hep",
        "topic": _infer_topic(metadata),
        "inspire_id": record.get("id"),
        "citation_count": cite_count,
    }


async def _fetch_page(
    session: aiohttp.ClientSession,
    url: str,
    params: Dict[str, Any],
) -> Dict[str, Any]:
    """Fetch a single page from the INSPIRE API with retry logic.

    Args:
        session: aiohttp session.
        url: API endpoint URL.
        params: Query parameters.

    Returns:
        JSON response dict.

    Raises:
        aiohttp.ClientError: If all retries fail.
    """
    for attempt, delay in enumerate(RETRY_DELAYS + [None]):
        try:
            async with session.get(url, params=params, timeout=aiohttp.ClientTimeout(total=30)) as resp:
                if resp.status == 429:
                    wait = int(resp.headers.get("Retry-After", 30))
                    logger.warning("INSPIRE rate limited; waiting %ds...", wait)
                    await asyncio.sleep(wait)
                    continue
                resp.raise_for_status()
                return await resp.json()
        except (aiohttp.ClientError, asyncio.TimeoutError) as e:
            if delay is None:
                raise
            logger.debug("INSPIRE request failed (attempt %d): %s. Retrying in %ds...", attempt + 1, e, delay)
            await asyncio.sleep(delay)
    raise RuntimeError("INSPIRE API unreachable after all retries")


class InspireHEPSource:
    """Fetches paper records from INSPIRE-HEP and generates Q&A pairs.

    Args:
        cache_dir: Directory to cache raw records.
        target_records: Number of records to fetch.
    """

    def __init__(self, cache_dir: Path, target_records: int = 15000) -> None:
        self.cache_dir = Path(cache_dir)
        self.target_records = target_records
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    async def fetch(self) -> List[Dict[str, Any]]:
        """Fetch INSPIRE records and generate Q&A pairs.

        Returns:
            List of Q&A example dicts.
        """
        cache_path = self.cache_dir / "inspire_examples.jsonl"

        if cache_path.exists():
            logger.info("INSPIRE: loading from cache %s", cache_path)
            examples = []
            with open(cache_path) as f:
                for line in f:
                    examples.append(json.loads(line))
            logger.info("INSPIRE: %d examples loaded from cache.", len(examples))
            return examples

        logger.info("INSPIRE: fetching up to %d records...", self.target_records)
        examples: List[Dict] = []

        # Query for different physics topics to get diversity
        queries = [
            "find t LHC and tc hep-ex",
            "find tc hep-ph and date > 2018",
            "find k detector and tc hep-ex",
            "find k Higgs boson",
            "find k dark matter and tc hep-ph",
            "find k QCD and tc hep-ph",
            "find k neutrino and date > 2015",
        ]
        per_query = max(self.target_records // len(queries), 100)

        headers = {
            "Accept": "application/json",
            "User-Agent": "hep-agent-mi300x/1.0 (research; contact: research@example.com)",
        }

        async with aiohttp.ClientSession(headers=headers) as session:
            for query in queries:
                if len(examples) >= self.target_records:
                    break
                logger.info("  INSPIRE query: %s", query)
                page = 1
                fetched_this_query = 0

                while fetched_this_query < per_query:
                    params = {
                        "q": query,
                        "fields": FIELDS,
                        "sort": "mostcited",
                        "size": PAGE_SIZE,
                        "page": page,
                    }
                    try:
                        data = await _fetch_page(
                            session, f"{INSPIRE_API_BASE}/literature", params
                        )
                    except Exception as e:
                        logger.error("  INSPIRE page %d failed: %s", page, e)
                        break

                    hits = data.get("hits", {}).get("hits", [])
                    if not hits:
                        break

                    for record in hits:
                        qa = _extract_qa_from_record(record)
                        if qa:
                            examples.append(qa)
                            fetched_this_query += 1

                    page += 1
                    await asyncio.sleep(0.5)  # Polite delay

        # Cache results
        with open(cache_path, "w") as f:
            for ex in examples:
                f.write(json.dumps(ex, ensure_ascii=False) + "\n")

        logger.info("INSPIRE: %d Q&A pairs generated and cached.", len(examples))
        return examples
