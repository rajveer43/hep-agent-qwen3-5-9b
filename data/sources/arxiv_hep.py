"""
arxiv_hep.py — Fetch hep-ph and hep-ex papers from the arXiv API
and generate Q&A pairs from abstracts.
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
import arxiv
from tqdm import tqdm

logger = logging.getLogger(__name__)

CATEGORIES = ["hep-ph", "hep-ex", "hep-th", "hep-lat"]

QA_TEMPLATES = [
    (
        "What is the main finding of this paper on {title}?",
        "{abstract}",
    ),
    (
        "Summarize the physics methodology described in: {title}",
        "The paper describes: {abstract}",
    ),
    (
        "What experimental or theoretical contribution does this paper make to high energy physics?\nPaper: {title}",
        "{abstract}",
    ),
    (
        "What are the key physics results and conclusions in this study?\nTitle: {title}",
        "Based on the abstract: {abstract}",
    ),
]


def _infer_topic(abstract: str, title: str) -> str:
    """Infer HEP topic category from abstract and title."""
    text = (abstract + " " + title).lower()
    if any(w in text for w in ["detector", "calorimeter", "tracker", "silicon", "readout"]):
        return "detectors"
    if any(w in text for w in ["quark", "lepton", "boson", "higgs", "neutrino", "meson", "baryon"]):
        return "particles"
    if any(w in text for w in ["cross section", "invariant mass", "transverse momentum", "rapidity"]):
        return "kinematics"
    if any(w in text for w in ["quantum field", "qcd", "perturbation", "feynman", "amplitude"]):
        return "theory"
    if any(w in text for w in ["measurement", "search", "analysis", "cms", "atlas", "lhc"]):
        return "experimental_methods"
    return "theory"


def _build_qa_pairs(
    result: arxiv.Result,
    template_idx: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """Generate Q&A pairs from an arXiv result.

    Args:
        result: arXiv API result object.
        template_idx: If specified, use only this template index. Otherwise use all.

    Returns:
        List of Q&A dicts.
    """
    abstract = result.summary.replace("\n", " ").strip()
    title = result.title.strip()

    if len(abstract) < 50 or len(title) < 5:
        return []

    pairs = []
    templates = [QA_TEMPLATES[template_idx]] if template_idx is not None else QA_TEMPLATES

    for q_tmpl, a_tmpl in templates[:2]:  # Use 2 templates per paper to avoid repetition
        question = q_tmpl.format(title=title, abstract=abstract)
        answer = a_tmpl.format(title=title, abstract=abstract)
        uid = hashlib.md5(f"{result.entry_id}{question}".encode()).hexdigest()[:12]
        pairs.append(
            {
                "id": uid,
                "question": question,
                "answer": answer,
                "source": "arxiv",
                "topic": _infer_topic(abstract, title),
                "arxiv_id": result.entry_id,
                "categories": result.categories,
                "published": str(result.published.date()) if result.published else None,
            }
        )
    return pairs


class ArxivHEPSource:
    """Fetches HEP papers from arXiv and generates Q&A pairs.

    Args:
        cache_dir: Directory to cache raw paper data.
        target_papers: Number of papers to fetch across all HEP categories.
    """

    def __init__(self, cache_dir: Path, target_papers: int = 10000) -> None:
        self.cache_dir = Path(cache_dir)
        self.target_papers = target_papers
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    async def fetch(self) -> List[Dict[str, Any]]:
        """Fetch papers and generate Q&A pairs.

        Returns:
            List of Q&A example dicts.
        """
        cache_path = self.cache_dir / "arxiv_papers.jsonl"

        if cache_path.exists():
            logger.info("ArXiv: loading from cache %s", cache_path)
            examples = []
            with open(cache_path) as f:
                for line in f:
                    examples.append(json.loads(line))
            logger.info("ArXiv: %d examples loaded from cache.", len(examples))
            return examples

        logger.info("ArXiv: fetching ~%d papers across categories: %s", self.target_papers, CATEGORIES)

        per_category = max(self.target_papers // len(CATEGORIES), 100)
        all_examples: List[Dict] = []

        for category in CATEGORIES:
            logger.info("  Fetching arXiv category: %s (max %d papers)...", category, per_category)
            await asyncio.sleep(1)  # Rate limiting

            try:
                papers = await asyncio.get_event_loop().run_in_executor(
                    None,
                    lambda cat=category: list(
                        arxiv.Client(
                            page_size=100,
                            delay_seconds=3,
                            num_retries=5,
                        ).results(
                            arxiv.Search(
                                query=f"cat:{cat}",
                                max_results=per_category,
                                sort_by=arxiv.SortCriterion.Relevance,
                            )
                        )
                    ),
                )
            except Exception as e:
                logger.error("  arXiv category %s failed: %s", category, e)
                continue

            category_examples = []
            for paper in tqdm(papers, desc=f"arXiv {category}", leave=False):
                pairs = _build_qa_pairs(paper)
                category_examples.extend(pairs)

            logger.info("  arXiv %s: %d examples", category, len(category_examples))
            all_examples.extend(category_examples)

        # Cache raw results
        with open(cache_path, "w") as f:
            for ex in all_examples:
                f.write(json.dumps(ex, ensure_ascii=False) + "\n")

        logger.info("ArXiv: total %d Q&A pairs generated and cached.", len(all_examples))
        return all_examples
