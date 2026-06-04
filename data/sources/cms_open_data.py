"""
cms_open_data.py — Generate Q&A from CMS Open Data portal metadata.
Fetches dataset records from http://opendata.cern.ch/ CERN Open Data API.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

import aiohttp

logger = logging.getLogger(__name__)

CERN_API_BASE = "https://opendata.cern.ch/api/records"
CMS_QUERY_PARAMS = {
    "experiment": "CMS",
    "type": "Dataset",
    "size": 100,
}

# Curated analysis Q&A for common CMS Open Data topics
CMS_ANALYSIS_QA = [
    {
        "question": "How does the CMS detector measure jet energy in proton-proton collisions?",
        "answer": (
            "The CMS (Compact Muon Solenoid) detector measures jet energy through a "
            "combination of sub-detector systems. The Electromagnetic Calorimeter (ECAL) "
            "measures electron and photon energies using lead tungstate (PbWO₄) crystals. "
            "The Hadron Calorimeter (HCAL) uses brass/scintillator sampling layers to measure "
            "hadronic shower energies. The Particle Flow (PF) algorithm combines information "
            "from the tracker, ECAL, HCAL, and muon systems to reconstruct individual particles "
            "and form jets using the anti-kT clustering algorithm with a cone size R=0.4 or 0.8. "
            "Jet energy corrections (JEC) are applied in layers: L1 pileup correction, L2 relative "
            "η correction, and L3 absolute pT correction. The energy resolution for QCD jets scales "
            "as σ(E)/E ≈ a/√E ⊕ b/E ⊕ c, where typical values are a≈1, b≈0, c≈0.05."
        ),
        "topic": "detectors",
        "source": "cms_open_data",
    },
    {
        "question": (
            "What is the CMS Open Data Run 2 dataset structure and how would you access "
            "electron candidates from a MiniAOD file?"
        ),
        "answer": (
            "CMS Run 2 data is stored in MiniAOD (Reduced Analysis Object Data) format, a "
            "compact ROOT-based format introduced in Run 2 (2015+). A typical MiniAOD file contains:\n\n"
            "- slimmedElectrons: pat::Electron collection with kinematics, ID variables, and isolation\n"
            "- slimmedMuons: pat::Muon collection\n"
            "- slimmedJets/slimmedJetsAK8: jet collections (AK4, AK8 algorithms)\n"
            "- slimmedMETs: missing transverse energy\n"
            "- offlinePrimaryVertices: reconstructed vertices\n\n"
            "To access electrons in CMSSW (C++):\n"
            "```cpp\n"
            "edm::Handle<pat::ElectronCollection> electrons;\n"
            "iEvent.getByToken(electronToken_, electrons);\n"
            "for (const auto& el : *electrons) {\n"
            "    if (el.pt() > 25.0 && fabs(el.eta()) < 2.5)\n"
            "        std::cout << 'pT=' << el.pt() << ' eta=' << el.eta() << std::endl;\n"
            "}\n"
            "```\n"
            "In Python (via coffea/uproot): use `events.Electron.pt`, `events.Electron.eta` "
            "from NanoAOD format which is more Python-friendly."
        ),
        "topic": "experimental_methods",
        "source": "cms_open_data",
    },
    {
        "question": "Describe the CMS trigger system and how collision events are selected for analysis.",
        "answer": (
            "The CMS trigger system selects 1 in ~40 million LHC bunch crossings (@ 40 MHz) for "
            "permanent storage, using a two-level architecture:\n\n"
            "**Level-1 (L1) Trigger (hardware, ~4 μs latency):**\n"
            "- Implemented in custom FPGAs and ASICs\n"
            "- Processes coarse-granularity calorimeter and muon system data\n"
            "- Reduces rate from 40 MHz → 100 kHz\n"
            "- Uses regional calorimeter trigger (RCT/GCT) and global muon trigger (GMT)\n\n"
            "**High-Level Trigger (HLT, software, ~150 ms latency):**\n"
            "- Runs on ~30,000 CPU cores in online computing farm\n"
            "- Reconstructs partial or full events using CMSSW algorithms\n"
            "- Reduces rate from 100 kHz → ~1 kHz for storage\n"
            "- ~500 trigger paths covering: isolated high-pT muons, electrons/photons,\n"
            "  jets, missing ET, and exotic combinations\n\n"
            "Examples: HLT_IsoMu24 (isolated muon, pT>24 GeV), HLT_Ele32_WPTight_Gsf "
            "(tight electron, pT>32 GeV). Trigger efficiency corrections are applied as "
            "scale factors derived from Z→ℓℓ and W→ℓν tag-and-probe studies."
        ),
        "topic": "detectors",
        "source": "cms_open_data",
    },
    {
        "question": (
            "How is pileup reweighting performed in CMS data analysis and why is it necessary?"
        ),
        "answer": (
            "Pileup (PU) refers to additional proton-proton interactions in the same LHC bunch "
            "crossing as the hard-scatter event. At Run 2 (√s=13 TeV), typical PU ranged from "
            "20–50 interactions per crossing.\n\n"
            "**Why it matters:** Monte Carlo (MC) simulation must match the observed PU "
            "distribution in data, or physics observables will be biased.\n\n"
            "**The reweighting procedure:**\n"
            "1. Measure the true PU distribution in data using the instantaneous luminosity and "
            "   total inelastic pp cross-section (σ_inel ≈ 69.2 mb)\n"
            "2. MC is generated with a target PU distribution (often flat or Poisson-like)\n"
            "3. Compute per-event weights: w = f_data(nPU) / f_MC(nPU)\n"
            "4. Apply weights to MC when filling histograms\n\n"
            "In CMSSW, the pileup.root file from the Luminosity POG provides the data PU profile. "
            "The `addPileupInfo` collection stores MC truth PU: `events.Pileup.nTrueInt`.\n\n"
            "Typical uncertainty: ±4.6% on σ_inel → evaluate systematic by shifting PU profile "
            "up/down by 1σ."
        ),
        "topic": "experimental_methods",
        "source": "cms_open_data",
    },
    {
        "question": (
            "What is the CMS silicon strip tracker and what measurements does it provide?"
        ),
        "answer": (
            "The CMS Silicon Strip Tracker (SST) is the world's largest silicon detector, "
            "surrounding the pixel detector at radii 20–110 cm from the beam axis. It consists of:\n\n"
            "- **Tracker Inner Barrel (TIB):** 4 layers, r=20–55 cm, single-sided 320 μm thick strips\n"
            "- **Tracker Outer Barrel (TOB):** 6 layers, r=55–110 cm, 500 μm thick strips\n"
            "- **Tracker Inner Disk (TID):** 3 disks per endcap\n"
            "- **Tracker Endcap (TEC):** 9 disks per endcap, |z|=120–280 cm\n\n"
            "Total: ~9.3 million silicon strips, ~200 m² of active silicon area.\n\n"
            "**Key measurements:**\n"
            "- Charged particle track reconstruction with pT resolution: σ(pT)/pT ≈ 1.5% for "
            "pT=100 GeV muons in |η|<1.6\n"
            "- Impact parameter resolution: ~15 μm transverse (with pixel detector)\n"
            "- Hit position resolution: ~15-53 μm depending on layer\n"
            "- Enables b-tagging via secondary vertex reconstruction (displaced tracks)\n"
            "- Provides dE/dx measurements for particle ID\n\n"
            "The tracker was replaced with the upgraded Phase-2 Outer Tracker for Run 4 (2029+)."
        ),
        "topic": "detectors",
        "source": "cms_open_data",
    },
]


def _extract_qa_from_dataset_record(record: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Generate a Q&A from a CERN Open Data dataset record.

    Args:
        record: Open Data API record dict.

    Returns:
        Q&A example dict or None.
    """
    meta = record.get("metadata", {})
    title = meta.get("title", "").strip()
    description = (meta.get("description") or "").replace("\n", " ").strip()
    experiment = meta.get("experiment", "CMS")
    run_period = meta.get("run_period", [""])[0] if meta.get("run_period") else ""
    energy = meta.get("collision_information", {}).get("energy", "")

    if len(title) < 10 or len(description) < 30:
        return None

    question = (
        f"What data is available in the CMS Open Data dataset '{title}'? "
        f"Describe its physics content and how it would be used in an analysis."
    )
    context = f"Run period: {run_period}. Center-of-mass energy: {energy}. " if run_period else ""
    answer = f"{context}{description}"

    uid = hashlib.md5(f"cms_{record.get('id', '')}{title}".encode()).hexdigest()[:12]
    return {
        "id": uid,
        "question": question,
        "answer": answer,
        "source": "cms_open_data",
        "topic": "experimental_methods",
    }


class CMSOpenDataSource:
    """Fetches dataset records from CERN Open Data and generates Q&A pairs.

    Args:
        cache_dir: Directory to cache raw records.
    """

    def __init__(self, cache_dir: Path) -> None:
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    async def fetch(self) -> List[Dict[str, Any]]:
        """Fetch CMS Open Data records and curated Q&A pairs.

        Returns:
            List of Q&A example dicts.
        """
        cache_path = self.cache_dir / "cms_examples.jsonl"

        if cache_path.exists():
            logger.info("CMS Open Data: loading from cache %s", cache_path)
            examples = []
            with open(cache_path) as f:
                for line in f:
                    examples.append(json.loads(line))
            return examples

        logger.info("CMS Open Data: fetching dataset records...")
        examples: List[Dict] = []

        # Start with curated high-quality Q&A pairs
        for qa in CMS_ANALYSIS_QA:
            qa["id"] = hashlib.md5(qa["question"].encode()).hexdigest()[:12]
            examples.append(qa)

        # Fetch additional records from the API
        headers = {
            "Accept": "application/json",
            "User-Agent": "hep-agent-mi300x/1.0 (research)",
        }
        async with aiohttp.ClientSession(headers=headers) as session:
            page = 1
            total_pages = 5

            while page <= total_pages:
                params = {
                    **CMS_QUERY_PARAMS,
                    "page": page,
                }
                try:
                    async with session.get(
                        CERN_API_BASE,
                        params=params,
                        timeout=aiohttp.ClientTimeout(total=30),
                    ) as resp:
                        if resp.status != 200:
                            logger.warning("CMS Open Data API returned %d", resp.status)
                            break
                        data = await resp.json()
                except Exception as e:
                    logger.warning("CMS Open Data API error: %s", e)
                    break

                hits = data.get("hits", {}).get("hits", [])
                if not hits:
                    break

                for record in hits:
                    qa = _extract_qa_from_dataset_record(record)
                    if qa:
                        examples.append(qa)

                page += 1
                await asyncio.sleep(0.5)

        # Cache results
        with open(cache_path, "w") as f:
            for ex in examples:
                f.write(json.dumps(ex, ensure_ascii=False) + "\n")

        logger.info("CMS Open Data: %d examples generated.", len(examples))
        return examples
