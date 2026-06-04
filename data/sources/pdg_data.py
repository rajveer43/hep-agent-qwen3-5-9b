"""
pdg_data.py — Generate Q&A from Particle Data Group (PDG) data.
Uses PDG particle table data and curated physics facts.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import math
from pathlib import Path
from typing import Any, Dict, List, Optional

import aiohttp

logger = logging.getLogger(__name__)

# Comprehensive curated PDG particle data for Q&A generation
PDG_PARTICLES = [
    {
        "name": "Higgs boson",
        "symbol": "H⁰",
        "mass_gev": 125.25,
        "mass_uncertainty": 0.17,
        "spin": 0,
        "charge": 0,
        "parity": "+1",
        "main_decays": [
            ("b b̄", 0.582),
            ("W⁺W⁻", 0.214),
            ("ZZ*", 0.0262),
            ("τ⁺τ⁻", 0.0627),
            ("γγ", 0.00228),
        ],
        "mean_lifetime_s": 1.6e-22,
        "topic": "particles",
    },
    {
        "name": "W boson",
        "symbol": "W±",
        "mass_gev": 80.377,
        "mass_uncertainty": 0.012,
        "spin": 1,
        "charge": "±1",
        "main_decays": [
            ("e ν_e", 0.1071),
            ("μ ν_μ", 0.1063),
            ("τ ν_τ", 0.1138),
            ("q q̄'", 0.674),
        ],
        "total_width_gev": 2.085,
        "topic": "particles",
    },
    {
        "name": "Z boson",
        "symbol": "Z⁰",
        "mass_gev": 91.1876,
        "mass_uncertainty": 0.0021,
        "spin": 1,
        "charge": 0,
        "main_decays": [
            ("hadrons", 0.6991),
            ("e⁺e⁻", 0.03363),
            ("μ⁺μ⁻", 0.03366),
            ("τ⁺τ⁻", 0.03370),
            ("invisible (νν̄)", 0.2000),
        ],
        "total_width_gev": 2.4952,
        "topic": "particles",
    },
    {
        "name": "top quark",
        "symbol": "t",
        "mass_gev": 172.57,
        "mass_uncertainty": 0.29,
        "spin": 0.5,
        "charge": "2/3",
        "main_decays": [
            ("W⁺ b", 0.999),
        ],
        "mean_lifetime_s": 5e-25,
        "topic": "particles",
    },
    {
        "name": "muon",
        "symbol": "μ",
        "mass_mev": 105.6584,
        "mass_uncertainty_mev": 0.0001,
        "spin": 0.5,
        "charge": -1,
        "main_decays": [
            ("e⁻ ν̄_e ν_μ", 0.9998),
        ],
        "mean_lifetime_s": 2.197e-6,
        "topic": "particles",
    },
    {
        "name": "tau lepton",
        "symbol": "τ",
        "mass_mev": 1776.86,
        "mass_uncertainty_mev": 0.12,
        "spin": 0.5,
        "charge": -1,
        "main_decays": [
            ("e⁻ ν̄_e ν_τ", 0.1782),
            ("μ⁻ ν̄_μ ν_τ", 0.1739),
            ("π⁻ ν_τ", 0.1082),
            ("π⁻ π⁰ ν_τ", 0.2549),
        ],
        "mean_lifetime_s": 2.903e-13,
        "topic": "particles",
    },
    {
        "name": "proton",
        "symbol": "p",
        "mass_mev": 938.272,
        "mass_uncertainty_mev": 0.0006,
        "spin": 0.5,
        "charge": 1,
        "is_stable": True,
        "magnetic_moment_nuclear": 2.7928,
        "topic": "particles",
    },
    {
        "name": "neutron",
        "symbol": "n",
        "mass_mev": 939.565,
        "mass_uncertainty_mev": 0.0006,
        "spin": 0.5,
        "charge": 0,
        "main_decays": [
            ("p e⁻ ν̄_e", 1.0),
        ],
        "mean_lifetime_s": 878.4,
        "topic": "particles",
    },
    {
        "name": "B meson (B⁰)",
        "symbol": "B⁰",
        "mass_mev": 5279.65,
        "spin": 0,
        "charge": 0,
        "mean_lifetime_s": 1.519e-12,
        "main_decays": [
            ("semileptonic", 0.1033),
            ("J/ψ K⁰", 0.000869),
        ],
        "topic": "particles",
    },
    {
        "name": "pion (π⁺)",
        "symbol": "π⁺",
        "mass_mev": 139.570,
        "spin": 0,
        "charge": 1,
        "main_decays": [
            ("μ⁺ ν_μ", 0.9998),
        ],
        "mean_lifetime_s": 2.603e-8,
        "topic": "particles",
    },
]

PDG_CONSTANTS = [
    {
        "name": "Strong coupling constant",
        "symbol": "αs(MZ)",
        "value": 0.1180,
        "uncertainty": 0.0009,
        "units": "dimensionless",
        "question": "What is the value of the strong coupling constant αs at the Z pole mass?",
    },
    {
        "name": "Fermi coupling constant",
        "symbol": "GF",
        "value": 1.1663788e-5,
        "units": "GeV⁻²",
        "question": "What is the Fermi coupling constant GF and what process was it originally extracted from?",
    },
    {
        "name": "Fine structure constant",
        "symbol": "α",
        "value": 1.0 / 137.036,
        "units": "dimensionless",
        "question": "What is the electromagnetic fine structure constant and its significance in QED?",
    },
    {
        "name": "Weinberg angle",
        "symbol": "sin²θW",
        "value": 0.23122,
        "uncertainty": 0.00003,
        "units": "dimensionless",
        "question": "What is the weak mixing angle (Weinberg angle) sin²θW?",
    },
]


def _generate_particle_qa(particle: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Generate multiple Q&A pairs for a single PDG particle.

    Args:
        particle: PDG particle data dict.

    Returns:
        List of Q&A example dicts.
    """
    name = particle["name"]
    symbol = particle.get("symbol", name)
    mass_gev = particle.get("mass_gev")
    mass_mev = particle.get("mass_mev")
    topic = particle.get("topic", "particles")
    pairs = []

    # Mass question
    if mass_gev is not None:
        mass_val = mass_gev
        mass_unit = "GeV/c²"
        unc = particle.get("mass_uncertainty", "")
        unc_str = f" ± {unc} GeV/c²" if unc else ""
    elif mass_mev is not None:
        mass_val = mass_mev
        mass_unit = "MeV/c²"
        unc = particle.get("mass_uncertainty_mev", "")
        unc_str = f" ± {unc} MeV/c²" if unc else ""
    else:
        mass_val = None
        mass_unit = ""
        unc_str = ""

    if mass_val is not None:
        q = f"What is the mass of the {name} ({symbol})?"
        a = (
            f"The {name} ({symbol}) has a mass of {mass_val}{unc_str} {mass_unit} "
            f"(PDG 2024). "
        )
        if particle.get("spin"):
            a += f"It has spin {particle['spin']}"
            if particle.get("charge") is not None:
                a += f" and electric charge {particle['charge']}e."
        pairs.append(
            {
                "id": hashlib.md5(q.encode()).hexdigest()[:12],
                "question": q,
                "answer": a,
                "source": "pdg",
                "topic": topic,
            }
        )

    # Decay modes question
    decays = particle.get("main_decays", [])
    if decays:
        decay_str = "; ".join(f"{mode}: BR={br:.4g}" for mode, br in decays)
        q = f"What are the main decay modes and branching ratios of the {name} ({symbol})?"
        a = (
            f"The {name} ({symbol}) decays via the following main channels:\n"
            + "\n".join(f"  • {mode}: BR = {br:.4g} ({br*100:.3g}%)" for mode, br in decays)
        )
        lifetime = particle.get("mean_lifetime_s")
        if lifetime:
            if lifetime < 1e-20:
                tau_str = f"{lifetime:.2e} s (Γ = {6.582e-25/lifetime*1e9:.3f} GeV)"
            else:
                tau_str = f"{lifetime:.4g} s"
            a += f"\n\nMean lifetime: τ = {tau_str}"
        pairs.append(
            {
                "id": hashlib.md5(q.encode()).hexdigest()[:12],
                "question": q,
                "answer": a,
                "source": "pdg",
                "topic": topic,
            }
        )

    return pairs


def _generate_constant_qa(const: Dict[str, Any]) -> Dict[str, Any]:
    """Generate a Q&A from a PDG physics constant.

    Args:
        const: PDG constant dict.

    Returns:
        Q&A example dict.
    """
    q = const["question"]
    if const["name"] == "Strong coupling constant":
        a = (
            f"The strong coupling constant αs evaluated at the Z boson mass scale is "
            f"αs(MZ) = {const['value']} ± {const['uncertainty']} (PDG 2024). "
            f"It governs the strength of the strong nuclear force (QCD). "
            f"Unlike QED, αs decreases at higher energy scales due to asymptotic freedom — "
            f"a property that earned Gross, Politzer, and Wilczek the 2004 Nobel Prize. "
            f"At low energies (~1 GeV), αs ≈ 0.4, making perturbative QCD inapplicable."
        )
    elif const["name"] == "Fermi coupling constant":
        a = (
            f"The Fermi coupling constant GF = {const['value']:.7e} {const['units']} "
            f"characterizes the strength of weak interactions in Fermi's effective theory. "
            f"It was originally extracted from the muon lifetime: τ_μ = 192π³/(GF² m_μ⁵). "
            f"In the Standard Model, GF = πα/(√2 sin²θW MW²), connecting it to the W boson mass "
            f"and weak mixing angle."
        )
    elif const["name"] == "Fine structure constant":
        a = (
            f"The fine structure constant α = e²/(4πε₀ℏc) ≈ 1/137.036 characterizes the "
            f"strength of electromagnetic interactions. It is dimensionless and sets the "
            f"scale for QED corrections. The anomalous magnetic moment of the electron "
            f"(g-2) is one of the most precisely tested QED predictions. "
            f"At the Z scale, α runs to ~1/128 due to vacuum polarization."
        )
    else:
        a = (
            f"The {const['name']} ({const['symbol']}) = {const['value']} {const['units']}. "
            f"This is a fundamental parameter of the Standard Model."
        )

    return {
        "id": hashlib.md5(q.encode()).hexdigest()[:12],
        "question": q,
        "answer": a,
        "source": "pdg",
        "topic": "theory",
    }


class PDGDataSource:
    """Generates Q&A from PDG particle data and constants.

    Args:
        cache_dir: Directory to cache generated examples.
    """

    def __init__(self, cache_dir: Path) -> None:
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    async def fetch(self) -> List[Dict[str, Any]]:
        """Generate PDG-based Q&A pairs.

        Returns:
            List of Q&A example dicts.
        """
        cache_path = self.cache_dir / "pdg_examples.jsonl"

        if cache_path.exists():
            logger.info("PDG: loading from cache %s", cache_path)
            examples = []
            with open(cache_path) as f:
                for line in f:
                    examples.append(json.loads(line))
            return examples

        logger.info("PDG: generating particle data Q&A pairs...")
        examples: List[Dict] = []

        for particle in PDG_PARTICLES:
            pairs = _generate_particle_qa(particle)
            examples.extend(pairs)

        for const in PDG_CONSTANTS:
            examples.append(_generate_constant_qa(const))

        # Cache
        with open(cache_path, "w") as f:
            for ex in examples:
                f.write(json.dumps(ex, ensure_ascii=False) + "\n")

        logger.info("PDG: %d examples generated.", len(examples))
        return examples
