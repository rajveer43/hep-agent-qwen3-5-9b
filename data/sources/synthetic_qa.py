"""
synthetic_qa.py — Generate synthetic Q&A from physics formulas and templates.
Covers: invariant mass, 4-vectors, decay kinematics, cross-sections, branching ratios.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import random
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

# Physical constants
HBAR_C = 0.1973269804  # GeV·fm (ℏc)
C_LIGHT = 2.998e8  # m/s


def _uid(text: str) -> str:
    return hashlib.md5(text.encode()).hexdigest()[:12]


# ── Invariant Mass Q&A ────────────────────────────────────────────────────────

def _generate_invariant_mass_qa(rng: random.Random) -> Dict[str, Any]:
    """Generate an invariant mass calculation Q&A."""
    # Choose a particle pair scenario
    scenarios = [
        ("dimuon", "μ⁺μ⁻", 0.1057, 0.1057),
        ("dielectron", "e⁺e⁻", 0.000511, 0.000511),
        ("diphoton", "γγ", 0.0, 0.0),
        ("pion pair", "π⁺π⁻", 0.13957, 0.13957),
    ]
    scenario_name, label, m1, m2 = rng.choice(scenarios)

    # Generate random 4-momenta
    pt1 = rng.uniform(5.0, 50.0)
    eta1 = rng.uniform(-2.5, 2.5)
    phi1 = rng.uniform(0, 2 * math.pi)
    mass1 = m1

    pt2 = rng.uniform(5.0, 50.0)
    eta2 = rng.uniform(-2.5, 2.5)
    phi2 = rng.uniform(0, 2 * math.pi)
    mass2 = m2

    # Compute 4-momenta in (E, px, py, pz)
    def p4(pt, eta, phi, m):
        px = pt * math.cos(phi)
        py = pt * math.sin(phi)
        pz = pt * math.sinh(eta)
        p = math.sqrt(px**2 + py**2 + pz**2)
        E = math.sqrt(p**2 + m**2)
        return E, px, py, pz

    E1, px1, py1, pz1 = p4(pt1, eta1, phi1, mass1)
    E2, px2, py2, pz2 = p4(pt2, eta2, phi2, mass2)

    # Invariant mass
    E_sum = E1 + E2
    px_sum = px1 + px2
    py_sum = py1 + py2
    pz_sum = pz1 + pz2
    m_inv_sq = E_sum**2 - px_sum**2 - py_sum**2 - pz_sum**2
    m_inv = math.sqrt(max(m_inv_sq, 0.0))

    question = (
        f"Calculate the invariant mass of a {scenario_name} system ({label}) "
        f"with the following 4-momenta:\n"
        f"  Particle 1: pT = {pt1:.2f} GeV, η = {eta1:.3f}, φ = {phi1:.3f} rad, m = {mass1*1000:.1f} MeV\n"
        f"  Particle 2: pT = {pt2:.2f} GeV, η = {eta2:.3f}, φ = {phi2:.3f} rad, m = {mass2*1000:.1f} MeV\n"
        f"Show the full calculation."
    )

    answer = (
        f"**Invariant Mass Calculation for {label} System**\n\n"
        f"The invariant mass is defined as: M² = (p₁ + p₂)² = (E₁+E₂)² - |p⃗₁+p⃗₂|²\n\n"
        f"**Step 1: Convert pT, η, φ to Cartesian 4-momenta**\n"
        f"  px = pT·cos(φ),  py = pT·sin(φ),  pz = pT·sinh(η)\n"
        f"  E = √(|p|² + m²)\n\n"
        f"  Particle 1 (pT={pt1:.2f} GeV, η={eta1:.3f}, φ={phi1:.3f} rad):\n"
        f"    px₁ = {px1:.4f} GeV,  py₁ = {py1:.4f} GeV,  pz₁ = {pz1:.4f} GeV\n"
        f"    E₁  = {E1:.4f} GeV\n\n"
        f"  Particle 2 (pT={pt2:.2f} GeV, η={eta2:.3f}, φ={phi2:.3f} rad):\n"
        f"    px₂ = {px2:.4f} GeV,  py₂ = {py2:.4f} GeV,  pz₂ = {pz2:.4f} GeV\n"
        f"    E₂  = {E2:.4f} GeV\n\n"
        f"**Step 2: Sum the 4-momenta**\n"
        f"  E_total  = {E_sum:.4f} GeV\n"
        f"  px_total = {px_sum:.4f} GeV\n"
        f"  py_total = {py_sum:.4f} GeV\n"
        f"  pz_total = {pz_sum:.4f} GeV\n\n"
        f"**Step 3: Compute invariant mass**\n"
        f"  M² = ({E_sum:.4f})² - ({px_sum:.4f})² - ({py_sum:.4f})² - ({pz_sum:.4f})²\n"
        f"     = {E_sum**2:.4f} - {px_sum**2 + py_sum**2 + pz_sum**2:.4f}\n"
        f"     = {m_inv_sq:.4f} GeV²\n"
        f"  M  = √{m_inv_sq:.4f} = **{m_inv:.4f} GeV/c²**"
    )

    q_hash = _uid(question)
    return {"id": q_hash, "question": question, "answer": answer, "source": "synthetic", "topic": "kinematics"}


# ── Decay Kinematics Q&A ──────────────────────────────────────────────────────

def _generate_decay_qa(rng: random.Random) -> Dict[str, Any]:
    """Generate a two-body decay kinematics Q&A."""
    # Parent → daughter1 + daughter2
    decays = [
        ("Z boson", "Z⁰", 91.188, "e⁺", 0.000511, "e⁻", 0.000511),
        ("Higgs boson", "H⁰", 125.25, "b quark", 4.18, "b̄ quark", 4.18),
        ("W boson", "W⁺", 80.379, "μ⁺", 0.1057, "ν_μ", 0.0),
        ("top quark", "t", 172.57, "W⁺", 80.379, "b quark", 4.18),
        ("B meson", "B⁰", 5.279, "D⁻", 1.870, "π⁺", 0.1396),
    ]
    parent_name, parent_sym, M, d1_name, m1, d2_name, m2 = rng.choice(decays)

    # Rest frame daughter momenta
    if M > m1 + m2:
        p_star = math.sqrt(
            (M**2 - (m1 + m2)**2) * (M**2 - (m1 - m2)**2)
        ) / (2 * M)
        E1_star = (M**2 + m1**2 - m2**2) / (2 * M)
        E2_star = M - E1_star
    else:
        p_star = 0.0
        E1_star = m1
        E2_star = m2

    question = (
        f"A {parent_name} ({parent_sym}) with mass M = {M} GeV/c² decays at rest into "
        f"{d1_name} (m₁ = {m1} GeV/c²) and {d2_name} (m₂ = {m2} GeV/c²).\n"
        f"(a) What is the magnitude of the momentum of each daughter in the rest frame?\n"
        f"(b) What are the energies of each daughter?\n"
        f"(c) Verify energy-momentum conservation."
    )

    answer = (
        f"**Two-Body Decay: {parent_sym} → {d1_name} + {d2_name}**\n\n"
        f"**Setup:** M = {M} GeV, m₁ = {m1} GeV, m₂ = {m2} GeV\n\n"
        f"**(a) Daughter momentum in rest frame:**\n"
        f"Using kinematics for two-body decay:\n"
        f"  p* = √[(M²-(m₁+m₂)²)(M²-(m₁-m₂)²)] / (2M)\n"
        f"     = √[({M}²-({m1+m2:.4g})²)({M}²-({abs(m1-m2):.4g})²)] / {2*M}\n"
        f"     = **{p_star:.4f} GeV/c**\n\n"
        f"  Both daughters have |p*| = {p_star:.4f} GeV/c (back-to-back in rest frame).\n\n"
        f"**(b) Daughter energies:**\n"
        f"  E₁* = (M² + m₁² - m₂²) / (2M)\n"
        f"       = ({M}² + {m1}² - {m2}²) / {2*M}\n"
        f"       = **{E1_star:.4f} GeV**\n\n"
        f"  E₂* = M - E₁* = {M} - {E1_star:.4f} = **{E2_star:.4f} GeV**\n\n"
        f"**(c) Verification:**\n"
        f"  Energy conservation:  E₁* + E₂* = {E1_star:.4f} + {E2_star:.4f} = {E1_star+E2_star:.4f} ≈ M = {M} ✓\n"
        f"  Momentum conservation: |p⃗₁*| = |p⃗₂*| = {p_star:.4f} GeV/c (opposite directions) ✓\n"
        f"  Mass check:  E₁*² - p*² = {E1_star**2:.4f} - {p_star**2:.4f} = {E1_star**2 - p_star**2:.4f} ≈ m₁² = {m1**2:.4f} ✓"
    )

    q_hash = _uid(question)
    return {"id": q_hash, "question": question, "answer": answer, "source": "synthetic", "topic": "kinematics"}


# ── Cross-Section Q&A ─────────────────────────────────────────────────────────

def _generate_cross_section_qa(rng: random.Random) -> Dict[str, Any]:
    """Generate a cross-section interpretation Q&A."""
    processes = [
        (
            "pp → H + X",
            "gluon fusion",
            "Higgs production via gluon fusion at the LHC",
            48.6,
            "pb",
            "13 TeV",
            "This is the dominant Higgs production mode at the LHC (~87% of total). "
            "The gg → H process proceeds through a top quark loop. "
            "The cross-section at √s=13 TeV is σ(gg→H) ≈ 48.6 pb (at N³LO+N³LL QCD). "
            "The large QCD corrections (K-factor ≈ 2-3) make precision calculations challenging.",
        ),
        (
            "pp → Z + X",
            "Drell-Yan",
            "Z boson production via Drell-Yan at the LHC",
            58000.0,
            "pb",
            "13 TeV",
            "The Drell-Yan process qq̄ → Z → ℓ⁺ℓ⁻ has σ × BR(Z→ℓ⁺ℓ⁻) ≈ 2000 pb at 13 TeV. "
            "It is extensively used for luminosity calibration, detector alignment, and "
            "precision electroweak measurements due to the clean dilepton final state.",
        ),
        (
            "e⁺e⁻ → μ⁺μ⁻",
            "QED",
            "e⁺e⁻ → μ⁺μ⁻ at √s = 10 GeV",
            0.865,
            "nb",
            "10 GeV",
            "The QED cross-section is σ = 4πα²/(3s). "
            "At √s = 10 GeV: σ = 4π(1/137)² / (3 × 100 GeV²) × (0.3894 GeV²·mb) ≈ 0.865 nb. "
            "This 'point cross-section' serves as a reference to define R = σ(e⁺e⁻→hadrons)/σ(e⁺e⁻→μ⁺μ⁻).",
        ),
    ]

    proc, mechanism, desc, sigma, units, energy, explanation = rng.choice(processes)

    question = (
        f"What is the production cross-section for {desc} and what factors determine it?"
    )
    answer = (
        f"**Cross-Section: {proc} at √s = {energy}**\n\n"
        f"σ({proc}) ≈ {sigma} {units} at {energy}.\n\n"
        f"{explanation}\n\n"
        f"**Key factors governing the cross-section:**\n"
        f"1. **Parton distribution functions (PDFs):** The probability of finding partons "
        f"with appropriate momentum fractions x₁, x₂ satisfying ŝ = x₁x₂s ≈ M².\n"
        f"2. **Hard scattering amplitude:** |M|² from the partonic subprocess ({mechanism}).\n"
        f"3. **Phase space:** Available kinematic configurations for the final state.\n"
        f"4. **QCD corrections:** Higher-order perturbative corrections often double the LO cross-section.\n\n"
        f"The total cross-section is σ = Σ_{{ij}} ∫ dx₁ dx₂ f_i(x₁, μ_F) f_j(x₂, μ_F) × σ̂_{{ij}}(ŝ, μ_R)"
    )

    q_hash = _uid(question)
    return {"id": q_hash, "question": question, "answer": answer, "source": "synthetic", "topic": "theory"}


# ── Detector Physics Q&A ──────────────────────────────────────────────────────

DETECTOR_QA = [
    {
        "question": "Derive the energy resolution formula for a sampling calorimeter and explain each term.",
        "answer": (
            "The energy resolution of a sampling calorimeter is parameterized as:\n\n"
            "  σ(E)/E = a/√E ⊕ b/E ⊕ c\n\n"
            "where ⊕ denotes addition in quadrature.\n\n"
            "**Stochastic term (a/√E):**\n"
            "Dominant at intermediate energies. Arises from statistical fluctuations in the "
            "number of shower particles sampled. For electromagnetic showers, N ~ E/E_critical, "
            "so σ(E)/E ~ 1/√N ~ 1/√E. Typical values: a ≈ 10-30% for hadron calorimeters, "
            "a ≈ 2-5% for crystal EM calorimeters.\n\n"
            "**Noise term (b/E):**\n"
            "Dominates at low energy. Sources: electronic noise (kTC noise, amplifier noise), "
            "pileup contributions, dark current in photodetectors. Proportional to E_noise/E, "
            "hence b/E dependence.\n\n"
            "**Constant term (c):**\n"
            "Dominates at high energy. Sources: non-uniformity of response across calorimeter "
            "cells, calibration errors, dead material, shower leakage. Sets the ultimate "
            "resolution ceiling. Typical goal: c < 1% for precision EM calorimeters.\n\n"
            "Example (CMS HCAL): a ≈ 100%/√E, b ≈ 0, c ≈ 5% for |η| < 3."
        ),
        "topic": "detectors",
        "source": "synthetic",
    },
    {
        "question": (
            "What is the Bethe-Bloch formula and how is it used in particle identification at colliders?"
        ),
        "answer": (
            "The Bethe-Bloch formula describes the mean energy loss rate of a charged particle "
            "traversing matter:\n\n"
            "  -⟨dE/dx⟩ = Kz²(Z/A)(1/β²)[½ln(2mₑc²β²γ²T_max/I²) - β² - δ(βγ)/2]\n\n"
            "where K = 4πNₐrₑ²mₑc² ≈ 0.307 MeV·cm²/mol, z = particle charge, Z/A = "
            "atomic/mass number ratio of material, β = v/c, γ = Lorentz factor, I = mean "
            "excitation energy, T_max = maximum energy transfer, δ = density correction.\n\n"
            "**Particle identification (PID) via dE/dx:**\n"
            "At the same momentum p, different particle masses give different βγ = p/(mc), "
            "hence different dE/dx. This allows separation of particle species:\n"
            "  • At low momentum (βγ < 3): clear separation between π, K, p bands\n"
            "  • 'Minimum ionizing' region (βγ ≈ 3-4): all particles converge\n"
            "  • 'Relativistic rise' (βγ > 100): logarithmic increase, helps at high pT\n\n"
            "Used in: ALICE TPC (excellent PID), CMS/ATLAS silicon trackers (limited), "
            "STAR TPC. Typical resolution: σ(dE/dx)/(dE/dx) ≈ 5-8% for TPCs."
        ),
        "topic": "detectors",
        "source": "synthetic",
    },
    {
        "question": "Explain the operation principle of a Time Projection Chamber (TPC) in HEP experiments.",
        "answer": (
            "A Time Projection Chamber (TPC) is a 3D tracking detector that provides "
            "simultaneous position and dE/dx measurements for charged particles.\n\n"
            "**Operating principle:**\n"
            "1. A uniform electric field E (typically 100-400 V/cm) is maintained between "
            "   cathode (high voltage) and anode (readout) planes.\n"
            "2. Charged particles ionize the fill gas (typically Ar/CO₂ or Ne/CO₂) along "
            "   their trajectory, creating electron-ion pairs (W ≈ 30 eV/pair for Ar).\n"
            "3. Ionization electrons drift to the anode at velocity v_drift ≈ 5-8 cm/μs.\n"
            "4. Drift time gives the z-coordinate: z = v_drift × Δt.\n"
            "5. x-y coordinates come from 2D segmented readout (pad rows or pixels).\n"
            "6. Gas amplification at anode wires or GEM/MPGD: gain ~10³-10⁴.\n\n"
            "**Key parameters:**\n"
            "  • Transverse diffusion: σ_x ~ 100-200 μm/√(cm drift)\n"
            "  • Space charge: major challenge at high luminosity (distorts E field)\n"
            "  • Ion backflow: managed by gating grid or IBF suppression in GEMs\n\n"
            "**Examples:** ALICE TPC (largest: 5m diameter), STAR TPC, PEP-4 TPC."
        ),
        "topic": "detectors",
        "source": "synthetic",
    },
]


# ── Branching Ratio Q&A ───────────────────────────────────────────────────────

def _generate_branching_ratio_qa(rng: random.Random) -> Dict[str, Any]:
    """Generate a branching ratio calculation Q&A."""
    # Total and partial widths for Z boson
    scenarios = [
        {
            "particle": "Z boson",
            "total_width_gev": 2.4952,
            "channel": "e⁺e⁻",
            "partial_width_gev": 0.08392,
            "formula": "Γ(Z→e⁺e⁻) = GF·M_Z³·(v_e² + a_e²)/(6π√2), "
                        "where v_e = -1/2 + 2sin²θ_W ≈ -0.038, a_e = -1/2",
        },
        {
            "particle": "Higgs boson",
            "total_width_gev": 4.07e-3,
            "channel": "γγ",
            "partial_width_gev": 9.28e-6,
            "formula": "Γ(H→γγ) proceeds via W and top quark loops; amplitudes interfere destructively",
        },
    ]
    sc = rng.choice(scenarios)

    br = sc["partial_width_gev"] / sc["total_width_gev"]
    question = (
        f"Calculate the branching ratio BR({sc['particle']} → {sc['channel']}) "
        f"given the total width Γ_total = {sc['total_width_gev']} GeV and "
        f"partial width Γ({sc['channel']}) = {sc['partial_width_gev']:.4g} GeV."
    )
    answer = (
        f"**Branching Ratio: {sc['particle']} → {sc['channel']}**\n\n"
        f"The branching ratio is defined as the fraction of decays into a specific channel:\n"
        f"  BR(X → Y) = Γ(X→Y) / Γ_total\n\n"
        f"**Given:**\n"
        f"  Γ_total = {sc['total_width_gev']} GeV\n"
        f"  Γ({sc['channel']}) = {sc['partial_width_gev']:.4g} GeV\n\n"
        f"**Calculation:**\n"
        f"  BR = {sc['partial_width_gev']:.4g} / {sc['total_width_gev']}\n"
        f"     = **{br:.6g}** ({br*100:.4g}%)\n\n"
        f"**Physics note:** {sc['formula']}\n\n"
        f"**Mean lifetime relation:** Γ_total × τ = ℏ, so\n"
        f"  τ = ℏ/Γ_total = (6.582×10⁻²⁵ GeV·s) / {sc['total_width_gev']} GeV\n"
        f"    = {6.582e-25 / sc['total_width_gev']:.4g} s"
    )

    q_hash = _uid(question)
    return {"id": q_hash, "question": question, "answer": answer, "source": "synthetic", "topic": "particles"}


class SyntheticQASource:
    """Generates synthetic physics Q&A from templates and formulas.

    Args:
        num_examples: Total number of examples to generate.
        seed: Random seed for reproducibility.
    """

    def __init__(self, num_examples: int = 20000, seed: int = 42) -> None:
        self.num_examples = num_examples
        self.seed = seed

    async def fetch(self) -> List[Dict[str, Any]]:
        """Generate synthetic Q&A pairs.

        Returns:
            List of Q&A example dicts.
        """
        logger.info("Synthetic: generating %d examples...", self.num_examples)
        rng = random.Random(self.seed)
        examples: List[Dict] = []

        # Add curated detector Q&A
        for qa in DETECTOR_QA:
            qa["id"] = _uid(qa["question"])
            examples.append(qa)

        # Generate parametric Q&A
        generators = [
            _generate_invariant_mass_qa,
            _generate_decay_qa,
            _generate_cross_section_qa,
            _generate_branching_ratio_qa,
        ]

        target = self.num_examples - len(DETECTOR_QA)
        per_generator = target // len(generators)

        for gen_fn in generators:
            seen_ids = set()
            count = 0
            attempts = 0
            while count < per_generator and attempts < per_generator * 3:
                attempts += 1
                try:
                    qa = gen_fn(rng)
                    if qa["id"] not in seen_ids:
                        seen_ids.add(qa["id"])
                        examples.append(qa)
                        count += 1
                except Exception as e:
                    logger.debug("Synthetic generation error (%s): %s", gen_fn.__name__, e)

        logger.info("Synthetic: %d examples generated.", len(examples))
        return examples
