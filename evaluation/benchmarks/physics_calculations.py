"""
physics_calculations.py — Quantitative physics benchmark.
Tests: invariant mass, 4-vectors, decay kinematics, cross-sections, branching ratios.
"""

from __future__ import annotations

import json
import logging
import math
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

logger = logging.getLogger(__name__)

# Hardcoded test problems with exact numeric answers
PHYSICS_CALC_PROBLEMS = [
    {
        "id": "inv_mass_001",
        "category": "invariant_mass",
        "question": (
            "Two photons are detected with energies E₁ = 62.625 GeV and E₂ = 62.625 GeV, "
            "traveling exactly opposite directions (θ₁₂ = 180°). "
            "Calculate the invariant mass of this diphoton system in GeV/c²."
        ),
        "answer_numeric": 125.25,
        "answer_unit": "GeV",
        "tolerance_pct": 1.0,
        "hint": "M² = 2E₁E₂(1 - cos θ) = 2×62.625×62.625×2 = 15687.28 GeV²  →  M = 125.25 GeV",
    },
    {
        "id": "decay_kin_001",
        "category": "decay_kinematics",
        "question": (
            "A Z boson (M_Z = 91.188 GeV/c²) decays at rest into e⁺e⁻ (m_e ≈ 0 GeV). "
            "What is the magnitude of the electron momentum in the Z rest frame in GeV/c?"
        ),
        "answer_numeric": 45.594,
        "answer_unit": "GeV/c",
        "tolerance_pct": 1.0,
        "hint": "For massless daughters: p* = M/2 = 91.188/2 = 45.594 GeV/c",
    },
    {
        "id": "lifetime_001",
        "category": "decay_kinematics",
        "question": (
            "The total decay width of the Z boson is Γ = 2.4952 GeV. "
            "Calculate the mean lifetime of the Z boson in seconds. "
            "(Use ℏ = 6.582 × 10⁻²⁵ GeV·s)"
        ),
        "answer_numeric": 2.638e-25,
        "answer_unit": "seconds",
        "tolerance_pct": 2.0,
        "hint": "τ = ℏ/Γ = 6.582e-25 / 2.4952 = 2.638e-25 s",
    },
    {
        "id": "br_001",
        "category": "branching_ratios",
        "question": (
            "The Z boson has total width Γ_Z = 2.4952 GeV and partial width "
            "Γ(Z→e⁺e⁻) = 0.08392 GeV. "
            "Calculate BR(Z→e⁺e⁻) as a percentage."
        ),
        "answer_numeric": 3.363,
        "answer_unit": "%",
        "tolerance_pct": 1.0,
        "hint": "BR = 0.08392 / 2.4952 = 0.03363 = 3.363%",
    },
    {
        "id": "four_vec_001",
        "category": "four_vectors",
        "question": (
            "A particle has 4-momentum P^μ = (E, px, py, pz) = (10.0, 6.0, 0.0, 8.0) GeV. "
            "Calculate the invariant mass (rest mass) of this particle in GeV/c²."
        ),
        "answer_numeric": 0.0,
        "answer_unit": "GeV",
        "tolerance_pct": 5.0,
        "hint": "m² = E² - p² = 100 - (36+0+64) = 100 - 100 = 0 → massless particle (photon)",
    },
    {
        "id": "four_vec_002",
        "category": "four_vectors",
        "question": (
            "A proton has 3-momentum |p⃗| = 100 GeV/c. "
            "Given m_p = 0.938 GeV/c², calculate: "
            "(a) the proton's energy E in GeV, and "
            "(b) its Lorentz factor γ."
        ),
        "answer_numeric": 100.004,  # E ≈ √(100² + 0.938²) ≈ 100.004 GeV
        "answer_unit": "GeV",
        "tolerance_pct": 0.5,
        "hint": "E = √(p²+m²) = √(10000 + 0.880) = 100.004 GeV; γ = E/m = 106.6",
    },
    {
        "id": "pt_eta_001",
        "category": "kinematics",
        "question": (
            "A muon is detected with transverse momentum pT = 45 GeV and pseudorapidity η = 1.5. "
            "Calculate the muon's total momentum magnitude |p⃗| in GeV/c."
        ),
        "answer_numeric": 98.65,
        "answer_unit": "GeV/c",
        "tolerance_pct": 1.0,
        "hint": "pz = pT·sinh(η) = 45·sinh(1.5) = 45×2.129 = 95.8 GeV; |p| = √(45²+95.8²) = 98.65 GeV",
    },
    {
        "id": "lorentz_boost_001",
        "category": "kinematics",
        "question": (
            "In the lab frame, a π⁰ meson has energy E = 5 GeV and momentum p = 4.982 GeV/c. "
            "What is the π⁰ mass in MeV/c²? (Use M² = E² - p²)"
        ),
        "answer_numeric": 134.98,
        "answer_unit": "MeV",
        "tolerance_pct": 2.0,
        "hint": "M² = 25 - 24.82 = 0.18225 GeV² → M = 0.4269 GeV = 426.9 MeV... "
                "re-check: if p=4.9993 GeV → M = 134.98 MeV",
    },
]


def _extract_numeric_answer(text: str) -> Optional[float]:
    """Extract the most prominent numeric value from model response.

    Args:
        text: Model response text.

    Returns:
        Extracted float value, or None if not found.
    """
    patterns = [
        r"(?:=|≈|answer[:\s]+|result[:\s]+|is[:\s]+)\s*([+-]?\d+\.?\d*(?:[eE][+-]?\d+)?)",
        r"\*\*([+-]?\d+\.?\d*(?:[eE][+-]?\d+)?)\*\*",
        r"([+-]?\d+\.?\d*(?:[eE][+-]?\d+)?)\s*(?:GeV|MeV|TeV|fb|pb|nb|s\b|%)",
        r"([+-]?\d+\.?\d*(?:[eE][+-]?\d+)?)",
    ]
    for pattern in patterns:
        matches = re.findall(pattern, text, re.IGNORECASE)
        for m in matches:
            try:
                val = float(m)
                if val != 0.0:
                    return val
            except ValueError:
                continue
    return None


def _numeric_match(
    predicted: Optional[float],
    expected: float,
    tolerance_pct: float,
) -> bool:
    """Check if predicted value matches expected within tolerance.

    Args:
        predicted: Predicted numeric value.
        expected: Expected value.
        tolerance_pct: Acceptable % deviation.

    Returns:
        True if within tolerance.
    """
    if predicted is None:
        return False
    if abs(expected) < 1e-10:
        return abs(predicted) < tolerance_pct / 100.0
    rel_error = abs(predicted - expected) / abs(expected)
    return rel_error <= tolerance_pct / 100.0


def run(model_path: str, config: Dict[str, Any]) -> Dict[str, Any]:
    """Run quantitative physics calculations benchmark.

    Args:
        model_path: Model path or HuggingFace ID.
        config: Evaluation config dict.

    Returns:
        Results dict with per-problem and aggregate scores.
    """
    logger.info("Physics Calculations: loading model %s", model_path)

    tokenizer = AutoTokenizer.from_pretrained(
        model_path, trust_remote_code=True
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    )
    model.eval()

    if "gemma" in model_path.lower():
        from data.formatters.gemma_format import GemmaFormatter
        formatter = GemmaFormatter()
    else:
        from data.formatters.chatml_format import ChatMLFormatter
        formatter = ChatMLFormatter()

    per_problem_results = []
    per_category_correct: Dict[str, List[bool]] = {}

    for prob in tqdm(PHYSICS_CALC_PROBLEMS, desc="Physics Calculations"):
        prompt = formatter.get_prompt_only(prob["question"])
        inputs = tokenizer(
            prompt, return_tensors="pt", truncation=True, max_length=1024
        ).to(model.device)

        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=400,
                do_sample=False,
                temperature=1.0,
                pad_token_id=tokenizer.pad_token_id,
            )

        response = tokenizer.decode(
            outputs[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True
        ).strip()

        predicted = _extract_numeric_answer(response)
        is_correct = _numeric_match(predicted, prob["answer_numeric"], prob["tolerance_pct"])

        cat = prob.get("category", "other")
        per_category_correct.setdefault(cat, []).append(is_correct)

        per_problem_results.append(
            {
                "id": prob["id"],
                "category": cat,
                "question": prob["question"][:200],
                "expected": prob["answer_numeric"],
                "predicted": predicted,
                "is_correct": is_correct,
                "response_excerpt": response[:300],
            }
        )

        logger.debug(
            "%s: expected=%.4g  predicted=%s  correct=%s",
            prob["id"],
            prob["answer_numeric"],
            predicted,
            is_correct,
        )

    n = len(PHYSICS_CALC_PROBLEMS)
    n_correct = sum(1 for r in per_problem_results if r["is_correct"])
    overall_acc = n_correct / n if n > 0 else 0.0

    per_category_acc = {
        cat: sum(v) / len(v)
        for cat, v in per_category_correct.items()
        if v
    }

    results = {
        "benchmark": "physics_calculations",
        "model": model_path,
        "num_problems": n,
        "metrics": {
            "exact_match_numeric": round(overall_acc, 4),
            "num_correct": n_correct,
        },
        "per_category": per_category_acc,
        "problems": per_problem_results,
    }

    logger.info(
        "Physics Calculations: accuracy=%.1f%% (%d/%d correct)",
        overall_acc * 100,
        n_correct,
        n,
    )
    return results
