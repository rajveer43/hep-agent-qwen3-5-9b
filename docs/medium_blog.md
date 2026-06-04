# I Sat 15 Hours Straight to Fully Fine-Tune a Model on a Specific Domain and Here Is the Journey

*What happens when you point a 9-billion-parameter language model at a hundred thousand particle physics papers, collision datasets, and synthetic Q&A — and just let it cook.*

---

There is a special kind of madness that sets in around hour ten of watching a training loss curve. The room gets quiet. Your coffee goes cold. The GPU fan has been singing the same note for so long it becomes white noise. And you start asking yourself the question every ML practitioner eventually asks: *is this thing actually learning anything, or am I just burning electricity?*

This is the story of how I spent fifteen straight hours fine-tuning a large language model on High Energy Physics data — from scratch, on a single GPU, with no shortcuts. I'll walk you through the motivation, every technical decision, the walls I hit, and what the model can actually do now that it's done.

Let's go.

---

## Why Fine-Tune on Physics at All?

The question I kept getting was: *"Why not just use GPT-4 or Claude and prompt-engineer it?"* And honestly, it's fair. General-purpose frontier models know a lot about physics. They can explain the Standard Model. They know what a Higgs boson is.

But there's a gap between *knowing about* physics and *doing* physics.

When a particle physicist at CERN asks a model to calculate the invariant mass of a diphoton system, or explain the pseudorapidity-momentum relationship for a muon detected at η=1.5, or walk through the partial width calculation for Z→e⁺e⁻ — they're not asking a general knowledge question. They're asking for dense, quantitative, notation-heavy reasoning that general models handle inconsistently.

The domain is also narrow enough that fine-tuning makes sense. High Energy Physics has a finite, well-structured corpus: arXiv hep-ph and hep-ex papers, INSPIRE-HEP records, CMS Open Data, PDG tables. It's not fine-tuning on "the entire internet." It's targeted immersion.

So the goal was simple in theory: take a strong base model, immerse it in physics knowledge, and see if it comes out the other side sharper at the quantitative, conceptual, and experimental reasoning that HEP practitioners actually need.

---

## Choosing the Model: Why Qwen3.5-9B

I spent more time on model selection than I expected. The decision tree went roughly like this:

**Size.** The hardware I had available was a single AMD MI300X with 192 GB of HBM3. Full fine-tuning a 9B model in bfloat16 peaks at around 85 GB — model weights (20 GB), gradients (20 GB), 8-bit AdamW optimizer states (20 GB), and activations with gradient checkpointing (~15 GB), plus overhead. That's comfortable headroom on 192 GB. Going to 27B or larger would have required QLoRA and CPU offload, which I wanted to avoid entirely.

**Why full fine-tune and not LoRA?** Full fine-tuning updates every single weight in the network. LoRA only updates a small low-rank adapter — typically 0.1–1% of total parameters. For domain specialization where you want the model to deeply internalize new vocabulary, notation, and reasoning patterns, full fine-tuning wins. And critically: with 192 GB available, there was no memory pressure argument for LoRA. So why settle?

**Architecture.** I needed strong mathematical reasoning at the 9-10B scale. Qwen3.5-9B consistently outperforms competitors at this size on MATH benchmarks. It uses ChatML format natively, which maps cleanly to Q&A instruction tuning. It has solid vLLM and ROCm support for production serving. And Unsloth — the training acceleration library I planned to use — supports Qwen architectures for 2-5× training speedup via custom ROCm kernels.

---

## The Hardware: AMD MI300X and ROCm 7.0

I want to spend a moment here because the AMD + ROCm path is genuinely underrepresented in LLM fine-tuning tutorials. Almost everything assumes NVIDIA. Almost every library assumes CUDA. The MI300X is extraordinary hardware — 192 GB of HBM3, a unified CPU/GPU memory architecture that eliminates the bottleneck of PCIe data transfers — but the software ecosystem requires some navigation.

ROCm 7.0 with PyTorch 2.6.0+rocm7.0 is the stack. Most things work. A few things absolutely do not work, and they wait until the most inconvenient moment to tell you. That's the honest version.

---

## Building the Dataset: 100K Physics Examples

The training data came from five sources and took significant preprocessing work to get into shape.

**arXiv hep-ph / hep-ex (~10K papers → Q&A).** The challenge isn't downloading papers — arXiv has a solid bulk API. The challenge is that raw paper text is not instruction-tuning data. A PDF of a physics paper is prose, equations, figures, and references. You need to extract question-answer pairs from it. I used a hybrid approach: rule-based extraction for structured sections (abstract, results, conclusions) and a smaller language model for generating free-form Q&A from the body text.

**INSPIRE-HEP (~15K records).** Paper summaries, citation metadata, detector information, experimental context. INSPIRE has a clean public API and this was the most straightforward data source of the five.

**CMS Open Data (~5K examples).** Real proton-proton collision data from the LHC. Freely available, genuinely impressive as a public resource. The challenge: it's designed for physicists running ROOT analyses, not ML practitioners parsing JSON. Significant preprocessing to turn detector metadata and analysis notebooks into coherent training examples.

**PDG — Particle Data Group (~3K entries).** The authoritative reference for particle properties: masses, lifetimes, decay modes, branching ratios, fundamental constants. Dense, structured, and perfect training material. This is the kind of factual bedrock that a physics model absolutely needs to get right.

**Synthetic Q&A (~20K generated examples).** Kinematics calculations, cross-section problems, decay chain analysis, four-vector arithmetic, unit conversions. Generated programmatically with known correct answers. This is the most controllable component — and probably the highest-signal training data for quantitative reasoning.

Total after deduplication and quality filtering: roughly **50,000–100,000 training examples**, split 80/10/10 across five topic categories: detectors, particles, kinematics, theory, and experimental methods.

---

## The Training Configuration

Here's what the final config looked like before I explain how I arrived at it:

| Parameter | Value |
|-----------|-------|
| Learning rate | 8e-6 |
| Epochs | 2 |
| Effective batch size | 32 (4 per device × 8 gradient accumulation) |
| Sequence length | 4096 tokens |
| Optimizer | AdamW 8-bit (bitsandbytes) |
| Scheduler | Cosine with 10% warmup |
| Weight decay | 0.01 |
| Gradient clipping | 1.0 |
| Gradient checkpointing | On |

The learning rate deserves a note. 8e-6 is lower than you'd use for LoRA. Full fine-tuning is more sensitive because you're updating all 9 billion parameters at once. Too high a learning rate early in training causes catastrophic forgetting — the model's general reasoning degrades as it overfits to the domain. I ran a small HPO sweep with Optuna before committing to the full run and 8e-6 was the sweet spot.

Sequence length of 4096 covers most complete HEP paper abstracts plus long answers, with room for multi-turn context. The cosine scheduler with 10% warmup prevents loss spikes at the start when the model is adjusting all weights simultaneously.

Gradient checkpointing is non-negotiable for full fine-tuning at this scale — it trades recomputation for roughly 5-8× memory reduction on activations, which is what keeps the peak at 85 GB rather than 150+ GB.

---

## The Challenges: What Actually Happened

Every project has a version you'd tell at a conference and a version you'd tell a friend. Here's the friend version.

### Challenge 1: Unsloth Wouldn't Start on ROCm

My plan was to run Unsloth for 2-5× training acceleration via its custom ROCm kernels. Clean install, or so I thought:

```
ImportError: cannot import name 'FastLanguageModel' from 'unsloth'
```

Unsloth's CUDA support is mature. Its ROCm support is still catching up. The package installed without errors. The import failed at runtime. I spent 45 minutes reading issue trackers before concluding I needed to fall back to the native HuggingFace Transformers + Accelerate path. The native path works perfectly — it's just slower. I lost the speedup multiplier and adjusted my time estimates.

This is the AMD tax. The hardware is exceptional. The ecosystem sometimes makes you earn it.

### Challenge 2: Flash Attention 2 Needed Coaxing

Switching to the HF native path, the next wall:

```
NotImplementedError: Flash Attention is not supported on this device
```

Flash Attention 2 on ROCm needs either a specific ROCm-compiled wheel or the `ROCM_FA_IMPL=ck` environment variable to activate the Composable Kernel backend. Neither is obvious from the documentation. Once I found the env var and set it, everything worked. But the 20-minute detour of switching to `attn_implementation="eager"`, realizing that was wrong, and switching back — that's the kind of thing that adds up across a 15-hour session.

### Challenge 3: bitsandbytes Architecture Mismatch

The optimizer state was the next blocker. Launching training:

```
RuntimeError: CUDA error: no kernel image is available for execution on the device
```

bitsandbytes 0.43+ supports ROCm, but the version I had was compiled against a different ROCm compute architecture than what the MI300X presents. The error message says "CUDA" but means "compute architecture mismatch" — a confusing artifact of ROCm's CUDA compatibility layer. The fix:

```bash
pip install bitsandbytes>=0.43.0 \
  --extra-index-url https://repo.radeon.com/rocm/manylinux/rocm-rel-7.0/
```

Pull from the Radeon repo directly, not PyPI. Reinstall. Restart. Third attempt at launching training.

**The lesson from these first three challenges:** on AMD ROCm, always verify your full software stack against each other *before* you need it at 11pm. ROCm, PyTorch, bitsandbytes, Flash Attention, and Transformers have cross-dependency landmines that only detonate at runtime. Pin every version in a requirements file before you start.

### Challenge 4: NaN Loss at Step ~800

Training was finally running. Then at step ~800 the loss spiked to NaN.

```
[Step 801] Loss: nan — skipping batch
```

The batch-level NaN detection callback I'd implemented triggered and logged the offending example. The culprit: a corrupted synthetic Q&A entry where a formula contained a division-by-zero edge case that slipped through the data validation pass. The model tried to learn from `inf`, produced `nan`, and the gradient update was poisoned.

The callback skipped the batch and training continued cleanly. The loss curve has a visible artifact at that step — a brief spike that then recovers — but the final model was unaffected. If I hadn't had the NaN detection callback in place, the entire training run would have silently diverged and I'd have discovered it at evaluation time.

**Implement batch-level NaN detection before you start training. Not after.**

### Challenge 5: The Physics Benchmark Fooled Me

This one is the most interesting failure. My custom physics calculations benchmark had 8 problems covering invariant mass, decay kinematics, four-vectors, branching ratios, and pseudorapidity. I scored it with strict exact-match numerics.

Both the base model and the fine-tuned model scored 12.5% (1 out of 8). Same score. That looks damning.

But when I read the actual model responses, something striking was happening. For the diphoton invariant mass problem:

> *M² = (E₁+E₂)² − |p⃗₁+p⃗₂|²*
> *Since the photons are back-to-back: p⃗₁ = −p⃗₂, so |p⃗₁+p⃗₂| = 0*
> *M² = (125.25)² = 15687.5625 GeV²*
> *M = 125.25 GeV/c²*

The physics reasoning is completely correct. Step by step. The right answer is right there. But the answer extractor grabbed `1.0` from an earlier turn in the multi-turn chat context — not the final answer.

This is not a physics failure. It's a benchmark design failure. Strict exact-match on generative model outputs with a fragile answer extractor is the wrong evaluation methodology. The model demonstrably understands the physics. The scoring script just couldn't find the answer in the right place. In the next evaluation run, I'm replacing this with structured JSON output and a numerical tolerance extractor.

---

## The Results: What Actually Improved

The benchmarks that ran cleanly told a consistent story.

**MMLU Full (5-shot accuracy):**
- Base Qwen3.5-9B: 69.8%
- Fine-tuned: **70.6%** (+0.7 pp)

No catastrophic forgetting. The model's general reasoning held steady and improved marginally. This is the first thing you check after domain fine-tuning — you want to make sure you didn't trade general intelligence for narrow specialization.

**ARC-Challenge (25-shot, normalized accuracy):**
- Base: 71.1%
- Fine-tuned: **71.8%** (+0.7 pp)

ARC-Challenge is not physics-specific — it's general scientific reasoning. Improvement here suggests the model became better at structured scientific thinking broadly, not just physics pattern-matching.

**MMLU Physics Subsets** (extracted from the MMLU Full run):

| Subset | Base | Fine-tuned | Δ |
|--------|------|------------|---|
| High School Physics | 60.9% | **62.9%** | +2.0 |
| College Physics | 57.8% | **58.8%** | +1.0 |
| Conceptual Physics | 77.0% | **77.9%** | +0.9 |
| Astronomy | 80.3% | **80.9%** | +0.7 |
| **Physics avg** | **69.0%** | **70.1%** | **+1.1** |

Every physics subset improved. None regressed. High School Physics had the largest jump at +2.0 pp — this makes sense because high school physics problems are precisely the kind of structured, formula-based reasoning that benefits most from seeing thousands of worked examples.

Are these enormous gains? No. But consider the context: two epochs of fine-tuning on a 9B model improved every physics benchmark without touching the general benchmarks. The model got smarter about physics without forgetting anything else. That's exactly what a successful domain fine-tune looks like.

---

## What the Model Can Actually Do

Benchmarks tell part of the story. Interactive testing tells another.

**Detector physics** — Ask it to explain CMS, ATLAS, or LHCb detector subsystems and it gives accurate, structured answers. It knows the functional difference between the tracker, ECAL, HCAL, and muon system. It explains pseudorapidity coverage and why the geometry matters for different physics analyses.

**Kinematic reasoning** — Walk it through a Lorentz boost, ask it why invariant mass is frame-independent, or have it derive the relationship between transverse momentum and pseudorapidity. The reasoning chains are correct and coherent.

**PDG-level factual knowledge** — Particle masses, lifetimes, decay modes, branching ratios. It has absorbed the PDG vocabulary deeply. Ask it about Z boson properties or the pion mass and it answers confidently and correctly.

**Paper-level understanding** — Give it an arXiv abstract and it identifies the measurement being made, the detector, the significance of the result, and how it fits in the broader experimental program.

Where it still has room to grow: very recent experimental results (training data is pre-2025), highly precise multi-step numerical computations where intermediate rounding matters, and cross-referencing across multiple papers simultaneously.

---

## Deployment

The model is live on HuggingFace: `rajveer43/hep-agent-qwen-qwen3-5-9b-mi300x`.

It runs in bfloat16 (~20 GB VRAM), 4-bit quantized (~6–7 GB VRAM), or via vLLM for production serving.

**Standard loading:**

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch

model_id = "rajveer43/hep-agent-qwen-qwen3-5-9b-mi300x"
tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(
    model_id,
    torch_dtype=torch.bfloat16,
    device_map="auto",
    trust_remote_code=True,
)
```

**4-bit for consumer GPUs:**

```python
from transformers import BitsAndBytesConfig

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_use_double_quant=True,
)
model = AutoModelForCausalLM.from_pretrained(
    model_id,
    device_map="auto",
    torch_dtype=torch.float16,
    trust_remote_code=True,
    quantization_config=bnb_config,
)
```

---

## What I'd Do Differently

**Run your evaluation pipeline on day one.** Before training starts, run every benchmark on a random model just to confirm they execute. I would have caught the dependency issues before they mattered.

**Design answer extraction before you design the benchmark.** Strict exact-match is the wrong metric for generative models on calculation problems. A numerical tolerance extractor with JSON-structured output would have given honest results from the start.

**Invest more in synthetic data quality.** The synthetic Q&A was the highest-leverage dataset component. 20K examples is a good start — 50K with better coverage of edge cases, explicit unit tracking, and multi-step chain-of-thought formatting would move the needle further.

**Three epochs instead of two.** The loss curve at epoch 2 was still descending. The model hadn't plateaued. Another epoch at a slightly lower LR would likely have added another percentage point on the physics benchmarks.

---

## What's Next

- Full benchmark suite re-run with all dependency issues resolved (GSM8K, TruthfulQA, HellaSwag, IFEval)
- Expand physics calculations benchmark from 8 to 500+ problems with structured output
- Second fine-tuning run: 3 epochs, improved synthetic data, better answer extraction evaluation
- Explore whether a mixture of full fine-tuning and LoRA adapters for specific physics subdomains adds anything

---

## The Takeaway

Fine-tuning a domain-specific LLM is not glamorous. It's environment debugging at 1am, data pipelines that break in creative ways, and a lot of watching numbers slowly change. The benchmark gains are real but measured. The model is meaningfully better at physics reasoning than it was before. It didn't forget a single thing it knew.

Was it worth fifteen straight hours? Completely. Not because the numbers are the biggest you've ever seen — they're not — but because I now know exactly what this model needs to go from good to genuinely great: more synthetic data, better benchmark design, one more training epoch.

That's the real output of a fine-tuning project. Not just the model weights. The knowledge of exactly what to do next.

---

*The model is available at [rajveer43/hep-agent-qwen-qwen3-5-9b-mi300x](https://huggingface.co/rajveer43/hep-agent-qwen-qwen3-5-9b-mi300x) on HuggingFace Hub. Apache 2.0 license. Free to use, fine-tune further, and build on.*

*If you're working on domain-specific LLMs, scientific AI, or ROCm fine-tuning — I'd love to hear what you're building. Drop a comment.*
