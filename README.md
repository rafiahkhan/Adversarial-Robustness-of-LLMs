# Adversarial Robustness of LLMs

> **Based on:** *Assessing Adversarial Robustness of Large Language Models: An Empirical Study* — Yang et al., 2024

---

## Overview

This project evaluates the **adversarial robustness** of transformer-based language models on binary sentiment classification tasks. Models are attacked using a **DeepFool-inspired embedding-space word substitution attack** and evaluated across in-domain and cross-domain transfer settings. Two robustness-enhancing techniques are applied: **Label Smoothing** and **8-bit Quantization (LLM.int8)**.

The core research question: *How robust are small-to-medium transformer LLMs to targeted adversarial word substitutions, and does that robustness generalise across domains?*

---

## Models

Three transformer architectures are benchmarked:

### 1. `google/t5-small` — T5-Small (Seq2Seq)
- **Architecture:** Encoder-Decoder (Text-to-Text Transfer Transformer)
- **Task framing:** Input prefixed with `"sentiment classification: ..."` → decoder generates `"positive"` or `"negative"` as a text sequence
- **LoRA:** (full decoder fine-tuning — `lm_head`, `decoder.block`, `final_layer_norm` unfrozen)
- **Quantization:** 8-bit via `LLM.int8()` (CUDA), full precision fallback on CPU
- **Parameters:** ~60M

### 2. `facebook/opt-125m` — OPT-125M (Causal LM + LoRA)
- **Architecture:** Decoder-only autoregressive transformer
- **Task framing:** Prompted as `"Review: {text}\nSentiment:"` → next generated token decoded as the label
- **LoRA:** (`r=16`, `alpha=32`, `dropout=0.1`, targets: `q_proj`, `v_proj`)
- **Quantization:** 8-bit via `LLM.int8()`
- **Parameters:** ~125M total (LoRA adds ~1–2M trainable)

### 3. `google/t5-small` — T5-Small + LoRA (Seq2Seq + LoRA)
- **Architecture:** Same encoder-decoder as T5-Small
- **Task framing:** Identical to T5-Small
- **LoRA:** (`r=16`, `alpha=32`, `dropout=0.1`, targets: `q`, `v`)
- **Quantization:** 8-bit via `LLM.int8()`
- **Purpose:** Tests whether parameter-efficient fine-tuning changes adversarial behaviour vs full fine-tuning

---

## Datasets

| Dataset | Source | Train Samples | Test Samples | Domain |
|---|---|---|---|---|
| IMDB | `huggingface: imdb` | 800 | 200 | Long-form movie reviews |
| SST-2 | `huggingface: glue/sst2` | 800 | 200 | Short syntactic sentences |

All subsets are randomly sampled with `seed=42` for reproducibility.

---

## Methodology

### Label Smoothing (`LS = 0.1`)

Standard cross-entropy assigns full probability (1.0) to the correct class. Label smoothing redistributes 10% of that mass uniformly:

```
loss = (1 - α) × NLL + α × uniform_entropy     [α = 0.1]
```

**Hypothesis:** Overconfident predictions amplify adversarial vulnerability — the model becomes brittle to small perturbations near decision boundaries. Softening targets reduces this overconfidence, raising the cost of adversarial flipping.

### 8-bit Quantization (LLM.int8)

All models are loaded with `BitsAndBytesConfig(load_in_8bit=True, llm_int8_threshold=6.0)`, replicating the quantization scheme from Yang et al. (2024). `prepare_model_for_kbit_training` is applied before LoRA injection to ensure gradient flow through quantized layers.

### DeepFool Geometry Attack

A unified embedding-space attack applied consistently to all models:

1. **Gradient scoring** — compute gradient norms w.r.t. input embeddings; rank tokens by influence magnitude
2. **Candidate retrieval** — for the highest-influence token, find top-K nearest neighbours in embedding space with cosine similarity ≥ ε
3. **Geometric selection** — pick the candidate that maximises the projection of its embedding delta onto the gradient direction; this implements eq. (3) from Yang et al.: `m = argmax |p_ij| / ||v_ei||`
4. **Iterative substitution** — repeat for `N_ATTACK_ITER` rounds

| Hyperparameter | Value |
|---|---|
| Cosine similarity threshold (ε) | 0.7 |
| Top-K neighbours | 10 |
| Attack iterations | 3 |
| Max sequence length | 256 |

---

## Evaluation Settings

| Setting | Train | Test | Type |
|---|---|---|---|
| 1 | IMDB | IMDB | In-domain |
| 2 | SST-2 | SST-2 | In-domain |
| 3 | IMDB | SST-2 | Cross-domain |

### Metrics

| Metric | Description |
|---|---|
| **Clean Accuracy** | Accuracy on unperturbed test samples |
| **ASR** | Attack Success Rate — fraction of correct predictions flipped by the attack *(lower = more robust)* |
| **Replacement Rate** | Average number of token substitutions per sample |

---

## Results & Discussion

### In-Domain Performance (Settings 1 & 2)

All three models achieve reasonable clean accuracy on in-domain test sets. **T5-Small + LoRA** consistently matches or exceeds vanilla T5-Small, suggesting that LoRA's parameter efficiency does not compromise discriminative power and may provide mild implicit regularisation through constrained update rank.

**OPT-125M**, despite being the largest model, can underperform on in-domain IMDB. Its causal (left-to-right) architecture processes the sentiment signal less efficiently than T5's bidirectional encoder, which sees the full input context before producing a label.

Label smoothing provides a consistent reduction in ASR across all models and settings, confirming the hypothesis: reducing output overconfidence increases the perturbation cost needed to flip a prediction.

### Cross-Domain Generalisation (Setting 3: IMDB → SST-2)

A consistent **accuracy drop** is observed in the cross-domain setting across all models. IMDB reviews are typically long, informal, and noisy, while SST-2 sentences are short, clean, and syntactically structured. A model trained to detect sentiment in verbose movie reviews learns distributional features that do not fully transfer to crisp, clipped newspaper excerpts.

Paired permutation significance tests (N = 5,000 permutations) confirm the in-domain vs cross-domain accuracy gap is **statistically significant** for most models, ruling out random variance as the cause. The domain gap metric `(SST-2 in-domain acc − IMDB→SST-2 cross-domain acc)` quantifies this per model.

### Model-Wise Observations

**T5-Small (no LoRA)**
Shows moderate clean accuracy and moderate ASR. Full fine-tuning of decoder layers enables strong task adaptation, but without LoRA regularisation the model is marginally more susceptible to gradient-guided substitutions near its decision boundary.

**OPT-125M (Causal LM + LoRA)**
Displays a distinctive vulnerability profile. The attack only needs to flip a single next-token prediction rather than a full generated sequence, meaning a well-targeted substitution near the end of the prompt can be highly effective. This results in a comparatively high ASR in some settings despite a low replacement rate — one substitution, strategically placed, is sufficient. This aligns with findings in Yang et al. that causal LMs exhibit qualitatively different adversarial behaviour from seq2seq models.

**T5-Small + LoRA**
Generally the most balanced model across all three settings. LoRA restricts parameter updates to low-rank subspaces of the attention projection matrices (`q`, `v`), acting as a structural regulariser. This translates to more consistent cross-domain accuracy and competitive adversarial robustness without increasing inference cost.

### Key Takeaways

- **Label Smoothing is a partial defence** — it reduces ASR consistently but does not eliminate adversarial vulnerability. It is best understood as a complementary technique rather than a standalone solution.
- **Seq2Seq models transfer better cross-domain** than causal LMs for sentence-level sentiment classification.
- **LoRA improves robustness consistency** without sacrificing clean accuracy, making it a practically attractive choice for deployment under adversarial conditions.
- **Domain shift is a significant and independent robustness factor** — even without adversarial attack, cross-domain accuracy drops substantially, and the drop compounds under attack.
- **The replacement rate reveals attack efficiency**: OPT achieves high ASR with fewer substitutions; T5 models require more replacements for a similar success rate, indicating the seq2seq prediction is harder to destabilise at the word level.

---

## Setup & Usage

### Requirements
- Python ≥ 3.9
- CUDA GPU recommended (8-bit quantization requires CUDA; CPU fallback uses full precision automatically)

### Install

```bash
git clone https://github.com/rafiahkhan/Adversarial-Robustness-of-LLMs.git
cd Adversarial-Robustness-of-LLMs
pip install -r requirements.txt
```

### Run

```bash
jupyter adversarial_robustness_llms.ipynb
```
Execute cells in order (1 → 8). The main experiment loop may take **30–90 minutes** on a GPU depending on hardware.
---

## Repository Structure

```
adversarial-robustness-llm/
│
├── adversarial_robustness_llms.ipynb              # Full experiment notebook
├── README.md                           # This file
├── requirements.txt                    # Python dependencies

```

## Reference

```bibtex
@article{yang2024adversarial,
  title   = {Assessing Adversarial Robustness of Large Language Models: An Empirical Study},
  author  = {Yang et al.},
  year    = {2024}
}
```

---

## Acknowledgements

| Resource | Link |
|---|---|
| T5-Small | [huggingface.co/google-t5/t5-small](https://huggingface.co/google-t5/t5-small) |
| OPT-125M | [huggingface.co/facebook/opt-125m](https://huggingface.co/facebook/opt-125m) |
| IMDB Dataset | [huggingface.co/datasets/imdb](https://huggingface.co/datasets/imdb) |
| SST-2 Dataset | [huggingface.co/datasets/glue](https://huggingface.co/datasets/glue) |
| PEFT / LoRA | [github.com/huggingface/peft](https://github.com/huggingface/peft) |
| BitsAndBytes | [github.com/bitsandbytes-foundation/bitsandbytes](https://github.com/bitsandbytes-foundation/bitsandbytes) |

---

*For questions or issues, please open a GitHub Issue.*
