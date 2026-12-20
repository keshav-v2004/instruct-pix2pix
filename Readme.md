# Optimizing Instruction-Guided Image Editing Pipelines: Overcoming the Structural Limitations of InstructPix2Pix

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/keshav-v2004/instruct-pix2pix/blob/main/instruct2pix_Final.ipynb)

Computer Vision (COCSC601) project, Department of Computer Science and Engineering, Netaji Subhas University of Technology (NSUT), New Delhi.

Keshav Verma
2023UCS1536
CSE-1

---

## Overview

Instruction-guided diffusion models such as **InstructPix2Pix** (IP2P) let users edit images with plain natural-language commands. However, treating every semantic and structural edit as an end-to-end generative process introduces severe architectural bottlenecks.

This project organizes the limitations of the baseline into a six-point framework (L1 to L6), then develops and evaluates three pipeline iterations, from the baseline to a highly optimized final architecture. Each limitation is mapped to a dedicated module that can be toggled independently, so every fix can be studied as part of an ablation.

## Table of Contents

1. [Problem Statement](#1-problem-statement)
2. [Base Paper and Its Limitations](#2-base-paper-and-its-limitations)
3. [Pipeline Architecture](#3-pipeline-architecture)
4. [Methodology](#4-methodology)
5. [Contributions and Novelty](#5-contributions-and-novelty)
6. [Results](#6-results)
7. [Notebook in This Repository](#7-notebook-in-this-repository)
8. [Quick Start](#8-quick-start)
9. [Repository Structure](#9-repository-structure)
10. [Authors](#10-authors)
11. [Reference](#11-reference)

---

## 1. Problem Statement

The baseline model exhibits the following critical failure modes:

| Failure mode | Description |
| --- | --- |
| **Instruction fragility** | Generalization is constrained by the training data. Vague or short prompts (e.g. "add snow", "make it day") often give weak, ignored, or failed edits. |
| **Cross-attention leakage (semantic isolation)** | Cross-attention maps are continuous, so there are no hard spatial boundaries. Localized edits bleed into non-target background pixels and destroy the original context. |
| **Spatial rigidity and identity entanglement** | Diffusion models lack object permanence. When asked to move or swap objects, the model hallucinates duplicate subjects or merges identities (the "binding problem"). |
| **Typographic hallucinations** | Byte Pair Encoding (BPE) tokenization and Variational Autoencoder (VAE) compression crush high-frequency geometric detail, so legible, correctly spelled text cannot be generated. |
| **Resolution limits and societal bias** | The architecture is fixed to a 512 px ceiling, and it inherits and amplifies demographic stereotypes from its training data. |

---

## 2. Base Paper and Its Limitations

**Base paper:** InstructPix2Pix (IP2P) by Brooks et al., CVPR 2023. The authors generated a large dataset by combining a large language model (GPT-3) to write text edits with a text-to-image model (Prompt-to-Prompt) to produce the paired images. They trained a conditional diffusion model (an 8-channel U-Net) that takes an input image and a text instruction and predicts the edited image in a single forward pass.

**Limitations stated in the paper:**

- **Large spatial transformations:** the model struggles with moving the camera, zooming in, and moving or swapping object locations.
- **Dependence on base models (data quality and bias):** it is bottlenecked by Stable Diffusion and GPT-3/Prompt-to-Prompt, and inherits their biases, artifacts and limitations.
- **Counting and exact manipulation:** edits that require counting or exact topological manipulation are difficult.
- **Imperfect evaluation metrics:** automated metrics such as CLIP directional similarity fail to fully capture human preference.

### Our six-point problem framework

| ID | Limitation | Summary |
| --- | --- | --- |
| **L1** | Visual quality ceiling | Default schedulers and training regimes limit the maximum fidelity of the outputs. |
| **L2** | Dataset dependency (GPT-3/P2P ability limit) | Bottlenecked by phrasing and synthetic-data limitations. |
| **L3** | Lack of spatial reasoning | Cannot handle spatial transformations without semantic bleed. |
| **L4** | Inherited biases | Unchecked demographic biases from the foundational weights. |
| **L5** | Absence of robust evaluation metrics | A standard way to measure both adherence and preservation is needed. |
| **L6** | Resolution constraints | Fixed 512 px inference resolution degrades high-resolution input. |

---

## 3. Pipeline Architecture

Three pipeline iterations were developed and evaluated.

| Pipeline | Checkpoint | Dual CFG (image / text) | Scheduler and add-ons |
| --- | --- | --- | --- |
| Base | `timbrooks/instruct-pix2pix` | 1.5 / 7.5 | Euler or DDIM |
| MagicBrush | `magicbrush-jul7` | 1.0 / 12.0 | T5 expander, SAM masking, CLIP bias auditor |
| DPM-Solver++ + Karras | `magicbrush-jul7` | 1.0 / 12.0 | `DPMSolverMultistepScheduler`, Karras sigmas, plus all MagicBrush add-ons |

### 3.1 Base pipeline (`instruct2pix_Final`)

The baseline uses the standard `StableDiffusionInstructPix2PixPipeline` with the original `timbrooks/instruct-pix2pix` checkpoint.

- **Input:** the 4-channel latent of the input image is concatenated with 4-channel Gaussian noise to feed an 8-channel U-Net.
- **Guidance:** basic dual classifier-free guidance (CFG) with the paper's defaults: image guidance `sI = 1.5`, text guidance `sT = 7.5`.
- **Sampling:** standard Euler or DDIM schedulers.
- **Drawbacks:** prone to cross-attention leakage and instruction fragility.

### 3.2 MagicBrush pipeline (second-best result)

To address dataset limitations, the pipeline uses the MagicBrush architecture.

- **Drop-in checkpoint:** the base model is replaced with `magicbrush-jul7`. It uses the exact same 8-channel U-Net, so no retraining is required.
- **Tuned dual CFG:** image guidance lowered to `sI = 1.0` (more freedom to edit) and text guidance raised to `sT = 12.0` (stricter adherence to the prompt). This produced dramatically more visible edits, especially for style transfer.
- **T5 instruction expander:** translates vague user prompts into the specific phrasing the model prefers.
- **SAM (Segment Anything Model) integration:** segments the target object to provide hard spatial masking, restricting diffusion updates to specific regions and eliminating background cross-attention leakage.
- **CLIP bias auditor:** a post-hoc module that evaluates outputs for demographic skew.

### 3.3 DPM-Solver++ and Karras sigmas pipeline (best result)

The most successful architecture keeps the MagicBrush improvements and overhauls the noise-reduction process.

- **Advanced scheduler replacement:** `DPMSolverMultistepScheduler` replaces the standard Euler/DDIM schedulers.
- **Karras noise schedule:** `use_karras_sigmas=True`. Step sizes adjust dynamically during reverse diffusion, with larger steps in the high-noise regime and much finer, denser steps near the final low-noise state.
- **Synergy:** combined with `sI = 1.0` / `sT = 12.0` and SAM masking, DPM-Solver++ with Karras sigmas converged on markedly better visual fidelity. It bypassed the visual quality ceiling of the base model, giving sharper textures, zero background artifacting, and the highest adherence to complex text instructions in fewer inference steps.

### 3.4 Limitation resolution map (L1 to L6)

| Limitation | Resolved by |
| --- | --- |
| **L1** Visual quality ceiling | `DPMSolverMultistepScheduler`, Karras sigmas, and increased step counts |
| **L2** Dataset / ability limit | T5 instruction expander that turns short queries into robust phrasing |
| **L3** Lack of spatial reasoning | SAM masking that enforces strict spatial boundaries |
| **L4** Inherited biases | CLIP bias auditor for quantifiable detection of demographic drift |
| **L5** Absence of robust metrics | Dual-metric framework: CLIP (text-edit adherence) and LPIPS (structural preservation) |
| **L6** Resolution constraints | Tiled inference for high-definition output at any resolution instead of the native 256/512 px limit |

---

## 4. Methodology

The work is structured as a systematic ablation and optimization study.

1. **Baseline benchmarking:** established a baseline with the standard InstructPix2Pix notebook and documented failure cases across prompt types (style transfer, object addition, background replacement).
2. **Modular feature integration:** mapped the six limitations to specific programmatic solutions, built as modular blocks (SAM for masking, T5 for prompt expansion, tiled inference for resolution) that can be toggled independently.
3. **Checkpoint experimentation:** tested the `magicbrush-jul7` checkpoint against the base model, evaluating how different fine-tuning datasets affect instruction adherence.
4. **Scheduler tuning:** tested multiple diffusion schedulers and isolated DPM-Solver++ with Karras sigmas as the optimal point for this 8-channel latent space.
5. **Dual-metric evaluation:** instead of subjective visual quality, used CLIP (how well the text prompt was followed) and LPIPS (how well the unedited portions were preserved).
6. **Deterministic cut-and-fill:** subjects are extracted as RGBA tensors. The occluded background is reconstructed with the Telea algorithm (Fast Marching Method), which solves the Eikonal equation to propagate boundary pixels inward. Subjects are then deterministically translated or cross-pasted back onto the canvas.
7. **Hybrid typographic rendering:** exact text is rendered onto the image array with the Python Imaging Library (PIL) to guarantee perfect spelling. The composite then goes through an image-to-image latent blending pipeline with a low denoising strength to add realistic lighting and shadows without altering the characters' structure.

---

## 5. Contributions and Novelty

- **Dual-CFG sweet spots:** shifting `sI` to 1.0 and `sT` to 12.0 gives markedly better style-transfer results than the original authors' parameters.
- **SAM-guided spatial isolation:** removes cross-attention leakage by enforcing hard spatial boundaries during latent denoising.
- **Prompt robustness via LLMs:** a T5-based prompt expander sits between the user and the diffusion model to address instruction fragility.
- **Scheduler superiority:** `DPMSolverMultistepScheduler` with Karras sigmas is the best configuration found for 8-channel instruction-based U-Nets, raising the visual quality ceiling.
- **High-resolution scaling:** tiled inference breaks the 512 px limit without memory exhaustion.
- **Automated bias and quality auditing:** a CLIP-based bias auditor and a CLIP/LPIPS dual-metric suite for standardized benchmarking.
- **Overall novelty:** rather than retraining the model, the work combines a tuned checkpoint, a better sampler, and explicit non-generative modules for masking, spatial edits and text into one toggleable pipeline, evaluated with a dual metric.

---

## 6. Results

### 6.1 Colour editing

(a) Original image, (b) baseline: "Make the cat blue", (c) ours: "Make the cat red".

![Colour editing](results/01_color_editing.png)

### 6.2 Typographic rendering

(a) Original image, (b) baseline: "make the cat hold a sign...", (c) ours: deterministic text injection. The baseline sign is illegible, while our output renders "HELLO" with correct spelling.

![Typographic rendering](results/02_text_injection.png)

### 6.3 Scheduler comparison

(a) Original image, (b) baseline (PNDM), (c) MagicBrush pipeline, (d) ours (DPM-Solver++).

![Scheduler comparison](results/03_scheduler_comparison.png)

### 6.4 Deterministic spatial swap

(a) Original image, (b) baseline: "Swap the man and the woman", (c) ours: deterministic spatial swap. The baseline does not carry out the swap.

![Spatial swap](results/04_spatial_swap.png)

### 6.5 Watercolor style transfer: DPM-Solver++ with Karras sigmas vs. MagicBrush with SA Solver

Instruction: "make it look like a watercolor painting".

![Watercolor comparison](results/05_watercolor_comparison.png)

### 6.6 SAM-guided masked editing

Original image, SAM mask (red = edited region), and masked edit for "make the jacket look like it is made of leather". Left: DPM-Solver++ with Karras sigmas. Right: MagicBrush with SA Solver.

![SAM-guided masked edit](results/06_sam_masked_edit.png)

### 6.7 Full pipeline with all six limitations fixed

Instruction: "make it look like a Van Gogh painting". Left: DPM-Solver++ with Karras sigmas. Right: MagicBrush with SA Solver.

![All six limitations fixed](results/07_all_limitations_fixed.png)

---

## 7. Notebook in This Repository

`instruct2pix_Final.ipynb` implements an `InstructPix2PixSolver` class with four deterministic solvers built on top of the pretrained models:

| Solver | Fixes | How it works |
| --- | --- | --- |
| `solve_isolation(image, instruction)` | Edit leaking into the background | Runs InstructPix2Pix, extracts the object mask with `rembg`, and composites the edited object over the original background. |
| `solve_spatial(image, shift_x, shift_y)` | Moving objects | Cuts the object out as an RGBA sticker, heals the hole with OpenCV Telea inpainting, and pastes the object at the shifted position. |
| `solve_swap(image)` | Swapping two subjects | Splits the frame into left and right halves, extracts both subjects, erases and heals the background, and pastes each subject into the other half. |
| `solve_text(image, text, position, font_size)` | Illegible or misspelled text | Renders the exact text with PIL, then blends it with a low-strength (0.15) Stable Diffusion img2img pass. |

Models and libraries: `timbrooks/instruct-pix2pix`, `runwayml/stable-diffusion-v1-5`, `rembg`, OpenCV, Hugging Face `diffusers`.

The notebook has five cells: (1) dependency setup, (2) the solver class, (3) isolation and spatial demo, (4) person-swap demo, (5) text demo.

> **Scope note:** the notebook in this repository covers the four solvers above. The other components described in this README (MagicBrush checkpoint with tuned CFG, T5 instruction expander, SAM masking, CLIP bias auditor, tiled inference, DPM-Solver++ with Karras sigmas, and the CLIP/LPIPS evaluation) are documented in the project report.

---

## 8. Quick Start

1. Click the **Open In Colab** badge at the top of this page.
2. Select a GPU runtime (**Runtime, Change runtime type, T4 GPU**).
3. Run Cell 1 to install dependencies, then restart the runtime if Colab asks you to.
4. Run Cells 2 to 5 in order.

---

## 9. Repository Structure

```
instruct-pix2pix/
├── README.md
├── instruct2pix_Final.ipynb
└── results/
    ├── 01_color_editing.png
    ├── 02_text_injection.png
    ├── 03_scheduler_comparison.png
    ├── 04_spatial_swap.png
    ├── 05_watercolor_comparison.png
    ├── 06_sam_masked_edit.png
    └── 07_all_limitations_fixed.png
```

---

## 10. Authors

Keshav Verma, Department of Computer Science and Engineering, Netaji Subhas University of Technology, New Delhi.

---

## 11. Reference

T. Brooks, A. Holynski, and A. A. Efros, "InstructPix2Pix: Learning to Follow Image Editing Instructions," in *Proc. IEEE/CVF Conf. Computer Vision and Pattern Recognition (CVPR)*, 2023.
