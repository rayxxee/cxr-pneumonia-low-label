# CS320 Project P06 — 7-Minute Presentation Script & Individual Viva Preparation Guide

**Project Title:** Label-Efficient 3-Class Pediatric Pneumonia Classification on Chest Radiographs Using 25% Training Labels  
**Course:** CS320 — Artificial Neural Networks & Deep Learning (BSAI-2k24, Fall 2026), NUST SEECS  
**Format:** **7 minutes presentation (420 seconds across 8 slides) + 3 minutes Q&A**, followed by **individual viva**.  
**Educational Disclaimer:** All models, metrics, Grad-CAM overlays, and the `demo/app.py` interface are strictly for academic coursework and are **not** certified medical devices.

---

## How Speaking Time Is Divided (Only 3 Clean Handoffs, Zero Time Wasted)

In a strict 7-minute slot, passing the clicker back and forth mid-slide wastes 15–25 seconds. This schedule gives **every member substantial technical depth** with only **three clean transitions**:

| Speaker | Assigned Slides | Exact Time | Focus Area |
| :--- | :--- | :---: | :--- |
| **Member 1 (Rayyan)** | **Slide 1** (Intro), **Slide 7** (Error Analysis/Grad-CAM/Limits), **Slide 8** (Contributions & Demo) | **1 min 45 sec** (`30s + 60s + 15s`) | Clinical problem framing, confusion/failure modes, Grad-CAM shortcut proof, calibration, demo & wrap-up |
| **Member 2** | **Slide 2** (Dataset & Audit), **Slide 3** (Baseline CNN), **Slide 5** (Experimental Setup) | **2 min 15 sec** (`45s + 45s + 45s`) | Data audit, split shift, letterbox border shortcut, 93K scratch CNN ablations, anti-leakage protocol |
| **Member 3** | **Slide 4** (Proposed Approach), **Slide 6** (Results & Learning Curves) | **3 min 00 sec** (`90s + 90s`) | System architecture, ConvNeXt/RAD-DINO/LoRA/FixMatch math, Domain A & B results, 10% learning curve |
| **Total** | **Slides 1–8** | **7 min 00 sec** (`420s`) | Leaves full 3 minutes for panel Q&A |

---

## Part 1: Word-for-Word 7-Minute Presentation Script (Clear Spoken Language)

> **Tip for delivery:** Speak conversationally at a steady pace (~135 words/minute). Do not read bullet text word-for-word—explain the *story* behind the numbers so both an undergraduate peer and a PhD professor/clinician follow effortlessly.

---

### Slide 1 — Title & Problem Description (`0:00 – 0:30` | **30 seconds** | Speaker: **Member 1 / Rayyan**)

"Assalam-o-Alaikum and good morning everyone. We are Group [XX], presenting **Project P06**: *3-Class Pediatric Pneumonia Classification Using Only 25% Training Labels*.

Clinically, when a child arrives with respiratory distress, doctors use a chest X-ray to separate three states: **healthy lungs**, **bacterial pneumonia**—which needs urgent antibiotics—and **viral pneumonia**, where antibiotics do not help and cause drug resistance. Hospitals collect thousands of raw X-rays easily, but getting expert pediatric radiologists to label them is slow and expensive. Our goal is to solve this 3-class problem using **only a stratified 25% subset—1,104 labeled X-rays**—while keeping validation and test splits untouched. I will now hand over to [Member 2] to show what we discovered inside the dataset."

---

### Slide 2 — Dataset, Task & Critical Phase-1 Audit Discoveries (`0:30 – 1:15` | **45 seconds** | Speaker: **Member 2**)

"Thank you, Rayyan. We use the standardized **MedIMeta `pneumonia`** benchmark—5,856 grayscale $224\times 224$ pediatric X-rays from Kermany et al. Before training any neural network, we audited the dataset and uncovered three critical facts:

First, checking `patient_id`s and SHA-256 hashes confirmed **zero cross-split patient leakage**.  
Second, the official validation split is 52.8% `BACTERIA`, whereas the test split is 38.8% `BACTERIA` and 37.5% `NORMAL`—a highly significant distribution shift ($p = 1.9\times 10^{-9}$). Because raw accuracy would reward guessing `BACTERIA`, we select every model strictly by **unweighted validation Macro-F1**.  
Third, we discovered a major **black-border letterbox shortcut**: wider pneumonia X-rays have thicker black padding bars at the top and bottom. When we erased the entire $180\times 180$ chest cavity to zero and showed a linear classifier **only the outer 10% border**, it still hit **0.6785 Macro-F1** versus 0.3333 chance! So our models must prove they read lungs, not black bars."

---

### Slide 3 — Mandatory Scratch CNN Baseline (`E1`) & Initial Fixes (`1:15 – 2:00` | **45 seconds** | Speaker: **Member 2**)

"Our mandatory baseline, **E1**, is the randomly initialized 3-block scratch CNN from our proposal—just 93,059 parameters trained on raw pixels with standard cross-entropy.

At 25% labels, E1 reaches only **0.5878 Test Macro-F1**—more than 10 points below the 100%-label scratch reference E0 at 0.6912. Why does it fail? Two reasons: **minority viral collapse**—`VIRUS` F1 drops to 0.3339, with 54% of viral cases misclassified as bacterial—and **border cheating**, with 48% of its Grad-CAM energy sitting in the outer 10% frame.

Interestingly, our first ablation **E2** gave an important negative result: adding data augmentation *alone* dropped this tiny scratch CNN to **0.5130**, because 93K random weights lack capacity to absorb geometric jitter. By contrast, switching solely to **class-weighted label smoothing** in **E3** equalized minority gradients and jumped **+7.1 points** to **0.6588**. Next, [Member 3] will explain our proposed architecture."

---

### Slide 4 — Proposed Approach: Two Unconfounded Domains (`2:00 – 3:30` | **90 seconds** | Speaker: **Member 3**)

"To build a rigorous comparison without confounding supervised learning and unlabeled data, we separated our methodology into two strict tracks, shown in our pipeline diagram:

In **Domain A**, models see **strictly the 1,104 labeled images**—nothing else.
- First, in **E7**, we transfer an ImageNet-pretrained **ConvNeXt-Tiny** backbone using differential learning rates—$5\times 10^{-5}$ on the backbone and $5\times 10^{-4}$ on the head—combined with X-ray-safe light augmentation and our winning class-weighted label smoothing loss.
- Second, because natural images still differ from grayscale X-rays, we compare frozen representations across **DenseNet-121**, **DINOv2**, multimodal **BiomedCLIP**, and **RAD-DINO**—a Vision Transformer pretrained via self-supervision *purely on chest radiographs*. Motivated by our Phase-1 border audit, we pair RAD-DINO with **`letterbox_trim`**, which crops dead black padding bars before embedding.
- Third, in **A4**, instead of fine-tuning all 86.9 million ViT weights—which overfits on 1,104 images—we inject **rank-8 LoRA adapters** into the attention query and value matrices, updating **just 297 thousand parameters, or 0.34%** of the model.

In **Domain B**, we test whether the remaining **3,311 training X-rays—with true labels completely stripped**—can push performance further. Warm-starting from E7, we compare fixed high-threshold **FixMatch** ($\tau = 0.95$ with an EMA teacher) against self-adaptive **FreeMatch with Distribution Alignment**, plus class-balanced self-training in RAD-DINO feature space. Every model passes through a validation-only Macro-F1 gate and post-hoc temperature scaling before touching the locked test set once."

---

### Slide 5 — Controlled Experimental Setup & Anti-Leakage Discipline (`3:30 – 4:15` | **45 seconds** | Speaker: **Member 2**)

"Briefly on experimental hygiene: every final configuration runs across **three nested stratified seeds—42, 123, and 2026**—with low pairwise overlap around 13–15%, so results never depend on one lucky 25% draw.

Our augmentations are anatomically safe: horizontal flips and mild $\pm 10^\circ$ rotations, with **no vertical flips** that would invert chest anatomy and no aggressive crops that cut peripheral lung opacities. Heavy runs executed on Google Colab L4 and T4 GPUs under FP16 mixed precision.

Most importantly, test independence is **enforced in code**: 20 automated `pytest` checks verify BatchNorm freezing and prove Domain B losses are mathematically invariant to hidden unlabeled labels, while `--final` writes a cryptographic hash to `test_access.log`—87 single-read entries, zero duplicates. Back to [Member 3] for the results."

---

### Slide 6 — Results & Comparative Analysis (`4:15 – 5:45` | **90 seconds** | Speaker: **Member 3**)

"Here is the complete 3-seed progression.

In **Domain A** (strictly 25% labels):
- Fine-tuned **ConvNeXt-Tiny (E7)** jumps from E1's **0.5878** to **0.8311 Test Macro-F1** ($p < 10^{-4}$), beating the **100%-label scratch CNN E0** (0.6912) by **14 points** using one-fourth the labels.
- Across foundation probes, accuracy scales cleanly with medical domain proximity: ImageNet DenseNet (0.7908) < natural-image DINOv2 (0.8181) < biomedical text-image BiomedCLIP (0.8548) < radiology-specific **RAD-DINO**.
- Our validation winner, **`X1_rad_dino_trim`**, reaches **0.8916 $\pm$ 0.0083 Test Macro-F1** and **0.9746 AUROC**—a **+30.2-point gain** over baseline E1 and **+6.1 points** over E7 ($p < 10^{-4}$). Notice `letterbox_trim` improved RAD-DINO validation F1 on every single seed because frozen ViTs pool all patch tokens, whereas fine-tuned ConvNeXt learned to ignore borders internally. Rank-8 **LoRA (A4)** matches at **0.8913 $\pm$ 0.0051** with the lowest variance in Domain A.
- Look at the learning curve on the right (**E10**): with **just 10% labels—442 X-rays**—frozen RAD-DINO (**0.8748**, trained in under 1 second on cached embeddings) beats the **100%-label scratch CNN** by **+18.4 points**!

In **Domain B** (adding 75% unlabeled images):
- On ConvNeXt, **FixMatch (`E8_fm`)** climbs +3.0 points over E7 to **0.8611**, achieving the lowest calibration error in our entire study (**ECE = 0.0398**), and significantly beats adaptive FreeMatch (0.8503, $p < 10^{-4}$).
- Self-training on raw RAD-DINO (**`X2_rd`**) hits the highest overall score at **0.8983**, though paired bootstrap shows its +0.0057 edge over supervised RAD-DINO ($p = 0.26$) is near linear saturation. Rayyan will now explain *why* these gains happened."

---

### Slide 7 — Error Analysis, Shortcut Proof, Limitations & Conclusion (`5:45 – 6:45` | **60 seconds** | Speaker: **Member 1 / Rayyan**)

"Thank you, [Member 3]. Numbers alone aren't enough in medical AI—we checked *how* errors changed and *where* models look.

First, in the confusion matrices on top, baseline E1 misclassified **54.1%** of `VIRUS` X-rays as `BACTERIA`. E7 and RAD-DINO cut that five-fold to **11.5%**, and `X1_rad_dino_trim` produces **zero false bacterial alarms on healthy lungs** (0 out of 234). Remaining high-confidence errors occur only along clinically ambiguous `NORMAL`$\to$`VIRUS` perihilar haze or dense `VIRUS`$\to$`BACTERIA` opacities with chest leads.

Second, did our models stop border cheating? Quantifying Grad-CAM across all 624 test scans proves E1 put **48.0%** of its attention in the outer 10% border—rising to **56.4% when wrong**, glowing bright red on black letterbox bars and `'R'` markers. E7 cut border energy by **42% relative** down to **0.2774**, shifting focus inside the ribcage.

Third, bottom right shows *why* FixMatch beat FreeMatch: starting from a strong E7 model, FreeMatch's adaptive threshold let in **99%** of unlabeled scans at only **81% purity** (~500 bacterial-viral errors), whereas FixMatch's strict 0.95 gate kept **93–97% purity**. Deduplicating near-identical test X-rays (`S1`, 606 kept) shifted F1 by at most 0.32%. Key limitations are single-hospital pediatric data, `val`/`test` class shift, and bacterial/viral X-ray overlap."

---

### Slide 8 — Individual Contributions & Educational Demonstration (`6:45 – 7:00` | **15 seconds** | Speaker: **Member 1 / Rayyan**)

"Finally, Slide 8 summarizes our individual contributions across auditing, supervised and foundation modeling, zero-leakage SSL, and Grad-CAM error analysis—and every member is prepared on the full codebase. We also built a runnable educational Gradio demo (`demo/app.py`) with calibrated probabilities, live Grad-CAM border-mass diagnostics, and non-clinical disclaimers. Thank you—we welcome your questions!"

---

## Part 2: Easy-Language + PhD-Level Intuition Cheat Sheet

Use these two-sentence explanations whenever an examiner asks **"Explain X intuitively and rigorously"**:

1. **Why Macro-F1 instead of Accuracy?**
   - *Simple intuition:* When one class (`BACTERIA`, 53% of `val`) is twice as common as `VIRUS` (24%), a lazy model can get decent accuracy while failing half the viral kids; Macro-F1 averages the three class F1 scores equally (`1/3 each`), so failing `VIRUS` immediately tanks the score.
   - *PhD nuance:* Because $\chi^2 = 40.19$ ($p = 1.88\times 10^{-9}$) proves prior shift $P_{\text{val}}(Y) \neq P_{\text{test}}(Y)$, unweighted Macro-F1 stabilizes model ranking against majority-prior drift across splits.

2. **What is the Black-Border Letterbox Shortcut?**
   - *Simple intuition:* In Kermany's hospital archive, pneumonia X-rays came from wider rectangular detector crops (median width/height $\approx 1.50$) than healthy scans ($\approx 1.22$). When MedIMeta shrunk every rectangle into a $224\times 224$ square without stretching the chest, wider images got thicker black bars at the top and bottom—so a naive CNN just measures black-bar thickness instead of lung infection!
   - *Proof from our repo:* Zeroing out the central $180\times 180$ pixels (`border_only_logreg`) gave **0.6785** Val Macro-F1, and scratch `E1` placed **47.98%** of its Grad-CAM energy in that outer 10% border (**56.39%** on errors).

3. **Why did Augmentation Alone (`E2`) Hurt the Baseline CNN, yet Help `ConvNeXt-Tiny` (`E7`)?**
   - *Simple intuition:* `BaselineCNN` has only 3 small `3x3` layers (93K weights) trained from random noise on 1,104 images; rotating and shifting images makes the target harder before the tiny network can even learn basic rib and lung edges (`0.5878 -> 0.5130`). `ConvNeXt-Tiny` (27.8M pretrained weights) already knows edges and textures, so augmentation prevents it from memorizing the 1,104 images (`0.8161 -> 0.8311`).

4. **Why did `letterbox_trim` Help Frozen `RAD-DINO` (`X1`), but Not Fine-Tuned `ConvNeXt-Tiny` (`E6/E7`)?**
   - *Simple intuition:* When `ConvNeXt-Tiny` is fine-tuned end-to-end, its convolutional weights actively learn to ignore dead zero-valued borders (proven by Grad-CAM border mass dropping to `0.2774`, `0.1338` on `NORMAL`). By contrast, a **frozen** Vision Transformer (`RAD-DINO`) cannot change its attention weights—it pools patch tokens over the whole $224\times 224$ grid—so trimming dead black border strips before feeding the ViT produces cleaner global embeddings across all 3 seeds (`0.7978 -> 0.8060` Val F1).

5. **How does Rank-8 LoRA (`A4_lora_raddino`) Work Mathematically?**
   - *Equation:* $h = W_0 x + \frac{\alpha}{r} B A x$, where $W_0 \in \mathbb{R}^{768\times 768}$ is frozen, $A \in \mathbb{R}^{8\times 768}$, $B \in \mathbb{R}^{768\times 8}$, $r=8, \alpha=16$.
   - *Parameter count math:* Each adapted linear projection (`query` and `value` in 12 ViT-B blocks = 24 matrices) adds $8\times 768 + 768\times 8 = 12{,}288$ weights. Across 24 matrices: $24 \times 12{,}288 = 294{,}912$ LoRA weights, plus the 3-class linear head $768\times 3 + 3 = 2{,}307$ weights $\Rightarrow$ **`297,219` trainable parameters** out of `86,877,699` (**`0.342%`**). Initializing $B=0$ means at step 0, $\Delta W = BA = 0$, preserving exact `RAD-DINO` features at initialization!

6. **Why did Fixed FixMatch (`E8_fm`) Beat Self-Adaptive FreeMatch+DA (`X3`)?**
   - *Simple intuition:* FreeMatch was designed for training *from scratch*, where confidence starts near $1/K$ and thresholds need to grow slowly. Because we warm-started from a strong `E7` model (`~83%` F1), `E7` was already fairly confident, causing FreeMatch's adaptive threshold to drop too low and accept **96–99%** of all unlabeled X-rays at **81–83% accuracy** (~500 `BACTERIA`<->`VIRUS` label errors per epoch). FixMatch's strict $\tau = 0.95$ gate only trusted the clearest **31–53%** of unlabeled X-rays at **93–97% accuracy**, avoiding confirmation bias.

7. **What does Post-Hoc Temperature Scaling Do?**
   - *Simple intuition:* Dividing logits $z$ by a scalar $T > 0$ before softmax ($\text{softmax}(z/T)$) stretches or softens predicted confidence percentages so "85% confident" truly means "right 85% of the time" (cutting `E7` ECE `0.0751 -> 0.0412` and `E8_fm` to `0.0398`), **without changing any predicted class** because argmax order is unchanged when dividing by a positive number.
   - *Why did it slightly raise test ECE on `RAD-DINO`?* Because $T^*$ is fit on `val` (52.8% `BACTERIA`) and evaluated on `test` (37.5% `NORMAL`), so `val`-optimal temperature over-adjusts when the class distribution shifts.

---

## Part 3: Individual Viva Q&A Bank & Exact Code-Trace Pointers

During the individual viva, instructors frequently ask: *"Open your repository and trace where X happens."* Use this exact map:

| Viva Question / Topic | Exact File & Function in Repo | Key Facts to State |
| :--- | :--- | :--- |
| **1. Where is the 25% stratified subset built, and how do you prevent leakage?** | `p06/data.py` $\to$ `make_nested_stratified_subsets()` | Splits indices per class (`0, 1, 2`) using `np.random.default_rng(seed)` on `train` only (`4,415` $\to$ `1,104`: `290 N / 527 B / 287 V`). Nested: $S_{10\%} \subset S_{25\%} \subset S_{50\%} \subset S_{100\%}$. Saved in `results/subsets/subsets_seed{seed}.json`. `val` (`817`) and `test` (`624`) are loaded untouched. |
| **2. Prove `BaselineCNN` has exactly 93,059 parameters.** | `p06/models.py` $\to$ `class BaselineCNN` | Conv1 (`1->32`, $3\times 3$): $1\cdot 32\cdot 9 + 32 = 320$. Conv2 (`32->64`, $3\times 3$): $32\cdot 64\cdot 9 + 64 = 18{,}496$. Conv3 (`64->128`, $3\times 3$): $64\cdot 128\cdot 9 + 128 = 73{,}856$. Head (`128->3`): $128\cdot 3 + 3 = 387$. Sum: $320 + 18{,}496 + 73{,}856 + 387 = \mathbf{93{,}059}$. |
| **3. Where is Class-Weighted Label Smoothing (`weighted_ls`) implemented?** | `p06/train.py` $\to$ `build_criterion(loss_name="weighted_ls")` | Computes `inv_weights = N / (K * counts)` on the 25% subset and returns `nn.CrossEntropyLoss(weight=weights_t, label_smoothing=0.05)` (benchmarked alongside `LogitAdjustedLoss` and `FocalLoss`). |
| **4. How do you freeze BatchNorm during linear probing (`E5`)?** | `p06/models.py` $\to$ `PretrainedClassifier.train()` & `_freeze_bn_eval()` | Overriding `.train(mode)` keeps frozen backbone `BatchNorm2d` layers in `.eval()` mode so running mean/variance do not drift on small 32-image mini-batches. Tested in `tests/test_models_and_losses.py`. |
| **5. How do you guarantee Domain B SSL never peeks at the 75% true labels?** | `p06/data.py` $\to$ `class WeakStrongUnlabeledDataset` & `p06/semisup.py` | Unlabeled dataset physically omits `y` in training batches (returns only weak/strong image views). Verified by `tests/test_semisup_no_leak.py`, which randomizes the 75% ground-truth array and asserts identical training loss and gradients to $10^{-7}$. |
| **6. How is the single-read test-set lock enforced?** | `p06/train.py` $\to$ `save_final_test_evaluation()` & `results/test_access.log` | Test loader runs **only** when `--final` CLI flag is passed. Checks `results/test_access.log` first; if `(domain, exp_tag, seed)` already exists, raises `RuntimeError` before reading test metrics. Contains 87 unique lines (69 Domain A + 18 Domain B). |
| **7. How is LoRA injected into `RAD-DINO` without external black-box wrappers?** | `p06/models.py` $\to$ `class LinearWithLoRA`, `_inject_vit_lora()` & `PretrainedClassifier` | Wraps ViT self-attention `query` and `value` `nn.Linear` layers across all 12 transformer blocks with `LinearWithLoRA(rank=8, alpha=16.0)`, freezes base ViT weights, and feeds 3-channel replicated CXRs normalized with `RAD-DINO`'s exact `AutoImageProcessor` statistics. |
| **8. How are Grad-CAM and the outer-10% border-mass score computed?** | `p06/analysis.py` $\to$ `class TensorGradCAM` & `border_mass_score()` | Attaches `.register_forward_hook` and tensor `.register_hook` directly to target spatial feature tensors (`features` in `BaselineCNN` / `ConvNeXt-Tiny`), global-average-pools gradients $\alpha_k = \frac{1}{HW}\sum_{i,j}\frac{\partial y^c}{\partial A^k_{ij}}$, computes $\mathrm{ReLU}(\sum_k \alpha_k A^k)$, upsamples to $224\times 224$, and divides outer $22$~px CAM energy by total CAM energy. |
| **9. Why does `RAD-DINO` score higher on `test` (`0.8916`) than `val` (`0.8060`)?** | `reports/data_audit.md` & Table 1 | Not overfitting or leakage! `val` has only `23.01%` `NORMAL` and `52.75%` `BACTERIA`, whereas `test` is balanced (`37.50%` `NORMAL`, `38.78%` `BACTERIA`). Because `RAD-DINO` achieves `0.9445` F1 on `NORMAL` and has tighter `BACTERIA`/`VIRUS` calibration on balanced priors, Macro-F1 rises naturally on the more balanced test set. |
| **10. Why wasn't `E9` (scratch SimCLR on 4,415 CXRs) or TPU `torch_xla` used?** | `implementation.md` §9.3 & `reports/env.md` | `E9` was pre-designated stretch/first-to-drop because 4,415 images is too small for scratch contrastive pretraining compared to large-scale radiology SSL (`RAD-DINO` `0.8916`) and FixMatch (`0.8611`). Cloud TPUs require static batch shapes (`drop_last=True`, altering exact `1,104` subset counts) and pay 30–90s XLA graph compile overhead on 18-batch epochs. |
