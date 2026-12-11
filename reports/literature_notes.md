# Literature Notes (`reports/literature_notes.md`)

All entries below were fetched and read via `scripts/fetch_literature.py` (backed by `results/literature_raw.json` from arXiv, CrossRef, and OpenAlex APIs). Preprints are explicitly labeled as preprints.

## 1. Dataset, Splits & Label Provenance

1. **MedIMeta (Peer-reviewed: *Scientific Data*, 2025)**
   - **Authors:** Stefano Woerner, Arthur Jaques, Christian F. Baumgartner
   - **Link:** https://doi.org/10.1038/s41597-025-04866-4 (preprint: http://arxiv.org/abs/2404.16000v2)
   - **Verified claim (abstract):** Introduces MedIMeta with 19 medical imaging datasets across 10 domains and 54 medical tasks standardized for PyTorch/ML frameworks, with technical validation via fully supervised and cross-domain few-shot learning baselines.
   - **Project use:** Defines our standardized `224x224` `pneumonia` dataset and predefined `train`/`val`/`test` splits (`4415`/`817`/`624`).

2. **Kermany et al. (*Cell*, 2018)**
   - **Title:** *Identifying Medical Diagnoses and Treatable Diseases by Image-Based Deep Learning*
   - **Authors:** Daniel S. Kermany, Michael Goldbaum, Wenjia Cai, Carolina C.S. Valentim, Huiying Liang, Sally L. Baxter, Alex McKeown, Ge Yang, et al.
   - **Link:** https://doi.org/10.1016/j.cell.2018.02.010
   - **Verified bibliographic note (`data/info.yaml` + CrossRef/OpenAlex):** Source dataset for MedIMeta `pneumonia` (`5,856` pediatric chest X-ray images, Mendeley Data V2 `10.17632/rscbjbr9sj.2`). Note: CrossRef/OpenAlex metadata lacked the full text abstract (`crossref_abstract=""`); clinical grading specifics (two expert physicians + third expert checking test set, pediatric ages 1–5 from Guangzhou Women and Children's Medical Center) require reading the full *Cell* 2018 text if cited in detail, and remain summarized as source metadata only.

## 2. Foundation Models, Linear Probing & PEFT Under Label Scarcity

3. **Woerner & Baumgartner (Preprint: arXiv `2408.08058`, 2024)**
   - **Title:** *Navigating Data Scarcity using Foundation Models: A Benchmark of Few-Shot and Zero-Shot Learning Approaches in Medical Imaging*
   - **Link:** http://arxiv.org/abs/2408.08058v1
   - **Verified claim (abstract):** Benchmarked 16 pretrained foundation models across 19 medical imaging datasets. Found that **BiomedCLIP** (pretrained exclusively on medical data) performed best on average for very small training set sizes, large LAION-2B CLIP models performed best with slightly more samples, and simply fine-tuning an ImageNet-pretrained **ResNet-18** performed similarly once more than ~5 examples per class were available.
   - **Project use:** Motivates testing `X1` frozen `BiomedCLIP` vs `RAD-DINO` vs `DINOv2` linear probes against `E5`/`E6` ImageNet CNNs (`resnet18`, `densenet121`, `convnext_tiny`) at our 25% budget (`287–527` samples/class) and across the `10%–100%` learning curve (`E10`).

4. **RAD-DINO (Preprint: arXiv `2401.10815`, 2024)**
   - **Title:** *Exploring scalable medical image encoders beyond text supervision*
   - **Authors:** Fernando Pérez-García et al. (Microsoft Health Futures)
   - **Link:** http://arxiv.org/abs/2401.10815v3 | Weights: https://huggingface.co/microsoft/rad-dino
   - **Verified claim (abstract):** Self-supervised biomedical image encoder pretrained solely on unimodal biomedical images (no text supervision); achieves similar or greater performance than biomedical language-supervised models across classification, semantic segmentation, and report generation benchmarks, and scales with training data diversity.
   - **Project use:** Primary domain-specific SSL vision encoder for `X1` linear probing and `A4` LoRA partial fine-tuning.

5. **BiomedCLIP (Preprint: arXiv `2303.00915`, 2023)**
   - **Title:** *BiomedCLIP: a multimodal biomedical foundation model pretrained from fifteen million scientific image-text pairs*
   - **Authors:** Sheng Zhang et al.
   - **Link:** http://arxiv.org/abs/2303.00915v3
   - **Verified claim (abstract):** Pretrained on PMC-15M (15M image-text pairs from 4.4M scientific articles); outperforms prior radiology-specific models such as BioViL on radiology tasks including RSNA pneumonia detection.
   - **Project use:** Primary vision-language foundation model in `X1` and `X2` frozen-embedding comparisons.

6. **DINOv2 on Radiology Benchmarks (Preprint: arXiv `2312.02366`, 2023)**
   - **Title:** *Evaluating General Purpose Vision Foundation Models for Medical Image Analysis: An Experimental Study of DINOv2 on Radiology Benchmarks*
   - **Authors:** Mohammed Baharoon, Waseem Qureshi, Jiahong Ouyang, Yanwu Xu, Abdulrhman Aljouie, Wei Peng
   - **Link:** http://arxiv.org/abs/2312.02366v4
   - **Verified claim (abstract):** Over 200 evaluations across X-ray, CT, and MRI comparing DINOv2 (self-supervised on 142M natural images) under kNN, few-shot, linear-probing, end-to-end fine-tuning, and parameter-efficient fine-tuning (PEFT), demonstrating strong cross-task generalizability.
   - **Project use:** Natural-image SSL ViT control (`facebook/dinov2-base`) alongside `microsoft/rad-dino`, and motivates `A4` LoRA PEFT (`<1%` trainable params) to prevent overfitting under 25% label scarcity.

## 3. Loss Design, Lung Cropping & Shortcut Learning

7. **Rajaraman et al. (Preprint: arXiv `2109.14433`, 2021)**
   - **Title:** *Multi-loss ensemble deep learning for chest X-ray classification*
   - **Authors:** Sivaramakrishnan Rajaraman, Ghada Zamzmi, Sameer Antani
   - **Link:** http://arxiv.org/abs/2109.14433v3
   - **Verified claim (abstract):** Studies 3-class pediatric CXR classification (`normal`, `bacterial`, `viral`), notes plain cross-entropy biases toward the majority class, benchmarks multi-class loss functions, and performs localization studies to verify models focus on disease manifestations rather than irrelevant regions.
   - **Project use:** Motivates `E3`/`E4`/`E7` class-weighted / label-smoothed / logit-adjusted losses and localization checks (`Grad-CAM`).

8. **DeGrave, Janizek, Lee (Peer-reviewed: *Nature Machine Intelligence*, 2021)**
   - **Title:** *AI for radiographic COVID-19 detection selects shortcuts over signal*
   - **Link:** https://doi.org/10.1038/s42256-021-00338-7
   - **Verified claim (abstract):** Demonstrates via explainable AI that chest-radiograph classifiers routinely exploit non-pathological confounding factors ("shortcuts") rather than lung pathology, and argues explainability audits are essential.
   - **Project use:** Directly supports our Phase 1 shortcut probe finding (`0.6785` border-only val macro-F1 from black letterbox padding), mandatory Grad-CAM border-mass audit, and controlled `A1` letterbox-trim / `A2` intensity-norm ablations.

## 4. Semi-Supervised Learning Under Class Imbalance (Separate Domain B)

9. **FixMatch (Preprint: arXiv `2001.07685`, 2020)**
   - **Title:** *FixMatch: Simplifying Semi-Supervised Learning with Consistency and Confidence*
   - **Authors:** Kihyuk Sohn et al.
   - **Link:** http://arxiv.org/abs/2001.07685v2
   - **Verified claim (abstract):** Combines weak-to-strong consistency regularization with fixed high-confidence pseudo-labeling ($\tau$), reaching `94.93%` on CIFAR-10 with 250 labels and `88.61%` with 40 labels.
   - **Project use:** Standard SSL baseline (`E8_fm`) in Domain B.

10. **Zenk et al. (Peer-reviewed: *Bildverarbeitung für die Medizin*, 2022)**
    - **Title:** *Realistic Evaluation of FixMatch on Imbalanced Medical Image Classification Tasks*
    - **Link:** https://doi.org/10.1007/978-3-658-36932-3_61
    - **Project use:** Highlights failure modes of standard fixed-threshold FixMatch on class-imbalanced medical datasets, motivating our comparison against distribution-aligned and class-adaptive SSL (`X3`, `X2`).

11. **ReMixMatch (Preprint: arXiv `1911.09785`, 2019) & FreeMatch (Preprint: arXiv `2205.07246`, 2022)**
    - **Links:** http://arxiv.org/abs/1911.09785v2 | http://arxiv.org/abs/2205.07246v3
    - **Verified claims (abstracts):** ReMixMatch introduces *Distribution Alignment* (aligning unlabeled marginal predictions to the labeled class prior). FreeMatch introduces *Self-Adaptive Thresholding* (adjusting confidence cutoffs by learning status) and *Self-Adaptive Class Fairness Regularization*, boosting imbalanced SSL and reducing error rate over FlexMatch by `5.78%` (CIFAR-10 1-label/class), `13.59%` (STL-10 4-labels/class), and `1.28%` (ImageNet 100-labels/class).
    - **Project use:** Directly informs `X3` (Distribution-Aligned + Class-Adaptive FixMatch/FreeMatch) in Domain B so minority/harder classes (`VIRUS` vs `BACTERIA`) are not starved of pseudo-labels.

## 5. Calibration

12. **Guo et al. (ICML 2017 / arXiv `1706.04599`)**
    - **Title:** *On Calibration of Modern Neural Networks*
    - **Link:** http://arxiv.org/abs/1706.04599v2
    - **Verified claim (abstract):** Deep networks with higher capacity, BatchNorm, and low weight decay are often overconfident/miscalibrated; single-parameter **temperature scaling** on validation logits is an effective post-processing calibration method without altering argmax accuracy.
    - **Project use:** Basis for 15-bin ECE evaluation and validation-fitted temperature scaling applied once to `--final` test logits.
