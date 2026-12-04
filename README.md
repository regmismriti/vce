# Auditing AI generalizability in capsule endoscopy using a source-aware evaluation

**Authors:** Smriti Regmi and Debesh Jha

**Affiliation:** Biomedical Perception & Intelligence Lab, Department of Computer Science, University of South Dakota, USA

---

## Overview

Video capsule endoscopy (VCE) is a non-invasive imaging technique used to examine the gastrointestinal (GI) tract and identify abnormalities such as ulcers, erosions, angiectasia, and bleeding.

Although deep learning models have demonstrated promising performance on established VCE benchmarks, reliable generalization remains challenging due to:

- Severe class imbalance.
- Limited source-video diversity.
- Visual redundancy between frames originating from the same recording.
- Variations in image appearance across datasets.
- Differences in validation and test evaluation protocols.

This study systematically investigates AI generalizability in VCE classification through source-aware validation and test evaluation, controlled source-video diversity experiments, and independent external evaluation.

We introduce **DMSNet**, a deformable multi-scale edge-guided attention network, and evaluate it alongside 18 representative convolutional, transformer-based, and pretrained vision architectures.

Our findings emphasize the importance of considering data characteristics and evaluation protocols alongside architectural development when assessing AI generalizability in capsule endoscopy.

---

## Key Contributions

### 1. Source-Aware Dataset Auditing

We examine source-video overlap between the official Kvasir-Capsule training and test partitions.

Our analysis identifies seven overlapping source-video identifiers, accounting for approximately 22% of the original test frames.

We further investigate how unequal source-video availability across classes constrains source-video-disjoint validation and construct a source-video-disjoint test subset by excluding frames associated with overlapping recordings.

### 2. Comprehensive Architecture Benchmarking

We evaluate 19 architectures, including DMSNet, under four in-domain evaluation configurations:

- Random frame-level validation with the full official test set.
- Random frame-level validation with the source-video-disjoint test subset.
- Source-video-disjoint validation with the full official test set.
- Source-video-disjoint validation with the source-video-disjoint test subset.

The results demonstrate that no single architecture consistently achieves the highest Matthews correlation coefficient (MCC) across all evaluation configurations.

### 3. Source-Video Diversity Analysis

We investigate the influence of source-video diversity under a per-class cap of 200 training frames.

With the total training-set size fixed at 2,010 frames, increasing the maximum source-video coverage from four to eight improves mean MCC in 17 of the 19 evaluated architectures.

### 4. Cross-Dataset Generalization

Models trained on Kvasir-Capsule are evaluated without additional fine-tuning on the independently collected CV2024 test set.

The results reveal limited external generalization across architectures, indicating that competitive in-domain performance does not necessarily translate to competitive external performance.

### 5. DMSNet Architecture

We introduce DMSNet, a classification network integrating:

- Adaptive Multi-Scale Feature Fusion (AMSFF).
- Deformable Lesion Refinement (DLR).
- Edge-Guided Attention (EGA).
- Sparse Feature Selection (SFS).

The architectural components are evaluated through a leave-one-module-out ablation study, together with computational efficiency analysis.

---

## Proposed Architecture: DMSNet

DMSNet is built on an EfficientNetV2-S backbone and consists of six major components.

### 1. EfficientNetV2-S Backbone

Extracts hierarchical feature representations from four stages of increasing depth.

Shallow features retain fine-grained spatial and boundary information, while deeper features encode higher-level semantic representations.

### 2. Adaptive Multi-Scale Feature Fusion (AMSFF)

The adaptive fusion module dynamically determines the contribution of features extracted from different backbone stages.

The module performs the following operations:

- Projects each backbone feature map to 256 channels using a 1 × 1 convolution, BatchNorm, and SiLU activation.
- Aligns the projected feature maps to the spatial resolution of the second selected backbone feature map through bilinear interpolation.
- Applies global average pooling to generate a channel descriptor for each feature scale.
- Uses scale-specific linear layers to estimate input-dependent importance scores.
- Normalizes the scale scores using softmax.
- Aggregates the aligned feature representations through weighted summation.
- Applies spatial attention using channel-wise average and maximum pooling, followed by a 7 × 7 convolution and sigmoid activation.
- Refines the attended features using two successive 3 × 3 convolutional blocks and a residual connection.

Unlike conventional fixed feature concatenation, AMSFF learns input-dependent weights for combining features from different backbone stages.

### 3. Deformable Lesion Refinement (DLR)

Uses deformable convolution with learned sampling offsets to adapt the receptive field to irregular gastrointestinal structures.

A residual connection combines the deformable representation with the original fused features.

### 4. Edge-Guided Attention (EGA)

Incorporates explicit boundary information through Sobel-based edge extraction.

The input image is converted to grayscale, and its edge magnitude is processed using a lightweight convolutional attention branch.

The resulting spatial attention map emphasizes boundary-aware regions while preserving the underlying representation through a residual connection.

### 5. Sparse Feature Selection (SFS)

Combines global average pooling (GAP) and global max pooling (GMP) to construct a feature representation.

A two-layer sigmoid gating network learns feature-wise weights, encouraging the suppression of less relevant feature dimensions.

A mean gate-activation sparsity penalty is incorporated into the training objective to regularize the learned gate activations.

### 6. Classification Head

The gated feature representation is passed through a linear classifier to produce logits for the 11 gastrointestinal categories.

---

## Datasets

### Kvasir-Capsule

[Kvasir-Capsule](https://datasets.simula.no/kvasir-capsule/) is the primary dataset used for training and in-domain evaluation.

The original dataset contains 47,238 labeled frames across 14 categories.

For this study, we construct an 11-class classification task by excluding Blood-hematin, Ampulla of Vater, and Polyp, while retaining Blood-fresh as Blood.

The resulting categories are:

1. Normal
2. Pylorus
3. Ileo-cecal Valve
4. Angiectasia
5. Blood
6. Erosion
7. Erythematous
8. Foreign Bodies
9. Lymphangiectasia
10. Reduced Mucosal View
11. Ulcer

Source-video identifiers are extracted from frame filenames to construct group-aware data partitions.

These identifiers represent individual source recordings rather than verified patient identities. Therefore, source-video-disjoint partitioning does not necessarily establish patient-level independence.

### CV2024

The [Capsule Vision 2024 Challenge test dataset](https://figshare.com/articles/dataset/Testing_Dataset_of_Capsule_Vision_2024_Challenge/27200664) is used for external evaluation.

Although the CV2024 training collection includes Kvasir-Capsule data, its held-out test set comprises independently collected data from the All India Institute of Medical Sciences (AIIMS), India.

Cross-dataset evaluation is restricted to eight semantically corresponding categories.

| Kvasir-Capsule | CV2024 |
|---|---|
| Angiectasia | Angioectasia |
| Blood (Blood-fresh) | Bleeding |
| Erosion | Erosion |
| Erythematous | Erythema |
| Foreign Bodies | Foreign Body |
| Lymphangiectasia | Lymphangiectasia |
| Normal | Normal |
| Ulcer | Ulcer |

The CV2024 categories Polyp and Worms are excluded from external evaluation, removing 38 frames.

The three Kvasir-Capsule categories absent from the shared label space—Ileo-cecal Valve, Pylorus, and Reduced Mucosal View—are masked from the prediction space before the final argmax operation.

Models are evaluated on CV2024 without additional fine-tuning.

---

## Experimental Setup

### Evaluated Architectures

We evaluate 19 architectures spanning convolutional neural networks, vision transformers, and pretrained vision models.

| Model family | Architectures |
|---|---|
| CNN-based models | ResNet-50, DenseNet-121, MobileNetV3-L, RegNetY-16GF, EfficientNet-B7, EfficientNetV2-S, ConvNeXt-Tiny, ConvNeXtV2 |
| Transformer-based models | ViT-B/16, DeiT, CaiT-S24, Swin-V1, Swin-V2, MaxViT, ViT-L/16 (MAE) |
| Pretrained vision models | DINOv3, EVA-02, Endo-FM |
| Proposed architecture | DMSNet |

### Training Configuration

| Parameter | Configuration |
|---|---|
| Framework | PyTorch |
| Input resolution | 224 × 224 |
| Batch size | 16 |
| Optimizer | AdamW |
| Initial learning rate | 1e-4 |
| Weight decay | 1e-4 |
| Maximum epochs | 100 |
| Learning rate scheduler | CosineAnnealingLR |
| Classification loss | Unweighted focal loss |
| Focal loss gamma | 2 |
| DMSNet sparsity penalty coefficient | 1e-3 |
| Early stopping criterion | Validation MCC |
| Checkpoint selection | Validation MCC |
| Random seeds | 41, 42, 43 |

All architectures are trained using unweighted focal loss.

DMSNet additionally incorporates a mean gate-activation sparsity penalty with a regularization coefficient of 1e-3.

All baseline architectures are fully fine-tuned except DINOv3, Endo-FM, and ViT-L/16 (MAE), which use a linear-probing protocol with frozen pretrained backbones and trainable linear classification heads.

### Data Augmentation

Training augmentation includes:

- Random horizontal flipping.
- Random vertical flipping.
- Random rotation of up to 15 degrees.
- Color jitter with brightness and contrast adjustments of 0.2.

Input images are resized to 224 × 224 pixels.

These transformations introduce variations in image orientation and appearance but do not increase independent source-video coverage.

### Evaluation Metrics

Four classification metrics are reported:

- Matthews correlation coefficient (MCC).
- Macro recall.
- Macro F1-score.
- Overall accuracy.

MCC is used as the primary evaluation metric due to the imbalanced nature of the classification task.

Classification results are reported as mean ± standard deviation across three random seeds.

---

## Evaluation Protocols

### 1. Random Frame-Level Validation

Frames from the official Kvasir-Capsule training pool are randomly partitioned into training and validation subsets.

Since partitioning is performed at the frame level, visually correlated frames originating from the same source video may occur in both subsets.

All 11 classes are represented in the random validation partition.

### 2. Source-Video-Disjoint Validation

All frames originating from a given source video are assigned to a single partition to prevent source-video overlap between training and validation sets.

Within the official Kvasir-Capsule training pool, source-video availability is limited for several categories.

| Category | Available source videos |
|---|---:|
| Blood | 1 |
| Erythematous | 1 |
| Lymphangiectasia | 1 |
| Ulcer | 1 |
| Foreign Bodies | 2 |

These five categories are retained entirely in training under the adopted source-video-disjoint validation protocol.

The remaining multi-video categories are partitioned using four-fold `StratifiedGroupKFold`, with source-video identifiers as grouping variables.

The resulting partition contains 15 training videos and four validation videos among the partitioned recordings, with no source-video overlap between the final training and validation sets.

Since the source-video-disjoint validation partition contains only six of the eleven categories, validation MCC is used for early stopping and checkpoint selection rather than as a comprehensive estimate of 11-class classification performance.

### 3. Source-Video-Disjoint Test Evaluation

An examination of the official Kvasir-Capsule partitions identifies seven source-video identifiers shared between the official training and test sets, accounting for approximately 22% of the original test frames.

To assess generalization to previously unseen source recordings, we construct a source-video-disjoint test subset by excluding test frames associated with source-video identifiers present in the official training pool.

Both validation protocols are evaluated on both test partitions.

| Validation strategy | Full official test set | Source-video-disjoint test subset |
|---|:---:|:---:|
| Random frame-level | Yes | Yes |
| Source-video-disjoint | Yes | Yes |

Both test partitions retain all 11 categories.

However, excluding overlapping recordings changes the class distribution and sample composition of the test set. Consequently, differences in performance cannot be attributed exclusively to source-video overlap.

### 4. Source-Video Diversity Experiment

To investigate the influence of source-video diversity, the maximum number of sampled source videos per class and seed is varied.

The experiment uses:

- Maximum source videos per class: k = 1, 2, 4, 8.
- Maximum training frames per class: 200.
- Frame sampling distributed as evenly as possible across selected source videos.

When fewer frames are available, all available frames are retained.

The resulting training-set sizes are:

| k | Training frames |
|---:|---:|
| 1 | 1,434 |
| 2 | 1,723 |
| 4 | 2,010 |
| 8 | 2,010 |

Here, k denotes the maximum number of source videos sampled per class.

The lower-k settings vary in both training frame count and source-video coverage.

The comparison between k = 4 and k = 8 provides the most controlled assessment of broader source-video coverage because both conditions contain exactly 2,010 training frames.

Only five of the eleven categories contain more than four source videos, restricting the increase in source-video coverage to these categories.

### 5. Cross-Dataset Evaluation

Models trained on Kvasir-Capsule using random frame-level validation are evaluated on the independent CV2024 test set without additional fine-tuning.

Evaluation is restricted to the eight semantically corresponding gastrointestinal categories shared between the two datasets.

---

## Experimental Results

The following tables summarize representative results from the manuscript.

Complete architecture-wise comparisons and source-video diversity results are provided in the manuscript and Supplementary Information.

### 1. In-Domain Benchmark: Full Official Test Set

Representative MCC results on the full official Kvasir-Capsule test set.

| Model | Random Validation MCC | Source-Video-Disjoint Validation MCC |
|---|---:|---:|
| DMSNet | **0.442 ± 0.020** | 0.426 ± 0.050 |
| MaxViT | 0.398 ± 0.024 | **0.452 ± 0.026** |
| Swin-V1 | 0.417 ± 0.019 | 0.365 ± 0.046 |
| EfficientNet-B7 | 0.397 ± 0.027 | 0.426 ± 0.049 |
| ConvNeXt-Tiny | 0.396 ± 0.018 | 0.390 ± 0.029 |
| DINOv3 | 0.407 ± 0.002 | 0.307 ± 0.047 |

**Key observations:**

- DMSNet achieves the highest mean MCC of 0.442 under random frame-level validation.
- MaxViT achieves the highest mean MCC of 0.452 under source-video-disjoint validation.
- Relative architecture rankings vary across validation protocols.

### 2. In-Domain Benchmark: Source-Video-Disjoint Test Subset

Representative MCC results on the source-video-disjoint test subset.

| Model | Random Validation MCC | Source-Video-Disjoint Validation MCC |
|---|---:|---:|
| DMSNet | 0.456 ± 0.037 | 0.454 ± 0.051 |
| MaxViT | 0.423 ± 0.029 | **0.456 ± 0.024** |
| Swin-V1 | 0.461 ± 0.029 | 0.372 ± 0.051 |
| EfficientNet-B7 | 0.404 ± 0.018 | 0.434 ± 0.041 |
| ConvNeXt-Tiny | 0.422 ± 0.026 | 0.385 ± 0.011 |
| DINOv3 | **0.487 ± 0.005** | 0.378 ± 0.055 |

**Key observations:**

- DINOv3 achieves the highest mean MCC of 0.487 under random frame-level validation.
- MaxViT achieves the highest mean MCC of 0.456 under source-video-disjoint validation.
- DMSNet remains competitive across evaluation configurations.
- No single architecture consistently achieves the highest MCC across all validation and test configurations.

The results highlight the importance of evaluating models across different validation protocols and source-video partitions.

Differences in validation class availability and test-set composition should also be considered when interpreting these results.

### 3. Effect of Source-Video Diversity

Representative MCC results under a per-class cap of 200 training frames.

| Model | k = 1 | k = 2 | k = 4 | k = 8 |
|---|---:|---:|---:|---:|
| DMSNet | 0.112 ± 0.056 | 0.167 ± 0.074 | 0.201 ± 0.074 | **0.290 ± 0.063** |
| MaxViT | 0.163 ± 0.120 | 0.179 ± 0.078 | 0.245 ± 0.071 | **0.311 ± 0.051** |
| ConvNeXtV2 | 0.171 ± 0.039 | 0.201 ± 0.059 | 0.261 ± 0.031 | **0.276 ± 0.059** |
| ViT-B/16 | 0.142 ± 0.071 | 0.195 ± 0.079 | 0.256 ± 0.034 | **0.297 ± 0.070** |
| DINOv3 | 0.067 ± 0.054 | 0.050 ± 0.031 | 0.107 ± 0.041 | **0.172 ± 0.027** |

With the total training-set size fixed at 2,010 frames, increasing the maximum source-video coverage from four to eight improves mean MCC in **17 of the 19 evaluated architectures**.

#### Statistical Analysis

A paired one-sided Wilcoxon signed-rank test is performed using architecture-level mean MCC values under the k = 4 and k = 8 conditions.

| Statistical measure | Result |
|---|---:|
| Number of evaluated architectures | 19 |
| Architectures with improved MCC | 17 |
| Percentage of architectures improved | 89.47% |
| Mean MCC improvement | +0.048 |
| Median MCC improvement | +0.044 |
| Wilcoxon test statistic | 187 |
| One-sided p-value | 9.54 × 10⁻⁶ |

The results indicate a consistent positive shift in MCC across the evaluated architectures.

Since the architectures share the underlying datasets, the statistical test is interpreted as exploratory evidence of consistency across architectures rather than independent patient-level statistical evidence.

These findings highlight the importance of considering source-video diversity alongside the total number of annotated training frames.

### 4. Cross-Dataset Generalization

Representative results on the independent CV2024 test set.

| Model | MCC |
|---|---:|
| ConvNeXt-Tiny | **0.207 ± 0.003** |
| MaxViT | 0.195 ± 0.024 |
| ConvNeXtV2 | 0.191 ± 0.038 |
| DINOv3 | 0.167 ± 0.012 |
| DMSNet | 0.137 ± 0.023 |

ConvNeXt-Tiny achieves the highest mean external MCC of 0.207.

DMSNet obtains an MCC of 0.137 ± 0.023, a macro recall of 0.207 ± 0.005, and a macro F1-score of 0.173 ± 0.016.

The relative architecture rankings differ between in-domain and external evaluation.

These results indicate that competitive performance on Kvasir-Capsule does not necessarily translate to competitive performance on independently acquired VCE data.

However, external evaluation involves an eight-class prediction space rather than the original eleven-class in-domain task. Therefore, the observed performance differences cannot be attributed exclusively to cross-dataset shift.

### 5. Class-Wise Performance and Error Analysis

The confusion matrix of DMSNet reveals substantial class-wise variation.

DMSNet achieves recall values of 92.2% for Normal and 69.9% for Pylorus.

Several other gastrointestinal categories are frequently misclassified as normal or anatomical findings.

| True category | Predicted category | Misclassification rate |
|---|---|---:|
| Blood | Pylorus | 74.2% |
| Erosion | Normal | 66.9% |
| Erythematous | Normal | 56.8% |
| Foreign Bodies | Normal | 60.1% |
| Reduced Mucosal View | Normal | 65.7% |

These observations highlight the importance of reporting class-wise performance alongside aggregate classification metrics.

### 6. DMSNet Ablation Study

A leave-one-module-out ablation study is conducted to investigate the contribution of individual architectural components while maintaining the training configuration.

| Configuration | MCC | Macro Recall | Macro F1 | Accuracy |
|---|---:|---:|---:|---:|
| Full DMSNet | **0.442 ± 0.025** | **0.321 ± 0.020** | **0.324 ± 0.019** | **0.740 ± 0.009** |
| Without DLR | 0.401 ± 0.039 | 0.273 ± 0.005 | 0.269 ± 0.017 | 0.728 ± 0.013 |
| Without AMSFF | 0.437 ± 0.015 | 0.297 ± 0.019 | 0.305 ± 0.033 | 0.739 ± 0.012 |
| Without SFS | 0.408 ± 0.040 | 0.277 ± 0.037 | 0.286 ± 0.040 | 0.735 ± 0.008 |
| Without EGA | 0.410 ± 0.019 | 0.273 ± 0.023 | 0.291 ± 0.017 | **0.740 ± 0.001** |

Removing any of the four architectural components reduces mean MCC relative to the complete DMSNet architecture.

The largest reduction is observed when Deformable Lesion Refinement (DLR) is removed.

The complete architecture achieves the highest mean MCC among the evaluated configurations, supporting the complementary roles of its components.

### 7. Computational Efficiency

DMSNet is evaluated at an input resolution of 224 × 224 on a single NVIDIA Tesla V100 GPU.

| Metric | DMSNet |
|---|---:|
| Parameters | 22.01 M |
| Trainable parameters | 22.01 M |
| Computational cost | 7.561 GFLOPs |
| Throughput | 565 frames/s |
| Reported per-image latency | 1.770 ms/image |

Computational cost is estimated using THOP with the convention:

`1 MAC = 2 FLOPs`

DMSNet maintains relatively moderate computational requirements compared with several larger transformer-based architectures while achieving competitive in-domain classification performance.

---

## Main Findings

**Source-video independence matters.**

An examination of source-video identifiers reveals overlapping recordings between the official Kvasir-Capsule training and test partitions.

**Class imbalance extends beyond frame counts.**

Limited source-video availability constrains the construction of comprehensive source-video-disjoint validation partitions.

**Evaluation protocol matters.**

Classification performance and relative architecture rankings vary across validation strategies and test-set compositions.

**Training-source diversity matters.**

Increasing maximum source-video coverage improves classification performance across most evaluated architectures without increasing the total number of training frames in the fixed-budget comparison.

**In-domain performance is insufficient to establish generalizability.**

Models achieving competitive performance on established benchmarks may exhibit limited performance on independently acquired datasets.

**Architectural improvements are complementary.**

DMSNet achieves competitive in-domain classification performance, but its limited external performance emphasizes the importance of data characteristics and evaluation protocols alongside architectural development.

---

## Limitations

Several limitations should be considered when interpreting the results:

- Source-video availability is highly imbalanced across gastrointestinal categories.

- Several categories contain too few source recordings to contribute to source-video-disjoint validation under the adopted protocol.

- Source-video identifiers correspond to recordings rather than verified patient identities. Consequently, source-video-disjoint evaluation does not necessarily ensure patient-level independence.

- Random frame-level and source-video-disjoint validation differ in class availability.

- Excluding overlapping recordings from the official test set changes the class distribution and sample composition.

- The lower-k diversity experiments differ in both frame count and source-video coverage.

- Only five of the eleven categories contain more than four source videos.

- External evaluation is restricted to eight shared categories, limiting direct comparison with the eleven-class in-domain task.

- The effect of increased source-video diversity on external generalization remains unexplored.

- The study focuses on frame-level classification and does not explicitly incorporate temporal information from complete VCE examinations.

Future research should investigate source-aware learning on larger multi-center datasets with verified patient identifiers, examine the relationship between source-video diversity and external generalization, and incorporate temporal modeling of complete VCE examinations.

---

## Data Availability

The datasets used in this study are available through the following sources:

- [Kvasir-Capsule Dataset](https://datasets.simula.no/kvasir-capsule/)

- [Capsule Vision 2024 Challenge — Testing Dataset](https://figshare.com/articles/dataset/Testing_Dataset_of_Capsule_Vision_2024_Challenge/27200664)

Access to the external test data is subject to the conditions specified by the dataset providers.

---

## Acknowledgements

This project was supported by the South Dakota Biomedical Computation Collaborative (SDBCC) at the University of South Dakota.

---
