# JEMNet: Joint Evidence Modeling for Video Moment Retrieval

## Introduction

This repository contains the official implementation of **JEMNet** for Video Moment Retrieval (VMR).

Video Moment Retrieval aims to localize the temporal segment in a video that corresponds to a natural language query. Existing methods typically perform localization directly from fused query-video representations, where diverse semantic cues are implicitly aggregated. However, complex queries often contain multiple semantic evidences that jointly determine the target moment.

To address this issue, we propose **JEMNet (Joint Evidence Modeling Network)**, a unified framework that explicitly discovers query-conditioned semantic evidences, grounds them onto the video timeline, and leverages the established evidence representations for moment localization.

JEMNet consists of two key components:

- **Competitive Evidence Discovery (CED)**: learns multiple complementary evidence hypotheses from the query through competitive assignment, enabling the model to capture diverse semantic cues beyond holistic query representations.

- **Deformable Temporal Evidence Establishment (DTEE)**: grounds each evidence hypothesis onto the video timeline by discovering fine-grained temporal supports through differentiable soft anchors and adaptive temporal refinement.

The established evidence tokens are further integrated through **Evidence Cross-Attention (ECA)** to enhance temporal representations for final moment prediction.

Our experiments on multiple benchmark datasets demonstrate that explicitly modeling semantic evidence provides more accurate and robust video moment retrieval.

## Baseline

Our implementation is built upon **LD-DETR** as the baseline framework. We retain the original DETR-based moment retrieval architecture and extend it with our proposed evidence modeling modules, including CED, DTEE, and ECA.

We thank the authors of LD-DETR for releasing their code.






## Codebase

This repository is built upon the official implementation of **LD-DETR**. 
We retain the original DETR-based moment retrieval framework and introduce additional modules for query-conditioned evidence discovery and deformable temporal evidence establishment.

The baseline implementation follows:
- LD-DETR: [paper link: https://arxiv.org/pdf/2501.10787 / code link: https://github.com/qingchen239/ld-detr]

We sincerely thank the LD-DETR authors for their valuable contribution to the community.
