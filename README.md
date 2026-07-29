# JEMNet: Joint Evidence Modeling for Video Moment Retrieval

JEMNet addresses Video Moment Retrieval by explicitly modeling the semantic evidence behind localization. Instead of directly matching holistic query-video representations, JEMNet discovers multiple query-conditioned evidence hypotheses, grounds them to fine-grained temporal supports, and integrates evidence-aware representations for accurate moment localization.

The framework consists of:
- **CED**: Competitive Evidence Discovery for learning diverse query evidence.
- **DTEE**: Deformable Temporal Evidence Establishment for temporal grounding.
- **ECA**: Evidence Cross-Attention for evidence-aware localization.

JEMNet is implemented upon the LD-DETR framework.


## Codebase

This repository is built upon the official implementation of **LD-DETR**. 
We retain the original DETR-based moment retrieval framework and introduce additional modules for query-conditioned evidence discovery and deformable temporal evidence establishment.

The baseline implementation follows:
- LD-DETR: [paper link: https://arxiv.org/pdf/2501.10787 / code link: https://github.com/qingchen239/ld-detr]

We sincerely thank the LD-DETR authors for their valuable contribution to the community.
