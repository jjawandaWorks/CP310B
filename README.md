> **Current workflow:** Start with [Training and Flask demo handoff](TRAINING_HANDOFF.md). The architecture and metric examples below are from the original research proposal.

# Neural Networks: Objects vs Surroundings Recognition
## Research Project - Development Skeleton

**Author:** Jjawanda  
**Date:** 2026-11-30  
**Status:** INITIAL SKELETON CREATED

---

## 📋 Project Overview

This repository contains the research skeleton and implementation for analyzing whether neural networks recognize **OBJECTS or their SURROUNDINGS**. The project provides:

- Core neural network architecture skeletons
- Evaluation metrics for object vs context detection
- Training pipeline code
- Initial draft research paper

---

## 📁 Directory Structure

```
CP310B/
├── README.md                           # This file
├── TO-DO.md                           # Task tracking (Updated by contributors)
├── HANDOFF.md                         # Handoff status tracking
├── code/
│   ├── core/
│   │   └── models.py                  # Neural network architectures
│   ├── evaluation/
│   │   └── metrics.py                 # Evaluation metrics computation
│   └── training/
│       └── train_hybrid.py            # Training pipeline
└── research/
    ├── draft_report.md                # Initial paper draft
    └── skeleton.md                    # Research structure outline
```

---

## 🔬 Core Research Question

**Question:** Do neural networks recognize OBJECTS or their SURROUNDINGS?

### Hypothesis
Neural networks are inherently **object-focused** due to:
- Training on object-centric datasets (COCO)
- Loss functions optimizing for bounding box alignment
- Evaluation metrics measuring isolated detection accuracy

---

## 🧠 Architecture Designs

### 1. Hybrid Neural Network
Combines object detection backbone with contextual attention mechanisms.

```python
class HybridNeuralNetwork(nn.Module):
    def __init__(self):
        self.obj_backbone = ResNetMobile(num_classes=80)   # Object-focused
        self.ctx_attention = CrossAttention(512, 512, 8)   # Context-aware
        self.detection_head = nn.Linear(512, 4)            # [y,x,h,w]
        self.context_head = nn.Linear(512, 512)            # Context embedding
    
    def forward(self, x):
        return {'detection': obj_features, 'context': ctx_features}
```

### 2. Dual-Stream Network
Separate streams for object and context understanding.

```python
class DualStreamNetwork(nn.Module):
    def __init__(self):
        self.shared_backbone = EfficientNet(num_classes=80)
        self.obj_stream = ObjectDetectionHead(512, 4)      # Isolated focus
        self.ctx_stream = ContextUnderstandingHead(512, 7)  # Environmental awareness
```

---

## 📊 Evaluation Metrics

### Dual-Metric Framework

| Metric | Type | Range | Interpretation |
|--------|------|-------|----------------|
| mAP_50-95 | Detection | 0-1 | Object detection quality |
| Context Similarity | Context | 0-1 | Surroundings understanding |
| Preference Ratio | Composite | -∞ to ∞ | Which is preferred? |

**Decision Rule:**
- If ratio > 2.0: Neural networks **prefer SURROUNDINGS**
- If ratio < 0.5: Neural networks **prefer OBJECTS**
- Otherwise: Balanced recognition

---

## 🚀 Next Steps

### Immediate Actions (To-Do List)
1. [ ] Install PyTorch and required dependencies
2. [ ] Load COCO dataset for testing
3. [ ] Implement hybrid architecture from `core/models.py`
4. [ ] Run evaluation on validation set
5. [ ] Generate metrics and preference ratio

### Research Roadmap
- **Phase 1:** Literature review (T1.1 - T1.5)
- **Phase 2:** Architecture design refinement (T2.1 - T2.5)
- **Phase 3:** Dataset preparation (T3.1 - T3.4)
- **Phase 4:** Full implementation and training (T4.1 - T4.5)
- **Phase 5:** Evaluation and analysis (T5.1 - T5.5)

---

## 📚 Required Resources

### Software Requirements
- [x] Python 3.9+
- [x] PyTorch 2.0+ (for model implementation)
- [x] COCO dataset access

### Hardware Requirements
- GPU with CUDA support (minimum: RTX 2080+)
- Memory: 32GB+ for large batch processing

---

## 📖 Research Paper Status

**Current State:** Initial Draft Complete  
**Next Version:** Full quantitative analysis expected after Phase 4 completion

See `research/draft_report.md` for current paper draft.

---

## 🔄 Handoff & Collaboration

This project follows a collaborative research model. Contributors must:
1. Review `TO-DO.md` for assigned tasks
2. Update `HANDOFF.md` with their work status
3. Complete all tasks before marking as complete

**Handoff Protocol:**
```markdown
| Task ID | Status | Owner | Notes |
|---------|--------|-------|-------|
| T1.1 | 🔵 In Progress | [Your Name] | Started literature review |
```

---

## 📝 License

MIT License - Research Use Only  
Author: Jjawanda  
Date: 2026-11-30


## Launch the Flask showcase

From the repository root, using the project virtual environment:

```bash
.venv/bin/python -m pip install -r demo/requirements.txt
.venv/bin/python code/generate_demo_images.py
.venv/bin/python -m flask --app demo/app run --host 127.0.0.1 --port 5000
```

Open [the local demo](http://127.0.0.1:5000/). The exporter needs the extracted COCO validation images and project training dependencies. The web app reads saved metrics and PNGs.
