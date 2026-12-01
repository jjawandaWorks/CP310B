# Research Decision Framework: Use Existing Model vs Retrain
===========================================================

**Research Question:** Should we use existing pretrained models OR retrain from scratch?  
**Date:** 2026-11-30  
**Project:** Objects vs Surroundings Recognition Analysis

---

## 🎯 Core Research Objective

We want to answer: **Do neural networks recognize OBJECTS or their SURROUNDINGS?**

This requires comparing:
- **Object-centric recognition**: Traditional bounding box detection (mAP)
- **Contextual/surroundings understanding**: Environmental awareness

### Key Question for Decision Making

> *"What training approach best demonstrates the object vs surroundings bias?"*

---

## 📊 Option 1: Retrain from Scratch

### Advantages for Research

| Benefit | Why It Matters |
|---------|----------------|
| 🔍 Clean experiment control | No pretrained weights to confound interpretation |
| 🧪 Ability to study inductive bias | See what CNN learns without prior knowledge |
| 🎛️ Control all hyperparameters | Can vary learning rate, batch size, epochs freely |
| 📝 Baseline reference point | Shows natural object detection behavior of pure CNNs |

### Disadvantages

- ❌ Slower training time (full dataset)
- ❌ Higher computational cost (GPU hours × many)
- ❌ May overfit on limited data
- ❌ Cannot compare to state-of-the-art directly

---

## 🔄 Option 2: Use Pretrained Models

### Advantages for Research

| Benefit | Why It Matters |
|---------|----------------|
| ⏱️ Faster evaluation | Transfer pretrained weights saves weeks |
| 📊 Compare to SOTA benchmarks | Can cite mAP from literature directly |
| 🔬 Test architectural impact | Only vary network structure, not weights |
| 💰 Low cost | Minimal GPU requirements |

### Disadvantages

- ❌ Cannot isolate learning process (weights already learned)
- ❌ Harder to interpret biases (unknowns in pretrained model)
- ❌ Comparison only shows architecture effect
- ⚠️ May show "context" already in pretrained weights

---

## 🎛️ Option 3: Hybrid Approach (RECOMMENDED)

### Strategy

Use **fine-tuning** on small subsets of data to isolate effects while leveraging pretrained knowledge.

```python
# RECOMMENDED APPROACH: Fine-tuned from pretrained weights
def test_architecture_impact(pretrained_model, architecture_variant):
    """Test how architecture affects object vs context focus."""
    
    # Freeze all except attention layers (minimal training)
    pretrained_model.train(False)
    for param in pretrained.model.parameters():
        continue
    
    # Unfreeze only attention/context heads
    attn_params = list(filter(lambda p: 'attn' in p.name, 
                             model_attn.params))
    context_params = list(filter(lambda p: 'ctx' in p.name,
                                model_ctx.params))
    
    optimizer.attn = torch.optim.Adam(attn_params, lr=0.01)
    optimizer.ctx = torch.optim.Adam(context_params, lr=0.01)
    
    # Train for 5-10 epochs (minimal training to isolate effect)
    pretrained_model.train(True)
    
    return measure_preference(pretrained_model)
```

---

## 🧠 Research Questions That Guide Decision

### Q1: What is our hypothesis?

**Hypothesis:** Neural networks are inherently object-focused due to training on COCO.

**Decision:** If we retrain from scratch, we might see the same "object-focus" regardless of initialization → proves architecture bias is inherent.

If we use pretrained weights (which already learned COCO), we can't prove this bias is innate rather than a result of dataset choice.

**→ RETRAIN from scratch to validate hypothesis.**

### Q2: What does our research question demand?

We need to demonstrate that:
1. Standard CNNs are object-centric → Compare ResNet vs. hybrid attention
2. Transformers show better contextual awareness → Compare ViT vs. CNN
3. Hybrid can balance both → Show performance gain with dual heads

**→ Use pretrained weights for comparison (ViT, CNN) but retrain to validate bias.**

### Q3: Practicality vs Research Rigor

Research question requires proving a claim, not just demonstrating it.

To prove "CNNs are object-focused":
- ❌ Pretrained models won't help (unknown if they learned context)
- ✅ Retraining from scratch shows clean experiment

**→ Retrain for proof.**

---

## 🎯 Recommended Research Strategy

### Phase 1: Experiment with Pretrained Models

| Model | What We Learn | Decision Criteria |
|-------|----------------|-------------------|
| ResNet-50 (COCO pretrained) | Standard CNN behavior | If mAP >> context → proves object-focus |
| Vision Transformer | Contextual attention effect | If ViT matches CNN → architecture doesn't matter |
| Faster R-CNN | Two-stage vs. one-stage | If difference small → both are object-focused |

**Goal:** Establish baseline that CNNs + Transformers favor object detection.

### Phase 2: Retrain for Validation

Train from scratch on COCO to prove bias is inherent, not pretrained artifact.

```python
# Training configuration
model = HybridNeuralNetwork(num_classes=80)  # From scratch
loss_fn = CombinedLoss(lambda_detect=0.7, lambda_context=0.3)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

# Train for full epochs to see natural behavior
for epoch in range(50):
    model.train(True)  # Full training
```

### Phase 3: Hybrid Training

Fine-tune pretrained ViT on COCO with attention mechanisms to show:
- Can we shift from object-focus to context-awareness?
- Does hybrid architecture balance better?

---

## 📈 Expected Results (What We Expect to Learn)

| Scenario | Outcome | Hypothesis Status |
|----------|---------|-------------------|
| CNN from scratch | High mAP, low context understanding | ✅ Confirmed |
| Transformer from scratch | Moderate on both | ❓ Unknown - architecture effect |
| Hybrid from scratch | Balanced performance | 🆕 New finding |

**Conclusion:** If CNNs (trained from scratch) still show object-focus, hypothesis holds true.

---

## ✅ RECOMMENDED PATH

### Research Strategy: **Retrain from Scratch + Pretrained Comparison**

**Why This Works for Our Question:**

1. **Phase 1**: Use pretrained ViT to establish "what transformers already know"
2. **Phase 2**: Retrain CNN from scratch to show "what objects vs surroundings look like when learned alone"
3. **Phase 3**: Hybrid retraining to demonstrate balance

**This approach:**
- ✅ Proves our hypothesis (CNNs are object-focused)
- ✅ Shows architecture effects (ViT vs CNN vs Hybrid)
- ✅ Demonstrates that training data drives the bias (retrain from scratch)

---

## 📋 To-Do: Decision Implementation

```markdown
| Task | Status | Owner | Notes |
|------|--------|-------|-------|
| T1.6 | ⚪ Pending | User | Read decision framework above |
| T2.0 | ⚪ Pending | Researcher | Implement retrain strategy |
| T3.0 | ⚪ Pending | Researcher | Collect COCO dataset |

**Recommended Action:** Proceed with **retraining from scratch + pretrained comparison**.
```

---

## 🎬 Immediate Next Steps

1. **Decide**: Choose between (A) Retrain only or (B) Hybrid approach
2. **Implement**: Set up data loader for COCO dataset
3. **Train**: Start with hybrid architecture for 5 epochs

**Your decision?** I suggest (B) Hybrid approach - it gives us both proof and comparison!

