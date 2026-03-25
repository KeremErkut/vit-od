# Experiment Results

All experiments are run with dummy data (random images and labels) for
pipeline and behavior verification. Each experiment changes exactly one
parameter from the baseline configuration.

---

## Baseline

**Branch:** dev  
**Config:**
- patch_size: 16
- embed_dim: 768
- num_blocks: 6
- num_heads: 8
- dropout: 0.1
- lr: 1e-4

**Training:** 3 epochs, 10 steps per epoch, batch_size 32

**Results:**
- Epoch 1 avg loss: 3.2675
- Epoch 2 avg loss: 3.2548
- Epoch 3 avg loss: 3.2543

**Observation:** Loss converges near random-chance level for 21 classes
(-log(1/21) ≈ 3.04), as expected from an untrained model on random labels.

---

## Experiment 1 — Attention Heads: 8 vs 4

**Branch:** experiment/heads-8-vs-4  
**Question:** Does reducing attention heads lead to information loss?  
**Change:** num_heads 8 → 4 (head_dim 96 → 192)

**Results:**
- Epoch 1 avg loss: 3.2661
- Epoch 2 avg loss: 3.2552
- Epoch 3 avg loss: 3.2537

**Comparison with baseline:**
- Epoch 1: -0.0014
- Epoch 2: +0.0004
- Epoch 3: -0.0006

**Observation:** No meaningful difference on dummy data. Parameter count
unchanged — num_heads does not affect total parameters, only how attention
capacity is distributed. Each head now operates in a 192-dimensional space
instead of 96. The real impact (reduced relational diversity) would only be
visible on real data with complex scenes.

---