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

## Experiment 2 — Patch Size: 16 vs 8

**Branch:** experiment/patch-16-vs-8  
**Question:** Does a smaller patch size affect token count, memory, and loss?  
**Change:** patch_size 16 → 8, batch_size 32 → 4 (forced by memory constraint)

**Results:**
- Epoch 1 avg loss: 3.2663
- Epoch 2 avg loss: 3.2552
- Epoch 3 avg loss: 3.2540

**Comparison with baseline:**
- Epoch 1: -0.0012
- Epoch 2: +0.0004
- Epoch 3: -0.0003

**Key observation — CUDA out of memory:**
Reducing patch size from 16 to 8 increases token count from 196 to 784 (4x).
Attention matrix grows quadratically:
- patch 16: 196²  =  38,416 elements
- patch  8: 784²  = 614,656 elements (16x larger)

batch_size 32 exceeded 8GB VRAM. Required reduction to batch_size 4.
Loss values are comparable to baseline but this is expected on dummy data.
The real cost of smaller patches is memory and compute — not necessarily
accuracy, which would require real training to evaluate.

---

## Experiment 3 — Dropout: 0.1 vs 0.0 (Planned)

**Branch:** experiment/dropout-0.1-vs-0.0
**Question:** Does removing dropout change training stability or loss behavior?
**Change:** dropout 0.1 → 0.0
**Status:** Pending

---

## Experiment 4 — Learning Rate: 1e-4 vs 1e-3 (Planned)

**Branch:** experiment/lr-1e4-vs-1e3
**Question:** Does 10x higher learning rate cause instability?
**Change:** lr 1e-4 → 1e-3
**Status:** Pending

---