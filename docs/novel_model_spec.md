# Novel Model Specification

## Overview
We propose a salience‑aware encoder‑decoder for multi‑document summarization on NewsSumm. The backbone is a long‑context encoder‑decoder (LongT5). We add a salience head that regularizes generation by encouraging salient token distributions across the decoded sequence.

## Architecture
- Backbone: LongT5 encoder‑decoder
- Module: Linear salience head on decoded token representations
- Loss: Cross‑entropy + salience regularization term

## Formulation
- Let y be target tokens and z the decoder hidden states.
- Base loss: L_ce
- Salience term: L_s = ||W · mean(z)||₁
- Total: L = L_ce + λ · L_s

## Justification
- Salience guidance reduces redundancy and promotes coverage across multiple input documents while remaining lightweight and compatible with HF training pipelines.
