# TokenScope AI — Next-Gen LLM Token, Sampling & Embedding Studio

TokenScope AI is an advanced, interactive exploration studio designed to demystify how Large Language Models (LLMs) process natural language into tokens, vectors, probability distributions, and attention fields.

Live Reference Inspiration: [llm-token-explorer.vercel.app](https://llm-token-explorer.vercel.app/)

---

## 🌟 Key Features

### 1. Multi-Model Tokenizer & Token Inspector
- **GPT-4o & GPT-4 (`o200k_base` / `cl100k_base`)**: Byte-level Byte-Pair Encoding with OpenAI regex splitting.
- **Llama 3.1 & DeepSeek-V3 (`128k BPE`)**: Meta tokenizer conventions with SentencePiece-style ` ` prefix.
- **Claude 3.5 Sonnet**: Anthropic subword style.
- **BERT (WordPiece)**: Subword splitting with `##` continuation prefixes and `[CLS]`/`[SEP]` tokens.
- **UTF-8 Raw Bytes & Hex**: Byte-level decomposition (`0xE2 0x9C 0x85`) and character codepoint inspection.
- **Token Deep Inspector**: Click any token to view Token ID, Byte Size, UTF-8 Hex, and Subword Type.

### 2. Byte-Pair Encoding (BPE) Algorithm Training Lab
- Live interactive simulation of the authentic BPE training algorithm.
- Counts adjacent symbol frequencies across a training corpus.
- Step-by-step merge inspector with forward, backward, reset, and auto-play controls.
- Dynamic vocabulary expansion and live corpus token re-mapping.

### 3. Next-Token Logits & Stochastic Sampling Simulator
- Real-time simulation of forward-pass logits and next-token prediction.
- Dynamic **Temperature** slider ($T \in [0.0, 2.0]$) demonstrating greedy argmax vs. high-entropy flattening:
  $$P(w_i) = \frac{\exp(z_i / T)}{\sum_j \exp(z_j / T)}$$
- **Top-P (Nucleus Sampling)** filter ($P \in [0.1, 1.0]$) and **Top-K** filter.
- **Repetition Penalty** adjustment ($1.0$ to $2.0$).
- Single-step token generation and "Auto-Generate 5 Tokens" with live animation.

### 4. Multi-Head Self-Attention Matrix Visualizer
- Calculates scaled dot-product attention weights:
  $$\text{Attention}(Q, K) = \text{softmax}\left(\frac{Q K^T}{\sqrt{d_k}}\right)$$
- $N \times N$ interactive attention heatmap with cell hover tooltips.
- Specialized attention heads:
  - **Syntactic Head**: High local dependency and neighbor weights.
  - **Positional Head**: Prefix token anchoring and sentence boundary attention.
  - **Semantic Head**: Long-distance correlation between thematic nouns and roots.
  - **Causal Masked Head**: Upper-triangle masked out ($-\infty$) for autoregressive decoders.

### 5. 3D Latent Embedding Space & Vector Math Lab
- High-dimensional (64-D) semantic embeddings projected into 3D Cartesian space via **Principal Component Analysis (PCA)** power iteration.
- Interactive Plotly 3D scatter manifold with 360° orbit, zoom, pan, and cluster color categorization.
- **Vector Arithmetic Playground**: Solve geometric analogies in latent space:
  $$\vec{V}_{\text{target}} = \vec{A} - \vec{B} + \vec{C}$$
  - Classic presets: `king - man + woman = queen`, `paris - france + japan = tokyo`, `puppy - dog + cat = kitten`.
  - Calculates Cosine Similarity, Euclidean Distance, and Geometric Angle $\theta$.

### 6. Glitches, Anomalies & Token Healing Lab
- Interactive showcase of notorious tokenizer phenomena:
  - **Glitch Tokens**: `SolidGoldMagikarp`, `StreamerBot`, `petertodd` with anomalous centroid positions.
  - **The Token Healing Trap**: How greedy prefixes like `http` cause generation failures.
  - **Emoji Multi-Byte Explosion**: How single glyphs like `👨‍👩‍👧‍👦` decompose into 7 separate tokens.
  - **Whitespace Divergence**: Difference between `"word"` and `" word"`.
  - **Multi-Lingual Token Tax**: Non-Latin scripts requiring 3x–5x more tokens.

### 7. Real-Time Token Economics & Context Window Calculator
- Real-time inference cost estimation across GPT-4o, GPT-4o Mini, Claude 3.5 Sonnet, Gemini 1.5 Pro, DeepSeek-V3, and Llama 3.3 70B.
- Prompt Caching discounts (50% to 90% savings).
- Dynamic Context Window gauge ($128k$ reference, $200k$, and $2M$ limits).

---

## 🚀 Deployment

Built as a high-performance, zero-latency client-side application with zero external API dependencies. Runs on Vercel, Cloudflare Pages, GitHub Pages, or any static host.
