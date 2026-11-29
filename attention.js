/**
 * TokenScope AI - Multi-Head Self-Attention Matrix Visualizer
 * Calculates interactive attention matrices: Attention(Q, K) = softmax(Q K^T / sqrt(d_k))
 * Simulates Syntactic, Positional, Semantic, and Causal attention heads.
 */

class AttentionVisualizer {
  constructor() {
    this.selectedHead = 'syntactic'; // 'syntactic', 'positional', 'semantic', 'causal'
    this.hoveredTokenIdx = null;
    this.selectedTokenIdx = null;
  }

  setHead(headName) {
    this.selectedHead = headName;
  }

  setSelectedToken(idx) {
    this.selectedTokenIdx = idx;
  }

  setHoveredToken(idx) {
    this.hoveredTokenIdx = idx;
  }

  /**
   * Compute N x N attention matrix for given list of tokens
   */
  computeAttentionMatrix(tokens) {
    const N = Math.min(tokens.length, 30); // Cap at 30 tokens for optimal grid visualization
    if (N === 0) return { matrix: [], tokens: [] };

    const slicedTokens = tokens.slice(0, N);
    const matrix = [];

    for (let i = 0; i < N; i++) {
      const row = [];
      const queryToken = slicedTokens[i];

      for (let j = 0; j < N; j++) {
        const keyToken = slicedTokens[j];
        let rawScore = 0;

        switch (this.selectedHead) {
          case 'syntactic':
            // High attention to immediate neighbors (distance 1 or 2)
            const dist = Math.abs(i - j);
            rawScore = 3.5 / (1 + dist * 1.8);
            if (i === j) rawScore += 1.2;
            break;

          case 'positional':
            // High attention to beginning of sequence (j=0) and recent tokens
            if (j === 0) rawScore += 3.0;
            if (j === i) rawScore += 2.0;
            if (j < i) rawScore += 1.0 / (1 + (i - j));
            break;

          case 'semantic':
            // Attention based on string similarity or shared semantic roots
            const qStr = queryToken.text.toLowerCase().trim();
            const kStr = keyToken.text.toLowerCase().trim();
            const similarity = this._semanticSimilarity(qStr, kStr);
            rawScore = similarity * 4.0;
            if (i === j) rawScore += 1.0;
            break;

          case 'causal':
            // Decoder-only autoregressive mask: tokens cannot attend to future tokens (j > i)
            if (j > i) {
              rawScore = -1e9; // Masked out
            } else {
              rawScore = 2.5 / (1 + (i - j) * 0.8);
              if (i === j) rawScore += 1.5;
            }
            break;

          default:
            rawScore = 1.0 / (1 + Math.abs(i - j));
        }

        // Add slight pseudo-random variation based on token IDs
        const tokenMod = ((queryToken.id * 17 + keyToken.id * 31) % 100) / 200 - 0.25;
        if (rawScore > -100) rawScore += tokenMod;

        row.push(rawScore);
      }

      // Softmax over row: exp(s) / sum(exp(s))
      const maxScore = Math.max(...row);
      const expScores = row.map(s => (s < -100 ? 0 : Math.exp(s - maxScore)));
      const sumExp = expScores.reduce((acc, v) => acc + v, 0);
      const normalizedRow = expScores.map(e => (sumExp > 0 ? parseFloat((e / sumExp).toFixed(3)) : 0));

      matrix.push(normalizedRow);
    }

    return {
      matrix,
      tokens: slicedTokens,
      head: this.selectedHead
    };
  }

  _semanticSimilarity(w1, w2) {
    if (!w1 || !w2) return 0.1;
    if (w1 === w2) return 0.8;
    if (w1.includes(w2) || w2.includes(w1)) return 0.6;

    // Check shared domain keywords
    const techWords = ['model', 'token', 'neural', 'learning', 'deep', 'transformer', 'attention', 'vector', 'embedding', 'ai'];
    if (techWords.includes(w1) && techWords.includes(w2)) return 0.75;

    let commonChars = 0;
    const minLen = Math.min(w1.length, w2.length);
    for (let c = 0; c < minLen; c++) {
      if (w1[c] === w2[c]) commonChars++;
    }
    return Math.min(0.5, commonChars / Math.max(w1.length, w2.length));
  }

  /**
   * Get list of top attended tokens for a specific token index
   */
  getTopAttended(matrixData, tokenIndex, limit = 5) {
    if (!matrixData.matrix[tokenIndex]) return [];
    const row = matrixData.matrix[tokenIndex];

    const indexed = row.map((weight, targetIdx) => ({
      sourceIdx: tokenIndex,
      targetIdx,
      targetToken: matrixData.tokens[targetIdx],
      weight
    }));

    indexed.sort((a, b) => b.weight - a.weight);
    return indexed.slice(0, limit);
  }
}

window.attentionVisualizer = new AttentionVisualizer();
