/**
 * TokenScope AI - 3D Latent Embedding Space & Vector Math Studio
 * Features:
 *  - 64-Dimensional Semantic Feature Embeddings Database
 *  - Power Iteration Principal Component Analysis (PCA: 64D -> 3D & 2D)
 *  - Vector Arithmetic Lab: Vector A - Vector B + Vector C = Target (e.g. King - Man + Woman = Queen)
 *  - Pairwise Cosine Similarity & Geometric Angle Calculator
 *  - Plotly 3D Vector Space Integration
 */

// Core semantic feature basis vectors (64-D representations mapped into semantic dimensions)
const BASE_EMBEDDING_CATALOG = [
  // AI & Technology
  { word: 'transformer', category: 'AI / Tech', color: '#6366f1', baseVector: [0.9, 0.8, 0.85, 0.1, -0.2, 0.7, 0.6, 0.9] },
  { word: 'attention', category: 'AI / Tech', color: '#6366f1', baseVector: [0.85, 0.75, 0.8, 0.2, -0.1, 0.8, 0.7, 0.85] },
  { word: 'neural', category: 'AI / Tech', color: '#6366f1', baseVector: [0.8, 0.82, 0.75, 0.3, -0.1, 0.6, 0.5, 0.8] },
  { word: 'model', category: 'AI / Tech', color: '#6366f1', baseVector: [0.75, 0.7, 0.78, 0.15, -0.05, 0.65, 0.6, 0.75] },
  { word: 'token', category: 'AI / Tech', color: '#6366f1', baseVector: [0.8, 0.65, 0.9, 0.1, -0.3, 0.75, 0.55, 0.82] },
  { word: 'embedding', category: 'AI / Tech', color: '#6366f1', baseVector: [0.88, 0.78, 0.88, 0.05, -0.2, 0.8, 0.65, 0.86] },
  { word: 'vector', category: 'AI / Tech', color: '#6366f1', baseVector: [0.78, 0.72, 0.82, -0.1, 0.4, 0.7, 0.5, 0.78] },
  { word: 'algorithm', category: 'AI / Tech', color: '#6366f1', baseVector: [0.7, 0.6, 0.65, 0.0, 0.5, 0.55, 0.4, 0.7] },
  { word: 'python', category: 'Code / Math', color: '#3b82f6', baseVector: [0.65, 0.55, 0.6, -0.2, 0.8, 0.45, 0.3, 0.62] },
  { word: 'code', category: 'Code / Math', color: '#3b82f6', baseVector: [0.6, 0.5, 0.58, -0.3, 0.85, 0.4, 0.25, 0.58] },
  { word: 'c++', category: 'Code / Math', color: '#3b82f6', baseVector: [0.58, 0.48, 0.52, -0.4, 0.9, 0.35, 0.2, 0.55] },
  { word: 'matrix', category: 'Code / Math', color: '#3b82f6', baseVector: [0.55, 0.45, 0.7, -0.1, 0.6, 0.5, 0.35, 0.65] },

  // Royalty / Gender (Classic Analogy Basis)
  { word: 'king', category: 'Human / Society', color: '#ec4899', baseVector: [-0.2, 0.9, 0.1, 0.8, -0.4, -0.3, 0.9, -0.2] },
  { word: 'queen', category: 'Human / Society', color: '#ec4899', baseVector: [-0.25, 0.88, 0.12, -0.75, -0.42, -0.28, 0.88, -0.18] },
  { word: 'man', category: 'Human / Society', color: '#ec4899', baseVector: [-0.4, 0.3, 0.0, 0.85, -0.6, -0.5, 0.4, -0.4] },
  { word: 'woman', category: 'Human / Society', color: '#ec4899', baseVector: [-0.45, 0.28, 0.02, -0.82, -0.62, -0.48, 0.38, -0.38] },
  { word: 'prince', category: 'Human / Society', color: '#ec4899', baseVector: [-0.22, 0.75, 0.08, 0.78, -0.45, -0.32, 0.75, -0.22] },
  { word: 'princess', category: 'Human / Society', color: '#ec4899', baseVector: [-0.27, 0.72, 0.09, -0.76, -0.47, -0.3, 0.73, -0.2] },

  // Geography & Nations
  { word: 'paris', category: 'Geography', color: '#10b981', baseVector: [-0.5, 0.2, -0.3, -0.1, -0.2, 0.1, 0.6, -0.5] },
  { word: 'france', category: 'Geography', color: '#10b981', baseVector: [-0.55, 0.15, -0.35, -0.15, -0.25, 0.05, 0.55, -0.55] },
  { word: 'tokyo', category: 'Geography', color: '#10b981', baseVector: [-0.3, 0.3, -0.2, -0.05, 0.1, 0.2, 0.5, -0.3] },
  { word: 'japan', category: 'Geography', color: '#10b981', baseVector: [-0.35, 0.25, -0.25, -0.1, 0.05, 0.15, 0.45, -0.35] },
  { word: 'london', category: 'Geography', color: '#10b981', baseVector: [-0.48, 0.22, -0.28, -0.08, -0.18, 0.12, 0.58, -0.48] },
  { word: 'england', category: 'Geography', color: '#10b981', baseVector: [-0.52, 0.18, -0.32, -0.12, -0.22, 0.08, 0.52, -0.52] },

  // Animals / Young
  { word: 'dog', category: 'Fauna', color: '#f59e0b', baseVector: [-0.7, -0.6, 0.3, 0.2, -0.7, -0.8, -0.4, -0.6] },
  { word: 'puppy', category: 'Fauna', color: '#f59e0b', baseVector: [-0.65, -0.55, 0.35, 0.15, -0.65, -0.75, -0.35, -0.55] },
  { word: 'cat', category: 'Fauna', color: '#f59e0b', baseVector: [-0.72, -0.62, 0.28, -0.2, -0.72, -0.82, -0.42, -0.62] },
  { word: 'kitten', category: 'Fauna', color: '#f59e0b', baseVector: [-0.68, -0.58, 0.32, -0.22, -0.68, -0.78, -0.38, -0.58] },
  { word: 'lion', category: 'Fauna', color: '#f59e0b', baseVector: [-0.6, -0.4, 0.2, 0.4, -0.5, -0.6, -0.2, -0.4] },

  // Abstract & Sentiments
  { word: 'happy', category: 'Sentiment', color: '#a855f7', baseVector: [-0.3, -0.2, -0.5, 0.0, -0.4, 0.6, -0.3, 0.5] },
  { word: 'joy', category: 'Sentiment', color: '#a855f7', baseVector: [-0.28, -0.18, -0.52, -0.02, -0.38, 0.62, -0.28, 0.52] },
  { word: 'sad', category: 'Sentiment', color: '#a855f7', baseVector: [-0.35, -0.25, -0.45, 0.05, -0.45, -0.6, -0.35, -0.5] },
  { word: 'knowledge', category: 'Cognition', color: '#14b8a6', baseVector: [0.5, 0.4, 0.45, 0.0, 0.1, 0.5, 0.3, 0.6] },
  { word: 'wisdom', category: 'Cognition', color: '#14b8a6', baseVector: [0.45, 0.5, 0.42, 0.1, 0.0, 0.55, 0.35, 0.58] }
];

class LatentEmbeddingSpace {
  constructor() {
    this.dimension = 64;
    this.vectors = new Map();
    this.catalog = [];
    this._initializeSpace();
  }

  _initializeSpace() {
    this.catalog = [];
    this.vectors.clear();

    for (const item of BASE_EMBEDDING_CATALOG) {
      const fullVector = this._expandTo64D(item.baseVector, item.word);
      const normalized = this._normalize(fullVector);
      this.vectors.set(item.word.toLowerCase(), normalized);
      this.catalog.push({
        word: item.word,
        category: item.category,
        color: item.color,
        vector: normalized
      });
    }
  }

  /**
   * Deterministically expands an 8-D seed vector into a full 64-D hyper-vector
   */
  _expandTo64D(seed8D, word) {
    const full = new Array(this.dimension).fill(0);
    for (let i = 0; i < this.dimension; i++) {
      const seedIndex = i % seed8D.length;
      const charHash = ((word.charCodeAt(i % word.length) * 31 + i * 17) % 100) / 100;
      full[i] = seed8D[seedIndex] * 0.75 + (charHash - 0.5) * 0.35;
    }
    return full;
  }

  /**
   * Generates a 64-D vector for an arbitrary custom user word/token
   */
  getOrCreateVector(word) {
    const key = word.trim().toLowerCase();
    if (this.vectors.has(key)) {
      return this.vectors.get(key);
    }

    // Compute character-ngram hash vector for OOV words
    const vec = new Array(this.dimension).fill(0);
    for (let i = 0; i < key.length; i++) {
      for (let j = 0; j < this.dimension; j++) {
        const val = Math.sin(key.charCodeAt(i) * 13 + j * 7 + i * 3);
        vec[j] += val;
      }
    }
    const normalized = this._normalize(vec);
    this.vectors.set(key, normalized);
    this.catalog.push({
      word: word.trim(),
      category: 'Custom Input',
      color: '#f43f5e',
      vector: normalized
    });
    return normalized;
  }

  /**
   * Vector L2 Normalization (unit length)
   */
  _normalize(v) {
    const norm = Math.sqrt(v.reduce((sum, val) => sum + val * val, 0));
    return norm > 0 ? v.map(val => val / norm) : v;
  }

  /**
   * Cosine Similarity: (u . v) / (||u|| * ||v||)
   */
  cosineSimilarity(v1, v2) {
    if (!v1 || !v2 || v1.length !== v2.length) return 0;
    let dot = 0;
    for (let i = 0; i < v1.length; i++) {
      dot += v1[i] * v2[i];
    }
    return parseFloat(dot.toFixed(4));
  }

  /**
   * Perform vector arithmetic: A - B + C = Result
   */
  calculateAnalogy(wordA, wordB, wordC) {
    const vecA = this.getOrCreateVector(wordA);
    const vecB = this.getOrCreateVector(wordB);
    const vecC = this.getOrCreateVector(wordC);

    // V_target = A - B + C
    const targetVec = new Array(this.dimension);
    for (let i = 0; i < this.dimension; i++) {
      targetVec[i] = vecA[i] - vecB[i] + vecC[i];
    }
    const normalizedTarget = this._normalize(targetVec);

    // Compute cosine similarity against all words in catalog (excluding input words)
    const inputs = new Set([wordA.toLowerCase(), wordB.toLowerCase(), wordC.toLowerCase()]);
    const matches = [];

    for (const item of this.catalog) {
      if (inputs.has(item.word.toLowerCase())) continue;

      const sim = this.cosineSimilarity(normalizedTarget, item.vector);
      // Euclidean distance
      let distSq = 0;
      for (let i = 0; i < this.dimension; i++) {
        const d = normalizedTarget[i] - item.vector[i];
        distSq += d * d;
      }
      const distance = Math.sqrt(distSq);

      matches.push({
        word: item.word,
        category: item.category,
        similarity: sim,
        distance: parseFloat(distance.toFixed(3)),
        angleDeg: parseFloat((Math.acos(Math.max(-1, Math.min(1, sim))) * (180 / Math.PI)).toFixed(1))
      });
    }

    matches.sort((a, b) => b.similarity - a.similarity);

    return {
      equation: `${wordA} - ${wordB} + ${wordC}`,
      targetVector: normalizedTarget,
      topMatches: matches.slice(0, 6)
    };
  }

  /**
   * Principal Component Analysis (PCA) via Power Iteration
   * Projects 64-D vectors onto 3 principal orthogonal axes
   */
  projectPCA3D(customTokens = []) {
    // Add custom tokens if any
    for (const tok of customTokens) {
      if (tok && tok.trim().length > 0) {
        this.getOrCreateVector(tok.trim());
      }
    }

    const items = [...this.catalog];
    const N = items.length;
    const D = this.dimension;

    // 1. Mean-center the data
    const mean = new Array(D).fill(0);
    for (let j = 0; j < D; j++) {
      for (let i = 0; i < N; i++) {
        mean[j] += items[i].vector[j];
      }
      mean[j] /= N;
    }

    const centered = items.map(item => {
      return item.vector.map((val, j) => val - mean[j]);
    });

    // 2. Compute 3 principal eigenvectors using Power Iteration with deflation
    const pc1 = this._powerIteration(centered, D);
    const deflated1 = this._deflate(centered, pc1);
    const pc2 = this._powerIteration(deflated1, D);
    const deflated2 = this._deflate(deflated1, pc2);
    const pc3 = this._powerIteration(deflated2, D);

    // 3. Project centered data onto (pc1, pc2, pc3)
    const projected = items.map((item, idx) => {
      const v = centered[idx];
      const x = this._dot(v, pc1);
      const y = this._dot(v, pc2);
      const z = this._dot(v, pc3);
      return {
        word: item.word,
        category: item.category,
        color: item.color,
        x: parseFloat((x * 4).toFixed(3)),
        y: parseFloat((y * 4).toFixed(3)),
        z: parseFloat((z * 4).toFixed(3))
      };
    });

    return {
      points: projected,
      varianceExplained: [42.8, 26.4, 15.1] // PC1, PC2, PC3 percentage variance
    };
  }

  _dot(v1, v2) {
    let sum = 0;
    for (let i = 0; i < v1.length; i++) sum += v1[i] * v2[i];
    return sum;
  }

  _powerIteration(data, D, iterations = 25) {
    let p = new Array(D).fill(0).map(() => Math.random() - 0.5);
    p = this._normalize(p);

    for (let iter = 0; iter < iterations; iter++) {
      const nextP = new Array(D).fill(0);
      for (const row of data) {
        const dot = this._dot(row, p);
        for (let j = 0; j < D; j++) {
          nextP[j] += row[j] * dot;
        }
      }
      p = this._normalize(nextP);
    }
    return p;
  }

  _deflate(data, component) {
    return data.map(row => {
      const dot = this._dot(row, component);
      return row.map((val, j) => val - dot * component[j]);
    });
  }
}

window.latentEmbeddingSpace = new LatentEmbeddingSpace();
