/**
 * TokenScope AI - Next-Token Logits, Probabilities & Sampling Simulator
 * Simulates LLM forward-pass logits, temperature scaling, top-p nucleus sampling,
 * top-k filtering, and stochastic token generation.
 */

class SamplingSimulator {
  constructor() {
    this.temperature = 0.7;
    this.topP = 0.9;
    this.topK = 20;
    this.repetitionPenalty = 1.1;

    // Common linguistic transitions for realistic candidate suggestions
    this.candidatePools = {
      default: [
        { text: ' is', logit: 4.8 },
        { text: ' the', logit: 4.5 },
        { text: ' that', logit: 4.1 },
        { text: ' of', logit: 3.9 },
        { text: ' and', logit: 3.7 },
        { text: ' in', logit: 3.4 },
        { text: ' to', logit: 3.1 },
        { text: ' a', logit: 2.9 },
        { text: ' with', logit: 2.6 },
        { text: ' for', logit: 2.3 },
        { text: ' as', logit: 2.0 },
        { text: ' on', logit: 1.8 },
        { text: ' by', logit: 1.5 },
        { text: ' which', logit: 1.2 },
        { text: '.', logit: 1.0 },
        { text: ',', logit: 0.8 },
        { text: ' also', logit: 0.5 },
        { text: ' not', logit: 0.2 },
        { text: ' can', logit: -0.1 },
        { text: ' will', logit: -0.4 }
      ],
      ai: [
        { text: ' models', logit: 5.2 },
        { text: ' systems', logit: 4.6 },
        { text: ' architecture', logit: 4.3 },
        { text: ' network', logit: 4.1 },
        { text: ' intelligence', logit: 3.9 },
        { text: ' algorithms', logit: 3.7 },
        { text: ' capabilities', logit: 3.3 },
        { text: ' training', logit: 3.1 },
        { text: ' tokens', logit: 2.8 },
        { text: ' representations', logit: 2.5 },
        { text: ' weights', logit: 2.2 },
        { text: ' layers', logit: 1.9 },
        { text: ' embeddings', logit: 1.6 },
        { text: ' inference', logit: 1.4 },
        { text: ' pipeline', logit: 1.1 },
        { text: ' accuracy', logit: 0.9 },
        { text: ' loss', logit: 0.6 },
        { text: ' dataset', logit: 0.3 },
        { text: ' parameters', logit: 0.1 },
        { text: ' generation', logit: -0.2 }
      ],
      code: [
        { text: ' def', logit: 4.9 },
        { text: ' return', logit: 4.7 },
        { text: ' self', logit: 4.3 },
        { text: ' import', logit: 4.0 },
        { text: ' =', logit: 3.8 },
        { text: ' class', logit: 3.5 },
        { text: ' for', logit: 3.2 },
        { text: ' if', logit: 3.0 },
        { text: ' None', logit: 2.7 },
        { text: ' True', logit: 2.4 },
        { text: '()', logit: 2.1 },
        { text: ':', logit: 1.9 },
        { text: ' print', logit: 1.6 },
        { text: ' async', logit: 1.3 },
        { text: ' await', logit: 1.0 },
        { text: ' try', logit: 0.8 },
        { text: ' except', logit: 0.5 },
        { text: ' list', logit: 0.2 },
        { text: ' dict', logit: -0.1 },
        { text: ' str', logit: -0.4 }
      ]
    };
  }

  setParams(temp, topP, topK, repPenalty) {
    this.temperature = Math.max(0.01, temp);
    this.topP = Math.min(1.0, Math.max(0.05, topP));
    this.topK = Math.max(1, Math.min(50, topK));
    this.repetitionPenalty = repPenalty || 1.0;
  }

  /**
   * Compute logits and probabilities for the given text prompt
   */
  computeDistribution(promptText) {
    if (!promptText || promptText.trim().length === 0) {
      promptText = "In artificial intelligence, neural";
    }

    const trimmed = promptText.trim();
    const lastWord = trimmed.split(/\s+/).pop().toLowerCase();

    // Select candidate basis
    let pool = this.candidatePools.default;
    if (/ai|model|neural|llm|token|transformer|gpt|vector|embedding|learning/.test(promptText.toLowerCase())) {
      pool = this.candidatePools.ai;
    } else if (/def|function|return|class|import|const|var|let|\{|\}|python/.test(promptText.toLowerCase())) {
      pool = this.candidatePools.code;
    }

    // Contextual logit modulation based on the last token
    const promptWords = promptText.toLowerCase().split(/\s+/);
    const seenWords = new Set(promptWords);

    let modulatedCandidates = pool.map((c, i) => {
      let logit = c.logit;

      // Deterministic variation per prompt context
      const hashBonus = (this._simpleHash(lastWord + c.text) % 20) / 10 - 1.0;
      logit += hashBonus;

      // Apply repetition penalty if candidate word already occurred in prompt
      const rawWord = c.text.trim().toLowerCase();
      if (seenWords.has(rawWord) && this.repetitionPenalty > 1.0) {
        logit = logit > 0 ? logit / this.repetitionPenalty : logit * this.repetitionPenalty;
      }

      return {
        text: c.text,
        baseLogit: parseFloat(c.logit.toFixed(2)),
        scaledLogit: parseFloat(logit.toFixed(2)),
        id: (typeof window !== 'undefined' && window.deterministicTokenId) ? window.deterministicTokenId(c.text, 2000, 100000) : 5000
      };
    });

    // Sort by logit descending
    modulatedCandidates.sort((a, b) => b.scaledLogit - a.scaledLogit);

    // Apply Temperature scaling: z' = z / T
    const isGreedy = this.temperature < 0.05;
    const temp = Math.max(0.01, this.temperature);

    const tempScaled = modulatedCandidates.map(c => ({
      ...c,
      tempLogit: isGreedy ? c.scaledLogit : c.scaledLogit / temp
    }));

    // Compute Softmax: P(w_i) = exp(z'_i) / sum(exp(z'_j))
    const maxLogit = Math.max(...tempScaled.map(c => c.tempLogit));
    const expValues = tempScaled.map(c => Math.exp(c.tempLogit - maxLogit)); // Numerical stability
    const sumExp = expValues.reduce((acc, v) => acc + v, 0);

    let probabilities = tempScaled.map((c, idx) => ({
      ...c,
      rawProb: sumExp > 0 ? expValues[idx] / sumExp : 0
    }));

    if (isGreedy) {
      probabilities = probabilities.map((p, idx) => ({
        ...p,
        rawProb: idx === 0 ? 1.0 : 0.0
      }));
    }

    // Apply Top-K filtering: keep only top K tokens
    const topKCandidates = probabilities.slice(0, this.topK);

    // Apply Top-P (Nucleus Sampling): accumulate probabilities up to topP
    let cumulativeProb = 0;
    const filteredCandidates = [];
    let insideNucleus = true;

    for (let i = 0; i < topKCandidates.length; i++) {
      const cand = topKCandidates[i];
      cumulativeProb += cand.rawProb;

      const isAllowed = insideNucleus;
      filteredCandidates.push({
        ...cand,
        cumulativeProb: parseFloat(cumulativeProb.toFixed(4)),
        inNucleus: isAllowed
      });

      if (cumulativeProb >= this.topP) {
        insideNucleus = false;
      }
    }

    // Renormalize probabilities among tokens accepted by Top-K & Top-P
    const acceptedTokens = filteredCandidates.filter(c => c.inNucleus);
    const acceptedSum = acceptedTokens.reduce((acc, c) => acc + c.rawProb, 0);

    const finalDistribution = filteredCandidates.map(c => {
      const finalP = (c.inNucleus && acceptedSum > 0) ? (c.rawProb / acceptedSum) : 0;
      return {
        ...c,
        finalProb: parseFloat(finalP.toFixed(4)),
        percentage: (finalP * 100).toFixed(1)
      };
    });

    return {
      candidates: finalDistribution,
      temperature: this.temperature,
      topP: this.topP,
      topK: this.topK,
      entropy: this._calculateEntropy(finalDistribution.map(c => c.finalProb)),
      mostLikelyToken: finalDistribution[0] ? finalDistribution[0].text : ''
    };
  }

  /**
   * Sample one token from the current probability distribution
   */
  sample(distribution) {
    const valid = distribution.candidates.filter(c => c.inNucleus && c.finalProb > 0);
    if (valid.length === 0) return distribution.candidates[0].text;

    if (this.temperature < 0.05) {
      return valid[0].text;
    }

    const rand = Math.random();
    let accumulated = 0;
    for (const cand of valid) {
      accumulated += cand.finalProb;
      if (rand <= accumulated) {
        return cand.text;
      }
    }
    return valid[0].text;
  }

  _calculateEntropy(probs) {
    let entropy = 0;
    for (const p of probs) {
      if (p > 0.0001) {
        entropy -= p * Math.log2(p);
      }
    }
    return parseFloat(entropy.toFixed(2));
  }

  _simpleHash(str) {
    let h = 0;
    for (let i = 0; i < str.length; i++) {
      h = (h * 31 + str.charCodeAt(i)) | 0;
    }
    return Math.abs(h);
  }
}

window.samplingSimulator = new SamplingSimulator();
