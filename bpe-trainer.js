/**
 * TokenScope AI - Interactive BPE (Byte-Pair Encoding) Training Lab
 * Simulates real BPE training step-by-step from raw text corpus to learned subword vocabulary.
 */

class BPETrainer {
  constructor() {
    this.corpus = "low lower newest widest lowest newer";
    this.maxVocab = 30;
    this.history = [];
    this.currentStep = 0;
    this.vocab = new Set();
    this.merges = [];
    this.isPlaying = false;
    this.playInterval = null;
    this.onUpdateCallback = null;
  }

  init(corpusText = null) {
    if (corpusText) {
      this.corpus = corpusText.trim();
    }
    this.history = [];
    this.currentStep = 0;
    this.merges = [];
    this.vocab = new Set();

    // Prepare initial word split with character tokens and </w> end marker
    const words = this.corpus.split(/\s+/).filter(w => w.length > 0);
    const wordFreqs = {};
    for (const w of words) {
      const chars = Array.from(w).join(' ') + ' </w>';
      wordFreqs[chars] = (wordFreqs[chars] || 0) + 1;
    }

    // Base vocab: all unique characters
    for (const char of this.corpus) {
      if (char !== ' ') this.vocab.add(char);
    }
    this.vocab.add('</w>');

    // Record Step 0
    this.history.push({
      step: 0,
      wordFreqs: JSON.parse(JSON.stringify(wordFreqs)),
      mergedPair: null,
      newSymbol: null,
      topCandidatePairs: this._countPairs(wordFreqs),
      vocabSize: this.vocab.size,
      vocabList: Array.from(this.vocab)
    });

    // Precompute up to 25 merge steps
    let currentWordFreqs = JSON.parse(JSON.stringify(wordFreqs));
    let runningVocab = new Set(this.vocab);

    for (let step = 1; step <= 25; step++) {
      const pairCounts = this._countPairs(currentWordFreqs);
      if (Object.keys(pairCounts).length === 0) break;

      // Find pair with max frequency
      let bestPair = null;
      let maxCount = -1;
      for (const [pairKey, count] of Object.entries(pairCounts)) {
        if (count > maxCount) {
          maxCount = count;
          bestPair = pairKey;
        }
      }

      if (!bestPair || maxCount < 1) break;

      const [first, second] = bestPair.split(':::');
      const newSymbol = first + second;
      runningVocab.add(newSymbol);

      // Merge pair in all word representations
      const nextWordFreqs = {};
      const targetPattern = new RegExp(`(^|\\s)${this._escapeRegex(first)}\\s+${this._escapeRegex(second)}(\\s|$)`, 'g');

      for (const [wStr, count] of Object.entries(currentWordFreqs)) {
        let updated = wStr;
        // Replace target pair with merged symbol
        const parts = updated.split(' ');
        const mergedParts = [];
        let i = 0;
        while (i < parts.length) {
          if (i < parts.length - 1 && parts[i] === first && parts[i + 1] === second) {
            mergedParts.push(newSymbol);
            i += 2;
          } else {
            mergedParts.push(parts[i]);
            i++;
          }
        }
        nextWordFreqs[mergedParts.join(' ')] = count;
      }

      currentWordFreqs = nextWordFreqs;

      this.history.push({
        step,
        wordFreqs: JSON.parse(JSON.stringify(currentWordFreqs)),
        mergedPair: [first, second],
        newSymbol,
        count: maxCount,
        topCandidatePairs: this._countPairs(currentWordFreqs),
        vocabSize: runningVocab.size,
        vocabList: Array.from(runningVocab)
      });
    }

    this._notify();
  }

  _escapeRegex(string) {
    return string.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
  }

  _countPairs(wordFreqs) {
    const pairCounts = {};
    for (const [wordStr, freq] of Object.entries(wordFreqs)) {
      const symbols = wordStr.split(' ');
      for (let i = 0; i < symbols.length - 1; i++) {
        const key = `${symbols[i]}:::${symbols[i + 1]}`;
        pairCounts[key] = (pairCounts[key] || 0) + freq;
      }
    }
    return pairCounts;
  }

  stepForward() {
    if (this.currentStep < this.history.length - 1) {
      this.currentStep++;
      this._notify();
    }
  }

  stepBackward() {
    if (this.currentStep > 0) {
      this.currentStep--;
      this._notify();
    }
  }

  goToStep(step) {
    if (step >= 0 && step < this.history.length) {
      this.currentStep = step;
      this._notify();
    }
  }

  togglePlay() {
    if (this.isPlaying) {
      this.pause();
    } else {
      this.play();
    }
  }

  play() {
    if (this.currentStep >= this.history.length - 1) {
      this.currentStep = 0;
    }
    this.isPlaying = true;
    this.playInterval = setInterval(() => {
      if (this.currentStep < this.history.length - 1) {
        this.stepForward();
      } else {
        this.pause();
      }
    }, 1200);
    this._notify();
  }

  pause() {
    this.isPlaying = false;
    if (this.playInterval) {
      clearInterval(this.playInterval);
      this.playInterval = null;
    }
    this._notify();
  }

  getCurrentState() {
    return {
      step: this.currentStep,
      totalSteps: this.history.length - 1,
      state: this.history[this.currentStep],
      history: this.history,
      isPlaying: this.isPlaying
    };
  }

  subscribe(callback) {
    this.onUpdateCallback = callback;
  }

  _notify() {
    if (this.onUpdateCallback) {
      this.onUpdateCallback(this.getCurrentState());
    }
  }
}

window.bpeTrainer = new BPETrainer();
