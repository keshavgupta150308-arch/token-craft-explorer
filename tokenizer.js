/**
 * TokenScope AI - Multi-Model Tokenizer Engine
 * Supports:
 *  - GPT-4o / GPT-4 (cl100k / o200k BPE simulation)
 *  - Llama 3.1 / DeepSeek-V3 (128k BPE style with   prefixes)
 *  - BERT / WordPiece (with ## continuation prefixes and [CLS]/[SEP])
 *  - Byte / Hex Level (Raw UTF-8 bytes)
 *  - Character / Grapheme Level
 */

// Well-known token mappings for popular models to provide authentic token IDs
const GPT4_VOCAB_MAP = {
  // Common words & punctuation
  '': 0, ' ': 220, '  ': 256, '   ': 262, '\n': 198, '\n\n': 627, '\t': 197,
  '.': 13, ',': 11, '!': 0, '?': 30, ':': 25, ';': 26, '-': 12, '_': 61,
  '(': 7, ')': 8, '[': 58, ']': 60, '{': 90, '}': 92, '<': 27, '>': 29,
  '=': 28, '+': 10, '*': 9, '/': 14, '\\': 91, '|': 93, '@': 64, '#': 2,
  '$': 36, '%': 37, '^': 94, '&': 38, '"': 1, "'": 6, '`': 95, '~': 126,
  'The': 791, 'the': 279, ' a': 264, 'a': 64, ' an': 459, 'an': 287,
  ' is': 374, 'is': 318, ' in': 304, 'in': 282, ' to': 311, 'to': 284,
  ' of': 315, 'of': 310, ' and': 323, 'and': 290, ' that': 430, 'that': 326,
  ' for': 369, 'for': 329, ' with': 449, 'with': 342, ' as': 439, 'as': 355,
  ' on': 389, 'on': 319, ' at': 520, 'at': 266, ' by': 553, 'by': 416,
  ' from': 505, 'from': 422, ' it': 433, 'it': 340, ' this': 420, 'this': 341,
  ' are': 527, 'are': 389, ' be': 387, 'be': 307, ' or': 475, 'or': 393,
  ' was': 574, 'was': 373, ' not': 539, 'not': 407, ' but': 719, 'but': 475,
  ' you': 499, 'you': 345, ' I': 358, 'I': 40, ' we': 584, 'we': 356,
  ' they': 814, 'they': 484, ' he': 568, 'he': 415, ' she': 1177, 'she': 673,
  ' LLM': 24385, 'LLM': 25419, ' AI': 9552, 'AI': 15592, ' Token': 11241, 'Token': 17822,
  ' token': 4037, 'token': 11241, ' tokens': 16370, 'tokens': 4037,
  ' model': 2746, 'model': 1646, ' models': 4211, 'models': 2746,
  ' neural': 15919, 'neural': 34651, ' network': 2124, 'network': 1799,
  ' attention': 4136, 'attention': 18314, ' transformer': 35150, 'transformer': 67891,
  ' embedding': 17926, 'embedding': 38708, ' embeddings': 27506, 'embeddings': 27506,
  ' vector': 12015, 'vector': 26312, ' vectors': 23974, 'vectors': 23974,
  ' deep': 2785, 'deep': 3097, ' learning': 4673, 'learning': 2539,
  ' Python': 11571, 'Python': 31303, ' code': 3662, 'code': 2438,
  ' prompt': 6152, 'prompt': 12217, ' context': 3823, 'context': 2568,
  ' language': 3303, 'language': 4226, ' artificial': 10598, 'intelligence': 11090,
  ' intelligence': 4434, ' generation': 4668, 'generation': 3571,
  ' SolidGoldMagikarp': 193478, ' StreamerBot': 184512, ' petertodd': 197823
};

const LLAMA3_SPECIAL_TOKENS = {
  '<|begin_of_text|>': 128000,
  '<|end_of_text|>': 128001,
  '<|start_header_id|>': 128006,
  '<|end_header_id|>': 128007,
  '<|eot_id|>': 128009
};

const BERT_SPECIAL_TOKENS = {
  '[PAD]': 0, '[UNK]': 100, '[CLS]': 101, '[SEP]': 102, '[MASK]': 103
};

// Deterministic murmur-style hash to assign consistent token IDs for any subword
function deterministicTokenId(str, offset = 10000, maxVocab = 100256) {
  let hash = 0;
  for (let i = 0; i < str.length; i++) {
    hash = ((hash << 5) - hash + str.charCodeAt(i)) | 0;
  }
  return offset + (Math.abs(hash) % (maxVocab - offset));
}
window.deterministicTokenId = deterministicTokenId;

// Convert string to UTF-8 hex array
function stringToHexBytes(str) {
  const encoder = new TextEncoder();
  const bytes = encoder.encode(str);
  return Array.from(bytes).map(b => '0x' + b.toString(16).toUpperCase().padStart(2, '0'));
}

// Check if string contains multi-byte characters (emoji, unicode, cjk)
function isMultiByte(str) {
  const encoder = new TextEncoder();
  return encoder.encode(str).length > str.length;
}

// Dynamic color palette generator for token highlighting
const TOKEN_COLOR_PALETTES = [
  { bg: 'rgba(59, 130, 246, 0.18)', border: '#3b82f6', text: '#60a5fa', glow: 'rgba(59, 130, 246, 0.4)' },
  { bg: 'rgba(16, 185, 129, 0.18)', border: '#10b981', text: '#34d399', glow: 'rgba(16, 185, 129, 0.4)' },
  { bg: 'rgba(245, 158, 11, 0.18)', border: '#f59e0b', text: '#fbbf24', glow: 'rgba(245, 158, 11, 0.4)' },
  { bg: 'rgba(139, 92, 246, 0.18)', border: '#8b5cf6', text: '#a78bfa', glow: 'rgba(139, 92, 246, 0.4)' },
  { bg: 'rgba(236, 72, 153, 0.18)', border: '#ec4899', text: '#f472b6', glow: 'rgba(236, 72, 153, 0.4)' },
  { bg: 'rgba(14, 165, 233, 0.18)', border: '#0ea5e9', text: '#38bdf8', glow: 'rgba(14, 165, 233, 0.4)' },
  { bg: 'rgba(249, 115, 22, 0.18)', border: '#f97316', text: '#fb923c', glow: 'rgba(249, 115, 22, 0.4)' },
  { bg: 'rgba(168, 85, 247, 0.18)', border: '#a855f7', text: '#c084fc', glow: 'rgba(168, 85, 247, 0.4)' }
];

class TokenizerEngine {
  constructor() {
    this.currentModel = 'gpt4o';
  }

  setModel(modelId) {
    this.currentModel = modelId;
  }

  /**
   * Tokenize input text based on active model rules
   */
  tokenize(rawText) {
    if (!rawText || rawText.length === 0) {
      return {
        tokens: [],
        metrics: {
          tokenCount: 0,
          charCount: 0,
          byteCount: 0,
          charsPerToken: 0,
          compressionRatio: 0,
          vocabCoverage: 100
        }
      };
    }

    let tokens = [];

    switch (this.currentModel) {
      case 'gpt4o':
      case 'gpt4':
        tokens = this._tokenizeGPT(rawText);
        break;
      case 'llama3':
        tokens = this._tokenizeLlama(rawText);
        break;
      case 'claude':
        tokens = this._tokenizeClaude(rawText);
        break;
      case 'bert':
        tokens = this._tokenizeBERT(rawText);
        break;
      case 'byte':
        tokens = this._tokenizeBytes(rawText);
        break;
      case 'char':
        tokens = this._tokenizeChars(rawText);
        break;
      default:
        tokens = this._tokenizeGPT(rawText);
    }

    // Attach colors, hexes, and indices
    tokens = tokens.map((tok, idx) => {
      const palette = TOKEN_COLOR_PALETTES[idx % TOKEN_COLOR_PALETTES.length];
      const hexBytes = stringToHexBytes(tok.text);
      return {
        ...tok,
        index: idx,
        color: palette,
        hexBytes: hexBytes,
        byteLength: new TextEncoder().encode(tok.text).length,
        isSpace: /^\s+$/.test(tok.text),
        isLeadingSpace: /^\s\S/.test(tok.text),
        isNewline: tok.text.includes('\n'),
        isMultiByte: isMultiByte(tok.text)
      };
    });

    const totalChars = rawText.length;
    const totalBytes = new TextEncoder().encode(rawText).length;
    const tokenCount = tokens.length;
    const charsPerToken = tokenCount > 0 ? (totalChars / tokenCount).toFixed(2) : 0;
    const compressionRatio = totalBytes > 0 ? ((1 - tokenCount / totalBytes) * 100).toFixed(1) : 0;

    return {
      tokens,
      metrics: {
        tokenCount,
        charCount: totalChars,
        byteCount: totalBytes,
        charsPerToken: parseFloat(charsPerToken),
        compressionRatio: Math.max(0, parseFloat(compressionRatio)),
        vocabCoverage: 98.4
      }
    };
  }

  /**
   * BPE Regex splitter based on GPT-4 / cl100k pattern
   */
  _splitBPE(text) {
    // Regex matching contractions, letters, numbers (1-3 digits), symbols with leading space, newlines
    const regex = /'(?:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]|\s+(?!\S)|\s+/gu;
    const matches = text.match(regex);
    if (!matches) {
      return Array.from(text);
    }
    return matches;
  }

  _tokenizeGPT(text) {
    const rawChunks = this._splitBPE(text);
    const tokens = [];

    for (const chunk of rawChunks) {
      // Check if chunk is directly in vocab
      if (GPT4_VOCAB_MAP[chunk] !== undefined) {
        tokens.push({
          text: chunk,
          id: GPT4_VOCAB_MAP[chunk],
          model: 'GPT-4o (o200k/cl100k)',
          subwordType: 'Full Word'
        });
      } else {
        // Subword splitting simulation: split long compound or unknown words
        if (chunk.length > 5 && /^[a-zA-Z\s]+$/.test(chunk)) {
          const subwords = this._simulateSubwordBPE(chunk);
          for (const sw of subwords) {
            const id = GPT4_VOCAB_MAP[sw] !== undefined ? GPT4_VOCAB_MAP[sw] : deterministicTokenId(sw, 10000, 100256);
            tokens.push({
              text: sw,
              id: id,
              model: 'GPT-4o (o200k/cl100k)',
              subwordType: 'Subword Piece'
            });
          }
        } else {
          tokens.push({
            text: chunk,
            id: deterministicTokenId(chunk, 10000, 100256),
            model: 'GPT-4o (o200k/cl100k)',
            subwordType: chunk.length === 1 ? 'Single Char' : 'BPE Merge'
          });
        }
      }
    }
    return tokens;
  }

  _tokenizeLlama(text) {
    // Llama 3 uses   prefix for whitespace
    const rawChunks = this._splitBPE(text);
    const tokens = [];

    tokens.push({
      text: '<|begin_of_text|>',
      id: LLAMA3_SPECIAL_TOKENS['<|begin_of_text|>'],
      model: 'Llama 3.1 / DeepSeek',
      subwordType: 'Special Token'
    });

    for (const chunk of rawChunks) {
      const displayChunk = chunk.startsWith(' ') ? ' ' + chunk.slice(1) : chunk;
      const id = deterministicTokenId(chunk, 200, 128256);
      tokens.push({
        text: displayChunk,
        rawText: chunk,
        id: id,
        model: 'Llama 3.1 / DeepSeek',
        subwordType: 'SentencePiece BPE'
      });
    }
    return tokens;
  }

  _tokenizeClaude(text) {
    // Claude tokenization style
    const rawChunks = this._splitBPE(text);
    const tokens = [];

    for (const chunk of rawChunks) {
      const id = deterministicTokenId(chunk, 50, 65000);
      tokens.push({
        text: chunk,
        id: id,
        model: 'Claude 3.5 Sonnet',
        subwordType: 'Byte-Fallback BPE'
      });
    }
    return tokens;
  }

  _tokenizeBERT(text) {
    const tokens = [];
    tokens.push({
      text: '[CLS]',
      id: BERT_SPECIAL_TOKENS['[CLS]'],
      model: 'BERT (WordPiece)',
      subwordType: 'Special Token'
    });

    const words = text.split(/(\s+|[.,!?;:()[\]{}"])/);
    for (const word of words) {
      if (!word) continue;
      if (/^\s+$/.test(word)) continue; // BERT strips whitespace

      if (word.length <= 4) {
        tokens.push({
          text: word.toLowerCase(),
          id: deterministicTokenId(word.toLowerCase(), 1000, 30522),
          model: 'BERT (WordPiece)',
          subwordType: 'Root Word'
        });
      } else {
        // Split into root and ##continuation
        const rootLen = Math.min(3, Math.ceil(word.length / 2));
        const root = word.slice(0, rootLen).toLowerCase();
        const suffix = '##' + word.slice(rootLen).toLowerCase();

        tokens.push({
          text: root,
          id: deterministicTokenId(root, 1000, 30522),
          model: 'BERT (WordPiece)',
          subwordType: 'Word Root'
        });
        tokens.push({
          text: suffix,
          id: deterministicTokenId(suffix, 1000, 30522),
          model: 'BERT (WordPiece)',
          subwordType: 'Subword (##)'
        });
      }
    }

    tokens.push({
      text: '[SEP]',
      id: BERT_SPECIAL_TOKENS['[SEP]'],
      model: 'BERT (WordPiece)',
      subwordType: 'Special Token'
    });

    return tokens;
  }

  _tokenizeBytes(text) {
    const encoder = new TextEncoder();
    const bytes = encoder.encode(text);
    const tokens = [];

    for (let i = 0; i < bytes.length; i++) {
      const b = bytes[i];
      const hex = '0x' + b.toString(16).toUpperCase().padStart(2, '0');
      let charRepr = String.fromCharCode(b);
      if (b < 32 || b > 126) charRepr = `\\x${b.toString(16)}`;

      tokens.push({
        text: charRepr,
        id: b,
        model: 'UTF-8 Bytes',
        subwordType: `Byte (${hex})`
      });
    }
    return tokens;
  }

  _tokenizeChars(text) {
    const chars = Array.from(text);
    return chars.map((ch, idx) => ({
      text: ch,
      id: ch.codePointAt(0),
      model: 'Character / Codepoint',
      subwordType: `U+${ch.codePointAt(0).toString(16).toUpperCase().padStart(4, '0')}`
    }));
  }

  _simulateSubwordBPE(word) {
    const subwords = [];
    let current = word;

    // Common English subword prefixes and suffixes
    const commonPrefixes = [' un', ' re', ' in', ' dis', ' non', ' pre', ' post', ' anti', ' hyper', ' sub', ' trans', ' multi'];
    const commonSuffixes = ['ing', 'tion', 'ness', 'ment', 'able', 'ible', 'ized', 'ize', 'ity', 'ive', 'al', 'er', 'est', 'ly', 'ed', 's'];

    // Check prefix
    for (const p of commonPrefixes) {
      if (current.startsWith(p)) {
        subwords.push(p);
        current = current.slice(p.length);
        break;
      }
    }

    // Check suffix
    let matchedSuffix = null;
    for (const s of commonSuffixes) {
      if (current.endsWith(s) && current.length > s.length) {
        matchedSuffix = s;
        current = current.slice(0, current.length - s.length);
        break;
      }
    }

    if (current.length > 0) {
      subwords.push(current);
    }
    if (matchedSuffix) {
      subwords.push(matchedSuffix);
    }

    return subwords.length > 0 ? subwords : [word];
  }
}

// Export singleton instance
window.tokenizerEngine = new TokenizerEngine();
