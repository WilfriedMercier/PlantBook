/**
 * Word-based article chunking for on-device embedding.
 *
 * Produces overlapping chunks sized to fit within the model's 128-token
 * limit. Uses word counts as a proxy for token counts (French text averages
 * ~1.3 tokens/word, so 80 words ≈ 104 tokens worst case, safely under 128).
 *
 * Matches the chunking strategy used in the full-dataset evaluation.
 */

export const CHUNK_WORDS = 80;
export const CHUNK_OVERLAP = 20;

export type ArticleChunk = {
  text: string;
};

/**
 * Split article text into overlapping word-based chunks.
 *
 * @param text The article plain text
 * @param title Article title, prepended to each chunk for context
 * @returns Array of chunk texts
 */
export function chunkArticleText(text: string, title: string): ArticleChunk[] {
  const prefix = title ? `${title} : ` : '';
  const words = text.split(/\s+/).filter(w => w.length > 0);
  if (words.length === 0) return [];

  // Short article: single chunk
  if (words.length <= CHUNK_WORDS) {
    return [{ text: prefix + words.join(' ') }];
  }

  const chunks: ArticleChunk[] = [];
  const step = CHUNK_WORDS - CHUNK_OVERLAP;

  for (let i = 0; i < words.length; i += step) {
    const chunkWords = words.slice(i, i + CHUNK_WORDS);
    if (chunkWords.length === 0) break;
    chunks.push({ text: prefix + chunkWords.join(' ') });
    if (i + CHUNK_WORDS >= words.length) break;
  }

  return chunks;
}
