/**
 * On-device embedding manager.
 *
 * Computes search embeddings for downloaded articles. Separate from the
 * download step so users can download content first (network-bound) and
 * embed later (compute-bound, e.g. while charging).
 *
 * Progress is persisted after each article. Pause takes effect between
 * articles. Already-embedded articles are skipped on resume.
 */

import AsyncStorage from '@react-native-async-storage/async-storage';
import { getPlantCatalog } from './plantArticles';
import { getDownloadedIds, loadArticle } from './articleStore';
import { indexArticleOnDevice, isArticleIndexed, getIndexingStats } from './vectorStore';
import { DB, open } from '@op-engineering/op-sqlite';

const EMBED_PROGRESS_KEY = '@plantbook/embed-progress-v1';

export type EmbedStatus = 'idle' | 'embedding' | 'paused' | 'complete' | 'error';

export type EmbedProgress = {
  status: EmbedStatus;
  articlesEmbedded: number;
  articlesPending: number;
  currentArticleTitle: string | null;
  chunksEncoded: number;
  error: string | null;
};

type PersistedEmbedProgress = {
  completedIds: string[];
  chunksEncoded: number;
};

async function loadEmbedProgress(): Promise<PersistedEmbedProgress> {
  const json = await AsyncStorage.getItem(EMBED_PROGRESS_KEY);
  if (!json) return { completedIds: [], chunksEncoded: 0 };
  try {
    const parsed = JSON.parse(json);
    if (
      typeof parsed !== 'object' || parsed === null ||
      !Array.isArray(parsed.completedIds) ||
      typeof parsed.chunksEncoded !== 'number'
    ) {
      return { completedIds: [], chunksEncoded: 0 };
    }
    return parsed as PersistedEmbedProgress;
  } catch {
    return { completedIds: [], chunksEncoded: 0 };
  }
}

async function saveEmbedProgress(progress: PersistedEmbedProgress): Promise<void> {
  await AsyncStorage.setItem(EMBED_PROGRESS_KEY, JSON.stringify(progress));
}

let pauseRequested = false;

export function requestEmbedPause(): void {
  pauseRequested = true;
}

export function clearEmbedPause(): void {
  pauseRequested = false;
}

/**
 * Get the current embedding status without starting embedding.
 */
export async function getEmbedStatus(): Promise<EmbedProgress> {
  const catalog = await getPlantCatalog();
  const downloadedIds = await getDownloadedIds();
  const progress = await loadEmbedProgress();
  const completedSet = new Set(progress.completedIds);

  // Count downloaded articles that still need embedding
  let pending = 0;
  let embedded = 0;
  for (const plant of catalog) {
    if (!downloadedIds.has(plant.id)) continue;
    if (completedSet.has(plant.id)) {
      embedded += 1;
    } else {
      pending += 1;
    }
  }

  const stats = await getIndexingStats();

  return {
    status: pending === 0 && downloadedIds.size > 0 ? 'complete' : 'idle',
    articlesEmbedded: embedded,
    articlesPending: pending,
    currentArticleTitle: null,
    chunksEncoded: progress.chunksEncoded,
    error: null,
  };
}

/**
 * Check if there are downloaded articles waiting to be embedded.
 */
export async function hasArticlesToEmbed(): Promise<boolean> {
  const status = await getEmbedStatus();
  return status.articlesPending > 0;
}

/**
 * Embed all downloaded articles that haven't been embedded yet.
 *
 * @param onProgress Called after each article
 */
export async function embedDownloadedArticles(
  onProgress: (progress: EmbedProgress) => void
): Promise<EmbedProgress> {
  const catalog = await getPlantCatalog();
  const downloadedIds = await getDownloadedIds();
  const progress = await loadEmbedProgress();
  const completedSet = new Set(progress.completedIds);

  // Build list of downloaded articles that need embedding
  const pending = catalog.filter(
    plant => downloadedIds.has(plant.id) && !completedSet.has(plant.id)
  );

  let chunksEncoded = progress.chunksEncoded;
  let embedded = completedSet.size;
  let processed = 0;

  const report = (status: EmbedStatus, currentTitle: string | null, error: string | null = null) => {
    onProgress({
      status,
      articlesEmbedded: embedded,
      articlesPending: pending.length - processed,
      currentArticleTitle: currentTitle,
      chunksEncoded,
      error,
    });
  };

  if (pending.length === 0) {
    const finalProgress: EmbedProgress = {
      status: downloadedIds.size > 0 ? 'complete' : 'idle',
      articlesEmbedded: embedded,
      articlesPending: 0,
      currentArticleTitle: null,
      chunksEncoded,
      error: null,
    };
    onProgress(finalProgress);
    return finalProgress;
  }

  clearEmbedPause();
  report('embedding', null);

  for (const plant of pending) {
    if (pauseRequested) {
      const pausedProgress: EmbedProgress = {
        status: 'paused',
        articlesEmbedded: embedded,
        articlesPending: pending.length - processed,
        currentArticleTitle: plant.title,
        chunksEncoded,
        error: null,
      };
      onProgress(pausedProgress);
      return pausedProgress;
    }

    try {
      report('embedding', plant.title);

      const content = await loadArticle(plant.id);
      if (!content) {
        // Article content was deleted; skip
        completedSet.add(plant.id);
        processed += 1;
        continue;
      }

      const alreadyIndexed = await isArticleIndexed(plant.id);
      if (!alreadyIndexed) {
        const chunkCount = await indexArticleOnDevice(plant.id, plant.title, content.text);
        chunksEncoded += chunkCount;
      }

      completedSet.add(plant.id);
      embedded += 1;
      processed += 1;
      await saveEmbedProgress({
        completedIds: [...completedSet],
        chunksEncoded,
      });

      report('embedding', null);
    } catch (error) {
      const message = error instanceof Error ? error.message : String(error);
      const errorProgress: EmbedProgress = {
        status: 'error',
        articlesEmbedded: embedded,
        articlesPending: pending.length - processed,
        currentArticleTitle: plant.title,
        chunksEncoded,
        error: message,
      };
      onProgress(errorProgress);
      return errorProgress;
    }
  }

  const completeProgress: EmbedProgress = {
    status: 'complete',
    articlesEmbedded: embedded,
    articlesPending: 0,
    currentArticleTitle: null,
    chunksEncoded,
    error: null,
  };
  onProgress(completeProgress);
  return completeProgress;
}

/**
 * Clear all computed embeddings (but keep downloaded article content).
 * The bundled 100 articles' embeddings are also cleared — they will be
 * re-imported from the bundled index on next app launch.
 */
export async function clearAllEmbeddings(): Promise<void> {
  const db = open({ name: 'plantbook-vectors.sqlite' });
  try {
    await db.executeBatch([
      ['DELETE FROM chunks'],
      ['DELETE FROM indexed_articles'],
    ]);
    // Also clear the bundled index version so it gets re-imported
    await db.execute('DELETE FROM index_metadata');
  } finally {
    db.close();
  }
  await AsyncStorage.removeItem(EMBED_PROGRESS_KEY);
}

/**
 * Reset embed progress tracking (does not delete embeddings).
 */
export async function resetEmbedProgress(): Promise<void> {
  await AsyncStorage.removeItem(EMBED_PROGRESS_KEY);
}
