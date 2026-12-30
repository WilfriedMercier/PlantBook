/**
 * Offline article library — SQLite-backed.
 *
 * Stores article content in the shared SQLite database (plantbook-vectors.sqlite)
 * instead of AsyncStorage, which cannot scale beyond ~100 articles.
 *
 * On first launch after upgrade, existing AsyncStorage data is migrated
 * to SQLite automatically.
 *
 * API is backward-compatible with the previous AsyncStorage implementation.
 */

import AsyncStorage from '@react-native-async-storage/async-storage';
import ReactNativeBlobUtil from 'react-native-blob-util';
import { PlantArticle } from './plantArticles';
import { removeReferenceSections } from './articleText';
import { ArticleTable, extractArticleTables } from './articleTables';
import {
  saveArticle,
  loadArticle,
  loadAllArticles,
  getDownloadedIds,
  deleteArticle,
  deleteAllArticles,
  countDownloadedArticles,
  ArticleContent,
} from './articleStore';

const LIBRARY_KEY = '@plantbook/articles-v1';
const FAVORITES_KEY = '@plantbook/favorites-v1';
const CLEANUP_KEY = '@plantbook/article-cleanup-v1';
const MIGRATION_KEY = '@plantbook/sqlite-migration-v1';
const API = 'https://fr.wikipedia.org/w/api.php';
const USER_AGENT = 'PlantBook/0.0.1 (offline plant reference)';

export type OfflineArticle = ArticleContent;
export type OfflineLibrary = Record<string, OfflineArticle>;

/**
 * One-time migration: copy existing AsyncStorage library to SQLite.
 */
async function migrateFromAsyncStorage(): Promise<void> {
  const migrated = await AsyncStorage.getItem(MIGRATION_KEY);
  if (migrated === 'done') return;

  try {
    const json = await AsyncStorage.getItem(LIBRARY_KEY);
    if (json) {
      const value = JSON.parse(json) as OfflineLibrary;
      for (const [id, article] of Object.entries(value)) {
        if (article && typeof article.text === 'string') {
          await saveArticle(id, article);
        }
      }
      // Clear the old AsyncStorage data after successful migration
      await AsyncStorage.removeItem(LIBRARY_KEY);
    }
    await AsyncStorage.setItem(MIGRATION_KEY, 'done');
  } catch {
    // Migration is best-effort; don't block app startup
    await AsyncStorage.setItem(MIGRATION_KEY, 'done');
  }
}

export async function loadLibrary(): Promise<OfflineLibrary> {
  await migrateFromAsyncStorage();
  const articles = await loadAllArticles();
  // Apply reference section cleanup (backward compatibility)
  const library: OfflineLibrary = {};
  for (const [id, article] of Object.entries(articles)) {
    const cleanedText = removeReferenceSections(article.text);
    library[id] = {
      ...article,
      text: cleanedText || article.text,
    };
  }
  return library;
}

export async function loadFavorites(): Promise<string[]> {
  const json = await AsyncStorage.getItem(FAVORITES_KEY);
  if (!json) return [];
  const value: unknown = JSON.parse(json);
  if (!Array.isArray(value) || !value.every(id => typeof id === 'string')) {
    throw new Error('La liste des favoris est invalide.');
  }
  return value;
}

export async function saveFavorites(ids: string[]): Promise<void> {
  await AsyncStorage.setItem(FAVORITES_KEY, JSON.stringify(ids));
}

export async function loadCleanupPending(): Promise<boolean> {
  const value = await AsyncStorage.getItem(CLEANUP_KEY);
  if (value !== null && value !== 'pending') throw new Error('État de nettoyage invalide.');
  return value === 'pending';
}

export async function deleteDownloadedArticles(onLibraryCleared: () => void): Promise<void> {
  await AsyncStorage.setItem(CLEANUP_KEY, 'pending');
  await deleteAllArticles();
  onLibraryCleared();
  const fs = ReactNativeBlobUtil.fs;
  const directory = fs.dirs.DocumentDir;
  const files = await fs.ls(directory);
  for (const file of files) {
    if (/^plantbook-\d+\.image$/.test(file)) {
      await fs.unlink(`${directory}/${file}`);
    }
  }
  await AsyncStorage.removeItem(CLEANUP_KEY);
}

async function request(params: Record<string, string>): Promise<Record<string, unknown>> {
  const query = new URLSearchParams({ action: 'query', format: 'json', formatversion: '2', maxlag: '5', ...params });
  const response = await fetch(`${API}?${query.toString()}`, { headers: { 'User-Agent': USER_AGENT } });
  if (!response.ok) throw new Error(`Wikipédia : HTTP ${response.status}`);
  const data = await response.json();
  if (data.error) throw new Error(`Wikipédia : ${data.error.info || data.error.code}`);
  if (!data.query || !Array.isArray(data.query.pages)) {
    throw new Error('Réponse Wikipédia invalide.');
  }
  return data.query.pages[0];
}

function plainMetadata(value: string): string {
  return value.replace(/<[^>]*>/g, ' ')
    .replace(/&nbsp;|&#160;/g, ' ')
    .replace(/&amp;/g, '&')
    .replace(/&quot;/g, '"')
    .replace(/&#39;|&apos;/g, "'")
    .replace(/&lt;/g, '<')
    .replace(/&gt;/g, '>')
    .replace(/\s+/g, ' ').trim();
}

type ArticlePage = {
  pageid?: number;
  extract?: string;
  revisions?: { revid?: number }[];
  pageimage?: string;
  thumbnail?: { source?: string };
};

type ImagePage = {
  title?: string;
  imageinfo?: {
    descriptionurl?: string;
    extmetadata?: Record<string, { value?: string }>;
  }[];
};

async function downloadArticle(plant: PlantArticle): Promise<OfflineArticle> {
  const page = await request({
    prop: 'extracts|pageimages|revisions',
    pageids: plant.id,
    explaintext: '1',
    piprop: 'name|thumbnail',
    pithumbsize: '320',
    rvprop: 'ids',
  }) as ArticlePage;
  const revision = page.revisions?.[0]?.revid;
  if (page.pageid !== Number(plant.id) || !page.extract?.trim() || !revision) {
    throw new Error(`Article incomplet : ${plant.title}`);
  }
  const text = removeReferenceSections(page.extract);
  if (!text) throw new Error(`Article sans contenu : ${plant.title}`);
  const query = new URLSearchParams({
    action: 'parse', oldid: String(revision), prop: 'text', format: 'json', formatversion: '2', maxlag: '5',
  });
  const response = await fetch(`${API}?${query.toString()}`, { headers: { 'User-Agent': USER_AGENT } });
  if (!response.ok) throw new Error(`Wikipédia : HTTP ${response.status}`);
  const data = await response.json();
  if (data.error) throw new Error(`Wikipédia : ${data.error.info || data.error.code}`);
  if (data.parse?.pageid !== page.pageid || data.parse?.revid !== revision || typeof data.parse?.text !== 'string') {
    throw new Error(`Tableaux Wikipédia invalides : ${plant.title}`);
  }
  const article: OfflineArticle = { text, revision, tables: extractArticleTables(data.parse.text) };
  if (page.pageimage && page.thumbnail?.source) {
    const imagePage = await request({
      prop: 'imageinfo',
      iiprop: 'url|extmetadata',
      titles: `File:${page.pageimage}`,
    }) as ImagePage;
    const info = imagePage.imageinfo?.[0];
    const metadata = info?.extmetadata;
    const author = plainMetadata(metadata?.Artist?.value || '') || 'Auteur non précisé ; voir la page du fichier';
    const license = plainMetadata(metadata?.LicenseShortName?.value || '');
    if (!info?.descriptionurl || !imagePage.title || !license) {
      throw new Error(`Crédits de photo incomplets : ${plant.title}`);
    }
    const url = page.thumbnail.source;
    if (!url.startsWith('https://upload.wikimedia.org/') && !url.startsWith('https://thumb.wikimedia.org/')) {
      throw new Error(`Adresse de photo invalide : ${plant.title}`);
    }
    const file = `${ReactNativeBlobUtil.fs.dirs.DocumentDir}/plantbook-${plant.id}.image`;
    const imageResponse = await ReactNativeBlobUtil.config({ path: file }).fetch('GET', url, { 'User-Agent': USER_AGENT });
    if (imageResponse.info().status !== 200) {
      throw new Error(`Photo de ${plant.title} : HTTP ${imageResponse.info().status}`);
    }
    article.photo = {
      uri: `file://${file}`,
      title: imagePage.title,
      author,
      sourceUrl: info.descriptionurl,
      license,
      licenseUrl: metadata?.LicenseUrl?.value,
    };
  }
  return article;
}

/**
 * Download articles from the catalog. Downloads content only — embeddings
 * are computed separately via the embed manager.
 *
 * Resumable: already-downloaded articles are skipped.
 * Pause: set pauseRequested=true to stop after the current article.
 *
 * @param catalog Full plant catalog
 * @param articlesToDownload Which articles to download
 * @param onProgress Called after each article
 * @param shouldPause Optional callback checked between articles
 */
export async function downloadArticles(
  catalog: PlantArticle[],
  articlesToDownload: PlantArticle[],
  onProgress: (library: OfflineLibrary, completed: number, total: number) => void,
  shouldPause?: () => boolean,
): Promise<'completed' | 'paused'> {
  await migrateFromAsyncStorage();
  const downloadedIds = await getDownloadedIds();
  let completed = articlesToDownload.filter(plant => downloadedIds.has(plant.id)).length;
  onProgress(await loadAllArticles(), completed, articlesToDownload.length);

  for (const plant of articlesToDownload) {
    if (shouldPause?.()) return 'paused';
    if (downloadedIds.has(plant.id)) continue;
    const article = await downloadArticle(plant);
    await saveArticle(plant.id, article);
    downloadedIds.add(plant.id);
    completed += 1;
    onProgress(await loadAllArticles(), completed, articlesToDownload.length);
    await new Promise<void>(resolve => setTimeout(resolve, 200));
  }
  return 'completed';
}

/**
 * Backward-compatible: download only indexed (bundled) articles.
 */
export async function downloadIndexedArticles(
  catalog: PlantArticle[],
  onProgress: (library: OfflineLibrary, completed: number, total: number) => void,
): Promise<void> {
  const selected = catalog.filter(plant => plant.indexed);
  if (!selected.length) throw new Error('Aucun article indexé à télécharger.');
  await downloadArticles(catalog, selected, onProgress);
}

/**
 * Download ALL articles in the catalog.
 */
export async function downloadAllArticles(
  catalog: PlantArticle[],
  onProgress: (library: OfflineLibrary, completed: number, total: number) => void,
  shouldPause?: () => boolean,
): Promise<'completed' | 'paused'> {
  return downloadArticles(catalog, catalog, onProgress, shouldPause);
}

/**
 * Get the count of downloaded articles.
 */
export async function getDownloadedCount(): Promise<number> {
  await migrateFromAsyncStorage();
  return countDownloadedArticles();
}
