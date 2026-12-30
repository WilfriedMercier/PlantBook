/**
 * SQLite-backed article content storage.
 *
 * Stores full article text, tables, and photo metadata in the same SQLite
 * database used for vector embeddings. Replaces the AsyncStorage JSON blob
 * which cannot scale beyond ~100 articles (6 MB Android limit).
 *
 * The database is shared with vectorStore.ts (plantbook-vectors.sqlite).
 */

import { DB, open } from '@op-engineering/op-sqlite';
import ReactNativeBlobUtil from 'react-native-blob-util';
import { ArticleTable } from './articleTables';

export type StoredArticle = {
  articleId: string;
  text: string;
  revision: number;
  tablesJson: string | null;
  photoUri: string | null;
  photoTitle: string | null;
  photoAuthor: string | null;
  photoSourceUrl: string | null;
  photoLicense: string | null;
  photoLicenseUrl: string | null;
};

export type ArticleContent = {
  text: string;
  revision: number;
  tables?: ArticleTable[];
  photo?: {
    uri: string;
    title: string;
    author: string;
    sourceUrl: string;
    license: string;
    licenseUrl?: string;
  };
};

let dbPromise: Promise<DB> | undefined;

async function getDb(): Promise<DB> {
  if (!dbPromise) {
    dbPromise = (async () => {
      const db = open({ name: 'plantbook-vectors.sqlite' });
      // Enable WAL mode for better read/write concurrency
      await db.execute('PRAGMA journal_mode=WAL');
      await db.execute('PRAGMA busy_timeout=5000');
      await db.execute(`
        CREATE TABLE IF NOT EXISTS articles (
          article_id TEXT PRIMARY KEY,
          text TEXT NOT NULL,
          revision INTEGER NOT NULL,
          tables_json TEXT,
          photo_uri TEXT,
          photo_title TEXT,
          photo_author TEXT,
          photo_source_url TEXT,
          photo_license TEXT,
          photo_license_url TEXT
        )
      `);
      return db;
    })();
  }
  try {
    return await dbPromise;
  } catch (error) {
    dbPromise = undefined;
    throw error;
  }
}

function rowToContent(row: Record<string, unknown>): ArticleContent {
  const content: ArticleContent = {
    text: row.text as string,
    revision: row.revision as number,
  };
  if (typeof row.tables_json === 'string' && row.tables_json) {
    try {
      content.tables = JSON.parse(row.tables_json) as ArticleTable[];
    } catch {
      // Ignore invalid tables JSON
    }
  }
  if (typeof row.photo_uri === 'string' && row.photo_uri) {
    content.photo = {
      uri: row.photo_uri,
      title: (row.photo_title as string) || '',
      author: (row.photo_author as string) || '',
      sourceUrl: (row.photo_source_url as string) || '',
      license: (row.photo_license as string) || '',
      licenseUrl: (row.photo_license_url as string) || undefined,
    };
  }
  return content;
}

/**
 * Save or update an article's content.
 */
export async function saveArticle(articleId: string, content: ArticleContent): Promise<void> {
  const db = await getDb();
  await db.execute(
    `INSERT OR REPLACE INTO articles (
      article_id, text, revision, tables_json,
      photo_uri, photo_title, photo_author, photo_source_url, photo_license, photo_license_url
    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`,
    [
      articleId,
      content.text,
      content.revision,
      content.tables ? JSON.stringify(content.tables) : null,
      content.photo?.uri ?? null,
      content.photo?.title ?? null,
      content.photo?.author ?? null,
      content.photo?.sourceUrl ?? null,
      content.photo?.license ?? null,
      content.photo?.licenseUrl ?? null,
    ]
  );
}

/**
 * Load a single article's content.
 */
export async function loadArticle(articleId: string): Promise<ArticleContent | null> {
  const db = await getDb();
  const result = await db.execute(
    'SELECT * FROM articles WHERE article_id = ? LIMIT 1',
    [articleId]
  );
  if (result.rows.length === 0) return null;
  return rowToContent(result.rows[0] as Record<string, unknown>);
}

/**
 * Load all downloaded articles as a map of articleId → content.
 * Used for backward-compatible OfflineLibrary interface.
 */
export async function loadAllArticles(): Promise<Record<string, ArticleContent>> {
  const db = await getDb();
  const result = await db.execute('SELECT * FROM articles');
  const library: Record<string, ArticleContent> = {};
  for (const row of result.rows) {
    const r = row as Record<string, unknown>;
    if (typeof r.article_id === 'string') {
      library[r.article_id] = rowToContent(r);
    }
  }
  return library;
}

/**
 * Get the set of article IDs that have downloaded content.
 */
export async function getDownloadedIds(): Promise<Set<string>> {
  const db = await getDb();
  const result = await db.execute('SELECT article_id FROM articles');
  const ids = new Set<string>();
  for (const row of result.rows) {
    if (typeof row.article_id === 'string') ids.add(row.article_id);
  }
  return ids;
}

/**
 * Count downloaded articles.
 */
export async function countDownloadedArticles(): Promise<number> {
  const db = await getDb();
  const result = await db.execute('SELECT COUNT(*) AS n FROM articles');
  return typeof result.rows[0]?.n === 'number' ? result.rows[0].n : 0;
}

/**
 * Delete an article's content.
 */
export async function deleteArticle(articleId: string): Promise<void> {
  const db = await getDb();
  await db.execute('DELETE FROM articles WHERE article_id = ?', [articleId]);
}

/**
 * Delete all article content (but keep embeddings).
 */
export async function deleteAllArticles(): Promise<void> {
  const db = await getDb();
  await db.execute('DELETE FROM articles');
}

/**
 * Check if the articles table has any data (for migration detection).
 */
export async function hasAnyArticles(): Promise<boolean> {
  const count = await countDownloadedArticles();
  return count > 0;
}

/**
 * Estimate storage used by downloaded article content (SQLite text + tables).
 * Returns size in bytes.
 */
export async function getArticlesStorageBytes(): Promise<number> {
  const db = await getDb();
  const result = await db.execute(`
    SELECT
      COALESCE(SUM(LENGTH(text)), 0) AS text_bytes,
      COALESCE(SUM(LENGTH(COALESCE(tables_json, ''))), 0) AS tables_bytes,
      COALESCE(SUM(
        LENGTH(COALESCE(photo_uri, '')) +
        LENGTH(COALESCE(photo_title, '')) +
        LENGTH(COALESCE(photo_author, '')) +
        LENGTH(COALESCE(photo_source_url, '')) +
        LENGTH(COALESCE(photo_license, '')) +
        LENGTH(COALESCE(photo_license_url, ''))
      ), 0) AS photo_meta_bytes
    FROM articles
  `);
  const row = result.rows[0] as Record<string, unknown>;
  return (
    (typeof row.text_bytes === 'number' ? row.text_bytes : 0) +
    (typeof row.tables_bytes === 'number' ? row.tables_bytes : 0) +
    (typeof row.photo_meta_bytes === 'number' ? row.photo_meta_bytes : 0)
  );
}

/**
 * Compute total size of downloaded photo files in DocumentDir.
 * Returns size in bytes.
 */
export async function getPhotoFilesBytes(): Promise<number> {
  try {
    const fs = ReactNativeBlobUtil.fs;
    const dir = fs.dirs.DocumentDir;
    const files = await fs.ls(dir);
    let total = 0;
    for (const file of files) {
      if (/^plantbook-\d+\.image$/.test(file)) {
        try {
          const stat = await fs.stat(`${dir}/${file}`);
          const size = typeof stat.size === 'number' ? stat.size : parseInt(stat.size, 10);
          if (!isNaN(size)) total += size;
        } catch {
          // Skip files that can't be stat'd
        }
      }
    }
    return total;
  } catch {
    return 0;
  }
}
