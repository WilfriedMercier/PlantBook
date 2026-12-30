import ReactNativeBlobUtil from 'react-native-blob-util';
import { DB, open } from '@op-engineering/op-sqlite';
import { embedText } from '../ml/embeddingService';
import { EMBEDDING_DIMENSIONS, MODEL_SHA256, TOKENIZER_SHA256 } from '../ml/modelConfig';
import { getPlantCatalog, PlantArticle } from './plantArticles';
import { chunkArticleText } from './articleChunker';

const MAX_RESULTS = 5;

export type IndexedPlantArticle = PlantArticle & { similarity?: number };

type IndexChunk = {
  articleId: string;
  text: string;
  embedding: number[];
};

type BundledIndex = {
  indexSha256: string;
  modelSha256: string;
  tokenizerSha256: string;
  articles: { articleId: string; sha256: string }[];
  chunks: IndexChunk[];
};

function isIndex(value: unknown, articles: PlantArticle[]): value is BundledIndex {
  if (typeof value !== 'object' || value === null) {
    return false;
  }
  const index = value as Record<string, unknown>;
  if (
    index.modelSha256 !== MODEL_SHA256 ||
    index.tokenizerSha256 !== TOKENIZER_SHA256 ||
    typeof index.indexSha256 !== 'string' || !/^[a-f0-9]{64}$/.test(index.indexSha256) ||
    !Array.isArray(index.articles) ||
    !Array.isArray(index.chunks) ||
    index.chunks.length === 0
  ) {
    return false;
  }
  const ids = new Set(articles.filter(article => article.indexed).map(article => article.id));
  const indexedIds = new Set<string>();
  for (const article of index.articles) {
    if (
      typeof article !== 'object' || article === null ||
      typeof article.articleId !== 'string' || !ids.has(article.articleId) ||
      typeof article.sha256 !== 'string' || !/^[a-f0-9]{64}$/.test(article.sha256) ||
      indexedIds.has(article.articleId)
    ) {
      return false;
    }
    indexedIds.add(article.articleId);
  }
  const chunkIds = new Set<string>();
  for (const chunk of index.chunks) {
    if (
      typeof chunk !== 'object' || chunk === null ||
      typeof chunk.articleId !== 'string' || !indexedIds.has(chunk.articleId) ||
      typeof chunk.text !== 'string' || !chunk.text.trim() ||
      !Array.isArray(chunk.embedding) || chunk.embedding.length !== EMBEDDING_DIMENSIONS ||
      !chunk.embedding.every((item: unknown) => typeof item === 'number' && Number.isFinite(item)) ||
      !chunk.embedding.some((item: number) => item !== 0)
    ) {
      return false;
    }
    chunkIds.add(chunk.articleId);
  }
  return indexedIds.size === ids.size && chunkIds.size === ids.size;
}

let databasePromise: Promise<DB> | undefined;

async function loadDatabase(): Promise<DB> {
  const fs = ReactNativeBlobUtil.fs;
  const json = await fs.readFile(fs.asset('plant-index.json'), 'utf8');
  const parsed: unknown = JSON.parse(json);
  if (!isIndex(parsed, await getPlantCatalog())) {
    throw new Error('L’index des articles ne correspond pas au modèle embarqué.');
  }
  const version = parsed.indexSha256;
  const db = open({ name: 'plantbook-vectors.sqlite' });
  try {
    // Enable WAL mode for better read/write concurrency
    await db.execute('PRAGMA journal_mode=WAL');
    await db.execute('PRAGMA busy_timeout=5000');
    await db.execute('CREATE TABLE IF NOT EXISTS index_metadata (version TEXT NOT NULL)');
    await db.execute('CREATE TABLE IF NOT EXISTS chunks (id INTEGER PRIMARY KEY, article_id TEXT NOT NULL, chunk_text TEXT NOT NULL, embedding BLOB NOT NULL)');
    await db.execute('CREATE TABLE IF NOT EXISTS indexed_articles (article_id TEXT PRIMARY KEY, indexed_at INTEGER NOT NULL)');
    const stored = await db.execute('SELECT version FROM index_metadata LIMIT 1');
    if (stored.rows[0]?.version !== version) {
      // Bundled index changed (app update): wipe everything including
      // incrementally-indexed articles so they get re-encoded with the
      // new model. Also clear the download progress so the download
      // manager knows to re-encode.
      await db.executeBatch([
        ['DELETE FROM chunks'],
        ['DELETE FROM index_metadata'],
        ['DELETE FROM indexed_articles'],
        ['INSERT INTO chunks (article_id, chunk_text, embedding) VALUES (?, ?, vec_f32(?))',
          parsed.chunks.map(chunk => [chunk.articleId, chunk.text, JSON.stringify(chunk.embedding)])],
        ['INSERT INTO index_metadata (version) VALUES (?)', [version]],
      ]);
    }
    return db;
  } catch (error) {
    db.close();
    throw error;
  }
}

async function getDatabase(): Promise<DB> {
  if (!databasePromise) {
    databasePromise = loadDatabase();
  }
  try {
    return await databasePromise;
  } catch (error) {
    databasePromise = undefined;
    throw error;
  }
}

export async function listPlantArticles(): Promise<IndexedPlantArticle[]> {
  return getPlantCatalog();
}

export async function searchPlantArticles(query: string): Promise<IndexedPlantArticle[]> {
  if (!query.trim()) {
    return listPlantArticles();
  }
  const db = await getDatabase();
  const embedding = await embedText(query);
  if (embedding.length !== EMBEDDING_DIMENSIONS || !embedding.every(Number.isFinite) || !embedding.some(value => value !== 0)) {
    throw new Error('Le modèle a produit un vecteur invalide.');
  }
  const result = await db.execute(
    `WITH scored AS (
       SELECT id, article_id, chunk_text, vec_distance_cosine(embedding, vec_f32(?)) AS distance
       FROM chunks
     ), ranked AS (
       SELECT *, ROW_NUMBER() OVER (PARTITION BY article_id ORDER BY distance, id) AS rank
       FROM scored
     )
     SELECT article_id, chunk_text, distance FROM ranked WHERE rank = 1
     ORDER BY distance, article_id LIMIT ?`,
    [JSON.stringify(embedding), MAX_RESULTS],
  );
  const articles = await getPlantCatalog();
  return result.rows.map(row => {
    if (typeof row.article_id !== 'string' || typeof row.chunk_text !== 'string' ||
        typeof row.distance !== 'number' || !Number.isFinite(row.distance)) {
      throw new Error('La base de recherche contient un résultat invalide.');
    }
    const article = articles.find(item => item.id === row.article_id);
    if (!article) {
      throw new Error('La base de recherche contient un article inconnu.');
    }
    return {
      ...article,
      similarity: Math.max(0, Math.min(1, 1 - row.distance)),
    };
  });
}

// ============================================================
// Incremental on-device indexing
// ============================================================

/**
 * Ensure the incremental indexing metadata table exists.
 */
async function ensureIncrementalTables(db: DB): Promise<void> {
  await db.execute(
    'CREATE TABLE IF NOT EXISTS indexed_articles (article_id TEXT PRIMARY KEY, indexed_at INTEGER NOT NULL)'
  );
}

/**
 * Check whether an article already has chunks in the search index.
 */
export async function isArticleIndexed(articleId: string): Promise<boolean> {
  const db = await getDatabase();
  await ensureIncrementalTables(db);
  const result = await db.execute(
    'SELECT 1 FROM indexed_articles WHERE article_id = ? LIMIT 1',
    [articleId]
  );
  return result.rows.length > 0;
}

/**
 * Get the set of article IDs that have been indexed on-device
 * (excludes the bundled articles which are tracked separately).
 */
export async function getIncrementalIndexedIds(): Promise<Set<string>> {
  const db = await getDatabase();
  await ensureIncrementalTables(db);
  const result = await db.execute('SELECT article_id FROM indexed_articles');
  const ids = new Set<string>();
  for (const row of result.rows) {
    if (typeof row.article_id === 'string') ids.add(row.article_id);
  }
  return ids;
}

/**
 * Encode and store search chunks for a single article.
 *
 * Chunks the article text, encodes each chunk with the on-device model,
 * and inserts into the vector DB. Marks the article as indexed.
 *
 * @param articleId The article's catalog ID
 * @param title Article title (prepended to chunks for context)
 * @param text Article plain text
 * @returns Number of chunks created
 */
export async function indexArticleOnDevice(
  articleId: string,
  title: string,
  text: string
): Promise<number> {
  const db = await getDatabase();
  await ensureIncrementalTables(db);

  // Skip if already indexed
  const alreadyIndexed = await isArticleIndexed(articleId);
  if (alreadyIndexed) return 0;

  const chunks = chunkArticleText(text, title);
  if (chunks.length === 0) return 0;

  // Encode each chunk on-device
  const encoded: { text: string; embedding: number[] }[] = [];
  for (const chunk of chunks) {
    const embedding = await embedText(chunk.text);
    if (
      embedding.length !== EMBEDDING_DIMENSIONS ||
      !embedding.every(Number.isFinite) ||
      !embedding.some(v => v !== 0)
    ) {
      throw new Error(`Encodage invalide pour un extrait de : ${title}`);
    }
    encoded.push({ text: chunk.text, embedding });
  }

  // Insert atomically: chunks + indexed marker
  type BatchTuple = [string, (string | number)[]];
  const batch: BatchTuple[] = [
    ['DELETE FROM chunks WHERE article_id = ?', [articleId]],
  ];
  for (const chunk of encoded) {
    batch.push([
      'INSERT INTO chunks (article_id, chunk_text, embedding) VALUES (?, ?, vec_f32(?))',
      [articleId, chunk.text, JSON.stringify(chunk.embedding)],
    ]);
  }
  batch.push([
    'INSERT OR REPLACE INTO indexed_articles (article_id, indexed_at) VALUES (?, ?)',
    [articleId, Date.now()],
  ]);
  await db.executeBatch(batch);

  return encoded.length;
}

/**
 * Get indexing statistics.
 */
export async function getIndexingStats(): Promise<{
  totalChunks: number;
  incrementalArticles: number;
}> {
  const db = await getDatabase();
  await ensureIncrementalTables(db);
  const chunkResult = await db.execute('SELECT COUNT(*) AS n FROM chunks');
  const articleResult = await db.execute('SELECT COUNT(*) AS n FROM indexed_articles');
  return {
    totalChunks: typeof chunkResult.rows[0]?.n === 'number' ? chunkResult.rows[0].n : 0,
    incrementalArticles: typeof articleResult.rows[0]?.n === 'number' ? articleResult.rows[0].n : 0,
  };
}

/**
 * Estimate storage used by embedding vectors and chunk text.
 * Each embedding is 384 float32 values = 1536 bytes, stored as a BLOB.
 * Returns size in bytes.
 */
export async function getEmbeddingsStorageBytes(): Promise<number> {
  const db = await getDatabase();
  const result = await db.execute(`
    SELECT
      COUNT(*) AS chunk_count,
      COALESCE(SUM(LENGTH(chunk_text)), 0) AS text_bytes,
      COALESCE(SUM(LENGTH(embedding)), 0) AS embedding_bytes
    FROM chunks
  `);
  const row = result.rows[0] as Record<string, unknown>;
  return (
    (typeof row.text_bytes === 'number' ? row.text_bytes : 0) +
    (typeof row.embedding_bytes === 'number' ? row.embedding_bytes : 0)
  );
}
