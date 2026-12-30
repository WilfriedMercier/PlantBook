import ReactNativeBlobUtil from 'react-native-blob-util';
import { open } from '@op-engineering/op-sqlite';
import { embedText } from '../src/ml/embeddingService';
import { listPlantArticles, searchPlantArticles } from '../src/data/vectorStore';

jest.mock('react-native-blob-util', () => ({
  fs: { asset: jest.fn(path => path), readFile: jest.fn() },
}));
jest.mock('../src/ml/embeddingService', () => ({ embedText: jest.fn() }));
jest.mock('../src/data/plantArticles', () => ({
  getPlantCatalog: jest.fn(async () => [
    { id: '2', title: 'Aloe vera', sourceUrl: 'https://fr.wikipedia.org/wiki/Aloe_vera', indexed: true },
    { id: '3', title: 'Autre', sourceUrl: 'https://fr.wikipedia.org/wiki/Autre', indexed: false },
    { id: '1', title: 'Basilic', sourceUrl: 'https://fr.wikipedia.org/wiki/Basilic', indexed: true },
  ]),
}));
jest.mock('@op-engineering/op-sqlite', () => ({
  open: jest.fn(() => ({
    execute: jest.fn(async (sql: string) => {
      if (sql.includes('WITH scored')) {
        return { rows: [{ article_id: '1', chunk_text: 'Herbe aromatique.', distance: 0.25 }] };
      }
      return { rows: [] };
    }),
    executeBatch: jest.fn().mockResolvedValue({}),
    close: jest.fn(),
  })),
}));

const readFile = jest.mocked(ReactNativeBlobUtil.fs.readFile);
const mockOpen = jest.mocked(open);
const mockEmbed = jest.mocked(embedText);
const vector = [1, ...Array<number>(383).fill(0)];
const index = {
  indexSha256: 'b'.repeat(64),
  modelSha256: '20b2c33fd7a4ff0964c90df3ea57a6ca0615375c99ed10413e3e73580bb8b3c3',
  tokenizerSha256: 'cad551d5600a84242d0973327029452a1e3672ba6313c2a3c3d69c4310e12719',
  articles: ['1', '2'].map(id => ({
    articleId: id,
    sha256: 'a'.repeat(64),
  })),
  chunks: ['1', '2'].map(id => ({
    articleId: id,
    text: 'Article de plante',
    embedding: vector,
  })),
};

describe('local semantic search', () => {
  it('lists plants alphabetically without loading the model', async () => {
    expect((await listPlantArticles()).map(article => article.title)).toEqual([
      'Aloe vera', 'Autre', 'Basilic',
    ]);
    expect(mockEmbed).not.toHaveBeenCalled();
  });

  it('rejects an index built for a different model', async () => {
    readFile.mockResolvedValueOnce(JSON.stringify({ ...index, modelSha256: 'wrong' }));
    await expect(searchPlantArticles('plante tropicale')).rejects.toThrow('ne correspond pas');
    expect(mockOpen).not.toHaveBeenCalled();
  });

  it('imports precomputed vectors and queries SQLite with the query embedding', async () => {
    readFile.mockResolvedValueOnce(JSON.stringify(index));
    mockEmbed.mockResolvedValue(vector);

    const results = await searchPlantArticles('herbe pour cuisiner');
    const db = mockOpen.mock.results[0].value;
    expect(results.map(item => item.title)).toEqual(['Basilic']);
    expect(results[0].similarity).toBe(0.75);
    expect(db.executeBatch).toHaveBeenCalledTimes(1);
    expect(mockEmbed).toHaveBeenCalledWith('herbe pour cuisiner');
    expect(db.execute).toHaveBeenCalledWith(expect.stringContaining('vec_distance_cosine'), [
      JSON.stringify(vector), 5,
    ]);
  });

  it('clamps cosine similarity to the display range and rejects invalid distances', async () => {
    const db = mockOpen.mock.results[0].value;
    db.execute.mockResolvedValueOnce({ rows: [
      { article_id: '1', chunk_text: 'Basilic', distance: -0.000001 },
      { article_id: '2', chunk_text: 'Aloe', distance: 1.5 },
    ] });
    expect((await searchPlantArticles('test')).map(result => result.similarity)).toEqual([1, 0]);

    db.execute.mockResolvedValueOnce({ rows: [
      { article_id: '1', chunk_text: 'Basilic', distance: null },
    ] });
    await expect(searchPlantArticles('test')).rejects.toThrow('résultat invalide');
  });

  it('rejects a malformed query embedding', async () => {
    mockEmbed.mockResolvedValueOnce([0]);
    await expect(searchPlantArticles('test')).rejects.toThrow('vecteur invalide');
  });
});
