/// <reference types="node" />
import { execFileSync } from 'node:child_process';
import { readFileSync } from 'node:fs';
import path from 'node:path';
import { embedText } from '../src/ml/embeddingService';
import { searchPlantArticles } from '../src/data/vectorStore';

jest.mock('react-native-blob-util', () => ({
  fs: {
    asset: (asset: string) => asset,
    readFile: async (asset: string) =>
      require('node:fs').readFileSync(require('node:path').join('models/android-assets', asset), 'utf8'),
  },
}));
jest.mock('../src/ml/embeddingService', () => ({ embedText: jest.fn() }));
jest.mock('@op-engineering/op-sqlite', () => ({
  open: () => {
    const { DatabaseSync } = require('node:sqlite');
    const db = new DatabaseSync(':memory:');
    db.function('vec_f32', (value: string) => value);
    db.function('vec_distance_cosine', (a: string, b: string) => {
      const left: number[] = JSON.parse(a);
      const right: number[] = JSON.parse(b);
      let dot = 0;
      let leftNorm = 0;
      let rightNorm = 0;
      for (let i = 0; i < left.length; i += 1) {
        const x = Math.fround(left[i]);
        const y = Math.fround(right[i]);
        dot += x * y;
        leftNorm += x * x;
        rightNorm += y * y;
      }
      return 1 - dot / Math.sqrt(leftNorm * rightNorm);
    });
    return {
      execute: async (sql: string, params: (string | number)[] = []) => {
        const statement = db.prepare(sql);
        if (sql.startsWith('SELECT') || sql.startsWith('WITH')) {
          return { rows: statement.all(...params) };
        }
        statement.run(...params);
        return { rows: [] };
      },
      executeBatch: async (commands: [string, (string | number)[] | (string | number)[][]][]) => {
        for (const [sql, bindings = []] of commands) {
          const statement = db.prepare(sql);
          if (Array.isArray(bindings[0])) {
            for (const row of bindings) {
              statement.run(...row as (string | number)[]);
            }
          } else {
            statement.run(...bindings as (string | number)[]);
          }
        }
      },
      close: () => db.close(),
    };
  },
}));

const queries = [
  ['Nelumbo nucifera', 'Nelumbo nucifera', 5],
  ['Victoria amazonica', 'Victoria amazonica', 1],
] as const;

const describeWithModel = process.env.PLANTBOOK_REAL_MODEL_TESTS === '1' ? describe : describe.skip;

describeWithModel('semantic search with the bundled CPU model', () => {
  beforeAll(() => {
    const python = process.env.PLANTBOOK_PYTHON || 'python';
    const program = readFileSync(path.join(__dirname, 'semanticSearchQueries.py'), 'utf8');
    const output = execFileSync(python, ['-c', program, ...queries.map(([query]) => query)], {
      cwd: path.join(__dirname, '..'),
      encoding: 'utf8',
    });
    const embeddings: number[][] = JSON.parse(output);
    jest.mocked(embedText).mockImplementation(async query => {
      const index = queries.findIndex(([text]) => text === query);
      if (index < 0 || !embeddings[index]) {
        throw new Error(`Missing embedding for query: ${query}`);
      }
      return embeddings[index];
    });
  }, 120000);

  it.each(queries)('returns the expected plant for %s', async (query, expected, maxRank) => {
    const results = await searchPlantArticles(query);
    expect(results.slice(0, maxRank).map(result => result.title)).toContain(expected);
    expect(results[0].similarity).toBeGreaterThan(0);
    expect(results[0].similarity).toBeLessThanOrEqual(1);
    expect(results.map(result => result.similarity)).toEqual(
      [...results.map(result => result.similarity)].sort((a, b) => (b ?? 0) - (a ?? 0)),
    );
    expect(new Set(results.map(result => result.id)).size).toBe(results.length);
  });
});
