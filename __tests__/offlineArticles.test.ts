import AsyncStorage from '@react-native-async-storage/async-storage';
import ReactNativeBlobUtil from 'react-native-blob-util';
import { deleteDownloadedArticles, downloadIndexedArticles, loadCleanupPending, loadFavorites, loadLibrary, saveFavorites } from '../src/data/offlineLibrary';
import { extractArticleTables } from '../src/data/articleTables';

jest.mock('@react-native-async-storage/async-storage', () =>
  require('@react-native-async-storage/async-storage/jest/async-storage-mock'),
);
jest.mock('react-native-blob-util', () => ({
  fs: {
    dirs: { DocumentDir: '/documents' },
    ls: jest.fn(async () => ['plantbook-1.image', 'plantbook-3.image', 'model.pte', 'plantbook-not-an-id.image']),
    unlink: jest.fn(),
  },
  config: jest.fn(() => ({
    fetch: jest.fn().mockResolvedValue({ info: () => ({ status: 200 }) }),
  })),
}));

const plants = [
  { id: '1', title: 'Plante', sourceUrl: 'https://fr.wikipedia.org/wiki/Plante', indexed: true },
  { id: '2', title: 'Autre', sourceUrl: 'https://fr.wikipedia.org/wiki/Autre', indexed: false },
];
const parsed = (pageid: number, revid: number, text = '<p>Sans tableau</p>') => ({
  ok: true, json: async () => ({ parse: { pageid, revid, text } }),
} as Response);

beforeEach(async () => {
  await AsyncStorage.clear();
  jest.restoreAllMocks();
  jest.clearAllMocks();
});

it('downloads only indexed text, persists it and resumes without downloading again', async () => {
  const fetchMock = jest.spyOn(globalThis, 'fetch').mockResolvedValueOnce({
    ok: true,
    json: async () => ({ query: { pages: [{ pageid: 1, extract: 'Texte\n== Description ==\nDétails', revisions: [{ revid: 42 }] }] } }),
  } as Response).mockResolvedValueOnce(parsed(1, 42));
  const progress = jest.fn();
  await downloadIndexedArticles(plants, progress);
  expect(await loadLibrary()).toEqual({ '1': { text: 'Texte\n== Description ==\nDétails', revision: 42, tables: [] } });
  expect(progress).toHaveBeenLastCalledWith(expect.anything(), 1, 1);
  await downloadIndexedArticles(plants, progress);
  expect(fetchMock).toHaveBeenCalledTimes(2);
});

it('does not mark an article as downloaded if the request fails', async () => {
  jest.spyOn(globalThis, 'fetch').mockResolvedValue({ ok: false, status: 503 } as Response);
  await expect(downloadIndexedArticles(plants, jest.fn())).rejects.toThrow('HTTP 503');
  expect(await loadLibrary()).toEqual({});
});

it('resumes at the failed article after an interrupted download', async () => {
  const second = { id: '3', title: 'Deuxième', sourceUrl: 'https://fr.wikipedia.org/wiki/Deuxi%C3%A8me', indexed: true };
  const firstResponse = {
    ok: true, json: async () => ({ query: { pages: [{ pageid: 1, extract: 'Premier', revisions: [{ revid: 42 }] }] } }),
  } as Response;
  const secondResponse = {
    ok: true, json: async () => ({ query: { pages: [{ pageid: 3, extract: 'Deuxième', revisions: [{ revid: 43 }] }] } }),
  } as Response;
  const fetchMock = jest.spyOn(globalThis, 'fetch')
    .mockResolvedValueOnce(firstResponse)
    .mockResolvedValueOnce(parsed(1, 42))
    .mockResolvedValueOnce({ ok: false, status: 503 } as Response)
    .mockResolvedValueOnce(secondResponse)
    .mockResolvedValueOnce(parsed(3, 43));
  await expect(downloadIndexedArticles([...plants, second], jest.fn())).rejects.toThrow('HTTP 503');
  expect(Object.keys(await loadLibrary())).toEqual(['1']);
  const progress = jest.fn();
  await downloadIndexedArticles([...plants, second], progress);
  expect(fetchMock).toHaveBeenCalledTimes(5);
  expect(String(fetchMock.mock.calls[3][0])).toContain('pageids=3');
  expect(progress).toHaveBeenNthCalledWith(1, expect.anything(), 1, 2);
  expect(Object.keys(await loadLibrary())).toEqual(['1', '3']);
});

it('deletes saved articles and matching image files while keeping favorites', async () => {
  await AsyncStorage.setItem('@plantbook/articles-v1', JSON.stringify({ '1': { text: 'Texte', revision: 1 } }));
  await saveFavorites(['1']);
  jest.mocked(ReactNativeBlobUtil.fs.unlink).mockResolvedValue();
  const onCleared = jest.fn();
  await deleteDownloadedArticles(onCleared);
  expect(await loadLibrary()).toEqual({});
  expect(await loadFavorites()).toEqual(['1']);
  expect(onCleared).toHaveBeenCalledTimes(1);
  expect(ReactNativeBlobUtil.fs.unlink).toHaveBeenCalledTimes(2);
  expect(ReactNativeBlobUtil.fs.unlink).toHaveBeenCalledWith('/documents/plantbook-1.image');
  expect(ReactNativeBlobUtil.fs.unlink).toHaveBeenCalledWith('/documents/plantbook-3.image');
});

it('allows image cleanup to be retried if deletion fails', async () => {
  await AsyncStorage.setItem('@plantbook/articles-v1', JSON.stringify({ '1': { text: 'Texte', revision: 1 } }));
  jest.mocked(ReactNativeBlobUtil.fs.unlink)
    .mockRejectedValueOnce(new Error('disk error'))
    .mockResolvedValue();
  const onCleared = jest.fn();
  await expect(deleteDownloadedArticles(onCleared)).rejects.toThrow('disk error');
  expect(await loadLibrary()).toEqual({});
  expect(await loadCleanupPending()).toBe(true);
  expect(onCleared).toHaveBeenCalledTimes(1);
  await expect(deleteDownloadedArticles(onCleared)).resolves.toBeUndefined();
  expect(await loadCleanupPending()).toBe(false);
  expect(ReactNativeBlobUtil.fs.unlink).toHaveBeenCalledWith('/documents/plantbook-1.image');
});

it('rejects invalid stored articles rather than treating them as downloaded', async () => {
  await AsyncStorage.setItem('@plantbook/articles-v1', JSON.stringify({ '1': { text: '' } }));
  await expect(loadLibrary()).rejects.toThrow('article invalide');
});

it('cleans reference sections from already downloaded articles and persists the result', async () => {
  await AsyncStorage.setItem('@plantbook/articles-v1', JSON.stringify({
    '1': { text: 'Texte\n== Références ==\nSource\n== Culture ==\nSoleil', revision: 1 },
  }));
  expect((await loadLibrary())['1'].text).toBe('Texte\n== Culture ==\nSoleil');
  expect(await AsyncStorage.getItem('@plantbook/articles-v1')).not.toContain('Références');
});

it('stores a local thumbnail and its attribution when Wikipedia provides one', async () => {
  jest.spyOn(globalThis, 'fetch')
    .mockResolvedValueOnce({
      ok: true,
      json: async () => ({ query: { pages: [{
        pageid: 1, extract: 'Texte', revisions: [{ revid: 42 }],
        pageimage: 'plant.jpg', thumbnail: { source: 'https://upload.wikimedia.org/plant.jpg' },
      }] } }),
    } as Response)
    .mockResolvedValueOnce(parsed(1, 42))
    .mockResolvedValueOnce({
      ok: true,
      json: async () => ({ query: { pages: [{
        title: 'Fichier:plant.jpg', imageinfo: [{
          descriptionurl: 'https://commons.wikimedia.org/wiki/File:plant.jpg',
          extmetadata: { Artist: { value: '<a>Alice</a>' }, LicenseShortName: { value: 'CC BY 4.0' } },
        }],
      }] } }),
    } as Response);
  await downloadIndexedArticles(plants, jest.fn());
  expect((await loadLibrary())['1'].photo).toEqual(expect.objectContaining({
    uri: 'file:///documents/plantbook-1.image', author: 'Alice', license: 'CC BY 4.0',
  }));
});

it('extracts classification and species text without including unrelated tables or markup', () => {
  const html = `<table class="taxobox_classification"><tr><th>Ignored</th><td>Other</td></tr></table>
    <div class="taxobox_v3"><table class="taxobox_classification"><caption>Classifi<i>cation</i></caption>
    <tr><th>Règne</th><td><a>Plantae &amp; amis</a></td></tr></table>
    <p class="bloc">Espèce</p><div class="center taxobox_classification"><b><i>Rosa alba</i></b><br> L.</div>
    <table class="taxobox_classification"><caption>Classification phylogénétique</caption>
    <tr><th>Famille</th><td>Rosaceae</td></tr></table></div>`;
  expect(extractArticleTables(html)).toEqual([
    { title: 'Classification', rows: [{ label: 'Règne', value: 'Plantae & amis' }] },
    { title: 'Espèce', rows: [{ label: '', value: 'Rosa alba L.' }] },
    { title: 'Classification phylogénétique', rows: [{ label: 'Famille', value: 'Rosaceae' }] },
  ]);
  expect(extractArticleTables('<p>Pas de taxobox</p>')).toEqual([]);
});

it('does not save an article when its revision-specific tables fail to load', async () => {
  jest.spyOn(globalThis, 'fetch')
    .mockResolvedValueOnce({ ok: true, json: async () => ({ query: { pages: [
      { pageid: 1, extract: 'Texte', revisions: [{ revid: 42 }] },
    ] } }) } as Response)
    .mockResolvedValueOnce(parsed(1, 43));
  await expect(downloadIndexedArticles(plants, jest.fn())).rejects.toThrow('Tableaux Wikipédia invalides');
  expect(await loadLibrary()).toEqual({});
});

it('rejects invalid stored classification rows', async () => {
  await AsyncStorage.setItem('@plantbook/articles-v1', JSON.stringify({
    '1': { text: 'Texte', revision: 42, tables: [{ title: 'Classification', rows: [{ label: 'Règne' }] }] },
  }));
  await expect(loadLibrary()).rejects.toThrow('tableau invalide');
});
