import ReactNativeBlobUtil from 'react-native-blob-util';

export type PlantArticle = {
  id: string;
  title: string;
  scientificName?: string;
  sourceUrl: string;
  indexed: boolean;
};

let catalogPromise: Promise<PlantArticle[]> | undefined;

export async function getPlantCatalog(): Promise<PlantArticle[]> {
  if (!catalogPromise) {
    catalogPromise = (async () => {
      const fs = ReactNativeBlobUtil.fs;
      const value: unknown = JSON.parse(await fs.readFile(fs.asset('plant-catalog.json'), 'utf8'));
      if (!Array.isArray(value) || value.length === 0) {
        throw new Error('Le catalogue des plantes est invalide.');
      }
      const ids = new Set<string>();
      for (const article of value) {
        if (
          typeof article !== 'object' || article === null ||
          typeof article.id !== 'string' || !/^\d+$/.test(article.id) || ids.has(article.id) ||
          typeof article.title !== 'string' || !article.title.trim() ||
          typeof article.sourceUrl !== 'string' || !article.sourceUrl.startsWith('https://fr.wikipedia.org/wiki/') ||
          typeof article.indexed !== 'boolean' ||
          (article.scientificName !== undefined && typeof article.scientificName !== 'string')
        ) {
          throw new Error('Le catalogue des plantes contient un article invalide.');
        }
        ids.add(article.id);
      }
      return value as PlantArticle[];
    })();
  }
  try {
    return await catalogPromise;
  } catch (error) {
    catalogPromise = undefined;
    throw error;
  }
}
