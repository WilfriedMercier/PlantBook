import { Platform } from 'react-native';
import ReactNativeBlobUtil from 'react-native-blob-util';
import { createTextEmbedder, TextEmbedder } from 'react-native-executorch';
import { MODEL_SHA256, TOKENIZER_SHA256 } from './modelConfig';

const MODEL_DIRECTORY = 'paraphrase-multilingual-minilm';
const FILES = [
  {
    asset: `${MODEL_DIRECTORY}/xnnpack/finetuned_minilm_l12_v2_8da4w.pte`,
    name: 'model-d16152c65d11.pte',
    sha256: MODEL_SHA256,
  },
  {
    asset: `${MODEL_DIRECTORY}/tokenizer.json`,
    name: 'tokenizer-cad551d5600a.json',
    sha256: TOKENIZER_SHA256,
  },
] as const;

let embedderPromise: Promise<TextEmbedder> | undefined;

async function prepareFile(asset: string, name: string, sha256: string): Promise<string> {
  const { fs } = ReactNativeBlobUtil;
  const destination = `${fs.dirs.DocumentDir}/${name}`;
  if (await fs.exists(destination)) {
    if ((await fs.hash(destination, 'sha256')) === sha256) {
      return destination;
    }
    await fs.unlink(destination);
  }
  const temporary = `${destination}.tmp`;
  if (await fs.exists(temporary)) {
    await fs.unlink(temporary);
  }
  await fs.cp(fs.asset(asset), temporary);
  if ((await fs.hash(temporary, 'sha256')) !== sha256) {
    await fs.unlink(temporary);
    throw new Error('Les fichiers du modèle sont endommagés.');
  }
  await fs.mv(temporary, destination);
  return destination;
}

export async function getEmbedder(): Promise<TextEmbedder> {
  if (Platform.OS !== 'android') {
    throw new Error('Le modèle local est disponible uniquement sur Android.');
  }
  if (!embedderPromise) {
    embedderPromise = (async () => {
      const [modelPath, tokenizerPath] = await Promise.all(
        FILES.map(file => prepareFile(file.asset, file.name, file.sha256)),
      );
      return createTextEmbedder({ modelPath, tokenizerPath });
    })();
  }
  try {
    return await embedderPromise;
  } catch (error) {
    embedderPromise = undefined;
    throw error;
  }
}

export async function embedText(text: string): Promise<number[]> {
  const embedder = await getEmbedder();
  return Array.from(await embedder.embed(`<s> ${text} </s>`));
}

export function cosineSimilarity(left: number[], right: number[]): number {
  if (left.length !== right.length || left.length === 0) {
    throw new Error('Impossible de comparer des vecteurs de dimensions différentes.');
  }
  let dot = 0;
  let leftNorm = 0;
  let rightNorm = 0;
  for (let i = 0; i < left.length; i += 1) {
    dot += left[i] * right[i];
    leftNorm += left[i] * left[i];
    rightNorm += right[i] * right[i];
  }
  if (leftNorm === 0 || rightNorm === 0) {
    throw new Error('Impossible de comparer un vecteur nul.');
  }
  return dot / Math.sqrt(leftNorm * rightNorm);
}
