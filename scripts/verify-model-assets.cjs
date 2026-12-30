const { createHash } = require('node:crypto');
const { createReadStream } = require('node:fs');
const { readFile } = require('node:fs/promises');
const path = require('node:path');

const root = path.join(__dirname, '..');
const assets = path.join(root, 'models/android-assets');
const articles = path.join(root, 'models/index-pages');
const modelHash = 'd16152c65d11ab50d9e92c7452da214d5fedf29afa18c6f52142ff750f2c00d4';
const tokenizerHash = 'cad551d5600a84242d0973327029452a1e3672ba6313c2a3c3d69c4310e12719';

async function hashFile(file) {
  const hash = createHash('sha256');
  for await (const chunk of createReadStream(file)) {
    hash.update(chunk);
  }
  return hash.digest('hex');
}

async function main() {
  const base = path.join(assets, 'paraphrase-multilingual-minilm');
  if (
    await hashFile(path.join(base, 'xnnpack/finetuned_minilm_l12_v2_8da4w.pte')) !== modelHash ||
    await hashFile(path.join(base, 'tokenizer.json')) !== tokenizerHash
  ) {
    throw new Error('Model or tokenizer checksum mismatch.');
  }
  const json = await readFile(path.join(assets, 'plant-index.json'), 'utf8');
  const index = JSON.parse(json);
  const suffix = `,"indexSha256":"${index.indexSha256}"}`;
  if (!json.endsWith(suffix)) {
    throw new Error('Invalid index checksum field.');
  }
  const indexHash = createHash('sha256').update(`${json.slice(0, -suffix.length)}}`).digest('hex');
  const extractionHash = await hashFile(path.join(root, 'scripts/extract-wikipedia-text.cjs'));
  const precomputeHash = await hashFile(path.join(root, 'scripts/precompute-index.py'));
  if (indexHash !== index.indexSha256 || index.modelSha256 !== modelHash ||
      index.tokenizerSha256 !== tokenizerHash || index.extractionSha256 !== extractionHash ||
      index.precomputeSha256 !== precomputeHash) {
    throw new Error('Index and model fingerprints do not match.');
  }
  const catalog = JSON.parse(await readFile(path.join(assets, 'plant-catalog.json'), 'utf8'));
  const ids = new Set(catalog.filter(article => article.indexed).map(article => article.id));
  if (ids.size !== 100 || index.articles.length !== ids.size) {
    throw new Error('The catalogue and indexed article set do not match.');
  }
  for (const entry of index.articles) {
    if (!ids.delete(entry.articleId) || await hashFile(path.join(articles, `${entry.articleId}.html`)) !== entry.sha256) {
      throw new Error(`The article index is out of date: ${entry.articleId}`);
    }
  }
  console.log(`Verified model and index for ${index.articles.length} articles.`);
}

main().catch(error => {
  console.error(`Model assets are missing or invalid. Follow the setup instructions in README.md.\n${error}`);
  process.exitCode = 1;
});
