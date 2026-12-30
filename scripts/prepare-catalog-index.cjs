const { DatabaseSync } = require('node:sqlite');
const { mkdir, readFile, writeFile } = require('node:fs/promises');
const path = require('node:path');

const root = path.join(__dirname, '..');
const assets = path.join(root, 'models/android-assets');
const pages = path.join(root, 'models/index-pages');
const headers = { 'User-Agent': 'PlantBook/0.0.1 (offline plant reference)' };

async function main() {
  const db = new DatabaseSync(path.join(root, 'models/plant-species.sqlite'), { readOnly: true });
  const rows = db.prepare('SELECT page_id, title, page_url, scientific_name FROM species ORDER BY catalogued_at, page_id').all();
  db.close();
  if (rows.length < 100) {
    throw new Error('The catalogue must contain at least 100 species.');
  }
  const articles = rows.map((row, index) => ({
    id: String(row.page_id),
    title: row.title,
    sourceUrl: row.page_url,
    ...(row.scientific_name ? { scientificName: row.scientific_name } : {}),
    indexed: index < 100,
  }));
  const collator = new Intl.Collator('fr');
  articles.sort((left, right) => collator.compare(left.title, right.title));
  await mkdir(assets, { recursive: true });
  await mkdir(pages, { recursive: true });
  await writeFile(path.join(assets, 'plant-catalog.json'), JSON.stringify(articles));
  for (const [index, article] of articles.filter(item => item.indexed).entries()) {
    const file = path.join(pages, `${article.id}.html`);
    try {
      await readFile(file);
    } catch (error) {
      if (error.code !== 'ENOENT') {
        throw error;
      }
      const url = `https://fr.wikipedia.org/api/rest_v1/page/mobile-html/${encodeURIComponent(article.title.replaceAll(' ', '_'))}`;
      const response = await fetch(url, { headers });
      if (!response.ok) {
        throw new Error(`${article.title}: HTTP ${response.status}`);
      }
      await writeFile(file, await response.text());
      await new Promise(resolve => setTimeout(resolve, 200));
    }
    console.log(`Prepared ${index + 1}/100: ${article.title}`);
  }
}

main().catch(error => {
  console.error(error);
  process.exitCode = 1;
});
