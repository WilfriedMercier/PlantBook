const { createHash } = require('node:crypto');
const { readFile, writeFile } = require('node:fs/promises');
const path = require('node:path');
const cheerio = require('cheerio');

const root = path.join(__dirname, '..');
const source = path.join(root, 'models/index-pages');
const excludedHeadings = new Set([
  'annexes',
  'articles connexes',
  'bibliographie',
  'liens externes',
  'notes',
  'notes et references',
  'references',
  'references taxinomiques',
  'sources',
  'sources et references',
  'voir aussi',
]);

function extractParagraphs(html) {
  const $ = cheerio.load(html);
  $('section').each((_, node) => {
    const section = $(node);
    const heading = section.children('h1, h2, h3, h4, h5, h6')
      .add(section.children('.pcs-edit-section-header').find('h1, h2, h3, h4, h5, h6'))
      .first().text().replace(/\s+/g, ' ').trim().toLowerCase()
      .normalize('NFD').replace(/[\u0300-\u036f]/g, '');
    if (excludedHeadings.has(heading)) {
      section.remove();
    }
  });
  $('sup, table, style, script, figure, .infobox, .taxobox_v3, .gallery, .bandeau-container, .bandeau-portail, .reflist, .references, .navbox, .bandeau, .hatnote, .noexcerpt, .plantbook-attribution').remove();
  return $('section p, section li').toArray()
    .map(node => $(node).text().replace(/\s+/g, ' ').trim())
    .filter(Boolean);
}

async function main() {
  const catalog = JSON.parse(await readFile(path.join(root, 'models/android-assets/plant-catalog.json'), 'utf8'));
  const selected = catalog.filter(article => article.indexed);
  if (selected.length !== 100) throw new Error('Expected exactly 100 indexed articles.');
  const articles = [];
  const extractionSha256 = createHash('sha256').update(await readFile(__filename)).digest('hex');
  for (const article of selected) {
    const file = `${article.id}.html`;
    const html = await readFile(path.join(source, file), 'utf8');
    const $ = cheerio.load(html);
    const title = $('title').text().trim();
    const paragraphs = extractParagraphs(html);
    if (!title || !paragraphs.length) {
      throw new Error(`Article has no searchable content: ${file}`);
    }
    articles.push({
      articleId: article.id,
      title,
      sha256: createHash('sha256').update(html).digest('hex'),
      extractionSha256,
      paragraphs,
    });
  }
  await writeFile(path.join(root, 'models/source-articles.json'), JSON.stringify(articles));
  console.log(`Extracted ${articles.length} Wikipedia articles.`);
}

module.exports = { extractParagraphs };

if (require.main === module) {
  main().catch(error => {
    console.error(error);
    process.exitCode = 1;
  });
}
