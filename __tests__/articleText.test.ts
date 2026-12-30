import { removeReferenceSections, splitArticleSections } from '../src/data/articleText';
import { paginateArticle } from '../src/ui/paginateArticle';

it('removes reference and external-link sections and their nested sections', () => {
  const text = [
    'Présentation.',
    '== Notes et références ==',
    'Une référence.',
    '=== Notes ===',
    'Une note.',
    '== Description ==',
    'Une plante.',
    '== Voir aussi ==',
    'Autre texte.',
    '=== Liens externes ===',
    'Un lien.',
    '==== Ressources ====', 'Autre lien.',
    '=== Culture ===', 'Du soleil.',
  ].join('\n');
  expect(removeReferenceSections(text)).toBe([
    'Présentation.', '== Description ==', 'Une plante.',
    '== Voir aussi ==', 'Autre texte.', '=== Culture ===', 'Du soleil.',
  ].join('\n'));
});

it('fills cards with multiple sections, splits long text and keeps all credits on the last card', () => {
  const pages = paginateArticle([
    { kind: 'body', lines: Array(15).fill('a'), lineHeight: 10 },
    { kind: 'heading', lines: ['H'], lineHeight: 10 },
    { kind: 'body', lines: Array(6).fill('b'), lineHeight: 10 },
  ], 50, 100, 30);
  expect(pages).not.toBeNull();
  const cards = pages!;
  expect(cards.flatMap(page => page.chunks).map(chunk => chunk.text).join(''))
    .toBe(`${'a'.repeat(15)}H${'b'.repeat(6)}`);
  expect(cards.filter(page => page.credits)).toEqual([cards[cards.length - 1]]);
  expect(cards[cards.length - 1].chunks.length).toBeGreaterThan(0);
  for (const [index, page] of cards.entries()) {
    const height = page.chunks.reduce((sum, chunk) => sum + chunk.gap + chunk.text.length * 10, 0) +
      (page.credits ? 30 + (page.chunks.length ? 8 : 0) : 0);
    expect(height).toBeLessThanOrEqual(index === 0 ? 50 : 100);
  }
});

it('uses a credits-only final card if they cannot fit after a single front card', () => {
  const pages = paginateArticle([{ kind: 'body', lines: ['Résumé'], lineHeight: 20 }], 30, 100, 70);
  expect(pages).toEqual([
    { chunks: [{ kind: 'body', text: 'Résumé', gap: 0 }], credits: false },
    { chunks: [], credits: true },
  ]);
  expect(paginateArticle([{ kind: 'body', lines: ['Texte'], lineHeight: 101 }], 20, 100, 30)).toBeNull();
});

it('keeps earlier cards full when moving content beside the final credits', () => {
  const pages = paginateArticle([{ kind: 'body', lines: Array(24).fill('x'), lineHeight: 10 }], 50, 100, 50);
  expect(pages).not.toBeNull();
  expect(pages![1].chunks[0].text).toHaveLength(10);
  expect(pages![2].chunks[0].text).toHaveLength(8);
  expect(pages![3].chunks[0].text).toHaveLength(1);
});

it('splits long classification cells together without losing either column', () => {
  const pages = paginateArticle([
    { kind: 'tableHeading', lines: ['Classification'], lineHeight: 10 },
    { kind: 'table', labels: ['Rang ', 'long'], lines: ['Premier ', 'second'], lineHeight: 10 },
  ], 20, 35, 10);
  expect(pages).not.toBeNull();
  const rows = pages!.flatMap(page => page.chunks).filter(chunk => chunk.kind === 'table');
  expect(rows.map(row => row.label).join('')).toBe('Rang long');
  expect(rows.map(row => row.text).join('')).toBe('Premier second');
});

it('splits the lead, sections and subsections in order without losing text', () => {
  expect(splitArticleSections('Introduction.\nSuite.\n== Description ==\nDétail.\n=== Habitat ===\nForêt.\n== Usage ==\nCuisine.')).toEqual([
    { title: null, text: 'Introduction.\nSuite.' },
    { title: 'Description', text: 'Détail.' },
    { title: 'Habitat', text: 'Forêt.' },
    { title: 'Usage', text: 'Cuisine.' },
  ]);
  expect(splitArticleSections('Un résumé sans section.')).toEqual([{ title: null, text: 'Un résumé sans section.' }]);
});
