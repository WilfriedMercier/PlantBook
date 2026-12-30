const { Parser }: typeof import('htmlparser2') = require('htmlparser2');

export type ArticleTable = {
  title: string;
  rows: { label: string; value: string }[];
};

export function extractArticleTables(html: string): ArticleTable[] {
  const tables: ArticleTable[] = [];
  const stack: string[] = [];
  let boxDepth = 0;
  let tableDepth = 0;
  let captureDepth = 0;
  let capture: 'caption' | 'label' | 'value' | 'speciesTitle' | 'species' | null = null;
  let content = '';
  let title = '';
  let label = '';
  let value = '';
  let speciesTitle = '';
  let rows: ArticleTable['rows'] = [];
  const clean = (text: string) => text.replace(/\s+/g, ' ').trim();
  const parser = new Parser({
    onopentag(name, attrs) {
      stack.push(name);
      const depth = stack.length;
      const classes = (attrs.class || '').split(/\s+/);
      if (!boxDepth && classes.includes('taxobox_v3')) boxDepth = depth;
      if (!boxDepth) return;
      if (!tableDepth && name === 'table' && classes.includes('taxobox_classification')) {
        tableDepth = depth;
        title = '';
        rows = [];
      } else if (tableDepth && !capture && name === 'caption') {
        capture = 'caption'; captureDepth = depth; content = '';
      } else if (tableDepth && !capture && (name === 'th' || name === 'td')) {
        capture = name === 'th' ? 'label' : 'value'; captureDepth = depth; content = '';
      } else if (!tableDepth && !capture && name === 'p' && classes.includes('bloc')) {
        capture = 'speciesTitle'; captureDepth = depth; content = '';
      } else if (!tableDepth && !capture && name === 'div' &&
                 classes.includes('taxobox_classification') && speciesTitle === 'Espèce') {
        capture = 'species'; captureDepth = depth; content = '';
      }
      if (capture && name === 'br') content += ' ';
    },
    ontext(text) {
      if (capture) content += text;
    },
    onclosetag(name) {
      const depth = stack.length;
      if (capture && captureDepth === depth) {
        const text = clean(content);
        if (capture === 'caption') title = text;
        else if (capture === 'label') label = text;
        else if (capture === 'value') value = text;
        else if (capture === 'speciesTitle') speciesTitle = text;
        else if (capture === 'species' && text) tables.push({ title: speciesTitle, rows: [{ label: '', value: text }] });
        capture = null;
      }
      if (tableDepth && name === 'tr') {
        if (label && value) rows.push({ label, value });
        label = ''; value = '';
      }
      if (tableDepth === depth && name === 'table') {
        if (rows.length) tables.push({ title: title || 'Classification', rows });
        tableDepth = 0;
      }
      if (boxDepth === depth) boxDepth = 0;
      stack.pop();
    },
  }, { decodeEntities: true });
  parser.end(html);
  return tables;
}
