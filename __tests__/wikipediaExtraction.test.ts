const { extractParagraphs } = require('../scripts/extract-wikipedia-text.cjs');

describe('Wikipedia text extraction', () => {
  it('excludes non-article sections and their descendants without excluding later sections', () => {
    const html = `
      <section><p>A tropical climbing plant.</p><div class="hatnote">See another plant.</div></section>
      <section>
        <div class="pcs-edit-section-header"><h2>Voir aussi</h2></div>
        <section><h3>Articles connexes</h3><ul><li>Related species.</li></ul></section>
      </section>
      <section>
        <div class="pcs-edit-section-header"><h2>Notes et références</h2></div>
        <p>Reference prose.</p><section><h3>Notes</h3><ul><li>Reference note.</li></ul></section>
      </section>
      <section><h2>Culture</h2><p>Grows in warm conditions.</p></section>
      <section><h2>Liens externes</h2><p>External source.</p></section>
    `;
    expect(extractParagraphs(html)).toEqual([
      'A tropical climbing plant.',
      'Grows in warm conditions.',
    ]);
  });

  it('does not index Wikipedia maintenance notices', () => {
    const html = '<section><p>Une plante.</p><div class="bandeau"><p>Cet article est une ébauche</p></div></section>';
    const text = extractParagraphs(html).join('\n');
    expect(text).toContain('Une plante');
    expect(text).not.toContain('Cet article est une ébauche');
  });
});
