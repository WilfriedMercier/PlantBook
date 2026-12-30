function isSupplementaryHeading(heading: string): boolean {
  const normalized = heading.toLowerCase().normalize('NFD')
    .replace(/[\u0300-\u036f]/g, '')
    .replace(/\s+/g, ' ').trim();
  return /\breferences?\b/.test(normalized) ||
    /\bliens? externes?\b/.test(normalized) ||
    normalized === 'notes';
}

export function removeReferenceSections(text: string): string {
  let excludedLevel: number | undefined;
  const lines: string[] = [];
  for (const line of text.split('\n')) {
    const heading = parseHeading(line);
    if (heading) {
      const level = heading[1].length;
      if (excludedLevel !== undefined && level > excludedLevel) continue;
      excludedLevel = isSupplementaryHeading(heading[2]) ? level : undefined;
    }

    if (excludedLevel === undefined) lines.push(line);
  }
  return lines.join('\n').trim();
}
function parseHeading(line: string): RegExpMatchArray | null {
  return line.match(/^(={2,6})\s*(.*?)\s*\1\s*$/);
}

export function splitArticleSections(text: string): { title: string | null; text: string }[] {
  const sections: { title: string | null; text: string }[] = [];
  let title: string | null = null;
  let lines: string[] = [];
  for (const line of text.split('\n')) {
    const heading = parseHeading(line);
    if (heading) {
      sections.push({ title, text: lines.join('\n').trim() });
      title = heading[2];
      lines = [];
    } else {
      lines.push(line);
    }
  }
  sections.push({ title, text: lines.join('\n').trim() });
  return sections;
}

