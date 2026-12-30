export type MeasuredBlock = {
  kind: 'heading' | 'body' | 'tableHeading' | 'table';
  lines: string[];
  labels?: string[];
  lineHeight: number;
};

export type ArticlePage = {
  chunks: { kind: MeasuredBlock['kind']; text: string; label?: string; gap: number }[];
  credits: boolean;
};

export function paginateArticle(
  blocks: MeasuredBlock[], firstHeight: number, pageHeight: number, creditsHeight: number,
): ArticlePage[] | null {
  type Chunk = { kind: MeasuredBlock['kind']; lines: string[]; labels?: string[]; lineHeight: number; gap: number };
  type WorkingPage = { chunks: Chunk[]; credits: boolean; capacity: number; used: number };
  const gap = 8;
  if (firstHeight < 0 || pageHeight <= 0 || creditsHeight > pageHeight) return null;
  const pages: WorkingPage[] = [{ chunks: [], credits: false, capacity: firstHeight, used: 0 }];
  let remaining = firstHeight;
  const nextPage = () => {
    pages.push({ chunks: [], credits: false, capacity: pageHeight, used: 0 });
    remaining = pageHeight;
  };

  for (let blockIndex = 0; blockIndex < blocks.length; blockIndex++) {
    const block = blocks[blockIndex];
    if (block.lineHeight <= 0 || block.lineHeight > pageHeight) return null;
    let offset = 0;
    while (offset < block.lines.length) {
      const current = pages[pages.length - 1];
      const previous = current.chunks[current.chunks.length - 1];
      const spacing = previous
        ? block.kind === 'table' && (previous.kind === 'table' || previous.kind === 'tableHeading') ? 1 : gap
        : 0;
      const next = blocks[blockIndex + 1];
      const keepHeading = (block.kind === 'heading' || block.kind === 'tableHeading') && offset === 0 && next &&
        block.lineHeight * block.lines.length + gap + next.lineHeight <= pageHeight;
      const needed = keepHeading
        ? block.lineHeight * block.lines.length + gap + next.lineHeight
        : block.lineHeight;
      if (remaining < spacing + needed) {
        nextPage();
        continue;
      }
      const count = Math.min(block.lines.length - offset, Math.floor((remaining - spacing) / block.lineHeight));
      current.chunks.push({ kind: block.kind, lines: block.lines.slice(offset, offset + count),
        labels: block.labels?.slice(offset, offset + count), lineHeight: block.lineHeight, gap: spacing });
      const height = spacing + count * block.lineHeight;
      current.used += height;
      remaining -= height;
      offset += count;
      if (offset < block.lines.length) nextPage();
    }
  }
  const current = pages[pages.length - 1];
  if (remaining < creditsHeight + (current.chunks.length ? gap : 0)) {
    nextPage();
    const last = pages[pages.length - 1];
    if (pages.length > 2) {
      while (current.chunks.length && (last.chunks.length === 0 ||
        (current.chunks[current.chunks.length - 1].kind === 'heading' ||
         current.chunks[current.chunks.length - 1].kind === 'tableHeading'))) {
        const chunk = current.chunks[current.chunks.length - 1];
        const lastGap = last.chunks.length ? gap : 0;
        const available = last.capacity - last.used - creditsHeight - gap - lastGap;
        let count = Math.min(chunk.lines.length, Math.floor(available / chunk.lineHeight), 1);
        if ((chunk.kind === 'heading' || chunk.kind === 'tableHeading') && last.chunks.length) {
          count = Math.min(chunk.lines.length, Math.floor(available / chunk.lineHeight));
        }
        const preceding = current.chunks[current.chunks.length - 2];
        if (count === chunk.lines.length && (chunk.kind === 'body' || chunk.kind === 'table') &&
            (preceding?.kind === 'heading' || preceding?.kind === 'tableHeading') &&
            count * chunk.lineHeight + gap + preceding.lines.length * preceding.lineHeight > available) {
          count--;
        }
        if (count < 1 || ((chunk.kind === 'heading' || chunk.kind === 'tableHeading') && count < chunk.lines.length)) break;
        const moved = chunk.lines.splice(chunk.lines.length - count, count);
        const movedLabels = chunk.labels?.splice(chunk.labels.length - count, count);
        current.used -= count * chunk.lineHeight;
        if (!chunk.lines.length) {
          current.chunks.pop();
          current.used -= chunk.gap;
        }
        if (last.chunks.length) last.chunks[0].gap = gap;
        last.chunks.unshift({ kind: chunk.kind, lines: moved, labels: movedLabels, lineHeight: chunk.lineHeight, gap: 0 });
        last.used += count * chunk.lineHeight + lastGap;
      }
    }
  }
  pages[pages.length - 1].credits = true;
  return pages.map(page => ({
    chunks: page.chunks.map(chunk => ({
      kind: chunk.kind, text: chunk.lines.join(''),
      ...(chunk.labels ? { label: chunk.labels.join('') } : {}), gap: chunk.gap,
    })),
    credits: page.credits,
  }));
}
