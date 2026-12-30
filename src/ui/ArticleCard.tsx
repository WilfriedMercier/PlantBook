import {
  ActivityIndicator, Animated, Easing, Image, PanResponder, Platform, Pressable,
  StyleSheet, Text, useWindowDimensions, View,
} from 'react-native';
import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { splitArticleSections } from '../data/articleText';
import { OfflineArticle } from '../data/offlineLibrary';
import { PlantArticle } from '../data/plantArticles';
import { ArticlePage, MeasuredBlock, paginateArticle } from './paginateArticle';

type Colors = {
  background: string; surface: string; border: string; title: string; text: string;
  muted: string; accent: string; onAccent: string; danger: string;
};

type Props = {
  plant: PlantArticle;
  article: OfflineArticle;
  colors: Colors;
  favorite: boolean;
  error: string | null;
  onBack: () => void;
  onFavorite: () => void;
  onOpenExternal: (url: string) => void;
  onPhoto: () => void;
  onPhotoCredits: () => void;
  /** Called when user swipes past the last page — parent should navigate to next plant. */
  onReachEnd?: () => void;
  /** Called when user swipes before the first page — parent should navigate to previous plant. */
  onReachStart?: () => void;
  /** Animated value (0–1) driven by the parent for the book-turn rotation. */
  turnProgress?: Animated.Value;
  /** Current pivot side for the book-turn hinge. */
  pivotSide?: 'left' | 'right';
};

type Measurement = {
  key: string;
  header?: number;
  credits?: number;
  blocks: Record<number, { height?: number; lines?: string[]; labelHeight?: number; labelLines?: string[] }>;
};

const FONT_TITLE = Platform.OS === 'android' ? 'GlassAntiqua-Regular' : 'serif';
const PAGE_CONTENT_PADDING_TOP = 12;

function ArticleCard({
  plant, article, colors, favorite, error, onBack, onFavorite, onOpenExternal,
  onPhoto, onPhotoCredits, onReachEnd, onReachStart, turnProgress, pivotSide = 'left',
}: Props) {
  const { fontScale, width: screenWidth, height: screenHeight } = useWindowDimensions();
  const styles = useMemo(() => createStyles(colors, fontScale), [colors, fontScale]);
  const paperTexture = colors.background === '#121b15'
    ? require('../../assets/bg_paper_dark.png')
    : require('../../assets/bg_paper_light.png');

  const blocks = useMemo(() => [
    ...splitArticleSections(article.text).flatMap(section => [
      ...(section.title ? [{ kind: 'heading' as const, text: section.title }] : []),
      ...section.text.split('\n').filter(line => line.trim()).map(text => ({ kind: 'body' as const, text })),
    ]),
    ...(article.tables || []).flatMap(table => [
      { kind: 'tableHeading' as const, text: table.title },
      ...table.rows.map(row => ({ kind: 'table' as const, text: row.value, label: row.label || undefined })),
    ]),
  ], [article.text, article.tables]);

  const [size, setSize] = useState({ width: 0, height: 0 });
  const measurementKey = `${size.width}:${size.height}:${fontScale}`;
  const [measurement, setMeasurement] = useState<Measurement>({ key: '', blocks: {} });
  const [pageIndex, setPageIndex] = useState(0);

  // Internal page-turn animation (when parent doesn't provide turnProgress)
  const internalTurn = useRef(new Animated.Value(1)).current;
  const turn = turnProgress ?? internalTurn;
  const [internalPivot, setInternalPivot] = useState<'left' | 'right'>('left');
  const activePivot = turnProgress ? pivotSide : internalPivot;

  const updateMeasurement = useCallback((update: (value: Measurement) => Measurement) => {
    setMeasurement(previous => update(previous.key === measurementKey
      ? previous : { key: measurementKey, blocks: {} }));
  }, [measurementKey]);

  const measured = measurement.key === measurementKey ? measurement : null;
  const layout = useMemo(() => {
    if (!measured || measured.header === undefined || measured.credits === undefined ||
        blocks.some((block, i) => measured.blocks[i]?.height === undefined || !measured.blocks[i]?.lines ||
          (block.kind === 'table' && block.label &&
            (measured.blocks[i]?.labelHeight === undefined || !measured.blocks[i]?.labelLines)))) return null;
    const pageHeight = size.height - 32 - 20 * fontScale;
    const contentHeight = pageHeight - measured.header - 8 - PAGE_CONTENT_PADDING_TOP;
    if (blocks.some((_, i) => !measured.blocks[i].lines?.length || !measured.blocks[i].height)) {
      return { imageHeight: 0, pages: null };
    }
    const measuredBlocks: MeasuredBlock[] = blocks.map((block, i) => {
      const item = measured.blocks[i];
      const values = item.lines || [];
      const labels = block.kind === 'table' && block.label ? item.labelLines || [] : undefined;
      const count = Math.max(values.length, labels?.length || 0);
      const lines = Array.from({ length: count }, (_, line) => values[line] || '');
      return {
        kind: block.kind, lines,
        labels: labels && Array.from({ length: count }, (_, line) => labels[line] || ''),
        lineHeight: Math.max(item.height || 0, item.labelHeight || 0) / count + 0.1,
      };
    });
    const reserve = measuredBlocks[0]?.lineHeight || 0;
    const imageHeight = article.photo ? Math.max(0, Math.min(contentHeight * 0.6, contentHeight - reserve - 8)) : 0;
    const firstHeight = contentHeight - (article.photo ? imageHeight + 8 : 0);
    return {
      imageHeight,
      pages: paginateArticle(measuredBlocks, firstHeight, contentHeight, measured.credits),
    };
  }, [article.photo, blocks, fontScale, measured, size.height]);

  // Widow control: move stranded headings from end of page to start of next
  const pages = useMemo(() => {
    const raw = layout?.pages;
    if (!raw) return raw;
    const result = raw.map(p => ({ ...p, chunks: [...p.chunks] }));
    for (let i = 0; i < result.length - 1; i++) {
      const page = result[i];
      const last = page.chunks[page.chunks.length - 1];
      if (last && (last.kind === 'heading' || last.kind === 'tableHeading')) {
        // Move the stranded heading to the next page
        page.chunks.pop();
        result[i + 1].chunks.unshift({ ...last, gap: 0 });
        if (result[i + 1].chunks.length > 1) {
          result[i + 1].chunks[1] = { ...result[i + 1].chunks[1], gap: 8 };
        }
      }
    }
    return result;
  }, [layout?.pages]);

  const pageCount = pages?.length || 0;
  const currentIndex = pageCount ? Math.min(pageIndex, pageCount - 1) : 0;

  // Reset page when article changes
  useEffect(() => {
    setPageIndex(0);
  }, [measurementKey, plant.id]);

  // Interactive page-turn state
  const [dragDirection, setDragDirection] = useState<'next' | 'prev' | null>(null);
  const dragDirectionRef = useRef<'next' | 'prev' | null>(null);
  const dragStartX = useRef(0);
  // Target page shown underneath during drag — stored in a ref so it doesn't
  // shift when pageIndex updates mid-transition
  const underPageIndexRef = useRef<number | null>(null);

  // Returns the target page index for a drag direction, or null if at boundary
  const getTargetIndex = useCallback((dir: 'next' | 'prev'): number | null => {
    const next = dir === 'next' ? currentIndex + 1 : currentIndex - 1;
    if (next < 0 || next >= pageCount) return null;
    return next;
  }, [currentIndex, pageCount]);

  // Commit a page turn (called on release past threshold)
  const commitTurn = useCallback((dir: 'next' | 'prev') => {
    const next = getTargetIndex(dir);
    if (next === null) {
      // At boundary — notify parent for plant navigation
      if (dir === 'next') onReachEnd?.(); else onReachStart?.();
      Animated.spring(turn, { toValue: 1, useNativeDriver: true, friction: 8 }).start();
      setDragDirection(null);
      dragDirectionRef.current = null;
      underPageIndexRef.current = null;
      return;
    }
    Animated.timing(turn, {
      toValue: 0,
      duration: 200,
      easing: Easing.bezier(0.4, 0, 0.2, 1),
      useNativeDriver: true,
    }).start(() => {
      // Page is fully turned (edge-on, invisible). Swap content, then on the
      // next frame reset turn and remove the underPage — deferring past the
      // React render avoids a one-frame flash of the old page content.
      setPageIndex(next);
      requestAnimationFrame(() => {
        turn.setValue(1);
        setDragDirection(null);
        dragDirectionRef.current = null;
        underPageIndexRef.current = null;
      });
    });
  }, [getTargetIndex, onReachEnd, onReachStart, turn]);

  // Interactive drag — page follows finger, adjacent page revealed underneath
  const pan = useMemo(() => PanResponder.create({
    onStartShouldSetPanResponder: () => false,
    onMoveShouldSetPanResponderCapture: (_, gesture) => {
      if (Math.abs(gesture.dx) <= 20 || Math.abs(gesture.dx) <= Math.abs(gesture.dy) * 2) return false;
      // Block drag at page boundaries — no visual turn when there's nowhere to go
      const dir = gesture.dx < 0 ? 'next' : 'prev';
      if (dir === 'next' && currentIndex >= pageCount - 1) return false;
      if (dir === 'prev' && currentIndex <= 0) return false;
      return true;
    },
    onPanResponderGrant: (evt) => {
      dragStartX.current = evt.nativeEvent.pageX;
      turn.stopAnimation();
    },
    onPanResponderMove: (_, gesture) => {
      const dx = gesture.dx;
      if (Math.abs(dx) < 10) return;
      const dir: 'next' | 'prev' = dx < 0 ? 'next' : 'prev';
      if (dragDirectionRef.current !== dir) {
        dragDirectionRef.current = dir;
        setDragDirection(dir);
        underPageIndexRef.current = getTargetIndex(dir);
        // Set hinge on opposite side of drag direction
        const pivot = dir === 'next' ? 'left' : 'right';
        if (!turnProgress) setInternalPivot(pivot);
      }
      // Page follows finger: 1 = flat, 0 = fully turned
      const progress = Math.max(0, Math.min(1, 1 - Math.abs(dx) / (size.width * 0.7)));
      turn.setValue(progress);
    },
    onPanResponderRelease: (_, gesture) => {
      const dir = dragDirectionRef.current;
      if (!dir) return;
      // Past 45° (turned 0.5 of 90°) → complete the turn, otherwise animate back.
      // Same formula as onPanResponderMove: turn = 1 - |dx| / (width * 0.7)
      const turned = Math.min(1, Math.abs(gesture.dx) / (size.width * 0.7));
      const shouldComplete = turned >= 0.5;
      if (shouldComplete) {
        commitTurn(dir);
      } else {
        // Snap back
        Animated.spring(turn, {
          toValue: 1,
          useNativeDriver: true,
          friction: 8,
        }).start(() => {
          setDragDirection(null);
          dragDirectionRef.current = null;
          underPageIndexRef.current = null;
        });
      }
    },
    onPanResponderTerminate: () => {
      Animated.spring(turn, { toValue: 1, useNativeDriver: true, friction: 8 }).start(() => {
        setDragDirection(null);
        dragDirectionRef.current = null;
        underPageIndexRef.current = null;
      });
    },
  }), [commitTurn, currentIndex, getTargetIndex, pageCount, size.width, turn, turnProgress]);

  const renderHeader = (measuring = false) => (
    <View style={styles.header}>
      {!measuring && (
        <Pressable accessibilityRole="button" accessibilityLabel="Retour" onPress={onBack} style={styles.backButton}>
          <Text style={styles.backText}>←</Text>
        </Pressable>
      )}
      <View style={styles.headerText}>
        <Text selectable={!measuring} accessibilityRole="header" style={styles.plantTitle}>{plant.title}</Text>
        {plant.scientificName && plant.scientificName !== plant.title && (
          <Text selectable={!measuring} style={styles.scientificName}>{plant.scientificName}</Text>
        )}
      </View>
      {!measuring && (
        <Pressable accessibilityRole="button"
          accessibilityLabel={favorite ? 'Retirer des favoris' : 'Ajouter aux favoris'}
          onPress={onFavorite} style={styles.favoriteButton}>
          <Text style={styles.star}>{favorite ? '★' : '☆'}</Text>
        </Pressable>
      )}
    </View>
  );

  const renderCredits = (measuring = false) => (
    <View style={styles.credits}>
      <Text selectable={!measuring} style={styles.attribution}>Article « {plant.title} », contributeurs de Wikipédia, licence CC BY-SA 4.0.</Text>
      <Pressable accessibilityRole="link" onPress={() => onOpenExternal(`${plant.sourceUrl}?oldid=${article.revision}`)}>
        <Text style={styles.link}>Version consultée</Text>
      </Pressable>
      <Pressable accessibilityRole="link" onPress={() => onOpenExternal(`${plant.sourceUrl}?action=history`)}>
        <Text style={styles.link}>Historique des auteurs</Text>
      </Pressable>
      <Pressable accessibilityRole="link" onPress={() => onOpenExternal('https://creativecommons.org/licenses/by-sa/4.0/deed.fr')}>
        <Text style={styles.link}>Licence CC BY-SA 4.0</Text>
      </Pressable>
      <Pressable accessibilityRole="link" onPress={() => onOpenExternal(plant.sourceUrl)}>
        <Text style={styles.link}>Ouvrir sur Wikipédia</Text>
      </Pressable>
    </View>
  );

  const renderPageContent = (page: ArticlePage, isFirst: boolean, measuring = false) => (
    <View>
      {isFirst && article.photo && layout && layout.imageHeight > 0 && !measuring && (
        <Pressable accessibilityRole="imagebutton" accessibilityLabel={`Photo de ${plant.title}`}
          accessibilityHint="Appuyer pour agrandir, ou appuyer longuement pour voir les crédits."
          onLongPress={onPhotoCredits} onPress={onPhoto} style={styles.photo}>
          <Image source={{ uri: article.photo.uri }} style={[styles.image, { height: layout.imageHeight }]} resizeMode="cover" />
        </Pressable>
      )}
      {page.chunks.map((chunk, chunkIndex) => chunk.kind === 'table' ? (
        <View key={chunkIndex} style={[styles.tableRow, { marginTop: chunk.gap }]}>
          {chunk.label !== undefined && <Text selectable={!measuring} style={styles.tableLabel}>{chunk.label}</Text>}
          <Text selectable={!measuring} style={[styles.tableValue, chunk.label === undefined && styles.tableSpecies]}>{chunk.text}</Text>
        </View>
      ) : (
        <Text selectable={!measuring} key={chunkIndex}
          accessibilityRole={chunk.kind === 'heading' || chunk.kind === 'tableHeading' ? 'header' : undefined}
          style={[
            chunk.kind === 'heading' ? styles.heading
              : chunk.kind === 'tableHeading' ? styles.tableHeading
              : styles.articleText,
            { marginTop: chunk.gap },
          ]}>
          {chunk.text}
        </Text>
      ))}
      {page.credits && <View style={styles.creditsGap}>{renderCredits(measuring)}</View>}
    </View>
  );

  // Book-turn rotation transform
  const rotateY = turn.interpolate({
    inputRange: [0, 1],
    outputRange: activePivot === 'left' ? ['-90deg', '0deg'] : ['90deg', '0deg'],
  });

  return (
    <View style={styles.screen} onLayout={event => {
      const { width, height } = event.nativeEvent.layout;
      setSize(previous => previous.width === width && previous.height === height ? previous : { width, height });
    }}>
      {error && <Text accessibilityLiveRegion="polite" style={styles.error}>{error}</Text>}

      {/* Measurement layer — hidden, used to compute pagination */}
      {size.width > 0 && (
        <View key={measurementKey} pointerEvents="none" importantForAccessibility="no-hide-descendants"
          accessibilityElementsHidden style={[styles.measurement, { width: size.width - 40 }]}>
          <View onLayout={event => {
            const height = event.nativeEvent.layout.height;
            updateMeasurement(previous => previous.header === height ? previous : { ...previous, header: height });
          }}>{renderHeader(true)}</View>
          {blocks.map((block, blockIndex) => {
            const label = block.kind === 'table' ? block.label : undefined;
            const updateBlock = (patch: Partial<Measurement['blocks'][number]>) => {
              updateMeasurement(previous => ({
                ...previous, blocks: { ...previous.blocks, [blockIndex]: { ...previous.blocks[blockIndex], ...patch } },
              }));
            };
            return (
              <View key={blockIndex} style={block.kind === 'table' ? styles.tableRow : undefined}>
                {label && <Text style={styles.tableLabel}
                  onLayout={event => {
                    const labelHeight = event.nativeEvent.layout.height;
                    if (measured?.blocks[blockIndex]?.labelHeight !== labelHeight) updateBlock({ labelHeight });
                  }}
                  onTextLayout={event => {
                    const labelLines = event.nativeEvent.lines.map(line => line.text);
                    if (JSON.stringify(measured?.blocks[blockIndex]?.labelLines) !== JSON.stringify(labelLines)) updateBlock({ labelLines });
                  }}>{label}</Text>}
                <Text
                  style={block.kind === 'heading' ? styles.heading : block.kind === 'tableHeading' ? styles.tableHeading
                    : block.kind === 'table' ? [styles.tableValue, !label && styles.tableSpecies] : styles.articleText}
                  onLayout={event => {
                    const height = event.nativeEvent.layout.height;
                    updateMeasurement(previous => previous.blocks[blockIndex]?.height === height ? previous : {
                      ...previous, blocks: { ...previous.blocks, [blockIndex]: { ...previous.blocks[blockIndex], height } },
                    });
                  }}
                  onTextLayout={event => {
                    const lines = event.nativeEvent.lines.map(line => line.text);
                    updateMeasurement(previous => JSON.stringify(previous.blocks[blockIndex]?.lines) === JSON.stringify(lines) ? previous : {
                      ...previous, blocks: { ...previous.blocks, [blockIndex]: { ...previous.blocks[blockIndex], lines } },
                    });
                  }}>{block.text}</Text>
              </View>
            );
          })}
          <View onLayout={event => {
            const height = event.nativeEvent.layout.height;
            updateMeasurement(previous => previous.credits === height ? previous : { ...previous, credits: height });
          }}>{renderCredits(true)}</View>
        </View>
      )}

      {/* Fixed header — never rotates */}
      {pages && (
        <View style={styles.fixedHeader}>
          <Image
            source={paperTexture}
            style={StyleSheet.absoluteFill}
            resizeMode="stretch"
            pointerEvents="none"
          />
          {renderHeader()}
        </View>
      )}

      {/* Content area — below fixed header, pages rotate here */}
      <View style={styles.contentArea}>
        {/* Adjacent page — underneath, revealed as current page rotates during drag */}
        {pages && dragDirection && underPageIndexRef.current !== null && (() => {
          const targetIndex = underPageIndexRef.current;
          if (targetIndex < 0 || targetIndex >= pageCount) return null;
          return (
            <View style={[styles.page, styles.underPage]} pointerEvents="none">
              <Image
                source={paperTexture}
                style={StyleSheet.absoluteFill}
                resizeMode="stretch"
                pointerEvents="none"
              />
              <View style={styles.pageContent}>
                {renderPageContent(pages[targetIndex], targetIndex === 0)}
              </View>
            </View>
          );
        })()}

        {/* Current page — rotates during drag, follows finger */}
        <Animated.View
          style={[styles.page, {
            zIndex: 1,
            backfaceVisibility: 'hidden',
            transform: [
              { perspective: 1200 },
              { rotateY },
            ],
            transformOrigin: activePivot === 'left' ? 'left center' : 'right center',
          }]}
          {...(turnProgress ? {} : pan.panHandlers)}
        >
          <Image
            source={paperTexture}
            style={StyleSheet.absoluteFill}
            resizeMode="stretch"
            pointerEvents="none"
          />
          {pages ? (
            <View style={styles.pageContent}>
              {renderPageContent(pages[currentIndex], currentIndex === 0)}
            </View>
          ) : layout ? (
            <Text style={styles.error}>La taille de l’écran ou du texte ne permet pas d’afficher cette page.</Text>
          ) : (
            <ActivityIndicator color={colors.accent} style={styles.loading} />
          )}
        </Animated.View>
      </View>

      {/* Page indicator — fixed at bottom, outside the rotating page */}
      {pageCount > 1 && (
        <View style={styles.pageIndicatorBar} pointerEvents="none">
          <Text style={styles.pageIndicator}>{currentIndex + 1} / {pageCount}</Text>
        </View>
      )}
    </View>
  );
}

const createStyles = (colors: Colors, fontScale: number) => StyleSheet.create({
  screen: { backgroundColor: colors.background, flex: 1 },
  measurement: { left: -99999, position: 'absolute', top: 0 },
  fixedHeader: { paddingHorizontal: 20, paddingTop: 8, position: 'relative' },
  contentArea: { backgroundColor: colors.background, flex: 1, overflow: 'hidden' },
  page: { backgroundColor: colors.background, flex: 1, overflow: 'hidden' },
  underPage: { bottom: 0, left: 0, position: 'absolute', right: 0, top: 0, backgroundColor: colors.background, zIndex: 0 },
  pageContent: { flex: 1, paddingBottom: 60, paddingHorizontal: 20, paddingTop: PAGE_CONTENT_PADDING_TOP },
  pageIndicatorBar: {
    alignItems: 'center',
    bottom: 8,
    left: 0,
    position: 'absolute',
    right: 0,
    zIndex: 10,
  },
  pageIndicator: { color: colors.muted, fontSize: 12 * fontScale, textAlign: 'center' },
  loading: { marginTop: 40 },
  error: { color: colors.danger, padding: 16, textAlign: 'center' },
  header: { alignItems: 'center', flexDirection: 'row', paddingBottom: 12 },
  backButton: { padding: 4 },
  backText: { color: colors.accent, fontSize: 26, fontWeight: '600' },
  headerText: { flex: 1, paddingHorizontal: 8 },
  plantTitle: {
    color: colors.title,
    fontFamily: FONT_TITLE,
    fontSize: 30 * fontScale,
    letterSpacing: 0.5,
  },
  scientificName: { color: colors.muted, fontSize: 15 * fontScale, fontStyle: 'italic', marginTop: 2 },
  favoriteButton: { padding: 4 },
  star: { color: colors.accent, fontSize: 26 },
  photo: { borderRadius: 12, marginBottom: 12, overflow: 'hidden' },
  image: { width: '100%' },
  heading: {
    color: colors.title,
    fontFamily: FONT_TITLE,
    fontSize: 22 * fontScale,
    letterSpacing: 0.3,
    marginBottom: 2,
  },
  tableHeading: { color: colors.title, fontSize: 17 * fontScale, fontWeight: '600', marginBottom: 2 },
  articleText: { color: colors.text, fontSize: 16 * fontScale, lineHeight: 24 * fontScale },
  tableRow: { flexDirection: 'row', gap: 8 },
  tableLabel: { color: colors.muted, flex: 1, fontSize: 14 * fontScale, fontStyle: 'italic' },
  tableValue: { color: colors.text, flex: 2, fontSize: 15 * fontScale },
  tableSpecies: { fontStyle: 'italic' },
  creditsGap: { marginTop: 16 },
  credits: { borderTopColor: colors.border, borderTopWidth: 1, gap: 6, paddingTop: 12 },
  attribution: { color: colors.muted, fontSize: 12 * fontScale, lineHeight: 18 * fontScale },
  link: { color: colors.accent, fontSize: 14 * fontScale, textDecorationLine: 'underline' },
});

export default ArticleCard;
