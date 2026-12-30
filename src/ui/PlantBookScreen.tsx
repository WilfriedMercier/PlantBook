import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  ActivityIndicator,
  Alert,
  Animated,
  BackHandler,
  Easing,
  FlatList,
  GestureResponderEvent,
  Image,
  Keyboard,
  KeyboardAvoidingView,
  LayoutAnimation,
  Linking,
  Modal,
  PanResponder,
  Platform,
  Pressable,
  ScrollView,
  StatusBar,
  StyleSheet,
  Text,
  TextInput,
  UIManager,
  useColorScheme,
  useWindowDimensions,
  View,
} from 'react-native';
import { SafeAreaView, useSafeAreaInsets } from 'react-native-safe-area-context';
import FrameSvg from '../../assets/frame.svg';
import PlantSvg from '../../assets/plant.svg';
import { getPlantCatalog, PlantArticle } from '../data/plantArticles';
import {
  deleteDownloadedArticles,
  downloadAllArticles,
  loadCleanupPending,
  loadFavorites,
  loadLibrary,
  OfflineLibrary,
  saveFavorites,
} from '../data/offlineLibrary';
import {
  embedDownloadedArticles,
  getEmbedStatus,
  clearAllEmbeddings,
  requestEmbedPause,
  EmbedProgress,
} from '../data/embedManager';
import { getArticlesStorageBytes, getPhotoFilesBytes } from '../data/articleStore';
import { getEmbeddingsStorageBytes, IndexedPlantArticle, listPlantArticles, searchPlantArticles } from '../data/vectorStore';
import { loadThemePreference, saveThemePreference, ThemePreference } from '../data/themePreference';
import ArticleCard from './ArticleCard';
import PhotoViewer from './PhotoViewer';

type Panel = 'results' | 'list' | 'article' | null;

const FLOWER_EMOJIS = ['🌸', '🌺', '🌼', '🌻', '💮', '🌷', '🥀', '🌹'];

type FlowerParticle = {
  id: number;
  emoji: string;
  originX: number;
  originY: number;
  angle: number;
  distance: number;
  size: number;
  duration: number;
  delay: number;
  spin: number;
};

/** Format a speed + ETA string from items-per-second rate. */
function formatSpeedEta(ratePerSec: number, remaining: number): string {
  if (ratePerSec <= 0 || remaining <= 0) return '';
  const perMin = ratePerSec * 60;
  const etaSec = remaining / ratePerSec;
  const speedStr = perMin >= 1
    ? `${perMin.toFixed(1)}/min`
    : `${(perMin * 60).toFixed(0)}/h`;
  let etaStr: string;
  if (etaSec < 60) {
    etaStr = `${Math.ceil(etaSec)} s`;
  } else if (etaSec < 3600) {
    etaStr = `${Math.ceil(etaSec / 60)} min`;
  } else {
    const hours = Math.floor(etaSec / 3600);
    const mins = Math.ceil((etaSec % 3600) / 60);
    etaStr = mins > 0 ? `${hours} h ${mins} min` : `${hours} h`;
  }
  return `${speedStr} — environ ${etaStr} restant${etaSec >= 120 ? 's' : ''}`;
}

/** Format bytes as a human-readable string. */
function formatBytes(bytes: number): string {
  if (bytes <= 0) return '0 Ko';
  if (bytes < 1024) return `${bytes} o`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} Ko`;
  if (bytes < 1024 * 1024 * 1024) return `${(bytes / (1024 * 1024)).toFixed(1)} Mo`;
  return `${(bytes / (1024 * 1024 * 1024)).toFixed(2)} Go`;
}
const themeChoices: { value: ThemePreference; label: string }[] = [
  { value: 'automatic', label: 'Automatique' },
  { value: 'light', label: 'Clair' },
  { value: 'dark', label: 'Sombre' },
];

function FlowerView({ particle }: { particle: FlowerParticle }) {
  const progress = useRef(new Animated.Value(0)).current;

  useEffect(() => {
    Animated.timing(progress, {
      toValue: 1,
      duration: particle.duration,
      delay: particle.delay,
      useNativeDriver: true,
    }).start();
  }, [particle.duration, particle.delay, progress]);

  const translateX = progress.interpolate({
    inputRange: [0, 1],
    outputRange: [0, Math.cos(particle.angle) * particle.distance],
  });
  const translateY = progress.interpolate({
    inputRange: [0, 1],
    outputRange: [0, Math.sin(particle.angle) * particle.distance],
  });
  const opacity = progress.interpolate({
    inputRange: [0, 0.15, 0.6, 1],
    outputRange: [0, 1, 1, 0],
  });
  const scale = progress.interpolate({
    inputRange: [0, 0.2, 0.7, 1],
    outputRange: [0, 1.2, 1, 0.3],
  });
  const rotate = progress.interpolate({
    inputRange: [0, 1],
    outputRange: ['0deg', `${particle.spin}deg`],
  });

  return (
    <Animated.View
      pointerEvents="none"
      style={{
        position: 'absolute',
        left: particle.originX - particle.size / 2,
        top: particle.originY - particle.size / 2,
        width: particle.size,
        height: particle.size,
        alignItems: 'center',
        justifyContent: 'center',
        opacity,
        transform: [{ translateX }, { translateY }, { scale }, { rotate }],
      }}
    >
      <Text style={{ fontSize: particle.size * 0.8, lineHeight: particle.size }}>
        {particle.emoji}
      </Text>
    </Animated.View>
  );
}

function PlantBookScreen() {
  const insets = useSafeAreaInsets();
  const systemScheme = useColorScheme();
  const [theme, setTheme] = useState<ThemePreference>('automatic');
  const [themeReady, setThemeReady] = useState(false);
  const [themeSaving, setThemeSaving] = useState(false);
  const [themeError, setThemeError] = useState<string | null>(null);
  const themeSaveInProgress = useRef(false);
  const isDark = theme === 'automatic' ? systemScheme === 'dark' : theme === 'dark';
  const colors = isDark ? darkColors : lightColors;
  const styles = isDark ? darkStyles : lightStyles;
  const [query, setQuery] = useState('');
  const [results, setResults] = useState<IndexedPlantArticle[]>([]);
  const [plants, setPlants] = useState<IndexedPlantArticle[]>([]);
  const [catalog, setCatalog] = useState<PlantArticle[]>([]);
  const [library, setLibrary] = useState<OfflineLibrary>({});
  const [favorites, setFavorites] = useState<string[]>([]);
  const [busy, setBusy] = useState(false);
  const [downloadAllActive, setDownloadAllActive] = useState(false);
  const [downloadPaused, setDownloadPaused] = useState(false);
  const downloadPauseRef = useRef(false);
  const downloadTimingRef = useRef({ startTime: 0, startCount: 0 });
  const embedTimingRef = useRef({ startTime: 0, startCount: 0 });
  const [embedProgress, setEmbedProgress] = useState<EmbedProgress | null>(null);
  const [embedding, setEmbedding] = useState(false);
  const [embedPaused, setEmbedPaused] = useState(false);
  const [downloadSpeed, setDownloadSpeed] = useState<string | null>(null);
  const [embedSpeed, setEmbedSpeed] = useState<string | null>(null);
  const [articlesBytes, setArticlesBytes] = useState(0);
  const [photosBytes, setPhotosBytes] = useState(0);
  const [embeddingsBytes, setEmbeddingsBytes] = useState(0);
  const [clearingEmbeddings, setClearingEmbeddings] = useState(false);
  const [deleting, setDeleting] = useState(false);
  const [cleanupPending, setCleanupPending] = useState(false);
  const [initialized, setInitialized] = useState(false);
  const [initializationError, setInitializationError] = useState<string | null>(null);
  const [photoPlant, setPhotoPlant] = useState<IndexedPlantArticle | null>(null);
  const tapCountRef = useRef(0);
  const tapTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  const [ascending, setAscending] = useState(true);
  const [listFilter, setListFilter] = useState<'all' | 'downloaded' | 'favorites'>('all');
  const [tooltipPlant, setTooltipPlant] = useState<string | null>(null);
  const tooltipTimer = useRef<ReturnType<typeof setTimeout> | null>(null);
  const listRef = useRef<FlatList<IndexedPlantArticle>>(null);
  const [panel, setPanel] = useState<Panel>(null);
  const [selectedPlant, setSelectedPlant] = useState<IndexedPlantArticle | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [flowers, setFlowers] = useState<FlowerParticle[]>([]);
  const flowerIdRef = useRef(0);
  // Page-turn animation for swipe-to-settings
  const pageTurn = useRef(new Animated.Value(0)).current;
  const pageTurnStartX = useRef(0);
  // Latest drag progress (0→1 = 0°→90°), used for the 45° release threshold
  const pageTurnProgress = useRef(0);
  const { width: screenWidth, height: screenHeight } = useWindowDimensions();
  // Frame sizing: fit within screen minus consistent padding, preserving SVG aspect ratio
  const FRAME_ASPECT = 234.2224 / 382.37216;
  const FRAME_PADDING = 24;
  const frameAvailW = screenWidth - FRAME_PADDING * 2;
  const frameAvailH = screenHeight - FRAME_PADDING * 2 - 120; // 120 for search box area
  const frameWidth = Math.min(frameAvailW, frameAvailH * FRAME_ASPECT);
  const frameHeight = frameWidth / FRAME_ASPECT;
  const [showingSettings, setShowingSettings] = useState(false);
  // Reverse page-turn (settings → main) uses the same Animated.Value
  const settingsBackPanStartX = useRef(0);

  // Page turn direction — determines rotation pivot (left for forward, right for reverse)
  const [turnDirection, setTurnDirection] = useState<'forward' | 'reverse'>('forward');
  // Which edge acts as the hinge — determined by where the touch starts
  const [pivotSide, setPivotSide] = useState<'left' | 'right'>('left');

  // Embed stats (needed early for search gating)
  const embedPending = embedProgress?.articlesPending ?? 0;
  const embedEmbedded = embedProgress?.articlesEmbedded ?? 0;
  const hasEmbeddings = embedEmbedded > 0 || (embedProgress?.chunksEncoded ?? 0) > 0;

  const refreshStorageStats = useCallback(async () => {
    try {
      const [artBytes, photoBytes, embBytes] = await Promise.all([
        getArticlesStorageBytes(),
        getPhotoFilesBytes(),
        getEmbeddingsStorageBytes(),
      ]);
      setArticlesBytes(artBytes);
      setPhotosBytes(photoBytes);
      setEmbeddingsBytes(embBytes);
    } catch {
      // Storage stats are best-effort
    }
  }, []);

  // List page slide-up animation
  const listPageAnim = useRef(new Animated.Value(0)).current;

  // Article page turn animation (list ↔ article)
  const articlePageTurn = useRef(new Animated.Value(1)).current;
  const [articlePivotSide, setArticlePivotSide] = useState<'left' | 'right'>('left');
  const [articleOrigin, setArticleOrigin] = useState<'list' | 'results'>('list');
  const [transitionPlant, setTransitionPlant] = useState<IndexedPlantArticle | null>(null);
  const transitionPlantRef = useRef<IndexedPlantArticle | null>(null);
  const transitionArticle = transitionPlant ? library[transitionPlant.id] : undefined;

  // Sync ref for use inside PanResponder closures
  useEffect(() => { transitionPlantRef.current = transitionPlant; }, [transitionPlant]);

  // Navigate between articles with a page-flip animation

  // Sync pageTurn with showingSettings state
  useEffect(() => {
    if (showingSettings) {
      pageTurn.setValue(1);
    } else {
      pageTurn.setValue(0);
    }
  }, [showingSettings, pageTurn]);

  useEffect(() => {
    let active = true;
    async function initializeTheme() {
      try {
        const savedTheme = await loadThemePreference();
        if (active) setTheme(savedTheme);
      } catch (reason) {
        if (active) setThemeError(`Impossible de charger le thème : ${String(reason)}`);
      } finally {
        if (active) setThemeReady(true);
      }
    }
    initializeTheme();
    return () => { active = false; };
  }, []);

  useEffect(() => {
    let active = true;
    async function initialize() {
      try {
        const [storedLibrary, storedFavorites, storedCatalog, pendingCleanup, embedStatus] = await Promise.all([
          loadLibrary(), loadFavorites(), getPlantCatalog(), loadCleanupPending(), getEmbedStatus(),
        ]);
        if (active) {
          setLibrary(storedLibrary);
          setFavorites(storedFavorites);
          setCatalog(storedCatalog);
          setCleanupPending(pendingCleanup);
          setEmbedProgress(embedStatus);
          setInitialized(true);
          refreshStorageStats();
        }
      } catch (reason) {
        if (active) setInitializationError(`Impossible de charger les données locales : ${String(reason)}`);
      }
    }
    initialize();
    return () => { active = false; };
  }, [refreshStorageStats]);

  useEffect(() => () => {
    if (tooltipTimer.current) clearTimeout(tooltipTimer.current);
    if (tapTimerRef.current) clearTimeout(tapTimerRef.current);
  }, []);

  useEffect(() => {
    if (Platform.OS === 'android') UIManager.setLayoutAnimationEnabledExperimental?.(true);
  }, []);

  const runSearch = useCallback(async () => {
    Keyboard.dismiss();
    if (!hasEmbeddings) {
      setError('La recherche nécessite des articles téléchargés et encodés. Téléchargez des articles puis lancez l’encodage dans les paramètres.');
      return;
    }
    setPanel('results');
    setBusy(true);
    setError(null);
    try {
      setResults(await searchPlantArticles(query));
    } catch (reason) {
      setError(`Impossible de rechercher : ${String(reason)}`);
    } finally {
      setBusy(false);
    }
  }, [query, hasEmbeddings]);

  const openList = useCallback(async () => {
    Keyboard.dismiss();
    setPanel('list');
    setError(null);
    setBusy(true);
    listPageAnim.setValue(0);
    Animated.timing(listPageAnim, {
      toValue: 1,
      duration: 300,
      easing: Easing.bezier(0.4, 0, 0.2, 1),
      useNativeDriver: true,
    }).start();
    try {
      setPlants(await listPlantArticles());
    } catch (reason) {
      setError(`Impossible d’ouvrir la collection : ${String(reason)}`);
    } finally {
      setBusy(false);
    }
  }, [listPageAnim]);

  const spawnFlowers = useCallback((x: number, y: number) => {
    const count = 10 + Math.floor(Math.random() * 5); // 10-14 flowers
    const newFlowers: FlowerParticle[] = [];
    for (let i = 0; i < count; i++) {
      newFlowers.push({
        id: flowerIdRef.current++,
        emoji: FLOWER_EMOJIS[Math.floor(Math.random() * FLOWER_EMOJIS.length)],
        originX: x,
        originY: y,
        angle: (i / count) * 2 * Math.PI + (Math.random() - 0.5) * 0.5,
        distance: 120 + Math.random() * 160,
        size: 20 + Math.random() * 16,
        duration: 600 + Math.random() * 300,
        delay: Math.random() * 40,
        spin: (Math.random() - 0.5) * 360,
      });
    }
    setFlowers(prev => [...prev, ...newFlowers]);
    // Clean up after all animations finish
    const maxDuration = Math.max(...newFlowers.map(f => f.duration + f.delay));
    setTimeout(() => {
      setFlowers(prev => prev.filter(f => !newFlowers.some(nf => nf.id === f.id)));
    }, maxDuration + 100);
  }, []);

  const handleIllustrationTap = useCallback((event: GestureResponderEvent) => {
    const { locationX, locationY } = event.nativeEvent;
    spawnFlowers(locationX, locationY);
    tapCountRef.current += 1;
    if (tapTimerRef.current) clearTimeout(tapTimerRef.current);
    if (tapCountRef.current >= 3) {
      tapCountRef.current = 0;
      openList();
      return;
    }
    tapTimerRef.current = setTimeout(() => {
      tapCountRef.current = 0;
    }, 500);
  }, [openList, spawnFlowers]);

  const downloadAll = async () => {
    setDownloadAllActive(true);
    setDownloadPaused(false);
    setDownloadSpeed(null);
    downloadPauseRef.current = false;
    setError(null);
    const startCount = Object.keys(library).length;
    downloadTimingRef.current = { startTime: Date.now(), startCount };
    try {
      const result = await downloadAllArticles(
        catalog,
        updated => {
          setLibrary(updated);
          // Compute download speed and ETA
          const now = Date.now();
          const elapsed = (now - downloadTimingRef.current.startTime) / 1000;
          const done = Object.keys(updated).length - downloadTimingRef.current.startCount;
          if (elapsed > 2 && done > 0) {
            const rate = done / elapsed;
            const remaining = totalCatalog - Object.keys(updated).length;
            setDownloadSpeed(formatSpeedEta(rate, remaining));
          }
          // Periodically refresh embed status during download
          getEmbedStatus().then(status => setEmbedProgress(status)).catch(() => {});
        },
        () => downloadPauseRef.current,
      );
      if (result === 'paused') {
        setDownloadPaused(true);
      }
      setDownloadSpeed(null);
      // Refresh embed status so the embed button appears for newly downloaded articles
      const status = await getEmbedStatus();
      setEmbedProgress(status);
      refreshStorageStats();
    } catch (reason) {
      setError(`Téléchargement interrompu : ${String(reason)}. Réessayez pour reprendre.`);
    } finally {
      setDownloadAllActive(false);
      downloadPauseRef.current = false;
      setDownloadSpeed(null);
      refreshStorageStats();
    }
  };

  const toggleDownloadPause = () => {
    if (downloadAllActive) {
      // Currently downloading → pause
      downloadPauseRef.current = true;
    } else if (downloadPaused) {
      // Currently paused → resume
      setDownloadPaused(false);
      downloadAll();
    } else {
      // Not started → start
      downloadAll();
    }
  };

  const runEmbed = async () => {
    setEmbedding(true);
    setEmbedPaused(false);
    setEmbedSpeed(null);
    setError(null);
    embedTimingRef.current = { startTime: Date.now(), startCount: embedEmbedded };
    try {
      await embedDownloadedArticles(progress => {
        setEmbedProgress(progress);
        if (progress.status === 'paused') {
          setEmbedPaused(true);
        }
        if (progress.status === 'error' && progress.error) {
          setError(`Encodage interrompu : ${progress.error}`);
        }
        // Compute embedding speed and ETA
        if (progress.status === 'embedding') {
          const now = Date.now();
          const elapsed = (now - embedTimingRef.current.startTime) / 1000;
          const done = progress.articlesEmbedded - embedTimingRef.current.startCount;
          if (elapsed > 2 && done > 0) {
            const rate = done / elapsed;
            setEmbedSpeed(formatSpeedEta(rate, progress.articlesPending));
          }
        }
      });
    } catch (reason) {
      setError(`Encodage interrompu : ${String(reason)}. Réessayez pour reprendre.`);
    } finally {
      setEmbedding(false);
      setEmbedSpeed(null);
      const status = await getEmbedStatus();
      setEmbedProgress(status);
      refreshStorageStats();
    }
  };

  const toggleEmbedPause = () => {
    if (embedding) {
      requestEmbedPause();
    } else if (embedPaused) {
      setEmbedPaused(false);
      runEmbed();
    } else {
      runEmbed();
    }
  };

  const confirmClearEmbeddings = () => {
    Alert.alert(
      'Effacer les embeddings ?',
      'Les vecteurs de recherche seront supprimés. Les articles téléchargés seront conservés. Vous pourrez relancer l’encodage depuis les paramètres.',
      [
        { text: 'Annuler', style: 'cancel' },
        {
          text: 'Effacer',
          style: 'destructive',
          onPress: async () => {
            setClearingEmbeddings(true);
            try {
              await clearAllEmbeddings();
              const status = await getEmbedStatus();
              setEmbedProgress(status);
              refreshStorageStats();
            } catch (reason) {
              setError(`Impossible d’effacer les embeddings : ${String(reason)}`);
            } finally {
              setClearingEmbeddings(false);
            }
          },
        },
      ],
      { cancelable: true },
    );
  };

  const deleteArticles = async () => {
    setDeleting(true);
    setError(null);
    try {
      await deleteDownloadedArticles(() => setLibrary({}));
      setCleanupPending(false);
      refreshStorageStats();
    } catch (reason) {
      setCleanupPending(true);
      setError(`Suppression interrompue : ${String(reason)}. Réessayez pour terminer.`);
    } finally {
      setDeleting(false);
    }
  };

  const confirmDelete = () => {
    Alert.alert(
      'Supprimer les articles téléchargés ?',
      'Les textes et les photos seront supprimés de cet appareil. Les favoris et la recherche seront conservés.',
      [
        { text: 'Annuler', style: 'cancel' },
        {
          text: 'Supprimer',
          style: 'destructive',
          onPress: deleteArticles,
        },
      ],
      { cancelable: true },
    );
  };

  const toggleFavorite = async (plant: IndexedPlantArticle) => {
    const updated = favorites.includes(plant.id)
      ? favorites.filter(id => id !== plant.id)
      : [...favorites, plant.id];
    try {
      await saveFavorites(updated);
      setFavorites(updated);
    } catch (reason) {
      setError(`Impossible d’enregistrer les favoris : ${String(reason)}`);
    }
  };

  const changeTheme = async (value: ThemePreference) => {
    if (!themeReady || themeSaveInProgress.current || (value === theme && !themeError)) return;
    themeSaveInProgress.current = true;
    setThemeSaving(true);
    setThemeError(null);
    try {
      await saveThemePreference(value);
      setTheme(value);
    } catch (reason) {
      setThemeError(`Impossible d’enregistrer le thème : ${String(reason)}`);
    } finally {
      themeSaveInProgress.current = false;
      setThemeSaving(false);
    }
  };

  const openExternal = async (url: string) => {
    try {
      await Linking.openURL(url);
    } catch (reason) {
      Alert.alert('Impossible d’ouvrir ce lien', String(reason));
    }
  };

  const showCredits = (plant: IndexedPlantArticle) => {
    const photo = library[plant.id]?.photo;
    if (!photo) return;
    Alert.alert('Crédits de la photo', `${photo.title}\n${photo.author} — ${photo.license}`, [
      { text: 'Source', onPress: () => openExternal(photo.sourceUrl) },
      ...(photo.licenseUrl ? [{ text: 'Licence', onPress: () => openExternal(photo.licenseUrl!) }] : []),
      { text: 'Fermer', style: 'cancel' },
    ], { cancelable: true });
  };

  const openArticle = (plant: IndexedPlantArticle, tapX?: number, origin: 'list' | 'results' = 'list') => {
    if (!library[plant.id]) {
      if (tooltipTimer.current) clearTimeout(tooltipTimer.current);
      setTooltipPlant(plant.id);
      tooltipTimer.current = setTimeout(() => setTooltipPlant(null), 3000);
      return;
    }
    setTooltipPlant(null);
    setSelectedPlant(plant);
    setError(null);
    setArticleOrigin(origin);
    setPanel('article');
    articlePageTurn.setValue(1); // Article fully visible, no open animation
  };

  const closePanel = () => {
    if (panel === 'article') {
      // Instant return to origin — no animation
      setPanel(articleOrigin === 'list' ? 'list' : 'results');
      setSelectedPlant(null);
      setError(null);
      setTooltipPlant(null);
      articlePageTurn.setValue(0);
      return;
    }
    // Close list → slide down and return to main
    Animated.timing(listPageAnim, {
      toValue: 0,
      duration: 250,
      easing: Easing.bezier(0.4, 0, 0.2, 1),
      useNativeDriver: true,
    }).start(() => {
      setPanel(null);
      setError(null);
      setTooltipPlant(null);
    });
  };

  // Android hardware back button — navigate the panel hierarchy
  useEffect(() => {
    const subscription = BackHandler.addEventListener('hardwareBackPress', () => {
      if (photoPlant) {
        setPhotoPlant(null);
        return true;
      }
      if (panel === 'article' || panel === 'list' || panel === 'results') {
        closePanel();
        return true;
      }
      if (showingSettings) {
        setShowingSettings(false);
        return true;
      }
      return false; // Let the system handle it (exit app)
    });
    return () => subscription.remove();
  }, [photoPlant, panel, showingSettings, closePanel]);

  // Swipe right-to-left to turn the page and reveal settings
  const pageTurnPanResponder = useRef(
    PanResponder.create({
      onStartShouldSetPanResponder: () => false,
      onMoveShouldSetPanResponderCapture: (_, gesture) =>
        Math.abs(gesture.dx) > 20 && Math.abs(gesture.dx) > Math.abs(gesture.dy) * 2,
      onPanResponderGrant: (evt) => {
        setTurnDirection('forward');
        // Hinge on the opposite side of where the touch starts
        setPivotSide(evt.nativeEvent.pageX > screenWidth / 2 ? 'left' : 'right');
        pageTurnStartX.current = evt.nativeEvent.pageX;
        pageTurn.stopAnimation();
      },
      onPanResponderMove: (_, gesture) => {
        // Respond to horizontal swipes in either direction
        const progress = Math.min(1, Math.abs(gesture.dx) / (screenWidth * 0.6));
        pageTurnProgress.current = progress;
        pageTurn.setValue(progress);
      },
      onPanResponderRelease: () => {
        // Past 45° (progress 0.5) → complete the turn, otherwise animate back
        if (pageTurnProgress.current >= 0.5) {
          // Complete the page turn → reveal settings page
          Animated.timing(pageTurn, {
            toValue: 1,
            duration: 350,
            easing: Easing.bezier(0.4, 0, 0.2, 1),
            useNativeDriver: true,
          }).start(() => {
            setShowingSettings(true);
          });
        } else {
          // Snap back
          Animated.spring(pageTurn, {
            toValue: 0,
            useNativeDriver: true,
            friction: 8,
          }).start();
        }
      },
    })
  ).current;

  // Swipe on settings to turn back to main page — either direction
  const settingsBackPanResponder = useRef(
    PanResponder.create({
      onStartShouldSetPanResponder: () => false,
      // Use capture phase so parent claims horizontal swipes before ScrollView
      onMoveShouldSetPanResponderCapture: (_, gesture) =>
        Math.abs(gesture.dx) > 20 && Math.abs(gesture.dx) > Math.abs(gesture.dy) * 2,
      onPanResponderGrant: (evt) => {
        setTurnDirection('reverse');
        // Hinge on the opposite side of where the touch starts
        setPivotSide(evt.nativeEvent.pageX > screenWidth / 2 ? 'left' : 'right');
        pageTurn.stopAnimation();
      },
      onPanResponderMove: (_, gesture) => {
        // Respond to horizontal swipes in either direction — pageTurn goes 1→0
        const turned = Math.min(1, Math.abs(gesture.dx) / (screenWidth * 0.6));
        pageTurnProgress.current = turned;
        pageTurn.setValue(Math.max(0, 1 - turned));
      },
      onPanResponderRelease: () => {
        // Past 45° (turned 0.5) → complete the turn, otherwise animate back
        if (pageTurnProgress.current >= 0.5) {
          // Complete the reverse turn → back to main
          Animated.timing(pageTurn, {
            toValue: 0,
            duration: 350,
            easing: Easing.bezier(0.4, 0, 0.2, 1),
            useNativeDriver: true,
          }).start(() => {
            setShowingSettings(false);
          });
        } else {
          // Snap back to settings
          Animated.spring(pageTurn, {
            toValue: 1,
            useNativeDriver: true,
            friction: 8,
          }).start();
        }
      },
    })
  ).current;

  const selectedArticle = selectedPlant ? library[selectedPlant.id] : undefined;
  const listed = useMemo(() => {
    if (panel === 'list') {
      const filtered = listFilter === 'downloaded'
        ? plants.filter(plant => Boolean(library[plant.id]))
        : listFilter === 'favorites'
          ? plants.filter(plant => favorites.includes(plant.id))
          : plants;
      return ascending ? filtered : [...filtered].reverse();
    }
    return results;
  }, [ascending, listFilter, favorites, library, panel, plants, results]);

  // Navigate to adjacent plant with book-page animation (triggered by ArticleCard reaching page boundaries)
  const navigateToPlant = useCallback((direction: 'next' | 'prev') => {
    if (!selectedPlant) return;
    const currentIndex = listed.findIndex(p => p.id === selectedPlant.id);
    if (currentIndex < 0) return;
    const newIndex = direction === 'next' ? currentIndex + 1 : currentIndex - 1;
    if (newIndex < 0 || newIndex >= listed.length) return;

    const newPlant = listed[newIndex];
    if (!library[newPlant.id]) return;

    const pivot = direction === 'next' ? 'left' : 'right';
    setArticlePivotSide(pivot);
    transitionPlantRef.current = newPlant;
    setTransitionPlant(newPlant);
    articlePageTurn.setValue(1);
    Animated.timing(articlePageTurn, {
      toValue: 0,
      duration: 350,
      easing: Easing.bezier(0.4, 0, 0.2, 1),
      useNativeDriver: true,
    }).start(() => {
      setSelectedPlant(newPlant);
      transitionPlantRef.current = null;
      setTransitionPlant(null);
      articlePageTurn.setValue(1);
    });
  }, [selectedPlant, listed, library, articlePageTurn]);

  const panelTitle = panel === 'list' ? 'Toutes les plantes' : 'Meilleurs résultats';
  // Full library download stats
  const totalCatalog = catalog.length;
  const totalDownloaded = Object.keys(library).length;
  const allCatalogDownloaded = totalCatalog > 0 && totalDownloaded >= totalCatalog;
  const deleteDisabled = !initialized || downloadAllActive || deleting || Object.keys(library).length === 0;

  return (
    <SafeAreaView style={styles.safeArea}>
      <StatusBar barStyle={isDark ? 'light-content' : 'dark-content'} />
      {/* Settings page — static during forward, animated during reverse */}
      <Animated.View
        style={[
          StyleSheet.absoluteFill,
          styles.settingsPage,
          {
            backgroundColor: colors.background,
            top: insets.top,
            bottom: insets.bottom,
            zIndex: turnDirection === 'reverse' ? 2 : 0,
          },
          {
            transformOrigin: pivotSide === 'left' ? 'left center' : 'right center',
            transform: [
              { perspective: 1200 },
              {
                rotateY: pageTurn.interpolate({
                  inputRange: [0, 1],
                  outputRange: turnDirection === 'reverse'
                    ? (pivotSide === 'left' ? ['-90deg', '0deg'] : ['90deg', '0deg'])
                    : ['0deg', '0deg'],
                }),
              },
            ],
            opacity: pageTurn.interpolate({
              inputRange: [0, 0.15, 1],
              outputRange: turnDirection === 'reverse' ? [0, 1, 1] : [1, 1, 1],
            }),
            overflow: 'hidden',
            backfaceVisibility: 'hidden',
          },
        ]}
        pointerEvents={showingSettings ? 'auto' : 'none'}
        {...settingsBackPanResponder.panHandlers}
      >
        {/* Paper texture background */}
        <Image
          source={isDark ? require('../../assets/bg_paper_dark.png') : require('../../assets/bg_paper_light.png')}
          style={StyleSheet.absoluteFill}
          resizeMode="stretch"
          pointerEvents="none"
        />
        <View style={styles.settingsPageHeader}>
          <Text style={styles.settingsPageTitle}>Paramètres</Text>
        </View>
        {(initializationError || error) && <Text style={styles.error}>{initializationError || error}</Text>}
        <ScrollView contentContainerStyle={styles.messageBox}>
          {/* === Download Section === */}
          <View style={styles.themeSection}>
            <Text style={styles.settingsHeading}>Téléchargement</Text>
            <Text style={styles.messageText}>
              Téléchargez tous les articles pour pouvoir les consulter localement hors ligne.
            </Text>
            <Text style={styles.messageText}>
              {initialized
                ? `${totalDownloaded} / ${totalCatalog} articles téléchargés`
                : initializationError ? 'Bibliothèque indisponible.' : 'Chargement...'}
            </Text>
            {totalDownloaded > 0 && (
              <Text style={styles.messageText}>
                Stockage : {formatBytes(articlesBytes + photosBytes)}
                {photosBytes > 0 ? ` (dont ${formatBytes(photosBytes)} de photos)` : ''}
              </Text>
            )}
            {downloadSpeed && (
              <Text style={styles.speedText}>{downloadSpeed}</Text>
            )}
            {initialized && (
              <View style={styles.settingsActions}>
                {!allCatalogDownloaded && (
                  <Pressable
                    accessibilityRole="button"
                    accessibilityLabel={downloadAllActive ? 'Mettre en pause le téléchargement' : downloadPaused ? 'Reprendre le téléchargement' : 'Télécharger tous les articles'}
                    disabled={!initialized || deleting || embedding}
                    onPress={toggleDownloadPause}
                    style={[styles.button, styles.settingsButton, (!initialized || deleting || embedding) && styles.disabled]}>
                    <Text style={styles.buttonText} numberOfLines={1} adjustsFontSizeToFit>
                      {downloadAllActive
                        ? 'Pause'
                        : downloadPaused
                          ? 'Reprendre'
                          : totalDownloaded > 0
                            ? 'Reprendre'
                            : 'Tout télécharger'}
                    </Text>
                  </Pressable>
                )}
                <Pressable
                  accessibilityRole="button"
                  accessibilityLabel="Supprimer les articles téléchargés"
                  accessibilityState={{ disabled: deleteDisabled }}
                  disabled={deleteDisabled}
                  onPress={confirmDelete}
                  style={[styles.deleteIconButton, deleteDisabled && styles.disabled]}>
                  <Text style={styles.deleteIcon}>🗑</Text>
                </Pressable>
              </View>
            )}
          </View>

          {/* === Embed Section === */}
          <View style={styles.themeSection}>
            <Text style={styles.settingsHeading}>Embeddings</Text>
            <Text style={styles.messageText}>
              Encodez tous les articles pour pouvoir effectuer des recherches locales hors ligne.
            </Text>
            <Text style={styles.messageText}>
              {embedEmbedded} articles encodés
              {embedPending > 0 ? ` — ${embedPending} en attente` : ''}
            </Text>
            {hasEmbeddings && (
              <Text style={styles.messageText}>
                Stockage : {formatBytes(embeddingsBytes)}
              </Text>
            )}
            {embedSpeed && (
              <Text style={styles.speedText}>{embedSpeed}</Text>
            )}
            {(embedPending > 0 || hasEmbeddings || totalDownloaded > 0) && (
              <View style={styles.settingsActions}>
                <Pressable
                  accessibilityRole="button"
                  accessibilityLabel={embedding ? 'Mettre en pause l’encodage' : embedPaused ? 'Reprendre l’encodage' : 'Encoder les articles pour la recherche'}
                  disabled={clearingEmbeddings || totalDownloaded === 0 || downloadAllActive || embedPending === 0}
                  onPress={toggleEmbedPause}
                  style={[styles.button, styles.settingsButton, (clearingEmbeddings || totalDownloaded === 0 || downloadAllActive || embedPending === 0) && styles.disabled]}>
                  <Text style={styles.buttonText} numberOfLines={1} adjustsFontSizeToFit>
                    {embedding
                      ? 'Pause'
                      : embedPaused
                        ? 'Reprendre'
                        : 'Encoder'}
                  </Text>
                </Pressable>
                {hasEmbeddings && (
                  <Pressable
                    accessibilityRole="button"
                    accessibilityLabel="Effacer tous les embeddings"
                    accessibilityState={{ disabled: clearingEmbeddings || embedding }}
                    disabled={clearingEmbeddings || embedding}
                    onPress={confirmClearEmbeddings}
                    style={[styles.deleteIconButton, (clearingEmbeddings || embedding) && styles.disabled]}>
                    <Text style={styles.deleteIcon}>🗑</Text>
                  </Pressable>
                )}
              </View>
            )}
            {embedPending === 0 && totalDownloaded === 0 && (
              <Text style={styles.messageText}>
                Téléchargez des articles pour pouvoir les encoder.
              </Text>
            )}
          </View>

          {cleanupPending && <Pressable accessibilityRole="button" accessibilityLabel="Réessayer le nettoyage"
            disabled={deleting} onPress={deleteArticles}>
            <Text style={styles.link}>Réessayer le nettoyage des photos</Text>
          </Pressable>}

          {/* === Theme === */}
          <View style={styles.themeSection}>
            <Text style={styles.settingsHeading}>Thème</Text>
            {themeError && <Text accessibilityLiveRegion="polite" style={styles.error}>{themeError}</Text>}
            <View accessibilityRole="radiogroup" style={styles.themeChoices}>
              {themeChoices.map(choice => (
                <Pressable key={choice.value} accessibilityRole="radio"
                  accessibilityLabel={`Thème ${choice.label.toLowerCase()}`}
                  accessibilityState={{ checked: theme === choice.value, disabled: !themeReady || themeSaving }}
                  disabled={!themeReady || themeSaving} onPress={() => changeTheme(choice.value)}
                  style={[styles.themeChoice, theme === choice.value && styles.themeChoiceSelected,
                    (!themeReady || themeSaving) && styles.disabled]}>
                  <Text style={[styles.themeChoiceText, theme === choice.value && styles.themeChoiceTextSelected]}
                    numberOfLines={1} adjustsFontSizeToFit>{choice.label}</Text>
                </Pressable>
              ))}
            </View>
          </View>
        </ScrollView>
      </Animated.View>
      <KeyboardAvoidingView
        behavior={Platform.OS === 'ios' ? 'padding' : 'height'}
        style={[styles.flex, { zIndex: turnDirection === 'forward' ? 1 : 0 }]}
        pointerEvents="box-none"
      >
        <Animated.View
          style={[
            styles.flex,
            { zIndex: 1, backgroundColor: colors.background },
            {
              transformOrigin: pivotSide === 'left' ? 'left center' : 'right center',
              transform: [
                { perspective: 1200 },
                {
                  rotateY: pageTurn.interpolate({
                    inputRange: [0, 1],
                    outputRange: turnDirection === 'forward'
                      ? (pivotSide === 'left' ? ['0deg', '-90deg'] : ['0deg', '90deg'])
                      : ['0deg', '0deg'],
                  }),
                },
              ],
              opacity: pageTurn.interpolate({
                inputRange: [0, 0.85, 1],
                outputRange: turnDirection === 'forward' ? [1, 1, 0] : [1, 1, 1],
              }),
              overflow: 'hidden',
              backfaceVisibility: 'hidden',
            },
          ]}
          pointerEvents={showingSettings ? 'none' : 'auto'}
          {...pageTurnPanResponder.panHandlers}
        >
        {/* Paper texture background */}
        <Image
          source={isDark ? require('../../assets/bg_paper_dark.png') : require('../../assets/bg_paper_light.png')}
          style={StyleSheet.absoluteFill}
          resizeMode="stretch"
          pointerEvents="none"
        />
        <View style={styles.content}>
          <View style={styles.illustrationFrame}>
            {/* Centered frame container — computed size preserving aspect ratio */}
            <View style={{ width: frameWidth, height: frameHeight }}>
              {/* Art Nouveau unified frame — fills container */}
              <View style={StyleSheet.absoluteFill} pointerEvents="none">
                <FrameSvg width="100%" height="100%" />
              </View>
              {/* Visual content — illustration + title inside the frame */}
              <View style={StyleSheet.absoluteFill} pointerEvents="none">
                <View style={styles.illustrationContent}>
                  <PlantSvg accessibilityLabel="Illustration botanique" width={140} height={210} />
                  <Text style={styles.appTitle}>PlantBook</Text>
                </View>
              </View>
            </View>
            {/* Touch capture — above visuals, below menu button */}
            <Pressable style={StyleSheet.absoluteFill} onPress={handleIllustrationTap} />
            {/* Flowers — top visual layer */}
            {flowers.map(flower => (
              <FlowerView key={flower.id} particle={flower} />
            ))}
          </View>
          {(initializationError || (error && panel === null)) && <Text style={styles.error}>{initializationError || error}</Text>}
          {themeError && panel === null && <Text accessibilityLiveRegion="polite" style={styles.error}>{themeError}</Text>}
          <View style={[styles.searchBox, !hasEmbeddings && styles.disabled]}>
            <Pressable
              style={styles.flex}
              disabled={hasEmbeddings}
              onPress={() => {
                setError('La recherche nécessite des articles téléchargés et encodés. Téléchargez des articles puis lancez l’encodage dans les paramètres.');
              }}>
              <TextInput accessibilityLabel="Rechercher des plantes" autoCapitalize="none"
                editable={hasEmbeddings}
                onChangeText={setQuery} onSubmitEditing={runSearch}
                placeholder={hasEmbeddings ? 'Rechercher des plantes...' : 'Téléchargez et encodez des articles pour rechercher...'}
                keyboardAppearance={isDark ? 'dark' : 'light'} placeholderTextColor={colors.placeholder}
                selectionColor={colors.accent} returnKeyType="search" style={styles.searchInput} value={query} />
            </Pressable>
            <Pressable accessibilityLabel="Rechercher" accessibilityRole="button"
              disabled={busy}
              onPress={runSearch} style={[styles.button, styles.searchButton, (!hasEmbeddings || busy) && styles.disabled]}>
              <View style={styles.searchIcon}>
                <View style={styles.searchLens} />
                <View style={styles.searchHandle} />
              </View>
            </Pressable>
          </View>
        </View>
        </Animated.View>
      </KeyboardAvoidingView>

      {/* Full-page plant list — slides up from bottom */}
      {(panel === 'list' || (panel === 'article' && articleOrigin === 'list')) && (
        <Animated.View
          style={[
            StyleSheet.absoluteFill,
            {
              backgroundColor: colors.background,
              top: insets.top,
              bottom: insets.bottom,
              zIndex: 20,
              transform: [{
                translateY: listPageAnim.interpolate({
                  inputRange: [0, 1],
                  outputRange: [screenHeight, 0],
                }),
              }],
            },
          ]}
        >
          <View style={styles.settingsPageHeader}>
            <Text style={styles.settingsPageTitle}>Toutes les plantes</Text>
            <Pressable
              accessibilityRole="button"
              accessibilityLabel="Fermer la liste"
              onPress={closePanel}
              style={styles.listCloseButton}
            >
              <Text style={styles.listCloseText}>✕</Text>
            </Pressable>
          </View>
          {(initializationError || error) && <Text style={styles.error}>{initializationError || error}</Text>}
          {busy || (!initialized && !initializationError) ? (
            <View style={styles.messageBoxCentered}><ActivityIndicator color={colors.accent} /></View>
          ) : (
            <>
              <View style={styles.listControls}>
                <Pressable accessibilityRole="button" accessibilityLabel="Trier les plantes"
                  accessibilityHint={ascending ? 'Ordre croissant. Appuyer pour trier en ordre décroissant.' : 'Ordre décroissant. Appuyer pour trier en ordre croissant.'}
                  onPress={() => {
                    LayoutAnimation.configureNext(LayoutAnimation.Presets.easeInEaseOut);
                    setAscending(value => !value);
                    setTooltipPlant(null);
                    listRef.current?.scrollToOffset({ offset: 0, animated: false });
                  }} style={styles.listControl}>
                  <Text style={styles.listControlText}>{ascending ? 'A → Z' : 'Z → A'}</Text>
                </Pressable>
                <Pressable accessibilityRole="button" accessibilityLabel="Filtrer les plantes"
                  accessibilityHint={`Filtre actuel : ${listFilter === 'all' ? 'toutes' : listFilter === 'downloaded' ? 'téléchargées' : 'favoris'}. Appuyer pour changer.`}
                  onPress={() => {
                    LayoutAnimation.configureNext(LayoutAnimation.Presets.easeInEaseOut);
                    setListFilter(value =>
                      value === 'all' ? 'downloaded' : value === 'downloaded' ? 'favorites' : 'all'
                    );
                    setTooltipPlant(null);
                    listRef.current?.scrollToOffset({ offset: 0, animated: false });
                  }} style={styles.listControl}>
                  <Text style={styles.listControlText}>
                    {listFilter === 'all' ? 'Toutes' : listFilter === 'downloaded' ? 'Téléchargées' : '★ Favoris'}
                  </Text>
                </Pressable>
              </View>
              <FlatList
                ref={listRef}
                data={listed}
                extraData={tooltipPlant}
                keyExtractor={plant => plant.id}
                contentContainerStyle={styles.listPageList}
                ListHeaderComponent={
                  <Text style={styles.messageText}>
                    {`${catalog.filter(plant => Boolean(library[plant.id])).length} / ${catalog.length} plantes téléchargées`}
                  </Text>
                }
                ListEmptyComponent={<Text style={styles.messageText}>
                  {listFilter === 'downloaded'
                    ? 'Aucune plante téléchargée.'
                    : listFilter === 'favorites'
                      ? 'Aucun favori.'
                      : 'Aucune plante à afficher.'}
                </Text>}
                renderItem={({ item: plant }) => {
                  const photo = library[plant.id]?.photo;
                  const available = Boolean(library[plant.id]);
                  return (
                    <View>
                    <Pressable accessibilityRole="button" accessibilityLabel={`Ouvrir l’article ${plant.title}`}
                      accessibilityHint={!available ? 'Article non téléchargé. Appuyer pour plus d’informations.' : undefined}
                      onPress={(evt) => openArticle(plant, evt.nativeEvent.pageX, 'list')}
                      style={[styles.resultCard, !available && styles.unavailable]}>
                      {photo && (
                        <Pressable accessibilityRole="imagebutton" accessibilityLabel={`Photo de ${plant.title}`}
                          accessibilityHint="Appuyer pour agrandir, ou appuyer longuement pour voir les crédits."
                          onLongPress={() => showCredits(plant)} onPress={() => setPhotoPlant(plant)}>
                          <Image source={{ uri: photo.uri }} style={styles.resultImage} />
                        </Pressable>
                      )}
                      <View style={styles.flex}>
                        <Text style={styles.resultTitle}>{plant.title}</Text>
                        {plant.scientificName && plant.scientificName !== plant.title && <Text style={styles.scientificName}>{plant.scientificName}</Text>}
                        {!available && <Text style={styles.messageText}>Non téléchargé</Text>}
                      </View>
                    </Pressable>
                    {tooltipPlant === plant.id && (
                      <Text accessibilityLiveRegion="polite" style={styles.tooltip}>
                        Téléchargez cette plante pour accéder à sa description.
                      </Text>
                    )}
                    </View>
                  );
                }}
              />
            </>
          )}
        </Animated.View>
      )}

      {/* Article page — paginated book; swipe turns pages, boundaries navigate plants */}
      {panel === 'article' && selectedPlant && selectedArticle && (
        <>
          {/* Transition target — underneath, revealed as current page rotates away */}
          {transitionPlant && transitionArticle && (
            <Animated.View
              style={[
                StyleSheet.absoluteFill,
                {
                  backgroundColor: colors.background,
                  top: insets.top,
                  bottom: insets.bottom,
                  zIndex: 20,
                },
              ]}
            >
              <ArticleCard
                key={transitionPlant.id}
                plant={transitionPlant}
                article={transitionArticle}
                colors={colors}
                favorite={favorites.includes(transitionPlant.id)}
                error={null}
                onBack={closePanel}
                onFavorite={() => toggleFavorite(transitionPlant)}
                onOpenExternal={openExternal}
                onPhoto={() => setPhotoPlant(transitionPlant)}
                onPhotoCredits={() => showCredits(transitionPlant)}
              />
            </Animated.View>
          )}

          {/* Current article — on top, rotates away during plant navigation */}
          <Animated.View
            style={[
              StyleSheet.absoluteFill,
              {
                backgroundColor: colors.background,
                top: insets.top,
                bottom: insets.bottom,
                zIndex: 30,
                transform: [
                  { perspective: 1200 },
                  {
                    rotateY: articlePageTurn.interpolate({
                      inputRange: [0, 1],
                      outputRange: articlePivotSide === 'left' ? ['-90deg', '0deg'] : ['90deg', '0deg'],
                    }),
                  },
                ],
                transformOrigin: articlePivotSide === 'left' ? 'left center' : 'right center',
              },
            ]}
          >
            <ArticleCard
              key={selectedPlant.id}
              plant={selectedPlant}
              article={selectedArticle}
              colors={colors}
              favorite={favorites.includes(selectedPlant.id)}
              error={error}
              onBack={closePanel}
              onFavorite={() => toggleFavorite(selectedPlant)}
              onOpenExternal={openExternal}
              onPhoto={() => setPhotoPlant(selectedPlant)}
              onPhotoCredits={() => showCredits(selectedPlant)}
              onReachEnd={() => navigateToPlant('next')}
              onReachStart={() => navigateToPlant('prev')}
            />
          </Animated.View>
        </>
      )}

      {/* Search results — kept in Modal */}
      <Modal animationType="slide" onRequestClose={closePanel} transparent visible={panel === 'results'}>
        <View style={styles.modalBackdrop}>
          <Pressable accessibilityLabel="Fermer" onPress={closePanel} style={styles.backdropDismiss} />
          <Animated.View style={[styles.panel, { maxHeight: '80%' }]}>
            <View style={styles.panelHeader}>
              <Text style={styles.panelTitle} numberOfLines={1}>{panelTitle}</Text>
              <Pressable accessibilityRole="button" accessibilityLabel="Fermer"
                onPress={closePanel}><Text style={styles.link}> Fermer</Text></Pressable>
            </View>
            {(initializationError || error) && <Text style={styles.error}>{initializationError || error}</Text>}
            {busy || (!initialized && !initializationError) ? (
              <View style={styles.messageBoxCentered}><ActivityIndicator color={colors.accent} /></View>
            ) : (
              <FlatList
                ref={listRef}
                data={listed}
                extraData={tooltipPlant}
                keyExtractor={plant => plant.id}
                contentContainerStyle={styles.resultsList}
                ListEmptyComponent={<Text style={styles.messageText}>Aucun article à afficher.</Text>}
                renderItem={({ item: plant }) => {
                  const photo = library[plant.id]?.photo;
                  const available = Boolean(library[plant.id]);
                  return (
                    <View>
                    <Pressable accessibilityRole="button" accessibilityLabel={`Ouvrir l’article ${plant.title}`}
                      accessibilityHint={!available ? 'Article non téléchargé. Appuyer pour plus d’informations.' : undefined}
                      onPress={(evt) => openArticle(plant, evt.nativeEvent.pageX, 'results')}
                      style={[styles.resultCard, !available && styles.unavailable]}>
                      {photo && (
                        <Pressable accessibilityRole="imagebutton" accessibilityLabel={`Photo de ${plant.title}`}
                          accessibilityHint="Appuyer pour agrandir, ou appuyer longuement pour voir les crédits."
                          onLongPress={() => showCredits(plant)} onPress={() => setPhotoPlant(plant)}>
                          <Image source={{ uri: photo.uri }} style={styles.resultImage} />
                        </Pressable>
                      )}
                      <View style={styles.flex}>
                        <Text style={styles.resultTitle}>{plant.title}</Text>
                        {plant.scientificName && plant.scientificName !== plant.title && <Text style={styles.scientificName}>{plant.scientificName}</Text>}
                        {plant.similarity !== undefined && <Text style={styles.similarity}>Similarité : {Math.round(plant.similarity * 100)} %</Text>}
                        {!available && <Text style={styles.messageText}>Non téléchargé</Text>}
                      </View>
                    </Pressable>
                    {tooltipPlant === plant.id && (
                      <Text accessibilityLiveRegion="polite" style={styles.tooltip}>
                        Téléchargez cette plante pour accéder à sa description.
                      </Text>
                    )}
                    </View>
                  );
                }}
              />
            )}
          </Animated.View>
        </View>
      </Modal>
      <PhotoViewer plant={photoPlant} onClose={() => setPhotoPlant(null)} />
    </SafeAreaView>
  );
}

const lightColors = {
  background: '#f5f4ed', surface: '#fffefa', panel: '#f8f7f0', border: '#e3e5da',
  cardBorder: '#e9e9df', controlBorder: '#b8c5b7', accent: '#315d3d', onAccent: '#fffefa',
  title: '#1e3525', text: '#24352a', cardText: '#253b2b', muted: '#697469',
  placeholder: '#788276', danger: '#a32020',
};
const darkColors = {
  background: '#121b15', surface: '#202e24', panel: '#19261c', border: '#394b3c',
  cardBorder: '#394b3c', controlBorder: '#6f8c72', accent: '#a7d6a9', onAccent: '#142418',
  title: '#e3f0e2', text: '#e0eadf', cardText: '#e0eadf', muted: '#b7c8b7',
  placeholder: '#adbfad', danger: '#ffb4a9',
};

const createStyles = (colors: typeof lightColors) => StyleSheet.create({
  safeArea: { backgroundColor: colors.background, flex: 1 },
  flex: { flex: 1 },
  content: { flex: 1, paddingBottom: 20, paddingHorizontal: 8, paddingTop: 8 },
  appTitle: { color: colors.accent, fontFamily: Platform.OS === 'android' ? 'GlassAntiqua-Regular' : 'serif', fontSize: 44, letterSpacing: 1, paddingHorizontal: 16, paddingVertical: 4, textAlign: 'center' },
  button: { backgroundColor: colors.accent, borderRadius: 13, paddingHorizontal: 12, paddingVertical: 12 },
  buttonText: { color: colors.onAccent, fontSize: 13, fontWeight: '700' },
  disabled: { opacity: 0.6 },
  illustrationFrame: { alignItems: 'center', flex: 1, justifyContent: 'center', marginBottom: 20 },
  illustrationContent: { alignItems: 'center', flex: 1, justifyContent: 'center', paddingHorizontal: 30, paddingBottom: 40, paddingTop: 80, width: '100%' },
  menuButton: { alignItems: 'center', backgroundColor: colors.accent, borderRadius: 12, gap: 5, justifyContent: 'center', height: 48, right: 14, position: 'absolute', top: 14, width: 48 },
  menuLine: { backgroundColor: colors.onAccent, borderRadius: 1, height: 2, width: 22 },
  drawerBackdrop: { backgroundColor: 'rgba(20, 34, 24, 0.48)', flex: 1, flexDirection: 'row', justifyContent: 'flex-end' },
  drawer: { backgroundColor: colors.panel, borderBottomLeftRadius: 24, elevation: 8, maxWidth: 340, paddingHorizontal: 22, width: '78%' },
  drawerTitle: { color: colors.title, fontSize: 24, fontWeight: '700', marginBottom: 28 },
  drawerItem: { alignItems: 'center', borderRadius: 12, flexDirection: 'row', gap: 16, minHeight: 58, paddingHorizontal: 12 },
  drawerIcon: { color: colors.accent, fontSize: 25, textAlign: 'center', width: 32 },
  drawerText: { color: colors.cardText, fontSize: 16, fontWeight: '600' },
  searchBox: { alignItems: 'center', backgroundColor: colors.surface, borderColor: colors.border, borderRadius: 18, borderWidth: 1, flexDirection: 'row', minHeight: 64, padding: 6 },
  searchInput: { color: colors.text, flex: 1, fontSize: 16, minHeight: 50, paddingHorizontal: 14 },
  searchButton: { alignItems: 'center', height: 50, justifyContent: 'center', width: 50 },
  searchIcon: { height: 25, width: 25 },
  searchLens: { borderColor: colors.onAccent, borderRadius: 9, borderWidth: 2, height: 17, left: 1, position: 'absolute', top: 1, width: 17 },
  searchHandle: { backgroundColor: colors.onAccent, borderRadius: 1, height: 10, left: 18, position: 'absolute', top: 15, transform: [{ rotate: '-45deg' }], width: 2 },
  modalBackdrop: { backgroundColor: 'rgba(20, 34, 24, 0.48)', flex: 1, justifyContent: 'flex-end' },
  backdropDismiss: { ...StyleSheet.absoluteFill },
  panel: { backgroundColor: colors.panel, borderTopLeftRadius: 26, borderTopRightRadius: 26, paddingBottom: 28, paddingHorizontal: 22, paddingTop: 8 },
  settingsPage: { zIndex: 0 },
  settingsPageHeader: { alignItems: 'center', flexDirection: 'row', justifyContent: 'center', paddingHorizontal: 20, paddingBottom: 12, paddingTop: 16 },
  settingsPageTitle: { color: colors.title, fontSize: 22, fontWeight: '700' },
  listCloseButton: { padding: 8, position: 'absolute', right: 16 },
  listCloseText: { color: colors.muted, fontSize: 22, fontWeight: '600' },
  dragHandleArea: { alignItems: 'center', paddingBottom: 8, paddingTop: 4 },
  dragHandle: { backgroundColor: colors.controlBorder, borderRadius: 3, height: 5, width: 40 },
  panelHeader: { alignItems: 'center', flexDirection: 'row', justifyContent: 'space-between', marginBottom: 16 },
  panelTitle: { color: colors.title, flexShrink: 1, fontSize: 21, fontWeight: '600' },
  link: { color: colors.accent, fontSize: 14, fontWeight: '700', paddingVertical: 6 },
  resultsList: { gap: 10, paddingBottom: 12 },
  listPageList: { gap: 10, paddingBottom: 12, paddingHorizontal: 20 },
  listControls: { flexDirection: 'row', gap: 10, marginBottom: 14, paddingHorizontal: 20 },
  listControl: { alignItems: 'center', borderColor: colors.controlBorder, borderRadius: 10, borderWidth: 1, flex: 1, paddingHorizontal: 10, paddingVertical: 9 },
  listControlText: { color: colors.accent, fontSize: 14, fontWeight: '700' },
  resultCard: { alignItems: 'center', backgroundColor: colors.surface, borderColor: colors.cardBorder, borderRadius: 15, borderWidth: 1, flexDirection: 'row', gap: 14, padding: 15 },
  unavailable: { opacity: 0.55 },
  tooltip: { alignSelf: 'flex-start', backgroundColor: colors.accent, borderRadius: 9, color: colors.onAccent, fontSize: 13, marginTop: 4, padding: 10 },
  resultImage: { backgroundColor: colors.cardBorder, borderRadius: 10, height: 72, width: 72 },
  resultTitle: { color: colors.cardText, fontSize: 17, fontWeight: '600' },
  scientificName: { color: colors.muted, fontSize: 13, fontStyle: 'italic', marginTop: 3 },
  similarity: { color: colors.accent, fontSize: 12, fontWeight: '600', marginTop: 6 },
  messageBox: { alignItems: 'flex-start', gap: 14, padding: 24 },
  messageBoxCentered: { alignItems: 'center', gap: 14, padding: 24 },
  messageText: { alignSelf: 'stretch', color: colors.muted, fontSize: 14, lineHeight: 20, textAlign: 'left' },
  speedText: { alignSelf: 'stretch', color: colors.accent, fontSize: 13, fontWeight: '600', textAlign: 'left' },
  settingsActions: { alignItems: 'stretch', flexDirection: 'row', gap: 10, width: '100%' },
  settingsButton: { alignItems: 'center', flex: 1, justifyContent: 'center' },
  themeSection: { alignSelf: 'stretch', gap: 10, marginTop: 16 },
  settingsHeading: { alignSelf: 'stretch', color: colors.title, fontSize: 17, fontWeight: '700', textAlign: 'left' },
  themeChoices: { flexDirection: 'row', gap: 6 },
  themeChoice: { alignItems: 'center', borderColor: colors.controlBorder, borderRadius: 10, borderWidth: 1, flex: 1, justifyContent: 'center', minHeight: 44, paddingHorizontal: 4, paddingVertical: 8 },
  themeChoiceSelected: { backgroundColor: colors.accent, borderColor: colors.accent },
  themeChoiceText: { color: colors.accent, fontSize: 13, fontWeight: '700' },
  themeChoiceTextSelected: { color: colors.onAccent },
  deleteButton: { alignItems: 'center', borderColor: colors.danger, borderRadius: 13, borderWidth: 1, flexDirection: 'row', gap: 8, paddingHorizontal: 12, paddingVertical: 9 },
  deleteIconButton: { alignItems: 'center', borderColor: colors.danger, borderRadius: 13, borderWidth: 1, justifyContent: 'center', paddingHorizontal: 14, paddingVertical: 12 },
  deleteIcon: { color: colors.danger, fontSize: 22 },
  deleteText: { color: colors.danger, fontSize: 13, fontWeight: '700' },
  error: { color: colors.danger, fontSize: 14, marginBottom: 8 },
});

const lightStyles = createStyles(lightColors);
const darkStyles = createStyles(darkColors);

export default PlantBookScreen;
