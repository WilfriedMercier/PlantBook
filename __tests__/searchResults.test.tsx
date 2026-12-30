import React from 'react';
import AsyncStorage from '@react-native-async-storage/async-storage';
import { Alert, Animated, FlatList, StatusBar, StyleSheet, TextInput, useColorScheme } from 'react-native';
import ReactTestRenderer, { act } from 'react-test-renderer';
import { WebView } from 'react-native-webview';
import App from '../App';
import PlantBookScreen from '../src/ui/PlantBookScreen';
import { getPlantCatalog } from '../src/data/plantArticles';
import { listPlantArticles } from '../src/data/vectorStore';
import { deleteDownloadedArticles, loadCleanupPending, loadLibrary, loadFavorites, saveFavorites } from '../src/data/offlineLibrary';

jest.mock('react-native-safe-area-context', () => ({
  SafeAreaView: require('react-native').View,
  SafeAreaProvider: require('react-native').View,
  useSafeAreaInsets: () => ({ top: 24, bottom: 0, left: 0, right: 0 }),
}));
jest.mock('@react-native-async-storage/async-storage', () =>
  require('@react-native-async-storage/async-storage/jest/async-storage-mock'),
);
jest.mock('react-native-blob-util', () => ({ fs: { dirs: { DocumentDir: '/documents' } } }));
jest.mock('react-native-webview', () => ({ WebView: 'WebView' }));
jest.mock('../src/data/plantArticles', () => ({ getPlantCatalog: jest.fn() }));
jest.mock('../src/data/vectorStore', () => ({ listPlantArticles: jest.fn(), searchPlantArticles: jest.fn() }));
jest.mock('../src/data/offlineLibrary', () => ({
  loadLibrary: jest.fn(), loadFavorites: jest.fn(), loadCleanupPending: jest.fn(), saveFavorites: jest.fn(),
  downloadIndexedArticles: jest.fn(), deleteDownloadedArticles: jest.fn(),
}));

const plant = { id: '1', title: 'Plante', sourceUrl: 'https://fr.wikipedia.org/wiki/Plante', indexed: true };
const other = { id: '2', title: 'Autre', sourceUrl: 'https://fr.wikipedia.org/wiki/Autre', indexed: false };
const article = { text: 'Texte', revision: 42 };

beforeEach(async () => {
  jest.restoreAllMocks();
  await AsyncStorage.clear();
  jest.clearAllMocks();
  jest.mocked(useColorScheme).mockReturnValue('light');
  jest.mocked(getPlantCatalog).mockResolvedValue([plant, other]);
  jest.mocked(listPlantArticles).mockResolvedValue([other, plant]);
  jest.mocked(loadLibrary).mockResolvedValue({ '1': article });
  jest.mocked(loadCleanupPending).mockResolvedValue(false);
  jest.mocked(loadFavorites).mockResolvedValue([]);
  jest.mocked(saveFavorites).mockResolvedValue();
});

it('saves explicit themes across restarts and returns to the device theme in automatic mode', async () => {
  let renderer: ReactTestRenderer.ReactTestRenderer;
  await act(async () => { renderer = ReactTestRenderer.create(<App />); });
  await openMenuItem(renderer!, 'Paramètres');
  const choice = (label: string) => renderer!.root.findByProps({ accessibilityLabel: `Thème ${label}` });
  const statusBar = () => renderer!.root.findByType(StatusBar).props.barStyle;
  expect(choice('automatique').props.accessibilityState.checked).toBe(true);

  await act(async () => { await choice('sombre').props.onPress(); });
  expect(statusBar()).toBe('light-content');
  await act(async () => { renderer!.unmount(); });
  await act(async () => { renderer = ReactTestRenderer.create(<App />); });
  await openMenuItem(renderer!, 'Paramètres');
  expect(choice('sombre').props.accessibilityState.checked).toBe(true);
  expect(statusBar()).toBe('light-content');

  jest.mocked(useColorScheme).mockReturnValue('dark');
  await act(async () => { await choice('clair').props.onPress(); });
  expect(statusBar()).toBe('dark-content');
  await act(async () => { await choice('automatique').props.onPress(); });
  expect(statusBar()).toBe('light-content');
  jest.mocked(useColorScheme).mockReturnValue('light');
  await act(async () => { renderer!.update(<App />); });
  expect(statusBar()).toBe('dark-content');
  await act(async () => { renderer!.unmount(); });
});

it('reports a failed theme save without changing the selected theme', async () => {
  jest.spyOn(AsyncStorage, 'setItem').mockRejectedValueOnce(new Error('disk error'));
  let renderer: ReactTestRenderer.ReactTestRenderer;
  await act(async () => { renderer = ReactTestRenderer.create(<App />); });
  await openMenuItem(renderer!, 'Paramètres');
  await act(async () => { await renderer!.root.findByProps({ accessibilityLabel: 'Thème sombre' }).props.onPress(); });
  expect(renderer!.root.findByProps({ accessibilityLabel: 'Thème automatique' }).props.accessibilityState.checked).toBe(true);
  expect(renderer!.root.findAll(node => typeof node.props.children === 'string' &&
    node.props.children.includes('Impossible d’enregistrer le thème')).length).toBeGreaterThan(0);
  await act(async () => { renderer!.unmount(); });
});

it('reports an invalid saved theme and allows automatic mode to repair it', async () => {
  await AsyncStorage.setItem('@plantbook/theme-v1', 'invalid');
  let renderer: ReactTestRenderer.ReactTestRenderer;
  await act(async () => { renderer = ReactTestRenderer.create(<App />); });
  await openMenuItem(renderer!, 'Paramètres');
  expect(renderer!.root.findAll(node => typeof node.props.children === 'string' &&
    node.props.children.includes('Impossible de charger le thème')).length).toBeGreaterThan(0);
  await act(async () => { await renderer!.root.findByProps({ accessibilityLabel: 'Thème automatique' }).props.onPress(); });
  expect(await AsyncStorage.getItem('@plantbook/theme-v1')).toBe('automatic');
  await act(async () => { renderer!.unmount(); });
});

it('follows device theme changes without closing the current panel', async () => {
  let renderer: ReactTestRenderer.ReactTestRenderer;
  await act(async () => { renderer = ReactTestRenderer.create(<App />); });
  await openMenuItem(renderer!, 'Paramètres');
  const input = () => renderer!.root.findByType(TextInput);
  const lightColor = StyleSheet.flatten(input().props.style).color;
  expect(renderer!.root.findByType(StatusBar).props.barStyle).toBe('dark-content');
  expect(input().props.keyboardAppearance).toBe('light');

  jest.mocked(useColorScheme).mockReturnValue('dark');
  await act(async () => { renderer!.update(<App />); });
  expect(renderer!.root.findByType(StatusBar).props.barStyle).toBe('light-content');
  expect(input().props.keyboardAppearance).toBe('dark');
  expect(StyleSheet.flatten(input().props.style).color).not.toBe(lightColor);
  expect(renderer!.root.findByProps({ accessibilityLabel: 'Télécharger les articles' })).toBeDefined();
  await act(async () => { renderer!.unmount(); });
});

async function openMenuItem(renderer: ReactTestRenderer.ReactTestRenderer, label: string) {
  await act(async () => { renderer.root.findByProps({ accessibilityLabel: 'Ouvrir le menu' }).props.onPress(); });
  await act(async () => { renderer.root.findByProps({ accessibilityLabel: label }).props.onPress(); });
}

async function measureCard(renderer: ReactTestRenderer.ReactTestRenderer, height = 500) {
  await act(async () => {
    renderer.root.findByProps({ testID: 'article-card-gesture' }).props.onLayout({
      nativeEvent: { layout: { width: 320, height } },
    });
  });
  await act(async () => {
    renderer.root.findByProps({ testID: 'article-measure-header' }).props.onLayout({ nativeEvent: { layout: { height: 90 } } });
    renderer.root.findByProps({ testID: 'article-measure-credits' }).props.onLayout({ nativeEvent: { layout: { height: 80 } } });
    const measured = renderer.root.findAll(node => typeof node.props.testID === 'string' &&
      node.props.testID.startsWith('article-measure-block-') && typeof node.props.onTextLayout === 'function');
    for (const item of measured) {
      item.props.onLayout({ nativeEvent: { layout: { height: 24 } } });
      item.props.onTextLayout({ nativeEvent: { lines: [{ text: item.props.children }] } });
    }
    const labels = renderer.root.findAll(node => typeof node.props.testID === 'string' &&
      node.props.testID.startsWith('article-measure-label-') && typeof node.props.onTextLayout === 'function');
    for (const item of labels) {
      item.props.onLayout({ nativeEvent: { layout: { height: 24 } } });
      item.props.onTextLayout({ nativeEvent: { lines: [{ text: item.props.children }] } });
    }
  });
}

it('explains unavailable plants temporarily without opening them', async () => {
  jest.useFakeTimers();
  let renderer: ReactTestRenderer.ReactTestRenderer;
  await act(async () => { renderer = ReactTestRenderer.create(<PlantBookScreen />); });
  await openMenuItem(renderer!, 'Toutes les plantes');
  expect(renderer!.root.findAllByProps({ children: '1 / 2 plantes téléchargées' }).length).toBeGreaterThan(0);
  const unavailable = renderer!.root.findByProps({ accessibilityLabel: 'Ouvrir l’article Autre' });
  await act(async () => { unavailable.props.onPress(); });
  expect(renderer!.root.findAllByProps({ children: 'Téléchargez cette plante pour accéder à sa description.' }).length).toBeGreaterThan(0);
  expect(renderer!.root.findAllByProps({ accessibilityLabel: 'Ajouter aux favoris' })).toHaveLength(0);
  await act(async () => { jest.advanceTimersByTime(3000); });
  expect(renderer!.root.findAllByProps({ children: 'Téléchargez cette plante pour accéder à sa description.' })).toHaveLength(0);
  await act(async () => { renderer!.root.findByProps({ accessibilityLabel: 'Ouvrir l’article Plante' }).props.onPress(); });
  await measureCard(renderer!);
  await act(async () => { await renderer!.root.findByProps({ accessibilityLabel: 'Ajouter aux favoris' }).props.onPress(); });
  expect(saveFavorites).toHaveBeenCalledWith(['1']);
  await act(async () => { renderer!.unmount(); });
  jest.useRealTimers();
});

it('opens a plant card and navigates its sections without wrapping', async () => {
  jest.useFakeTimers();
  jest.mocked(listPlantArticles).mockResolvedValue([{ ...plant, scientificName: 'Planta testensis' }]);
  jest.mocked(loadLibrary).mockResolvedValue({
    '1': { ...article, text: 'Résumé de la plante.\n== Description ==\nDes fleurs.\n=== Habitat ===\nUne forêt.' },
  });
  let renderer: ReactTestRenderer.ReactTestRenderer;
  await act(async () => { renderer = ReactTestRenderer.create(<PlantBookScreen />); });
  await openMenuItem(renderer!, 'Toutes les plantes');
  await act(async () => { renderer!.root.findByProps({ accessibilityLabel: 'Ouvrir l’article Plante' }).props.onPress(); });
  await measureCard(renderer!, 310);
  const counter = () => renderer!.root.findAll(node => typeof node.props.accessibilityLabel === 'string' &&
    node.props.accessibilityLabel.startsWith('Carte '))[0];
  const textExists = (text: string) => renderer!.root.findByProps({ testID: 'article-visible-page' })
    .findAllByProps({ children: text }).length > 0;
  const turn = async (direction: 'next' | 'previous') => {
    await act(async () => { counter().props.onAccessibilityAction({ nativeEvent: { actionName: direction === 'next' ? 'increment' : 'decrement' } }); });
    await act(async () => { jest.advanceTimersByTime(600); });
  };
  expect(textExists('Résumé de la plante.')).toBe(true);
  expect(textExists('Planta testensis')).toBe(true);
  for (const text of ['Plante', 'Planta testensis', 'Résumé de la plante.', 'Description']) {
    expect(renderer!.root.findByProps({ testID: 'article-visible-page' })
      .findAllByProps({ children: text, selectable: true }).length).toBeGreaterThan(0);
  }
  expect(counter().props.accessibilityLabel).toBe('Carte 1 sur 2');
  await turn('previous');
  expect(counter().props.accessibilityLabel).toBe('Carte 1 sur 2');
  expect(renderer!.root.findByProps({ accessibilityLabel: 'Ajouter aux favoris' })).toBeDefined();
  expect(textExists('Description')).toBe(true);
  expect(textExists('Des fleurs.')).toBe(true);
  await turn('next');
  expect(textExists('Habitat')).toBe(true);
  expect(textExists('Résumé de la plante.')).toBe(false);
  expect(textExists('Licence CC BY-SA 4.0')).toBe(true);
  expect(counter().props.accessibilityLabel).toBe('Carte 2 sur 2');
  await turn('next');
  expect(counter().props.accessibilityLabel).toBe('Carte 2 sur 2');
  await turn('previous');
  expect(textExists('Description')).toBe(true);
  expect(textExists('Résumé de la plante.')).toBe(true);
  await act(async () => { counter().props.onAccessibilityAction({ nativeEvent: { actionName: 'escape' } }); });
  expect(renderer!.root.findByProps({ accessibilityLabel: 'Ouvrir l’article Plante' })).toBeDefined();
  await act(async () => { renderer!.unmount(); });
  jest.useRealTimers();
});

it('keeps a summary-only article on its single card without a photo', async () => {
  let renderer: ReactTestRenderer.ReactTestRenderer;
  await act(async () => { renderer = ReactTestRenderer.create(<PlantBookScreen />); });
  await openMenuItem(renderer!, 'Toutes les plantes');
  await act(async () => { renderer!.root.findByProps({ accessibilityLabel: 'Ouvrir l’article Plante' }).props.onPress(); });
  await measureCard(renderer!);
  const counter = renderer!.root.findByProps({ accessibilityLabel: 'Carte 1 sur 1' });
  await act(async () => { counter.props.onAccessibilityAction({ nativeEvent: { actionName: 'increment' } }); });
  expect(renderer!.root.findByProps({ accessibilityLabel: 'Carte 1 sur 1' })).toBeDefined();
  expect(renderer!.root.findAllByProps({ accessibilityLabel: 'Photo de Plante' })).toHaveLength(0);
  await act(async () => { renderer!.unmount(); });
});

it('tilts during a drag, springs back for a short drag and turns for a long drag', async () => {
  jest.useFakeTimers();
  jest.mocked(loadLibrary).mockResolvedValue({
    '1': { ...article, tables: [{ title: 'Classification', rows: [{ label: 'Règne', value: 'Plantae' }] }] },
  });
  let renderer: ReactTestRenderer.ReactTestRenderer;
  await act(async () => { renderer = ReactTestRenderer.create(<PlantBookScreen />); });
  await openMenuItem(renderer!, 'Toutes les plantes');
  await act(async () => { renderer!.root.findByProps({ accessibilityLabel: 'Ouvrir l’article Plante' }).props.onPress(); });
  await measureCard(renderer!, 250);
  const card = () => renderer!.root.findByProps({ testID: 'article-card-gesture' });
  const counter = () => renderer!.root.findAll(node => typeof node.props.accessibilityLabel === 'string' &&
    node.props.accessibilityLabel.startsWith('Carte '))[0].props.accessibilityLabel;
  const visibleFaces = () => renderer!.root.findAllByProps({ testID: 'article-visible-page' }).length;
  const restingFaces = visibleFaces();
  const gesture = (dx: number, dy: number, time: number, previousX = 0) => ({
    touchHistory: {
      numberActiveTouches: 1, indexOfSingleActiveTouch: 0, mostRecentTimeStamp: time,
      touchBank: [{ touchActive: true, currentTimeStamp: time, previousPageX: previousX, previousPageY: 0, currentPageX: dx, currentPageY: dy }],
    },
  });
  await act(async () => {
    card().props.onResponderGrant(gesture(0, 0, 1));
    card().props.onResponderMove(gesture(-30, 20, 150));
    jest.advanceTimersByTime(300);
  });
  expect(visibleFaces()).toBe(restingFaces * 2);
  await act(async () => { card().props.onResponderRelease(gesture(-30, 20, 151)); jest.advanceTimersByTime(2000); });
  expect(counter()).toMatch(/^Carte 1 sur /);
  await act(async () => {
    card().props.onResponderGrant(gesture(0, 0, 200));
    card().props.onResponderMove(gesture(-80, 0, 380));
  });
  const rotation = () => StyleSheet.flatten(renderer!.root.findAllByProps({ testID: 'article-front-face' })[0].props.style).transform;
  const radians = Math.abs(parseFloat(rotation()[3].rotateY.__getValue())) * Math.PI / 180;
  const projectedEdge = (160 * Math.cos(radians) + rotation()[1].translateX.__getValue()) /
    (1 - 160 * Math.sin(radians) / 1200);
  expect(projectedEdge).toBeCloseTo(80, 5);
  await act(async () => { card().props.onResponderMove(gesture(0, 0, 390, -80)); });
  expect(rotation()[3].rotateY).toBe('0deg');
  await act(async () => { card().props.onResponderMove(gesture(-160, 130, 400)); });
  expect(rotation()[3].rotateY.__getValue()).toBe('-90deg');
  const edge = StyleSheet.flatten(renderer!.root.findAllByProps({ testID: 'article-card-depth' })[0].props.style);
  const back = StyleSheet.flatten(renderer!.root.findAllByProps({ testID: 'article-back-face' })[0].props.style);
  expect(edge.transform[2].translateX.__getValue()).toBeGreaterThan(0);
  expect(edge.transform[2].translateX.__getValue()).toBeCloseTo(back.transform[2].translateX.__getValue());
  expect(edge.transform[3].translateY.__getValue()).toBeCloseTo(back.transform[3].translateY.__getValue());
  const cap = StyleSheet.flatten(renderer!.root.findAllByProps({ testID: 'article-card-edge' })[0].props.style);
  expect(cap.opacity.__getValue()).toBe(1);
  expect(cap.transform[4].translateX.__getValue() * 2).toBeCloseTo(edge.transform[2].translateX.__getValue());
  await act(async () => { card().props.onResponderMove(gesture(-320, 400, 450, -160)); });
  expect(rotation()[3].rotateY.__getValue()).toBe('-180deg');
  expect(rotation()[2].rotateX.__getValue()).toBe('-30deg');
  expect(cap.opacity.__getValue()).toBe(0);
  expect(edge.transform[3].translateY.__getValue()).toBeGreaterThan(0);
  await act(async () => { card().props.onResponderRelease(gesture(-320, 400, 451)); jest.advanceTimersByTime(2000); });
  expect(counter()).toMatch(/^Carte 2 sur /);
  expect(renderer!.root.findAllByProps({ children: 'Règne' }).length).toBeGreaterThan(0);
  expect(renderer!.root.findAllByProps({ children: 'Plantae' }).length).toBeGreaterThan(0);
  expect(renderer!.root.findAllByProps({ children: 'Règne', selectable: true }).length).toBeGreaterThan(0);
  expect(renderer!.root.findAllByProps({ children: 'Plantae', selectable: true }).length).toBeGreaterThan(0);
  await act(async () => {
    card().props.onResponderGrant(gesture(0, 0, 475));
    card().props.onResponderMove(gesture(-320, 0, 490));
  });
  expect(rotation()[3].rotateY.__getValue()).toBe('-45deg');
  await act(async () => { card().props.onResponderRelease(gesture(-320, 0, 491)); jest.advanceTimersByTime(2000); });
  expect(counter()).toMatch(/^Carte 2 sur /);
  await act(async () => {
    card().props.onResponderGrant(gesture(0, 0, 500));
    card().props.onResponderMove(gesture(320, -130, 700));
  });
  expect(rotation()[3].rotateY.__getValue()).toBe('180deg');
  expect(rotation()[2].rotateX.__getValue()).toBe('30deg');
  await act(async () => { card().props.onResponderRelease(gesture(320, -130, 701)); jest.advanceTimersByTime(2000); });
  expect(counter()).toMatch(/^Carte 1 sur /);
  await act(async () => {
    card().props.onResponderGrant(gesture(0, 0, 800));
    card().props.onResponderMove(gesture(320, 0, 1000));
  });
  expect(rotation()[3].rotateY.__getValue()).toBe('45deg');
  expect(visibleFaces()).toBe(restingFaces);
  await act(async () => { card().props.onResponderRelease(gesture(320, 0, 1001)); jest.advanceTimersByTime(2000); });
  expect(counter()).toMatch(/^Carte 1 sur /);
  await act(async () => {
    card().props.onResponderGrant(gesture(0, 0, 1100));
    card().props.onResponderMove(gesture(-5, 0, 1110));
    card().props.onResponderMove(gesture(-30, 0, 1120, -5));
    card().props.onResponderRelease(gesture(-30, 0, 1121));
  });
  await act(async () => { jest.advanceTimersByTime(2000); });
  expect(counter()).toMatch(/^Carte 2 sur /);
  await act(async () => { renderer!.unmount(); });
  jest.useRealTimers();
});

it('handles rapid swipes during turns and stops at the first card', async () => {
  jest.useFakeTimers();
  jest.mocked(loadLibrary).mockResolvedValue({
    '1': { ...article, text: Array.from({ length: 25 }, (_, i) => `Paragraphe ${i}`).join('\n') },
  });
  let renderer: ReactTestRenderer.ReactTestRenderer;
  await act(async () => { renderer = ReactTestRenderer.create(<PlantBookScreen />); });
  await openMenuItem(renderer!, 'Toutes les plantes');
  await act(async () => { renderer!.root.findByProps({ accessibilityLabel: 'Ouvrir l’article Plante' }).props.onPress(); });
  await measureCard(renderer!, 250);
  const card = () => renderer!.root.findByProps({ testID: 'article-card-gesture' });
  const counter = () => renderer!.root.findAll(node => typeof node.props.accessibilityLabel === 'string' &&
    node.props.accessibilityLabel.startsWith('Carte '))[0].props.accessibilityLabel;
  const event = (x: number, time: number) => ({
    touchHistory: {
      numberActiveTouches: 1, indexOfSingleActiveTouch: 0, mostRecentTimeStamp: time,
      touchBank: [{ touchActive: true, currentTimeStamp: time, previousPageX: 0, previousPageY: 0, currentPageX: x, currentPageY: 0 }],
    },
  });
  const swipe = async (x: number, time: number) => {
    await act(async () => {
      expect(card().props.onMoveShouldSetResponderCapture(event(x, time))).toBe(true);
      card().props.onResponderGrant(event(x, time));
      card().props.onResponderRelease(event(x, time + 1));
    });
  };
  await swipe(-50, 10);
  await swipe(-50, 20);
  await swipe(-50, 30);
  for (let i = 0; i < 3; i++) await act(async () => { jest.advanceTimersByTime(1500); });
  expect(counter()).toMatch(/^Carte 4 sur /);
  await swipe(50, 40);
  await swipe(50, 50);
  for (let i = 0; i < 2; i++) await act(async () => { jest.advanceTimersByTime(1500); });
  expect(counter()).toMatch(/^Carte 2 sur /);
  await swipe(50, 60);
  await swipe(50, 70);
  await swipe(50, 80);
  for (let i = 0; i < 3; i++) await act(async () => { jest.advanceTimersByTime(1500); });
  expect(counter()).toMatch(/^Carte 1 sur /);
  await act(async () => { renderer!.unmount(); });
  jest.useRealTimers();
});

it('immediately hands an active turn and spring-back to a new drag', async () => {
  jest.useFakeTimers();
  jest.mocked(loadLibrary).mockResolvedValue({
    '1': { ...article, text: Array.from({ length: 25 }, (_, i) => `Paragraphe ${i}`).join('\n') },
  });
  let renderer: ReactTestRenderer.ReactTestRenderer;
  await act(async () => { renderer = ReactTestRenderer.create(<PlantBookScreen />); });
  await openMenuItem(renderer!, 'Toutes les plantes');
  await act(async () => { renderer!.root.findByProps({ accessibilityLabel: 'Ouvrir l’article Plante' }).props.onPress(); });
  await measureCard(renderer!, 250);
  const card = () => renderer!.root.findByProps({ testID: 'article-card-gesture' });
  const counter = () => renderer!.root.findAll(node => typeof node.props.accessibilityLabel === 'string' &&
    node.props.accessibilityLabel.startsWith('Carte '))[0].props.accessibilityLabel;
  const rotation = () => StyleSheet.flatten(renderer!.root.findAllByProps({ testID: 'article-front-face' })[0].props.style)
    .transform[3].rotateY.__getValue();
  const event = (x: number, time: number) => ({
    touchHistory: {
      numberActiveTouches: 1, indexOfSingleActiveTouch: 0, mostRecentTimeStamp: time,
      touchBank: [{ touchActive: true, currentTimeStamp: time, previousPageX: 0, previousPageY: 0, currentPageX: x, currentPageY: 0 }],
    },
  });
  const startDrag = (x: number, time: number) => {
    expect(card().props.onMoveShouldSetResponderCapture(event(x, time))).toBe(true);
    card().props.onResponderGrant(event(x, time));
  };
  await act(async () => { startDrag(-50, 10); card().props.onResponderRelease(event(-50, 11)); });
  await act(async () => { startDrag(-60, 20); });
  expect(counter()).toMatch(/^Carte 2 sur /);
  expect(parseFloat(rotation())).toBeLessThan(-40);
  await act(async () => { card().props.onResponderRelease(event(-60, 21)); });
  await act(async () => { jest.advanceTimersByTime(1500); });
  expect(counter()).toMatch(/^Carte 3 sur /);
  await act(async () => { startDrag(-13, 30); jest.advanceTimersByTime(300); card().props.onResponderRelease(event(-13, 31)); });
  await act(async () => { startDrag(60, 40); });
  expect(counter()).toMatch(/^Carte 3 sur /);
  expect(parseFloat(rotation())).toBeGreaterThan(40);
  await act(async () => { card().props.onResponderRelease(event(60, 41)); });
  await act(async () => { jest.advanceTimersByTime(1500); });
  expect(counter()).toMatch(/^Carte 2 sur /);
  await act(async () => { renderer!.unmount(); });
  jest.useRealTimers();
});

it('settles interrupted and stalled card animations', async () => {
  jest.useFakeTimers();
  jest.mocked(loadLibrary).mockResolvedValue({
    '1': { ...article, text: Array.from({ length: 25 }, (_, i) => `Paragraphe ${i}`).join('\n') },
  });
  let renderer: ReactTestRenderer.ReactTestRenderer;
  await act(async () => { renderer = ReactTestRenderer.create(<PlantBookScreen />); });
  await openMenuItem(renderer!, 'Toutes les plantes');
  await act(async () => { renderer!.root.findByProps({ accessibilityLabel: 'Ouvrir l’article Plante' }).props.onPress(); });
  await measureCard(renderer!, 250);
  const card = () => renderer!.root.findByProps({ testID: 'article-card-gesture' });
  const counter = () => renderer!.root.findAll(node => typeof node.props.accessibilityLabel === 'string' &&
    node.props.accessibilityLabel.startsWith('Carte '))[0].props.accessibilityLabel;
  const event = (x: number) => ({
    touchHistory: {
      numberActiveTouches: 1, indexOfSingleActiveTouch: 0, mostRecentTimeStamp: 10,
      touchBank: [{ touchActive: true, currentTimeStamp: 10, previousPageX: 0, previousPageY: 0, currentPageX: x, currentPageY: 0 }],
    },
  });
  const warning = jest.spyOn(console, 'warn').mockImplementation(() => {});
  const stop = jest.fn();
  jest.spyOn(Animated, 'parallel')
    .mockReturnValueOnce({ start: callback => callback?.({ finished: false }), stop, reset: jest.fn() })
    .mockReturnValueOnce({ start: jest.fn(), stop, reset: jest.fn() });
  await act(async () => {
    card().props.onMoveShouldSetResponderCapture(event(-80));
    card().props.onResponderGrant(event(-80));
    card().props.onResponderRelease(event(-80));
  });
  expect(counter()).toMatch(/^Carte 2 sur /);
  await act(async () => {
    card().props.onMoveShouldSetResponderCapture(event(-13));
    card().props.onResponderGrant(event(-13));
    jest.advanceTimersByTime(300);
    card().props.onResponderRelease(event(-13));
    jest.advanceTimersByTime(2000);
  });
  expect(counter()).toMatch(/^Carte 2 sur /);
  expect(StyleSheet.flatten(renderer!.root.findAllByProps({ testID: 'article-front-face' })[0].props.style).transform[3].rotateY).toBe('0deg');
  expect(stop).toHaveBeenCalledTimes(1);
  expect(warning).toHaveBeenCalledTimes(2);
  await act(async () => { renderer!.unmount(); });
  jest.useRealTimers();
});

it('sorts the catalogue in both directions and filters downloaded plants', async () => {
  let renderer: ReactTestRenderer.ReactTestRenderer;
  await act(async () => { renderer = ReactTestRenderer.create(<PlantBookScreen />); });
  await openMenuItem(renderer!, 'Toutes les plantes');
  const titles = () => renderer!.root.findByType(FlatList).props.data.map((item: typeof plant) => item.title);
  expect(titles()).toEqual(['Autre', 'Plante']);
  await act(async () => { renderer!.root.findByProps({ accessibilityLabel: 'Trier les plantes' }).props.onPress(); });
  expect(titles()).toEqual(['Plante', 'Autre']);
  await act(async () => { renderer!.root.findByProps({ accessibilityLabel: 'Filtrer les plantes' }).props.onPress(); });
  expect(titles()).toEqual(['Plante']);
  await act(async () => { renderer!.root.findByProps({ accessibilityLabel: 'Filtrer les plantes' }).props.onPress(); });
  expect(titles()).toEqual(['Plante', 'Autre']);
  await act(async () => { renderer!.unmount(); });
});

it('shows accurate download availability and asks before deleting', async () => {
  const alert = jest.spyOn(Alert, 'alert').mockImplementation(() => {});
  jest.mocked(deleteDownloadedArticles).mockImplementation(async onCleared => onCleared());
  let renderer: ReactTestRenderer.ReactTestRenderer;
  await act(async () => { renderer = ReactTestRenderer.create(<PlantBookScreen />); });
  await openMenuItem(renderer!, 'Paramètres');
  expect(renderer!.root.findByProps({ accessibilityLabel: 'Télécharger les articles' }).props.disabled).toBe(true);
  expect(renderer!.root.findAllByProps({ children: '1 / 1 articles disponibles téléchargés' }).length).toBeGreaterThan(0);
  expect(renderer!.root.findAllByProps({ children: '1 articles sont disponibles au téléchargement parmi les 2 plantes du catalogue.' }).length).toBeGreaterThan(0);
  await act(async () => { renderer!.root.findByProps({ accessibilityLabel: 'Supprimer les articles téléchargés' }).props.onPress(); });
  expect(deleteDownloadedArticles).not.toHaveBeenCalled();
  const buttons = alert.mock.calls[0][2];
  const confirm = buttons?.find(button => button.style === 'destructive');
  await act(async () => { await confirm?.onPress?.(); });
  expect(deleteDownloadedArticles).toHaveBeenCalledTimes(1);
  expect(renderer!.root.findByProps({ accessibilityLabel: 'Télécharger les articles' }).props.disabled).toBe(false);
  expect(renderer!.root.findByProps({ accessibilityLabel: 'Supprimer les articles téléchargés' }).props.disabled).toBe(true);
  await act(async () => { renderer!.unmount(); });
  alert.mockRestore();
});

it('allows interrupted photo cleanup to be retried while deletion is disabled', async () => {
  const alert = jest.spyOn(Alert, 'alert').mockImplementation(() => {});
  jest.mocked(deleteDownloadedArticles)
    .mockImplementationOnce(async onCleared => { onCleared(); throw new Error('disk error'); })
    .mockImplementationOnce(async onCleared => onCleared());
  let renderer: ReactTestRenderer.ReactTestRenderer;
  await act(async () => { renderer = ReactTestRenderer.create(<PlantBookScreen />); });
  await openMenuItem(renderer!, 'Paramètres');
  await act(async () => { renderer!.root.findByProps({ accessibilityLabel: 'Supprimer les articles téléchargés' }).props.onPress(); });
  await act(async () => { await alert.mock.calls[0][2]?.find(button => button.style === 'destructive')?.onPress?.(); });
  expect(renderer!.root.findByProps({ accessibilityLabel: 'Supprimer les articles téléchargés' }).props.disabled).toBe(true);
  expect(renderer!.root.findByProps({ accessibilityLabel: 'Télécharger les articles' }).props.disabled).toBe(true);
  await act(async () => { await renderer!.root.findByProps({ accessibilityLabel: 'Réessayer le nettoyage' }).props.onPress(); });
  expect(renderer!.root.findByProps({ accessibilityLabel: 'Télécharger les articles' }).props.disabled).toBe(false);
  expect(renderer!.root.findAllByProps({ accessibilityLabel: 'Réessayer le nettoyage' })).toHaveLength(0);
  await act(async () => { renderer!.unmount(); });
});

it('offers cleanup after restarting with an interrupted deletion', async () => {
  jest.mocked(loadLibrary).mockResolvedValue({});
  jest.mocked(loadCleanupPending).mockResolvedValue(true);
  let renderer: ReactTestRenderer.ReactTestRenderer;
  await act(async () => { renderer = ReactTestRenderer.create(<PlantBookScreen />); });
  await openMenuItem(renderer!, 'Paramètres');
  expect(renderer!.root.findByProps({ accessibilityLabel: 'Supprimer les articles téléchargés' }).props.disabled).toBe(true);
  expect(renderer!.root.findByProps({ accessibilityLabel: 'Télécharger les articles' }).props.disabled).toBe(true);
  expect(renderer!.root.findByProps({ accessibilityLabel: 'Réessayer le nettoyage' })).toBeDefined();
  await act(async () => { renderer!.unmount(); });
});

it.each(['Toutes les plantes', 'Favoris'])('opens a zoomable thumbnail from %s', async label => {
  const alert = jest.spyOn(Alert, 'alert').mockImplementation(() => {});
  jest.mocked(loadLibrary).mockResolvedValue({
    '1': { ...article, photo: {
      uri: 'file:///documents/plantbook-1.image', title: 'photo', author: 'Auteur',
      sourceUrl: 'https://commons.wikimedia.org/wiki/File:photo', license: 'CC BY 4.0',
    } },
  });
  jest.mocked(loadFavorites).mockResolvedValue(['1']);
  let renderer: ReactTestRenderer.ReactTestRenderer;
  await act(async () => { renderer = ReactTestRenderer.create(<PlantBookScreen />); });
  await openMenuItem(renderer!, label);
  const photo = renderer!.root.findByProps({ accessibilityLabel: 'Photo de Plante' });
  await act(async () => { photo.props.onLongPress(); });
  expect(alert).toHaveBeenCalledWith('Crédits de la photo', expect.stringContaining('Auteur'), expect.any(Array), { cancelable: true });
  await act(async () => { photo.props.onPress(); });
  const viewer = renderer!.root.findByType(WebView);
  expect(viewer.props.setBuiltInZoomControls).toBe(true);
  expect(viewer.props.source.html).toContain('plantbook-1.image');
  await act(async () => { viewer.props.onMessage({ nativeEvent: { data: 'close' } }); });
  expect(renderer!.root.findAllByType(WebView)).toHaveLength(0);
  await act(async () => { renderer!.unmount(); });
  alert.mockRestore();
});
