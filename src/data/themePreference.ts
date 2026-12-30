import AsyncStorage from '@react-native-async-storage/async-storage';

const THEME_KEY = '@plantbook/theme-v1';

export type ThemePreference = 'automatic' | 'light' | 'dark';

export async function loadThemePreference(): Promise<ThemePreference> {
  const value = await AsyncStorage.getItem(THEME_KEY);
  if (value === null) return 'automatic';
  if (value === 'automatic' || value === 'light' || value === 'dark') return value;
  throw new Error('Le thème enregistré est invalide.');
}

export async function saveThemePreference(value: ThemePreference): Promise<void> {
  await AsyncStorage.setItem(THEME_KEY, value);
}
