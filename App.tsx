import { SafeAreaProvider } from 'react-native-safe-area-context';
import PlantBookScreen from './src/ui/PlantBookScreen';

function App() {
  return (
    <SafeAreaProvider>
      <PlantBookScreen />
    </SafeAreaProvider>
  );
}

export default App;
