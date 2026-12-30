import { useState } from 'react';
import { Modal, Pressable, StyleSheet, Text, View } from 'react-native';
import ReactNativeBlobUtil from 'react-native-blob-util';
import { WebView } from 'react-native-webview';

type Props = {
  plant: { id: string; title: string } | null;
  onClose: () => void;
};

function PhotoViewer({ plant, onClose }: Props) {
  const [error, setError] = useState(false);
  const baseUrl = `file://${ReactNativeBlobUtil.fs.dirs.DocumentDir}/`;
  const html = plant && /^\d+$/.test(plant.id) ? `
    <!doctype html><html><head>
      <meta name="viewport" content="width=device-width, initial-scale=1, maximum-scale=8, user-scalable=yes">
      <meta http-equiv="Content-Security-Policy" content="default-src 'none'; img-src file:; style-src 'unsafe-inline'; script-src 'unsafe-inline'">
      <style>html,body{margin:0;width:100%;height:100%;background:transparent}
      body{display:flex;align-items:center;justify-content:center}
      img{max-width:100%;max-height:100%;object-fit:contain}</style>
    </head><body>
      <img id="photo" src="plantbook-${plant.id}.image" onerror="window.ReactNativeWebView.postMessage('error')">
      <script>document.addEventListener('click',function(e){if(e.target.id!=='photo')window.ReactNativeWebView.postMessage('close')})</script>
    </body></html>` : '';

  const close = () => {
    setError(false);
    onClose();
  };

  return (
    <Modal animationType="fade" onRequestClose={close} transparent visible={plant !== null}>
      <View style={styles.backdrop}>
        <Pressable accessibilityLabel="Fermer la photo" onPress={close} style={StyleSheet.absoluteFill} />
        {plant && (
          <View style={styles.photoArea}>
            <WebView
              accessibilityLabel={`Agrandissement de ${plant.title}`}
              allowFileAccess
              allowFileAccessFromFileURLs
              blockNetworkLoads
              javaScriptEnabled
              onError={() => setError(true)}
              onMessage={event => {
                if (event.nativeEvent.data === 'close') close();
                if (event.nativeEvent.data === 'error') setError(true);
              }}
              onShouldStartLoadWithRequest={request => request.url === baseUrl || request.url === 'about:blank'}
              originWhitelist={['file://*', 'about:blank']}
              setBuiltInZoomControls
              setDisplayZoomControls={false}
              source={{ html, baseUrl }}
              style={styles.webView}
            />
            {error && <Text style={styles.error}>Impossible de charger la photo locale.</Text>}
          </View>
        )}
        <Pressable accessibilityRole="button" accessibilityLabel="Fermer l’agrandissement"
          onPress={close} style={styles.closeButton}>
          <Text style={styles.closeText}>×</Text>
        </Pressable>
      </View>
    </Modal>
  );
}

const styles = StyleSheet.create({
  backdrop: { alignItems: 'center', backgroundColor: 'rgba(0, 0, 0, 0.88)', flex: 1, justifyContent: 'center' },
  photoArea: { height: '75%', width: '100%' },
  webView: { backgroundColor: 'transparent', flex: 1 },
  closeButton: { alignItems: 'center', height: 48, justifyContent: 'center', position: 'absolute', right: 16, top: 16, width: 48 },
  closeText: { color: '#ffffff', fontSize: 36 },
  error: { color: '#ffffff', position: 'absolute', textAlign: 'center', top: '50%', width: '100%' },
});

export default PhotoViewer;
