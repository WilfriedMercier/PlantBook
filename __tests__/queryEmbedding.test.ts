import ReactNativeBlobUtil from 'react-native-blob-util';
import { createTextEmbedder } from 'react-native-executorch';
import { embedText } from '../src/ml/embeddingService';
import { MODEL_SHA256, TOKENIZER_SHA256 } from '../src/ml/modelConfig';

jest.mock('react-native', () => ({ Platform: { OS: 'android' } }));
jest.mock('react-native-blob-util', () => ({
  fs: {
    dirs: { DocumentDir: '/documents' },
    exists: jest.fn(),
    hash: jest.fn(),
  },
}));
jest.mock('react-native-executorch', () => ({ createTextEmbedder: jest.fn() }));

it('embeds queries with the same special tokens used for article vectors', async () => {
  jest.mocked(ReactNativeBlobUtil.fs.exists).mockResolvedValue(true);
  jest.mocked(ReactNativeBlobUtil.fs.hash).mockImplementation(async file =>
    file.endsWith('.pte') ? MODEL_SHA256 : TOKENIZER_SHA256,
  );
  const embed = jest.fn().mockResolvedValue(new Float32Array([0.25, 0.75]));
  jest.mocked(createTextEmbedder).mockResolvedValue({
    embed,
    embedWorklet: jest.fn(),
    dispose: jest.fn(),
  });

  await expect(embedText('plante tropicale')).resolves.toEqual([0.25, 0.75]);
  expect(embed).toHaveBeenCalledWith('<s> plante tropicale </s>');
});
