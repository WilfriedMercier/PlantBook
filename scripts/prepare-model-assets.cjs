const { createHash } = require('node:crypto');
const { createReadStream } = require('node:fs');
const { copyFile, mkdir } = require('node:fs/promises');
const path = require('node:path');

const root = path.join(__dirname, '../models');
const source = path.join(root, 'paraphrase-multilingual-minilm');
const destination = path.join(root, 'android-assets/paraphrase-multilingual-minilm');
const files = [
  ['xnnpack/finetuned_minilm_l12_v2_8da4w.pte', 'd16152c65d11ab50d9e92c7452da214d5fedf29afa18c6f52142ff750f2c00d4'],
  ['tokenizer.json', 'cad551d5600a84242d0973327029452a1e3672ba6313c2a3c3d69c4310e12719'],
];

async function checksum(file) {
  const hash = createHash('sha256');
  for await (const chunk of createReadStream(file)) {
    hash.update(chunk);
  }
  return hash.digest('hex');
}

async function main() {
  for (const [file, expected] of files) {
    const from = path.join(source, file);
    if (await checksum(from) !== expected) {
      throw new Error(`Unexpected model checksum: ${from}`);
    }
    const to = path.join(destination, file);
    await mkdir(path.dirname(to), { recursive: true });
    await copyFile(from, to);
  }
}

main().catch(error => {
  console.error(error);
  process.exitCode = 1;
});
