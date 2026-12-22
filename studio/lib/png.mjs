// Lossless straight-RGBA PNG encoder and uncompressed ZIP layer packager.
function word(n) {
  return new Uint8Array([n >>> 24, n >>> 16, n >>> 8, n]);
}

const crcTable = Uint32Array.from({ length: 256 }, (_, value) => {
  for (let k = 0; k < 8; k++) value = (value >>> 1) ^ ((value & 1) ? 0xedb88320 : 0);
  return value;
});

function chunk(tag, data = new Uint8Array()) {
  const type = new TextEncoder().encode(tag);
  let crc = 0xffffffff;
  for (const part of [type, data]) {
    for (let i = 0; i < part.length; i++) crc = crcTable[(crc ^ part[i]) & 255] ^ (crc >>> 8);
  }
  return new Blob([word(data.length), type, data, word(crc ^ 0xffffffff)]);
}

export async function encodePNG(w, h, rgba) {
  if (!w || !h || rgba.length !== w * h * 4) throw Error("Invalid PNG dimensions.");
  const header = new Uint8Array([...word(w), ...word(h), 8, 6, 0, 0, 0]);
  const zip = new CompressionStream("deflate");
  const output = new Response(zip.readable).arrayBuffer();
  const writer = zip.writable.getWriter();
  const step = 4 * w;
  for (let y = 0; y < h; y += 64) {
    const rows = Math.min(h - y, 64), block = new Uint8Array((step + 1) * rows);
    for (let j = 0, from = step * y, to = 0; j < rows; j++, from += step) {
      block[to++] = 1; // PNG Sub filter
      for (let i = 0; i < 4; i++) block[to++] = rgba[from + i];
      for (let i = 4; i < step; i++) block[to++] = rgba[from + i] - rgba[from + i - 4];
    }
    await writer.write(block);
  }
  await writer.close();
  return new Blob([
    new Uint8Array([137, 80, 78, 71, 13, 10, 26, 10]),
    chunk("IHDR", header), chunk("sRGB", new Uint8Array([0])),
    chunk("IDAT", new Uint8Array(await output)), chunk("IEND")
  ], { type: "image/png" });
}

export async function layerArchive(items) {
  if (!items.length || items.length > 16) throw Error("Invalid layer archive list.");
  const parts = [], directory = [], seen = new Set();
  const header = (len) => new DataView(new ArrayBuffer(len));
  const short = (at, k, n) => at.setUint16(k, n, true);
  const long = (at, k, n) => at.setUint32(k, n, true);
  let offset = 0, centralSize = 0;
  for (const [name, blob] of items) {
    if (!/^[a-z-]{1,30}\.(?:png|json)$/.test(name) || seen.has(name)) throw Error("Invalid layer filename.");
    seen.add(name);
    const file = new TextEncoder().encode(name);
    if (!(blob instanceof Blob) || blob.size > 0x7fffffff || offset + blob.size + file.length + 30 > 0xffffffff)
      throw Error("Archive file too large.");
    let crc = 0xffffffff;
    const reader = blob.stream().getReader();
    try {
      for (;;) {
        const { done, value } = await reader.read();
        if (done) break;
        for (let i = 0; i < value.length; i++) crc = crcTable[(crc ^ value[i]) & 255] ^ (crc >>> 8);
      }
    } finally { reader.releaseLock(); }
    const local = header(30), central = header(46);
    long(local, 0, 0x04034b50); long(central, 0, 0x02014b50); short(central, 4, 20);
    for (const [at, diff] of [[local, 0], [central, 2]]) {
      short(at, 4 + diff, 20);
      short(at, 12 + diff, 0x21);
      long(at, 14 + diff, crc ^ 0xffffffff);
      long(at, 18 + diff, blob.size); long(at, 22 + diff, blob.size);
      short(at, 26 + diff, file.length);
    }
    long(central, 42, offset);
    parts.push(local, file, blob);
    directory.push(central, file);
    offset += 30 + file.length + blob.size;
    centralSize += 46 + file.length;
  }
  const end = header(22);
  long(end, 0, 0x06054b50); short(end, 8, items.length); short(end, 10, items.length);
  long(end, 12, centralSize); long(end, 16, offset);
  return new Blob([...parts, ...directory, end], { type: "application/zip" });
}
