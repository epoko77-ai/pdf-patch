// Read ONNX ModelProto.metadata_props (field 14) without copying the graph or loading protobuf.
function* protobufFields(bytes) {
  let pos = 0;
  function integer() {
    let value = 0;
    for (let shift = 0; shift < 56 && pos < bytes.length; shift += 7) {
      const b = bytes[pos++];
      value += (b & 127) * 2 ** shift;
      if (b < 128) return value;
    }
    throw Error('Invalid ONNX varint');
  }
  while (pos < bytes.length) {
    const tag = integer();
    const wire = tag % 8;
    if (wire === 2) {
      const length = integer();
      if (length > bytes.length - pos) throw Error('Invalid ONNX field size');
      yield [Math.floor(tag / 8), bytes.subarray(pos, pos + length)];
      pos += length;
    } else if (wire === 0) integer();
    else if (wire === 1) pos += 8;
    else if (wire === 5) pos += 4;
    else throw Error('Unsupported ONNX wire type');
  }
}

function alphabet(bytes) {
  const decoder = new TextDecoder();
  for (const [field, data] of protobufFields(bytes)) {
    if (field !== 14) continue;
    const entry = new Map(protobufFields(data));
    if (decoder.decode(entry.get(1)) === 'character') {
      const chars = decoder.decode(entry.get(2)).replace(/\r?\n$/, '').split(/\r?\n/);
      return ['', ...chars, ' '];
    }
  }
  throw Error('Missing Korean model dictionary');
}

function decode(output, dictionary, withScores) {
  const [batch, steps, classes] = output.dims;
  if (classes !== dictionary.length) throw Error('CTC dictionary size mismatch');
  const lines = [];
  for (let i = 0; i < batch; i++) {
    let previous = -1, line = '', score = 0, count = 0;
    const scores = [];
    for (let step = 0; step < steps; step++) {
      const start = (i * steps + step) * classes;
      let best = 0;
      for (let j = 1; j < classes; j++) {
        if (output.data[start + j] > output.data[start + best]) best = j;
      }
      if (best && best !== previous) {
        line += dictionary[best];
        score += output.data[start + best];
        if (withScores) for (const char of dictionary[best]) scores.push(output.data[start + best]);
        count++;
      }
      previous = best;
    }
    const accepted = count && score / count >= 0.5 ? line : '';
    lines.push(withScores ? [accepted, accepted ? scores : []] : accepted);
  }
  return lines;
}

export async function createOCR(ort, base, wasm, detector, recognizer) {
  ort.env.wasm.numThreads = 1;
  ort.env.wasm.proxy = false;
  ort.env.wasm.wasmPaths = { mjs: new URL('ort-wasm-simd-threaded.mjs', base).href };
  ort.env.wasm.wasmBinary = wasm;
  const dictionary = alphabet(recognizer);
  const sessions = {};
  const initMs = {};
  for (const [name, bytes] of Object.entries({ detector, recognizer })) {
    const start = performance.now();
    sessions[name] = await ort.InferenceSession.create(bytes, { executionProviders: ['wasm'] });
    initMs[name] = performance.now() - start;
  }
  return {
    initMs, classes: dictionary.length,
    async run(name, array, withScores = false) {
      const view = array.getBuffer('f32');
      let input;
      try {
        input = new ort.Tensor('float32', view.data.slice(), view.shape);
      } finally {
        view.release();
      }
      const session = sessions[name];
      try {
        const result = await session.run({ [session.inputNames[0]]: input });
        const output = result[session.outputNames[0]];
        try {
          return name === 'detector' ? output.data.slice() : JSON.stringify(decode(output, dictionary, withScores));
        } finally {
          output.dispose();
        }
      } finally {
        input.dispose();
      }
    },
  };
}
