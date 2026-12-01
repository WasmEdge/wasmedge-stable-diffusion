'use strict';

// Cargo runner for the WASI integration tests. Exercise the actual import
// signatures and linear-memory layout without requiring model weights in CI.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const { WASI } = require('node:wasi');

async function run(module, version, tests) {
  const wasi = new WASI({
    version: 'preview1', args: ['session_abi', '--test-threads=1', ...tests],
    env: { MOCK_VERSION: String(version) }, preopens: {}, returnOnExit: true,
  });
  let memory;
  let next = 0;
  const sessions = new Map();
  const view = () => new DataView(memory.buffer);
  const put = (p, n) => view().setUint32(p, n, true);
  const get = (p) => view().getUint32(p, true);
  const bytes = (p, n) => Buffer.from(memory.buffer, p, n);
  const json = (p, n) => JSON.parse(bytes(p, n).toString('utf8'));
  const rawSize = 1024 * 512 * 3;
  const plugin = {
    abi_version() { return version; },
    session_open(p, n, out) {
      assert.equal(version, 2);
      assert.deepEqual(json(p, n), { model_path: '/models/test' });
      sessions.set(next, '');
      put(out, next++); // Zero is a valid session id.
      return 0;
    },
    session_close(id) {
      assert.ok(sessions.delete(id), 'closed an invalid session or closed twice');
      return 0;
    },
    generate(id, p, n, table, count, out) {
      assert.ok(sessions.has(id));
      const req = json(p, n);
      if (req.prompt === 'images') {
        assert.equal(count, 3);
        for (const [i, name] of ['init', 'mask', 'control'].entries()) {
          assert.deepEqual(req[name + '_image'], { blob: i });
          assert.equal(bytes(get(table + i * 8), get(table + i * 8 + 4)).toString(), name);
        }
      } else {
        assert.equal(count, 0);
        assert.equal(table, 0);
      }
      if (req.prompt === 'fail') return 99;
      sessions.set(id, req.prompt);
      put(out, req.prompt === 'bad count' ? 17 : req.prompt === 'empty batch' ? 0 : req.batch_count ?? 1);
      return 0;
    },
    result_info(id, index, format, out) {
      assert.ok(sessions.has(id));
      assert.ok(index < (sessions.get(id) === 'images' ? 2 : 1));
      const size = format === 0 ? 4 : rawSize;
      [1024, 512, 3, sessions.get(id) === 'bad size' ? 1 : size].forEach((v, i) => put(out + 4 * i, v));
      return 0;
    },
    result_read(id, index, format, p, n, written) {
      const prompt = sessions.get(id);
      assert.ok(prompt);
      assert.notEqual(prompt, 'bad size', 'invalid metadata reached result_read');
      assert.ok(written + 4 <= p || p + n <= written);
      assert.equal(n, format === 0 ? 4 : rawSize);
      if (prompt === 'small buffer') {
        put(written, n + 1);
        return 6;
      }
      if (format === 0) bytes(p, n).write('test');
      else bytes(p, n).fill(41 + index);
      put(written, prompt === 'short write' ? n - 1 : prompt === 'long write' ? n + 1 : n);
      return 0;
    },
  };
  const instance = await WebAssembly.instantiate(module, {
    wasi_snapshot_preview1: wasi.wasiImport, wasmedge_stablediffusion: plugin,
  });
  memory = instance.exports.memory;
  assert.equal(wasi.start(instance), 0);
  assert.equal(sessions.size, 0, 'session leaked');
  if (version === 2) assert.ok(next > 0);
  else assert.equal(next, 0, 'version mismatch must stop before session_open');
}

(async () => {
  const module = await WebAssembly.compile(fs.readFileSync(process.argv[2]));
  const imports = WebAssembly.Module.imports(module)
    .filter(({ module: name }) => name === 'wasmedge_stablediffusion').map(({ name }) => name).sort();
  assert.deepEqual(imports, ['abi_version', 'generate', 'result_info', 'result_read', 'session_close', 'session_open']);
  await run(module, 2, ['--skip', 'version_gate']);
  for (const version of [0, 3]) await run(module, version, ['--exact', 'version_gate']);
})().catch((err) => { console.error(err); process.exitCode = 1; });
