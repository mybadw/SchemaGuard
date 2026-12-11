/**
 * SchemaGuard Local Vulkan GPU Runner + Native Logit-Level Prefix-Branch Lock-in Probe.
 *
 * Uses node-llama-cpp (Vulkan offload) on the local RTX 4060 Ti to execute:
 *   1. Exact GBNF constrained decoding across all arms (legacy, omit_*, nullable_*)
 *   2. Exact unconstrained first-key log-probability probing via sequence.controlledEvaluate
 *      right after '{', measuring P_unconstrained('"{key}":' | prompt + '{') for every
 *      competing required/optional key.
 *   3. Crash-safe resumable JSONL output compatible with scripts/evaluate_results.py.
 *
 * Usage:
 *   node scripts/run_vulkan.mjs --jobs <jobs.json> --model <path.gguf> --model-id <name> --out <out.jsonl> [--no-probe]
 */
import { createHash } from 'node:crypto';
import { appendFileSync, existsSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { createRequire } from 'node:module';
import { dirname, resolve } from 'node:path';
import { pathToFileURL } from 'node:url';

function parseArgs(argv) {
    const out = { probe: true, runtime: './runtime', gpuLayers: 'max' };
    for (let i = 0; i < argv.length; i++) {
        const a = argv[i];
        if (a === '--jobs') out.jobs = argv[++i];
        else if (a === '--model') out.model = argv[++i];
        else if (a === '--model-id') out.modelId = argv[++i];
        else if (a === '--out') out.out = argv[++i];
        else if (a === '--runtime') out.runtime = argv[++i];
        else if (a === '--gpu-layers') out.gpuLayers = argv[++i] === 'max' ? 'max' : Number(argv[i]);
        else if (a === '--no-probe') out.probe = false;
    }
    if (!out.jobs || !out.model || !out.modelId || !out.out) {
        throw new Error('Required: --jobs <file> --model <gguf> --model-id <id> --out <jsonl>');
    }
    return out;
}

const args = parseArgs(process.argv.slice(2));
const sha = (v) => createHash('sha256').update(v).digest('hex');

const jobBytes = readFileSync(args.jobs);
const jobSpec = JSON.parse(jobBytes);

const pkg = resolve(args.runtime, 'node_modules/node-llama-cpp/package.json');
const { getLlama, LlamaGrammarEvaluationState } = await import(
    pathToFileURL(createRequire(pkg).resolve('node-llama-cpp')).href
);

const llama = await getLlama({ gpu: 'vulkan', build: 'never' });
if (llama.gpu !== 'vulkan') throw new Error(`Expected Vulkan GPU, got: ${llama.gpu}`);

// Compile and fixture-verify every unique GBNF grammar
const grammars = new Map();
let fixtureChecks = 0;
for (const [ghash, gspec] of Object.entries(jobSpec.grammars)) {
    const g = await llama.createGrammar({ grammar: gspec.source });
    for (const [text, expected] of Object.entries(gspec.fixtures)) {
        const got = g._testText(text);
        if (got !== expected) {
            throw new Error(`Grammar conformance failure (${ghash}): text=${JSON.stringify(text)} expected=${expected} got=${got}`);
        }
        fixtureChecks++;
    }
    grammars.set(ghash, g);
}
console.log(`[SchemaGuard-Vulkan] Verified ${grammars.size} unique grammars (${fixtureChecks} fixtures passed).`);

const model = await llama.loadModel({ modelPath: resolve(args.model), gpuLayers: args.gpuLayers });
console.log(`[SchemaGuard-Vulkan] Loaded ${args.modelId} (gpuLayers=${model.gpuLayers})`);
const context = await model.createContext({ contextSize: jobSpec.context, threads: 6, batchSize: 256 });
const sequence = context.getSequence();

// Load completed keys for crash-safe resume
const outPath = resolve(args.out);
mkdirSync(dirname(outPath), { recursive: true });
const completed = new Set();
if (existsSync(outPath)) {
    for (const ln of readFileSync(outPath, 'utf8').split('\n')) {
        if (!ln.trim()) continue;
        const r = JSON.parse(ln);
        completed.add(`${r.id}||${r.arm}||${r.prompt_order}`);
    }
}

/**
 * Probe exact unconstrained log P(first key = key | prompt + '{') using controlledEvaluate.
 * Tests the model's preferred whitespace prefix after '{' (compact '{"' vs pretty '{\n  "')
 * automatically via a single forward check on '{', then scores every candidate key cleanly.
 */
async function probeFirstKeyLogprobs(promptTokens, candidateKeys) {
    const openToks = model.tokenize('{', false);
    // Detect whether the model prefers pretty-printed '{\n  ' or compact '{' right after '{'
    await sequence.clearHistory();
    const baseOpen = [...promptTokens, ...openToks];
    const openInput = [];
    for (let i = 0; i < baseOpen.length - 1; i++) openInput.push(baseOpen[i]);
    openInput.push([baseOpen[baseOpen.length - 1], { generateNext: { probabilities: true } }]);
    const openRes = await sequence.controlledEvaluate(openInput);
    const openProbs = openRes[baseOpen.length - 1]?.next?.probabilities;
    const prettyToks = model.tokenize('\n  ', false);
    const quoteToks = model.tokenize('"', false);
    const pPretty = (openProbs && prettyToks.length) ? (openProbs.get(prettyToks[0]) ?? 0) : 0;
    const pQuote = (openProbs && quoteToks.length) ? (openProbs.get(quoteToks[0]) ?? 0) : 0;
    const wsPrefix = pPretty > pQuote ? '\n  ' : '';
    const prefixToks = model.tokenize('{' + wsPrefix, false);

    const logprobs = {};
    for (const key of candidateKeys) {
        const keyToks = model.tokenize(`"${key}":`, false);
        if (!keyToks.length) {
            logprobs[key] = -Infinity;
            continue;
        }
        await sequence.clearHistory();
        const base = [...promptTokens, ...prefixToks];
        const evalInput = [];
        for (let i = 0; i < base.length - 1; i++) evalInput.push(base[i]);
        evalInput.push([base[base.length - 1], { generateNext: { probabilities: true } }]);
        for (let j = 0; j < keyToks.length - 1; j++) {
            evalInput.push([keyToks[j], { generateNext: { probabilities: true } }]);
        }
        const results = await sequence.controlledEvaluate(evalInput);
        let lp = 0.0;
        let ok = true;
        for (let j = 0; j < keyToks.length; j++) {
            const idx = (base.length - 1) + j;
            const probsMap = results[idx]?.next?.probabilities;
            const p = probsMap ? probsMap.get(keyToks[j]) : undefined;
            if (typeof p !== 'number' || p <= 0) {
                lp = -1e9;
                ok = false;
                break;
            }
            lp += Math.log(p);
        }
        logprobs[key] = ok ? Number(lp.toFixed(5)) : -1e9;
    }

    const finite = Object.values(logprobs).filter((v) => Number.isFinite(v) && v > -1e8);
    const probs = {};
    let topKey = null;
    if (finite.length > 0) {
        const mx = Math.max(...finite);
        let denom = 0;
        const exps = {};
        for (const [k, v] of Object.entries(logprobs)) {
            const e = (Number.isFinite(v) && v > -1e8) ? Math.exp(v - mx) : 0;
            exps[k] = e;
            denom += e;
        }
        let bestP = -1;
        for (const [k, e] of Object.entries(exps)) {
            const p = denom > 0 ? e / denom : 0;
            probs[k] = Number(p.toFixed(6));
            if (p > bestP) {
                bestP = p;
                topKey = k;
            }
        }
    }
    return {
        ws_prefix: wsPrefix,
        candidate_logprobs: logprobs,
        candidate_probs: probs,
        unconstrained_top_first_key: topKey,
    };
}

const totalCalls = jobSpec.rows.reduce((acc, r) => acc + r.arms.length, 0);
console.log(`[SchemaGuard-Vulkan] Rows=${jobSpec.rows.length}, TotalCalls=${totalCalls}, AlreadyDone=${completed.size}`);

const tStart = performance.now();
let doneNow = completed.size;

try {
    for (let ri = 0; ri < jobSpec.rows.length; ri++) {
        const row = jobSpec.rows[ri];
        // Cache logit probe by (prompt text hash) so arms sharing identical prompt only probe ONCE!
        const probeCache = new Map();

        for (const armSpec of row.arms) {
            const ckey = `${row.id}||${armSpec.arm}||${armSpec.prompt_order}`;
            if (completed.has(ckey)) continue;

            const promptTokens = model.tokenize(armSpec.prompt, true);
            if (promptTokens.length + jobSpec.max_tokens >= jobSpec.context) {
                throw new Error(`Context overflow on ${row.id} (${promptTokens.length} + ${jobSpec.max_tokens} >= ${jobSpec.context})`);
            }

            let logitProbe = null;
            if (args.probe && (armSpec.arm === 'omit_first' || armSpec.arm === 'omit_last')) {
                const ph = sha(armSpec.prompt);
                if (!probeCache.has(ph)) {
                    probeCache.set(ph, await probeFirstKeyLogprobs(promptTokens, row.probe_keys));
                }
                logitProbe = probeCache.get(ph);
            }

            const state = new LlamaGrammarEvaluationState({ model, grammar: grammars.get(armSpec.grammar_hash) });
            await sequence.clearHistory();
            const t0 = performance.now();
            const generated = [];
            let text = '';
            let stop = 'eos';
            for await (const token of sequence.evaluate(promptTokens, {
                temperature: 0,
                yieldEogToken: true,
                grammarEvaluationState: state,
            })) {
                if (model.isEogToken(token)) break;
                generated.push(token);
                text = model.detokenize(generated, false, promptTokens);
                if (text.trimEnd().endsWith('}')) {
                    try {
                        const parsed = JSON.parse(text);
                        if (parsed && typeof parsed === 'object' && !Array.isArray(parsed)) {
                            stop = 'object';
                            break;
                        }
                    } catch (err) {
                        if (!(err instanceof SyntaxError)) throw err;
                    }
                }
                if (generated.length >= jobSpec.max_tokens) {
                    stop = 'cap';
                    break;
                }
            }
            const ms = Number((performance.now() - t0).toFixed(2));
            const outRow = {
                id: row.id,
                corpus: row.corpus,
                regime: row.regime,
                group: row.group,
                model_id: args.modelId,
                arm: armSpec.arm,
                prompt_order: armSpec.prompt_order,
                prompt_tokens: promptTokens.length,
                generated_tokens: generated.length,
                stop_reason: stop,
                hit_token_cap: stop === 'cap',
                latency_ms: ms,
                raw_output: text.trim(),
                logit_probe: logitProbe,
            };
            appendFileSync(outPath, JSON.stringify(outRow) + '\n');
            completed.add(ckey);
            doneNow++;
        }

        if ((ri + 1) % 10 === 0 || (ri + 1) === jobSpec.rows.length) {
            const elapsed = ((performance.now() - tStart) / 1000).toFixed(1);
            console.log(`  [${args.modelId}] ${ri + 1}/${jobSpec.rows.length} records (${doneNow}/${totalCalls} calls) in ${elapsed}s`);
        }
    }

    const seal = {
        model_id: args.modelId,
        model_file: resolve(args.model),
        gpu_layers: model.gpuLayers,
        dataset: jobSpec.dataset,
        dataset_sha256: jobSpec.dataset_sha256,
        jobs_sha256: sha(jobBytes),
        output_sha256: sha(readFileSync(outPath)),
        total_calls: completed.size,
        fixture_checks: fixtureChecks,
        probed_logits: args.probe,
    };
    const sealPath = outPath.replace(/\.jsonl$/, '.seal.json');
    writeFileSync(sealPath, JSON.stringify(seal, null, 2) + '\n');
    console.log(`[SchemaGuard-Vulkan] Sealed -> ${sealPath}`);
} finally {
    await context.dispose();
    await model.dispose();
    await llama.dispose();
}
