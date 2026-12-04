// Trained shape-reaching network (sim/rubiksnake/policy.py, ChainPolicy) in
// plain JavaScript, plus a controller that runs it the way the training
// environment does (sim/rubiksnake/env.py, task reach_shape).
//
// Weights come from sim/train/export_web.py (src/models/<stage>.json). Only
// the actor is exported: a 1x1 input layer, residual blocks of dilated 1D
// convolutions along the chain and a small head shared by all joints that
// gives two logits per joint (turn +1, turn -1). Action a = 2*joint + (0 for
// +1, 1 for -1), as in the environment.

import { twist, validMoves } from './kinematics.js';
import { isTwistFree } from './sweep.js';

function decode(entry) {
    const bin = atob(entry.data);
    const bytes = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
    const arr = new Float32Array(bytes.buffer); // little-endian, as written by numpy '<f4'
    const n = entry.shape.reduce((a, b) => a * b, 1);
    if (arr.length !== n) throw new Error('weight size does not match its shape');
    return arr;
}

/** The actor network of a ChainPolicy. */
export class ChainPolicy {
    /** @param {object} model parsed JSON written by export_web.py */
    constructor(model) {
        if (model.format !== 'rubiksnake-chainpolicy-v1') throw new Error(`unknown model format ${model.format}`);
        this.name = model.name;
        this.numJoints = model.num_joints;
        this.channels = model.channels;
        this.onehot = model.onehot;   // e.g. ["angles", "target", "delta"]
        this.flags = model.flags;     // e.g. ["action_mask", "blocked", "revisit"]
        // Trained with blocked flags kept per shape for the whole episode
        // (RubikSnakeEnv blocked_memory) instead of cleared on every shape change.
        this.blockedMemory = !!model.blocked_memory;
        this.inCh = 4 * this.onehot.length + 2 * this.flags.length;
        this.inpW = decode(model.inp_w);
        this.inpB = decode(model.inp_b);
        if (model.inp_w.shape[1] !== this.inCh) throw new Error('input layer does not match the observation layout');
        this.blocks = model.blocks.map(b => ({
            dilation: b.dilation,
            convW: decode(b.conv_w), convB: decode(b.conv_b),
            mixW: decode(b.mix_w), mixB: decode(b.mix_b),
        }));
        this.h1W = decode(model.head1_w);
        this.h1B = decode(model.head1_b);
        this.h2W = decode(model.head2_w);
        this.h2B = decode(model.head2_b);
    }

    /** True if the network was trained with the observation `key`. */
    uses(key) {
        return this.onehot.includes(key) || this.flags.includes(key);
    }

    /**
     * Logits for all 2*numJoints actions (before masking).
     * @param {object} obs arrays as in the environment: angles, target, delta
     *        (values 0..3, numJoints each), action_mask, blocked, revisit
     *        (0/1, 2*numJoints each)
     */
    logits(obs) {
        const n = this.numJoints, C = this.channels, inCh = this.inCh;
        // Input features, channel-major: input[c * n + j]
        const input = new Float32Array(inCh * n);
        let c0 = 0;
        for (const key of this.onehot) {
            const v = obs[key];
            for (let j = 0; j < n; j++) input[(c0 + v[j]) * n + j] = 1;
            c0 += 4;
        }
        for (const key of this.flags) {
            const v = obs[key];
            for (let j = 0; j < n; j++) {
                input[c0 * n + j] = v[2 * j];
                input[(c0 + 1) * n + j] = v[2 * j + 1];
            }
            c0 += 2;
        }

        let x = new Float32Array(C * n);
        for (let o = 0; o < C; o++) {
            for (let j = 0; j < n; j++) {
                let s = this.inpB[o];
                for (let i = 0; i < inCh; i++) s += this.inpW[o * inCh + i] * input[i * n + j];
                x[o * n + j] = s;
            }
        }

        // Residual blocks: x + mix(relu(conv(relu(x))))
        const h = new Float32Array(C * n), r = new Float32Array(C * n);
        for (const b of this.blocks) {
            for (let k = 0; k < C * n; k++) h[k] = x[k] > 0 ? x[k] : 0;
            const d = b.dilation;
            for (let o = 0; o < C; o++) {
                for (let j = 0; j < n; j++) {
                    let s = b.convB[o];
                    for (let t = 0; t < 3; t++) {
                        const jj = j + (t - 1) * d;
                        if (jj < 0 || jj >= n) continue; // zero padding
                        const wBase = o * C * 3 + t;
                        for (let i = 0; i < C; i++) s += b.convW[wBase + i * 3] * h[i * n + jj];
                    }
                    r[o * n + j] = s > 0 ? s : 0;
                }
            }
            const next = new Float32Array(C * n);
            for (let o = 0; o < C; o++) {
                for (let j = 0; j < n; j++) {
                    let s = b.mixB[o];
                    for (let i = 0; i < C; i++) s += b.mixW[o * C + i] * r[i * n + j];
                    next[o * n + j] = x[o * n + j] + s;
                }
            }
            x = next;
        }

        // Shared head per joint on relu(features)
        const out = new Float32Array(2 * n);
        const f = new Float32Array(C), hid = new Float32Array(C);
        for (let j = 0; j < n; j++) {
            for (let i = 0; i < C; i++) { const v = x[i * n + j]; f[i] = v > 0 ? v : 0; }
            for (let o = 0; o < C; o++) {
                let s = this.h1B[o];
                for (let i = 0; i < C; i++) s += this.h1W[o * C + i] * f[i];
                hid[o] = s > 0 ? s : 0;
            }
            for (let a = 0; a < 2; a++) {
                let s = this.h2B[a];
                for (let i = 0; i < C; i++) s += this.h2W[a * C + i] * hid[i];
                out[2 * j + a] = s;
            }
        }
        return out;
    }
}

/** Load a network from a URL (browser) or from parsed JSON. */
export async function loadPolicy(source) {
    if (typeof source !== 'string') return new ChainPolicy(source);
    const res = await fetch(source);
    if (!res.ok) throw new Error(`${res.status} ${res.statusText}`);
    return new ChainPolicy(await res.json());
}

/**
 * Probabilities of the allowed actions (softmax over the masked logits,
 * divided by the temperature: 1 is the network's own distribution, below 1
 * sharpens it towards the most likely move, above 1 flattens it).
 */
export function maskedProbabilities(logits, mask, temperature = 1) {
    let max = -Infinity;
    for (let a = 0; a < logits.length; a++) if (mask[a] && logits[a] > max) max = logits[a];
    const p = new Float64Array(logits.length);
    let sum = 0;
    for (let a = 0; a < logits.length; a++) {
        if (!mask[a]) continue;
        p[a] = Math.exp((logits[a] - max) / temperature);
        sum += p[a];
    }
    if (sum > 0) for (let a = 0; a < p.length; a++) p[a] /= sum;
    return p;
}

export function actionMove(action) {
    return { joint: action >> 1, direction: action % 2 === 0 ? 1 : -1 };
}

export function moveAction(joint, direction) {
    return 2 * joint + (direction === 1 ? 0 : 1);
}

/** End-state mask over actions, as valid_move_mask() in the environment. */
export function actionMask(angles) {
    const mask = new Uint8Array(2 * angles.length);
    for (const { joint, direction } of validMoves(angles)) mask[moveAction(joint, direction)] = 1;
    return mask;
}

function sameAngles(a, b) {
    return a.length === b.length && a.every((v, i) => v === b[i]);
}

/** Quarter turns between two shapes, also read from the other end (as env.distance()). */
export function shapeDistance(angles, target) {
    const one = t => {
        let d = 0;
        for (let i = 0; i < angles.length; i++) {
            const x = (((angles[i] - t[i]) % 4) + 4) % 4;
            d += Math.min(x, 4 - x);
        }
        return d;
    };
    return Math.min(one(target), one(target.slice().reverse()));
}

export function isShape(angles, target) {
    return sameAngles(angles, target) || sameAngles(angles, target.slice().reverse());
}

/**
 * Runs a policy like RubikSnakeEnv: keeps the observation flags `blocked`
 * (moves tried in the current shape that got stuck on the way; cleared when the
 * shape changes, or remembered per shape for networks trained with blocked
 * memory) and `revisit` (moves leading back to a shape seen earlier).
 * A move is blocked if the exact sweep check (sweep.js) finds a collision,
 * like the kinematic executor of the training environment.
 */
export class NetworkController {
    constructor(policy, { isFree = isTwistFree } = {}) {
        this.policy = policy;
        this.isFree = isFree;
    }

    reset(start, target) {
        this.angles = start.slice();
        this.target = target.slice();
        this.steps = 0;
        this.blockedCount = 0;
        this.mask = actionMask(this.angles);
        this.blocked = new Uint8Array(this.mask.length);
        this.visited = new Set([this.angles.join(',')]);
        this.blockedAt = new Map([[this.angles.join(','), this.blocked]]);
    }

    get done() {
        return isShape(this.angles, this.target);
    }

    get distance() {
        return shapeDistance(this.angles, this.target);
    }

    revisitFlags() {
        const flags = new Uint8Array(this.mask.length);
        for (let a = 0; a < this.mask.length; a++) {
            if (!this.mask[a]) continue;
            const { joint, direction } = actionMove(a);
            flags[a] = this.visited.has(twist(this.angles, joint, direction).join(',')) ? 1 : 0;
        }
        return flags;
    }

    observation() {
        const delta = this.target.map((t, i) => (((t - this.angles[i]) % 4) + 4) % 4);
        return {
            angles: this.angles, target: this.target, delta,
            action_mask: this.mask, blocked: this.blocked, revisit: this.revisitFlags(),
        };
    }

    /**
     * What the network would do now, without doing it.
     * temperature 0 takes the most likely move (greedy); above 0 the move is
     * drawn from softmax(logits / temperature). Without a temperature,
     * deterministic picks 0 (default) or 1.
     * probs are the network's own probabilities (temperature 1); sampleProbs
     * the distribution the move was drawn from (null when greedy).
     * @returns {{action, joint, direction, probs: Float64Array, sampleProbs, temperature, logits}}
     */
    decide({ deterministic = true, temperature, random = Math.random } = {}) {
        if (temperature === undefined) temperature = deterministic ? 0 : 1;
        const logits = this.policy.logits(this.observation());
        const probs = maskedProbabilities(logits, this.mask);
        const greedy = !(temperature > 0);
        const sampleProbs = greedy ? null
            : temperature === 1 ? probs : maskedProbabilities(logits, this.mask, temperature);
        let action = -1;
        if (greedy) {
            let best = -Infinity;
            for (let a = 0; a < logits.length; a++) {
                if (this.mask[a] && logits[a] > best) { best = logits[a]; action = a; }
            }
        } else {
            let u = random(), acc = 0;
            for (let a = 0; a < sampleProbs.length; a++) {
                if (!this.mask[a]) continue;
                acc += sampleProbs[a];
                action = a;
                if (u < acc) break;
            }
        }
        if (action < 0) return null; // no move possible
        return { action, ...actionMove(action), probs, sampleProbs, temperature: greedy ? 0 : temperature, logits };
    }

    /**
     * Carry out an action (normally from decide()).
     * @returns {{joint, direction, blocked: boolean, revisit: boolean}}
     */
    apply(action) {
        const { joint, direction } = actionMove(action);
        this.steps++;
        if (!this.mask[action]) throw new Error('action not allowed in this shape');
        if (!this.isFree(this.angles, joint, direction)) {
            this.blocked[action] = 1;
            this.blockedCount++;
            return { joint, direction, blocked: true, revisit: false };
        }
        this.angles = twist(this.angles, joint, direction);
        this.mask = actionMask(this.angles);
        const key = this.angles.join(',');
        if (this.policy.blockedMemory) {
            if (!this.blockedAt.has(key)) this.blockedAt.set(key, new Uint8Array(this.mask.length));
            this.blocked = this.blockedAt.get(key);
        } else {
            this.blocked = new Uint8Array(this.mask.length);
        }
        const revisit = this.visited.has(key);
        this.visited.add(key);
        return { joint, direction, blocked: false, revisit };
    }
}
