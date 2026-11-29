import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { ChainPolicy, NetworkController, actionMask } from '../src/policy.js';
import { straight } from '../src/kinematics.js';
import { parseNotation } from '../src/notation.js';

// test/policy-vectors.json comes from sim/train/export_web.py --vectors: logits
// computed by stable-baselines3 for recorded observations, and the trajectories
// of the most likely action with the exact (kinematic) executor.
const vectors = JSON.parse(readFileSync(new URL('policy-vectors.json', import.meta.url), 'utf8'));
const models = new URL('../src/models/', import.meta.url);

for (const v of vectors) {
    const policy = new ChainPolicy(JSON.parse(readFileSync(new URL(`${v.network}.json`, models), 'utf8')));

    test(`${v.network}: logits match the trained network`, () => {
        assert.ok(v.samples.length > 0);
        for (const s of v.samples) {
            const out = policy.logits(s.obs);
            assert.deepEqual(Array.from(actionMask(s.obs.angles)), s.obs.action_mask, 'end-state mask');
            for (let a = 0; a < out.length; a++) {
                assert.ok(Math.abs(out[a] - s.logits[a]) < 1e-3 * (1 + Math.abs(s.logits[a])),
                    `action ${a}: ${out[a]} vs ${s.logits[a]}`);
            }
        }
    });

    for (const t of v.trajectories) {
        test(`${v.network}: same moves as in Python towards ${t.kind} shape`, () => {
            const c = new NetworkController(policy);
            c.reset(straight(), parseNotation(t.target));
            const moves = [];
            while (!c.done && c.steps < t.moves.length) {
                const d = c.decide();
                c.apply(d.action);
                moves.push([d.joint, d.direction]);
            }
            assert.deepEqual(moves, t.moves);
            assert.equal(c.done, t.success);
        });
    }
}
