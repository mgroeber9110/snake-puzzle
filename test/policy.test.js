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

test('blocked flags are kept per shape only for networks trained with blocked memory', () => {
    const ball = [3, 3, 1, 1, 3, 1, 3, 3, 1, 3, 1, 1, 3, 3, 1, 1, 3, 1, 3, 3, 1, 3, 1];
    for (const keep of [false, true]) {
        // apply() needs no network, only whether it was trained with blocked memory
        const c = new NetworkController({ blockedMemory: keep });
        c.reset(ball, straight());
        // try the Ball's moves until one is blocked, then one that completes, and back
        let blocked = -1, done = -1;
        for (let a = 0; a < c.mask.length && done < 0; a++) {
            if (!c.mask[a]) continue;
            if (c.apply(a).blocked) blocked = a; else done = a;
        }
        assert.ok(blocked >= 0 && done >= 0);
        c.apply(done ^ 1);
        assert.deepEqual(c.angles, ball);
        assert.equal(c.blocked[blocked], keep ? 1 : 0);
    }
});
