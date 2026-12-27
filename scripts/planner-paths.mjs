// Paths of the trained planner (src/models/<network>.json, greedy, exact sweep as executor)
// from the straight stick to the shapes of sim/runs/deadend/eval/shapes.json and the named shapes.
// Used by sim/train/robot_moves.py (docs/continuous-control.md, step A).
//   node scripts/planner-paths.mjs [network] > sim/runs/robot/paths.json
import { readFileSync } from 'node:fs';
import { ChainPolicy, NetworkController } from '../src/policy.js';
import { straight } from '../src/kinematics.js';
import { parseNotation } from '../src/notation.js';

const network = process.argv[2] ?? 'deadend';
const root = new URL('../', import.meta.url);
const policy = new ChainPolicy(JSON.parse(readFileSync(new URL(`src/models/${network}.json`, root), 'utf8')));
const shapes = JSON.parse(readFileSync(new URL('sim/runs/deadend/eval/shapes.json', root), 'utf8'))
    .map((s) => ({ name: s.kind, target: s.angles }));
for (const name of ['ball', 'cobra', 'snowflake']) {
    const r = JSON.parse(readFileSync(new URL(`src/replays/${name}.json`, root), 'utf8'));
    shapes.unshift({ name, target: parseNotation(r.meta.target) });
}
const out = [];
for (const s of shapes) {
    const c = new NetworkController(policy);
    c.reset(straight(), s.target);
    const moves = [];
    while (!c.done && c.steps < 200) {
        const d = c.decide();
        if (!d) break;
        if (!c.apply(d.action).blocked) moves.push([d.joint, d.direction]);
    }
    out.push({ name: s.name, target: Array.from(s.target), success: c.done, moves });
}
console.log(JSON.stringify(out));
