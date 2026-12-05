"""Do two joints moving together open paths that one joint at a time cannot?

For each state of a bank (e.g. runs/deadend/bank.json) and each pair of quarter-turn moves on two joints whose
end state is valid but which is blocked one after the other in both orders (exact sweep), try 7 paths in the
(joint i, joint j) angle plane with the exact geometry: both at the same rate, or one joint to 25/50/75 %, the
other all the way, then the rest. Only pairs with at least one joint that still differs from the target.
See docs/continuous-control.md, section 5.

    PYTHONPATH=. python train/two_joint_moves.py runs/deadend/bank.json SECONDS STEP OUT.json OFFSET
(states bank[OFFSET::STEP], stops after SECONDS; the draft used STEP 14 with OFFSET 0 and 7, 560 s each)
"""
import sys, json, time, math, numpy as np
from rubiksnake.executor import KinematicExecutor
from rubiksnake.kinematics import forward_kinematics, is_valid, twist, angle_distance
from rubiksnake.sweep import _axis_rotation, _intersect, RADIUS

def segment_free(cells, rots, i, j, ti, tj, tol=1e-4, max_step=0.05):
    """ti, tj: arrays of angles (rad) along a sampled path."""
    n = len(cells); seg = np.zeros(n, int); seg[i+1:] += 1; seg[j+1:] += 1
    fi = cells[i] - 0.5 * rots[i][:, 2]; ui = rots[i+1][:, 1]
    fj = cells[j] - 0.5 * rots[j][:, 2]; uj = rots[j+1][:, 1]
    Ri = _axis_rotation(ui, ti); Rj = _axis_rotation(uj, tj); S = len(ti)
    P = np.repeat(cells[None], S, 0); R = np.repeat(rots[None], S, 0)
    C = seg == 2; BC = seg >= 1
    P[:, C] = (cells[C] - fj) @ Rj.transpose(0, 2, 1) + fj
    R[:, C] = Rj[:, None] @ rots[C][None]
    P[:, BC] = (P[:, BC] - fi) @ Ri.transpose(0, 2, 1) + fi
    R[:, BC] = Ri[:, None] @ R[:, BC]
    a, b = np.nonzero(seg[:, None] < seg[None, :])
    d2 = ((P[:, a] - P[:, b]) ** 2).sum(-1)
    s_idx, k = np.nonzero(d2 < 4 * RADIUS**2)
    if len(s_idx) == 0: return True
    return not _intersect(R[s_idx, a[k]], P[s_idx, a[k]], R[s_idx, b[k]], P[s_idx, b[k]], tol).any()

def path_free(angles, i, di, j, dj, waypoints):
    cells, rots = forward_kinematics(angles); cells = cells.astype(float); rots = rots.astype(float)
    reach = np.linalg.norm(cells - cells[i], axis=1).max() + np.linalg.norm(cells - cells[j], axis=1).max() + 2
    for (a0, b0), (a1, b1) in zip(waypoints, waypoints[1:]):
        L = max(abs(a1 - a0), abs(b1 - b0)) * math.pi / 2
        S = max(2, math.ceil(L * reach / 0.05))
        f = np.linspace(0, 1, S)
        ti = di * (a0 + (a1 - a0) * f) * math.pi / 2; tj = dj * (b0 + (b1 - b0) * f) * math.pi / 2
        if not segment_free(cells, rots, i, j, ti, tj): return False
    return True

PATHS = {'diag': [(0, 0), (1, 1)]}
for a in (0.25, 0.5, 0.75):
    PATHS[f'i{a}'] = [(0, 0), (a, 0), (a, 1), (1, 1)]
    PATHS[f'j{a}'] = [(0, 0), (0, a), (1, a), (1, 1)]

if __name__ == '__main__':
    bank = json.load(open(sys.argv[1])); limit = float(sys.argv[2]); step = int(sys.argv[3])
    ex = KinematicExecutor(); t0 = time.time()
    st = dict(states=0, seq_blocked_pairs=0, frac_free=0, states_with=0, states_toward=0, by_path={})
    found = []
    for e in bank[int(sys.argv[5])::step]:
        s, tgt = np.array(e['start']), np.array(e['target'])
        free = {(j, d): ex.execute(s, j, d).done for j in range(23) for d in (1, -1) if is_valid(twist(s, j, d))}
        keys = list(free); n = 0; toward = False
        for x in range(len(keys)):
            for y in range(x + 1, len(keys)):
                (i, di), (j, dj) = sorted([keys[x], keys[y]])
                if i == j: continue
                if s[i] == tgt[i] and s[j] == tgt[j]: continue
                end = twist(twist(s, i, di), j, dj)
                if not is_valid(end): continue
                if (free[(i, di)] and ex.execute(twist(s, i, di), j, dj).done) or \
                   (free[(j, dj)] and ex.execute(twist(s, j, dj), i, di).done): continue
                st['seq_blocked_pairs'] += 1
                for name, wp in PATHS.items():
                    if path_free(s, i, di, j, dj, wp):
                        n += 1; st['by_path'][name] = st['by_path'].get(name, 0) + 1
                        found.append(dict(start=e['start'], moves=[[i, di], [j, dj]], path=name))
                        if angle_distance(end, tgt) < angle_distance(s, tgt): toward = True
                        break
        st['states'] += 1; st['frac_free'] += n; st['states_with'] += n > 0; st['states_toward'] += toward
        print(st, f'{time.time()-t0:.0f}s', flush=True)
        if time.time() - t0 > limit: break
    print('FINAL', st); json.dump(found, open(sys.argv[4], 'w'))
