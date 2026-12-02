"""Cube reorientation policy on the real ORCA hand. Run from this folder (deploy/).

  check   read-only: servo positions vs usable range, temperatures, voltage, registers, asset checksums
  rest    torque on, move slowly to the cupped rest pose, hold until Enter (place the cube, calibrate cameras)
  shadow  torque OFF; tracker + policy run at 20 Hz on real readings and print what they would command
  live    rest pose -> place the cube -> Enter -> policy + planner at 20 Hz -> torque off at the end

`rest` and `live` move the hand. Ctrl-C at any time: torque off, torque-limit register back to 10 %.
Logs: runs/<mode>-<time>/ (steps.npz + events.json).
Tasks for live/shadow (in order; default = random targets until --seconds):
  --prims yaw_plus yaw_minus roll_to_wrist   single trained primitives (best first test)
  --goals 2 5 1                              tag id that should end on top, planner picks the primitives
"""
from __future__ import annotations

import argparse
import hashlib
import json
import signal
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from cube_deploy.core import (ASSETS, FACE_AXES, PRIM_NAMES, Controller, Planner, Policy, load_constants,  # noqa: E402
                              quat_angle, quat_conj, quat_mul, quat_to_mat)

TRAINING_MAPPING_SHA = '5af66cf9728236a62eda4b9ea459c9728fc6fdbc28c7a221b8d41c1c41f9ca91'
# mappings checked against the training one (python run.py check prints the per-joint comparison) and accepted
DEFAULT_MAPPING = ASSETS / 'joint_mapping_20261201b.json'
ACCEPTED_MAPPINGS = {
    '359f975b80ccacc0b072708a4cbd647e9238abc902762ec8868918171ee7a8ea': 'two-camera alignment of 2026-12-01 evening (algorithms/real2sim_alignment)',
}
FAKE = {}          # tests inject a fake serial transport / tracker here


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def deg(x):
    return np.degrees(x)


class Logger:
    def __init__(self, mode):
        self.dir = HERE / 'runs' / f'{mode}-{time.strftime("%Y%m%d-%H%M%S")}'
        self.dir.mkdir(parents=True, exist_ok=True)
        self.rows, self.events = [], []

    def row(self, **k):
        self.rows.append(k)

    def event(self, msg, **k):
        self.events.append(dict(t=time.time(), msg=msg, **k))
        print(f'[{time.strftime("%H:%M:%S")}] {msg}', flush=True)

    def save(self, meta):
        (self.dir / 'events.json').write_text(json.dumps(dict(meta=meta, events=self.events), indent=1, default=str))
        if self.rows:
            np.savez_compressed(self.dir / 'steps.npz', **{k: np.array([r[k] for r in self.rows]) for k in self.rows[0]})
        print('log:', self.dir, flush=True)


MAPPING_ARG = {}    # set from --mapping / --accept-mapping in main()


def mapping_report(path, const):
    """Per-joint comparison of a joint mapping with the one the policy was trained with (usable range in model rad)."""
    import math
    tr = {j['joint'].replace('right_', ''): j for j in json.loads((ASSETS / 'joint_mapping.json').read_text())['joints']}
    nw = {j['joint'].replace('right_', ''): j for j in json.loads(Path(path).read_text())['joints']}
    rows, worst = [], 0.0
    for i, name in enumerate(const['joints']):
        a, b = tr[name], nw[name]
        rng = lambda m: sorted(m['rad_per_tick'] * t + m['offset_rad'] for t in m['usable_ticks'])
        lo_n, hi_n = rng(b)
        lo_t, hi_t = const['lower'][i], const['upper'][i]
        # same encoder reading -> angle difference at the middle of the old usable range
        mid = sum(a['usable_ticks']) / 2
        dq = (b['rad_per_tick'] * mid + b['offset_rad']) - (a['rad_per_tick'] * mid + a['offset_rad'])
        short = max(0.0, lo_n - lo_t) + max(0.0, hi_t - hi_n)       # training range the new usable range no longer covers
        worst = max(worst, abs(math.degrees(dq)))
        rows.append((name, math.degrees(dq), math.degrees(short), b['servo_id'] == a['servo_id']))
    return rows, worst


def open_hand(const):
    from cube_deploy.hand import HandIO
    mapping = Path(MAPPING_ARG.get('path') or DEFAULT_MAPPING)
    s = sha(mapping)
    if s in ACCEPTED_MAPPINGS and not MAPPING_ARG.get('report'):
        print(f'joint mapping: {mapping.name} (sha {s[:12]}, accepted: {ACCEPTED_MAPPINGS[s]})')
    elif s != TRAINING_MAPPING_SHA:
        rows, worst = mapping_report(mapping, const)
        print(f'joint mapping {mapping} (sha {s[:12]}) is NOT the one the policy was trained with ({TRAINING_MAPPING_SHA[:12]}):')
        print(f'  {"joint":12s} {"angle change at same ticks":>27s} {"training range not covered":>27s}')
        for name, dq, short, same_id in rows:
            print(f'  {name:12s} {dq:+26.1f}d {short:26.1f}d' + ('' if same_id else '  SERVO ID CHANGED'))
        if not all(r[3] for r in rows):
            raise SystemExit('servo ids differ between mappings: stop')
        if not (MAPPING_ARG.get('accept') or s in ACCEPTED_MAPPINGS):
            raise SystemExit('re-run with --accept-mapping to use this mapping (the policy itself is unchanged; '
                             'joint angles are converted with the new mapping)')
        print(f'  accepted (largest change {worst:.1f} deg)')
    return HandIO(const['joints'], mapping, stop_margin=MAPPING_ARG.get('stop_margin', 0)).open(transport=FAKE.get('transport'))


def make_guard(hand, a):
    from cube_deploy.hand import Guard
    return Guard(len(hand.ids), hand.lo_ticks, hand.hi_ticks, temp_max=a.temp_max, cur_sustain_ma=a.cur_sustain_ma,
                 cur_sustain_s=a.cur_sustain_s)


def make_tracker(a, log_dir=None):
    if 'tracker' in FAKE:
        return FAKE['tracker']
    from cube_deploy.tracker import CubeTracker
    if a.record and log_dir is not None:      # camera frames with detections, 10 per second per camera, half size
        return CubeTracker(a.calib, exposure=a.exposure, save_dir=str(Path(log_dir) / 'frames'), save_every=0.1, save_scale=0.5,
                           save_raw=True)
    return CubeTracker(a.calib, exposure=a.exposure)


class Tasks:
    """Queue of final orientations: ('prim', k) one trained primitive, ('tag', id) tag on top, ('random',)."""

    def __init__(self, a, planner, rng):
        self.planner, self.rng = planner, rng
        if a.prims:
            self.q = [('prim', PRIM_NAMES.index(p)) for p in a.prims]
        elif a.goals:
            self.q = [('tag', int(g)) for g in a.goals]
        else:
            self.q = None    # random forever

    def next(self, cur):
        if self.q is None:
            t = int(self.rng.integers(24))
            while t == cur:
                t = int(self.rng.integers(24))
            return t
        if not self.q:
            return None
        kind, v = self.q.pop(0)
        if kind == 'prim':
            return int(self.planner.nxt[cur, v])
        cands = [i for i in range(24) if quat_to_mat(self.planner.A[i])[2, FACE_AXES[v][0]] * FACE_AXES[v][1] > .9]
        cands = [i for i in cands if i != cur] or cands
        return min(cands, key=lambda i: self.planner.dist[cur, i])


# ------------------------------------------------------------------ check
def mode_check(a, const):
    print('policy  :', const['checkpoint'], 'update', const['update'])
    print('assets  : policy.npz', sha(ASSETS / 'policy.npz')[:12], '| deploy_constants', sha(ASSETS / 'deploy_constants.json')[:12])
    hand = open_hand(const)
    try:
        st = hand.read_state()
        rest_t = hand.rad_to_ticks(const['rest'])
        print(f'\n{"joint":12s} {"id":>3s} {"ticks":>6s} {"usable":>11s} {"q deg":>7s} {"rest":>6s} {"V":>5s} {"C":>3s} {"TL":>4s} {"torq":>4s}  note')
        bad = []
        for i, j in enumerate(hand.joints):
            sid = hand.ids[i]
            try:
                reg = hand.read_registers(sid)
            except Exception as ex:   # noqa: BLE001
                reg = dict(torque='?', torque_limit='?'); bad.append(f'{j}: register read failed ({ex})')
            if not st['ok'][i]:
                print(f'{j:12s} {sid:3d}  NO REPLY'); bad.append(f'{j}: no reply'); continue
            inside = hand.lo_ticks[i] - 10 <= st['ticks'][i] <= hand.hi_ticks[i] + 10
            note = ('' if inside else 'OUT OF USABLE RANGE ') + (f'fault {st["err"][i]}' if st['err'][i] else '')
            if note:
                bad.append(f'{j}: {note}')
            print(f'{j:12s} {sid:3d} {st["ticks"][i]:6d} {hand.lo_ticks[i]:5d}-{hand.hi_ticks[i]:<5d} {deg(st["rad"][i]):7.1f} '
                  f'{deg(const["rest"][i]):6.1f} {st["volt"][i]:5.1f} {st["temp"][i]:3d} {reg["torque_limit"]!s:>4s} {reg["torque"]!s:>4s}  {note}')
        print(f'\nwrist (id 17) ticks: {st["wrist_ticks"]}  (training keeps the wrist rigid: make sure it cannot move)')
        print('rest pose (ticks)  :', ' '.join(f'{j}={t}' for j, t in zip(hand.joints, rest_t.tolist())))
        print('\nRESULT:', 'OK' if not bad else 'PROBLEMS:\n  ' + '\n  '.join(bad))
    finally:
        hand.close()


# ------------------------------------------------------------------ rest
def mode_rest(a, const):
    log = Logger('rest')
    hand = open_hand(const)
    guard = make_guard(hand, a)
    meta = dict(mode='rest', args=vars(a))
    try:
        log.event(f'moving slowly to the cupped rest pose (torque limit {a.move_tl}, 300 ticks/s)')
        st, goal = hand.go_to(const['rest'], guard, tl_move=a.move_tl)
        err = np.abs(st['ticks'] - goal)
        hand.arm_for_policy(goal, a.torque_limit)
        log.event(f'at rest (max error {err.max()} ticks, {hand.joints[int(err.argmax())]}); holding with torque limit '
                  f'{a.torque_limit}. Place the cube (ID4 up, ID0 toward the fingertips), calibrate, then Enter / Ctrl-C.')
        t0 = time.monotonic(); last = 0
        while a.hold_seconds is None or time.monotonic() - t0 < a.hold_seconds:
            st = hand.read_state(include_wrist=False)
            guard.check(st, hand.joints, time.monotonic() - t0)
            if time.monotonic() - last > 2:
                last = time.monotonic()
                print(f'holding: max error {np.abs(st["ticks"] - goal).max()} ticks, max current {st["cur_ma"].max():.0f} mA, '
                      f'max temp {st["temp"].max()} C', flush=True)
            if _enter_pressed():
                break
            time.sleep(.05)
    except KeyboardInterrupt:
        log.event('Ctrl-C')
    except Exception as ex:   # noqa: BLE001
        log.event(f'ABORT: {ex!r}'); meta['abort'] = repr(ex)
    finally:
        hand.restore_safe()
        log.event('torque off, torque limit back to 10 %')
        hand.close()
        log.save(meta)


# ------------------------------------------------------------------ shadow / live
def run_loop(a, const, live):
    log = Logger('live' if live else 'shadow')
    planner, policy = Planner(), (Policy(a.policy) if a.policy else Policy())
    if a.policy:
        print('policy file:', a.policy)
    ctl = Controller(const, policy, planner)
    rng = np.random.default_rng(a.seed)
    home = np.array(const['home_m']); palm_top = const['palm_top_z']
    settled = const['settled_start']['randomize_0']
    tr = make_tracker(a, log.dir); tr.start()
    hand = open_hand(const)
    guard = make_guard(hand, a)
    meta = dict(mode='live' if live else 'shadow', args=vars(a), checkpoint=const['checkpoint'], calib=a.calib)
    armed = False
    t_wait = time.monotonic()
    try:
        if live:
            log.event(f'moving slowly to the cupped rest pose (torque limit {a.move_tl}, 300 ticks/s)')
            st, rest_ticks = hand.go_to(const['rest'], guard, tl_move=a.move_tl)
            err = np.abs(st['ticks'] - rest_ticks)
            hand.arm_for_policy(rest_ticks, a.torque_limit)
            armed = True
            log.event(f'holding rest (max error {err.max()} ticks); torque limit {a.torque_limit}, acc/speed registers 0 '
                      '(the configuration real2sim measured)')
        log.event('put the cube in the cup: ID4 up, ID0 toward the fingertips, let go. Press Enter to start (Ctrl-C aborts).')
        # ---- wait for a good start (guard keeps running while the hand holds) ----
        still = []          # (t, pos, quat) for --auto-start
        while True:
            st = hand.read_state(include_wrist=False)
            guard.check(st, hand.joints, time.monotonic() - t_wait)
            c = tr.latest()
            if c is None:
                print('\rcube not seen yet ...' + ' ' * 40, end='', flush=True)
            else:
                dp = 1000 * np.linalg.norm(c['pos'] - np.array(settled['pos_mean']))
                dq = deg(quat_angle(quat_mul(c['quat'], quat_conj(np.array(settled['quat_mean'])))))
                print(f'\rcube {dp:5.1f} mm / {dq:5.1f} deg from the training start pose; {planner.describe(planner.index(c["quat"]))}; '
                      f'tags {c["ntags"]}   ', end='', flush=True)
            if (a.yes and c is not None) or (_enter_pressed() and c is not None):
                break
            if a.auto_start and c is not None:
                now = time.monotonic()
                still = [x for x in still if now - x[0] <= a.auto_start] + [(now, c['pos'].copy(), c['quat'].copy())]
                steady = all(1000 * np.linalg.norm(p - c['pos']) < 3 and deg(quat_angle(quat_mul(q, quat_conj(c['quat'])))) < 4
                             for _, p, q in still)
                d_set = 1000 * np.linalg.norm(c['pos'] - np.array(settled['pos_mean']))
                q_set = np.array(settled['quat_mean'])
                if a.start_any_yaw:   # only the tilt matters: angle between world up and the closest cube axis
                    R_c = quat_to_mat(c['quat'])
                    dev = deg(np.arccos(np.clip(np.abs(R_c[2]).max(), -1, 1)))
                else:
                    dev = min(deg(quat_angle(quat_mul(c['quat'], quat_conj(quat_mul(q_set, Ak))))) for Ak in planner.A)
                near = d_set < a.start_tol_mm and dev < a.start_tol_deg      # same limits as calib verify
                if not (steady and near):
                    still = [still[-1]]
                elif now - still[0][0] >= a.auto_start - 0.15:
                    print(f'\ncube still in the cup for {a.auto_start:.1f} s: starting', flush=True)
                    break
            time.sleep(.1)
        print()
        c = tr.latest()
        off = 1000 * np.linalg.norm(c['pos'] - home)
        if off > max(30.0, a.start_tol_mm + 8):
            raise RuntimeError(f'cube is {off:.0f} mm from the palm centre: put it in the cup first')
        tasks = Tasks(a, planner, rng)
        st = hand.read_state(include_wrist=False)
        cur = planner.index(c['quat'])
        target = tasks.next(cur)
        ctl.reset(st['rad'], c['pos'], c['quat'], target, target_rad=const['rest'])
        last_seq = c['seq']
        log.event(f'start: cube {planner.describe(cur)} -> {planner.describe(target)} ({planner.dist[cur, target]} primitives)')
        reached, overruns, dt = 0, 0, 1.0 / const['control_hz']
        t_start = time.monotonic(); next_t = t_start; last_print = 0.0
        meta['t_start_mono'] = t_start           # camera frames are stamped with time.monotonic() too
        if hasattr(tr, 'intrinsics') and hasattr(tr, 'serials'):
            meta['intrinsics'] = {s: tr.intrinsics(s) for s in tr.serials}
        if 'tracker' not in FAKE and Path(a.calib).exists():
            meta['calib_data'] = json.loads(Path(a.calib).read_text())
        for k in range(int(a.seconds * const['control_hz'])):
            act, target_rad = ctl.act()
            sent = hand.send_rad(target_rad) if live else hand.rad_to_ticks(target_rad)
            next_t += dt
            slack = next_t - time.monotonic()
            if slack > 0:
                time.sleep(slack)
            else:
                overruns += 1
                next_t = time.monotonic()
            st = hand.read_state(include_wrist=False)
            guard.check(st, hand.joints, time.monotonic() - t_start)
            c = tr.latest()
            fresh = c is not None and c['seq'] != last_seq
            if fresh:
                last_seq = c['seq']
            res = ctl.observe(st['rad'], (c['pos'], c['quat']) if fresh else None)
            log.row(t=time.monotonic() - t_start, ticks=st['ticks'], q=st['rad'], target=target_rad, sent=sent, action=act,
                    cube_pos=ctl.vis_pos.copy(), cube_quat=ctl.vis_quat.copy(), age=ctl.age, goal=ctl.goal.copy(), prim=ctl.prim,
                    dist=res['dist'], success=res['success'], cur_ma=st['cur_ma'], temp=st['temp'], ok=st['ok'],
                    target_idx=ctl.target_idx, fresh=fresh, reached=reached)
            if res['reached_target']:
                reached += 1
                cur = planner.index(ctl.vis_quat)
                target = tasks.next(cur)
                if target is None:
                    log.event(f'all tasks done: {reached} reached at {time.monotonic() - t_start:.1f} s'); break
                ctl.new_target(target, st['rad'])
                log.event(f'reached {reached} at {time.monotonic() - t_start:.1f} s; next {planner.describe(target)}')
            pos = ctl.vis_pos
            if ctl.age > a.max_tracker_age:
                log.event(f'cube not seen for {ctl.age} steps: stopping'); break
            if pos[2] < palm_top - .02 or np.linalg.norm(pos[:2] - home[:2]) > .09:
                log.event(f'cube left the hand (offset {np.round(1000 * (pos - home)).astype(int).tolist()} mm): stopping'); break
            if time.monotonic() - last_print > .5:
                last_print = time.monotonic()
                print(f'{last_print - t_start:6.1f}s {PRIM_NAMES[ctl.prim]:13s} error {deg(res["dist"]):5.1f} deg  reached {reached}  '
                      f'tracker age {ctl.age}  max current {st["cur_ma"].max():4.0f} mA  max temp {st["temp"].max()} C  '
                      f'overruns {overruns}', flush=True)
        el = time.monotonic() - t_start
        log.event(f'done: {reached} reached in {el:.1f} s ({60 * reached / max(el, 1e-6):.1f}/min), loop overruns {overruns}')
        meta.update(reached=reached, seconds=el, overruns=overruns)
    except KeyboardInterrupt:
        log.event('Ctrl-C'); meta['abort'] = 'ctrl-c'
    except Exception as ex:   # noqa: BLE001
        log.event(f'ABORT: {ex!r}'); meta['abort'] = repr(ex)
    finally:
        if armed:
            try:
                st = hand.read_state(include_wrist=False)
                hand.send_ticks(st['ticks'])    # freeze where the fingers are before relaxing
                time.sleep(.3)
            except Exception:   # noqa: BLE001
                pass
        if live:
            hand.restore_safe()
            log.event('torque off, torque limit back to 10 %')
        hand.close()
        tr.stop()
        log.save(meta)
    return meta


def _enter_pressed():
    import select
    if not sys.stdin or not sys.stdin.isatty():
        return False
    r, _, _ = select.select([sys.stdin], [], [], 0)
    if r:
        sys.stdin.readline()
        return True
    return False


def parse(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('mode', choices=['check', 'rest', 'shadow', 'live'])
    ap.add_argument('--calib', default=str(HERE / 'calib/latest.json'), help='camera calibration written by cube_deploy.calib')
    ap.add_argument('--seconds', type=float, default=60)
    ap.add_argument('--prims', nargs='*', choices=PRIM_NAMES, help='run these single primitives in order')
    ap.add_argument('--goals', nargs='*', help='tag ids that should end on top, in order (e.g. 2 5 1)')
    ap.add_argument('--torque-limit', type=int, default=500, help='torque-limit register during the policy (500 = as real2sim measured)')
    ap.add_argument('--move-tl', type=int, default=300, help='torque-limit register while moving slowly to rest')
    ap.add_argument('--temp-max', type=int, default=65)
    ap.add_argument('--cur-sustain-ma', type=float, default=1500, help='abort if a servo draws more than this ...')
    ap.add_argument('--cur-sustain-s', type=float, default=3.0, help='... for this long (pressing on the cube is normal; this only catches a stalled finger)')
    ap.add_argument('--max-tracker-age', type=int, default=20, help='stop if no fresh cube pose for this many steps (20 = 1 s)')
    ap.add_argument('--hold-seconds', type=float, default=None, help='rest mode: release after this many seconds')
    ap.add_argument('--exposure', type=float, default=None, help='manual RGB exposure for the cameras (default auto); smaller = less motion blur, darker')
    ap.add_argument('--mapping', default=None, help=f'joint mapping json (default: {DEFAULT_MAPPING.name})')
    ap.add_argument('--stop-margin', type=int, default=20, help='keep joint commands this many ticks inside the usable range (mechanical stops)')
    ap.add_argument('--accept-mapping', action='store_true', help='allow a mapping that differs from the training one')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--yes', action='store_true', help='start as soon as the cube is seen (no Enter)')
    ap.add_argument('--auto-start', type=float, default=None, metavar='S',
                    help='start once the cube has stayed still (<3 mm, <4 deg) for S seconds in the sim settled spot '
                         '(within --start-tol-mm and --start-tol-deg of the settled pose, any face up)')
    ap.add_argument('--policy', default=None, help='policy npz (default assets/policy.npz = cube-p6 final)')
    ap.add_argument('--record', action='store_true', help='save camera frames (10/s per camera) into the run folder')
    ap.add_argument('--start-tol-mm', type=float, default=15.0)
    ap.add_argument('--start-tol-deg', type=float, default=12.0)
    ap.add_argument('--start-any-yaw', action='store_true', help='auto-start: ignore the rotation about the vertical, '
                    'require only position and tilt (< --start-tol-deg) to be in range')
    return ap.parse_args(argv)


def _sigterm(signum, frame):
    raise KeyboardInterrupt      # kill / timeout -> same safe stop as Ctrl-C (freeze, torque off, TL 10 %)


def main(argv=None):
    a = parse(argv)
    try:
        signal.signal(signal.SIGTERM, _sigterm)
    except ValueError:           # not in the main thread (tests)
        pass
    const = load_constants()
    MAPPING_ARG.clear(); MAPPING_ARG.update(path=a.mapping, accept=a.accept_mapping, stop_margin=a.stop_margin,
                                            report=a.mode == 'check')
    if a.mode == 'check':
        return mode_check(a, const)
    if a.mode == 'rest':
        return mode_rest(a, const)
    if 'tracker' not in FAKE and not Path(a.calib).exists():
        raise SystemExit(f'no camera calibration at {a.calib}: run  .venv/bin/python -m cube_deploy.calib  first')
    return run_loop(a, const, live=(a.mode == 'live'))


if __name__ == '__main__':
    main()
