"""Palm-up ORCA v1 scene with a free object (cube or pen), real2sim joint ranges and servo-side gains.

Frame (palm-up model): fingers point to +x, palm normal is +z, thumb/index on -y, pinky on +y.
The original ORCA wrist tower is kept only as a non-colliding visual (the real hand has a different
Feetech wrist base; add `wrist_block_mm` once its height above the palm is measured).
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from .params import MODEL, HandParams, JOINTS, ROOT

PEN_JSON = ROOT / 'assets/objects_v4/pen.json'
PALM_CENTER = np.array([.149, .05])   # palm-up frame, metres
FINGERS = ('thumb', 'index', 'middle', 'ring', 'pinky')


@dataclass
class SceneConfig:
    obj: str = 'cube'                 # 'cube' | 'pen' | 'none'
    cube_size: float = .055
    cube_mass: float = .049           # 15% infill PLA estimate for 55 mm; replace with the weighed value
    pen_mass: float | None = None     # None: pen.json nominal
    friction: float = .8
    timestep: float = .005
    solver: str = 'Newton'
    iterations: int = 30
    ls_iterations: int = 40
    lock_thumb_dip: bool = False
    wrist_block_mm: float | None = None   # height of the real wrist base above the palm top
    # slanted wrist wall measured on the real hand 2026-12-02 from tag 320 (20 mm, lies on it): a plane through
    # wall_point_mm (relative to palm centre x/y and palm top z) with inward normal wall_normal; collides with the cube only
    wrist_wall: bool = False
    wall_point_mm: tuple = (-60.0, -7.0, 26.0)
    wall_normal: tuple = (0.82, 0.0, 0.57)
    gravity_up: tuple = (0.0, 0.0, 1.0)   # true "up" in the palm frame (real hand: (0.04, 0.011, 0.999) by the D435i IMU)
    remove_collision: tuple = ()          # collision meshes to drop, by name substring (e.g. "thumb_dp_skin": the thumb-tip silicone pad came off)
    palm_decomp: bool = False             # palm collision = convex decomposition (keeps the palm cup) instead of one hull
    kp: float = 8.0
    force_limit: float = .30
    damping: float = .03
    armature: float = .001
    frictionloss: float = .001


@dataclass
class SceneInfo:
    xml: str
    q: np.ndarray        # qpos addresses of the 16 joints (JOINTS order)
    v: np.ndarray
    act: np.ndarray
    oq: int = -1
    ov: int = -1
    obody: int = -1
    ogeoms: np.ndarray = field(default_factory=lambda: np.zeros(0, int))
    finger_of_geom: np.ndarray = field(default_factory=lambda: np.zeros(0, int))  # -1 / 0..4 per geom
    palm_geoms: np.ndarray = field(default_factory=lambda: np.zeros(0, int))
    palm_top: float = .1564


def _pen_parts():
    pen = json.loads(PEN_JSON.read_text())
    return pen, pen['collision_parts']


def build(params: HandParams, cfg: SceneConfig):
    root = ET.parse(MODEL).getroot()
    for mesh in root.findall('asset/mesh'):
        mesh.set('file', str((MODEL.parent / mesh.get('file')).resolve()))
    if cfg.palm_decomp:   # MuJoCo collides with a mesh hull: replace each palm collision mesh by its convex parts
        import json as _json
        dec = ROOT / "assets/palm_decomp"
        parts = _json.loads((dec / "info.json").read_text())
        asset = root.find("asset")
        for body in root.iter("body"):
            if body.get("name") != "right_palm":
                continue
            for g in list(body.findall("geom")):
                src = (g.get("mesh") or "").replace("_mesh", "")
                if g.get("class") == "right_collision" and src in parts:
                    body.remove(g)
                    for k, f in enumerate(parts[src]["parts"]):
                        mn = f"{src}_part{k:02d}"
                        ET.SubElement(asset, "mesh", name=mn, file=str(dec / f))
                        ng = ET.SubElement(body, "geom", **{kk: vv for kk, vv in g.attrib.items() if kk != "mesh"})
                        ng.set("mesh", mn)
    if cfg.remove_collision:
        for body in root.iter('body'):
            for g in list(body.findall('geom')):
                if g.get('class') == 'right_collision' and any(k in (g.get('mesh') or '') for k in cfg.remove_collision):
                    body.remove(g)
    for body in root.iter('body'):
        if body.get('name') == 'right_tower':
            for g in body.findall('geom'):
                if g.get('class') == 'right_collision':
                    g.set('contype', '0'); g.set('conaffinity', '0')
                else:
                    g.set('rgba', '.35 .38 .42 .3')
    up = np.asarray(cfg.gravity_up, float); up /= np.linalg.norm(up)
    ET.SubElement(root, 'option', timestep=str(cfg.timestep), integrator='implicitfast', solver=cfg.solver,
                  iterations=str(cfg.iterations), ls_iterations=str(cfg.ls_iterations), cone='pyramidal',
                  gravity=' '.join(f'{-9.81 * v:.5f}' for v in up))
    vis = ET.SubElement(root, 'visual')
    ET.SubElement(vis, 'global', offwidth='1280', offheight='960')
    eq = ET.SubElement(root, 'equality')
    ET.SubElement(eq, 'joint', joint1='right_wrist', polycoef='0 0 0 0 0')   # wrist held at its ref angle
    if cfg.lock_thumb_dip:
        ET.SubElement(eq, 'joint', joint1='right_thumb_dip', polycoef='0 0 0 0 0')
    world = root.find('worldbody')
    ET.SubElement(world, 'light', pos='.3 -.2 .8', dir='-.3 .25 -1', diffuse='.8 .8 .8')
    ET.SubElement(world, 'geom', name='floor', type='plane', size='1 1 .01', rgba='.9 .9 .88 1')
    if cfg.wrist_block_mm:
        h = cfg.wrist_block_mm / 1000
        top = .1564 + h
        ET.SubElement(world, 'geom', name='wrist_block', type='box', pos=f'.075 .04 {top - .03}',
                      size='.018 .055 .03', rgba='.2 .2 .22 1')
    if cfg.wrist_wall:
        n = np.asarray(cfg.wall_normal, float); n /= np.linalg.norm(n)
        T = np.array([PALM_CENTER[0], PALM_CENTER[1], .1564]) + np.asarray(cfg.wall_point_mm) / 1000
        hx = .03
        c = T - n * hx
        phi = float(np.arctan2(-n[2], n[0]))                # rad (compiler angle=radian): box +x face normal onto n
        ET.SubElement(world, 'geom', name='wrist_wall', type='box', pos=' '.join(f'{v:.5f}' for v in c),
                      size=f'{hx} .06 .06', euler=f'0 {phi:.3f} 0', contype='2', conaffinity='2', rgba='.2 .2 .22 1')
    if cfg.obj == 'cube':
        h = cfg.cube_size / 2
        b = ET.SubElement(world, 'body', name='object', pos=f'{PALM_CENTER[0]} {PALM_CENTER[1]} {.1564 + h + .005}')
        ET.SubElement(b, 'freejoint', name='object_free')
        og = ET.SubElement(b, 'geom', name='object_geom', type='box', size=f'{h} {h} {h}', mass=str(cfg.cube_mass),
                           friction=f'{cfg.friction} .005 .0001', condim='4', rgba='.96 .78 .35 1')
        if cfg.wrist_wall:
            og.set('contype', '3'); og.set('conaffinity', '3')
        # Non-colliding face colours matching tag IDs: +x red(0) +y green(2) +z blue(4)
        for axis, color in ((0, '.85 .15 .1 1'), (1, '.15 .7 .3 1'), (2, '.15 .4 .9 1')):
            p = np.zeros(3); p[axis] = h + .0002
            s = np.full(3, h * .8); s[axis] = .0002
            ET.SubElement(b, 'geom', type='box', pos=' '.join(map(str, p)), size=' '.join(map(str, s)),
                          rgba=color, contype='0', conaffinity='0', mass='0', group='2')
    elif cfg.obj == 'pen':
        pen, parts = _pen_parts()
        mass = cfg.pen_mass or pen['nominal_mass_kg']
        vol = sum(p['volume_m3'] for p in parts)
        b = ET.SubElement(world, 'body', name='object', pos='.18 .04 .25')
        ET.SubElement(b, 'freejoint', name='object_free')
        for i, part in enumerate(parts):
            ET.SubElement(root.find('asset'), 'mesh', name=f'pen_mesh_{i}', scale='1 1 1',
                          vertex=' '.join(map(str, np.asarray(part['vertices_m']).ravel())),
                          face=' '.join(map(str, np.asarray(part['triangles']).ravel())))
            color = '.85 .12 .1 1' if i == 0 else '.1 .45 .9 1' if i == len(parts) - 1 else '.88 .72 .25 1'
            ET.SubElement(b, 'geom', name=f'object_geom_{i}', type='mesh', mesh=f'pen_mesh_{i}',
                          mass=str(mass * part['volume_m3'] / vol), friction=f'{cfg.friction} .005 .0001',
                          condim='4', rgba=color)
    xml = ET.tostring(root, encoding='unicode')
    m = mujoco.MjModel.from_xml_string(xml)

    # Real2sim ranges, servo-side gains and joint parameters (numeric edits after compile).
    q = np.array([m.joint('right_' + j).qposadr[0] for j in JOINTS])
    v = np.array([m.joint('right_' + j).dofadr[0] for j in JOINTS])
    act = np.array([m.actuator('right_' + j + '_actuator').id for j in JOINTS])
    for i, j in enumerate(JOINTS):
        jid = m.joint('right_' + j).id
        m.jnt_range[jid] = [params.lower[i], params.upper[i]]
        m.actuator_ctrlrange[act[i]] = [params.lower[i], params.upper[i]]
        m.actuator_gainprm[act[i], 0] = cfg.kp
        m.actuator_biasprm[act[i], 1] = -cfg.kp
        m.actuator_forcerange[act[i]] = [-cfg.force_limit, cfg.force_limit]
        m.dof_damping[v[i]] = cfg.damping
        m.dof_armature[v[i]] = cfg.armature
        m.dof_frictionloss[v[i]] = cfg.frictionloss

    finger = np.full(m.ngeom, -1, dtype=int)
    palm = []
    for g in range(m.ngeom):
        name = m.body(m.geom_bodyid[g]).name or ''
        for k, f in enumerate(FINGERS):
            if f'right_{f}_' in name:
                finger[g] = k
        if name == 'right_palm' and m.geom_contype[g]:
            palm.append(g)
    info = SceneInfo(xml=xml, q=q, v=v, act=act, finger_of_geom=finger, palm_geoms=np.array(palm))
    if cfg.obj != 'none':
        info.oq = int(m.joint('object_free').qposadr[0]); info.ov = int(m.joint('object_free').dofadr[0])
        info.obody = int(m.body('object').id)
        info.ogeoms = np.array([g for g in range(m.ngeom) if m.geom_bodyid[g] == info.obody and m.geom_contype[g]])
    return m, info


def rest_pose(kind='open'):
    """Joint vector (JOINTS order) for simple scripted poses; neutral = model ref angles."""
    spec = json.loads((ROOT / 'assets/v1_right.json').read_text())
    neutral = dict(zip(spec['joint_names'], spec['neutral']))
    q = np.array([neutral[j] for j in JOINTS], dtype=float)
    idx = {j: i for i, j in enumerate(JOINTS)}
    if kind == 'cupped':
        for f in ('index', 'middle', 'ring', 'pinky'):
            q[idx[f + '_mcp']] = .45
            q[idx[f + '_pip']] = .4
        q[idx['thumb_mcp']], q[idx['thumb_abd']], q[idx['thumb_pip']] = .2, -.65, .2
    return q
