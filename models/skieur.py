"""Generate a stylized low-poly skier as a binary STL file.

Coordinates: Y = up, Z = forward (skiing direction), X = right.
Units: meters. Assembled from primitives (boxes, cylinders, spheres);
overlapping solids are fine for slicers and viewers.
"""

import math
import struct

TRIS = []


def add_tri(a, b, c):
    ux, uy, uz = b[0] - a[0], b[1] - a[1], b[2] - a[2]
    vx, vy, vz = c[0] - a[0], c[1] - a[1], c[2] - a[2]
    nx = uy * vz - uz * vy
    ny = uz * vx - ux * vz
    nz = ux * vy - uy * vx
    ln = math.sqrt(nx * nx + ny * ny + nz * nz)
    if ln > 1e-12:
        nx, ny, nz = nx / ln, ny / ln, nz / ln
    TRIS.append(((nx, ny, nz), a, b, c))


def xf(verts, rx, ry, rz, tx, ty, tz):
    def rot(p):
        x, y, z = p
        if rx:
            cy, sy = math.cos(rx), math.sin(rx)
            y, z = y * cy - z * sy, y * sy + z * cy
        if ry:
            cy, sy = math.cos(ry), math.sin(ry)
            x, z = x * cy + z * sy, -x * sy + z * cy
        if rz:
            cz, sz = math.cos(rz), math.sin(rz)
            x, y = x * cz - y * sz, x * sz + y * cz
        return (x, y, z)
    return [tuple(v + t for v, t in zip(rot(p), (tx, ty, tz))) for p in verts]


def add_box(w, h, d, rx=0, ry=0, rz=0, tx=0, ty=0, tz=0):
    hx, hy, hz = w / 2, h / 2, d / 2
    v = [(-hx, -hy, -hz), (hx, -hy, -hz), (hx, -hy, hz), (-hx, -hy, hz),
         (-hx, hy, -hz), (hx, hy, -hz), (hx, hy, hz), (-hx, hy, hz)]
    v = xf(v, rx, ry, rz, tx, ty, tz)
    faces = [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4),
             (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]
    for a, b, c, dd in faces:
        add_tri(v[a], v[b], v[c])
        add_tri(v[a], v[c], v[dd])


def add_cylinder(r, h, n=16, rx=0, ry=0, rz=0, tx=0, ty=0, tz=0):
    """Cylinder of radius r, height h, along Y, with caps."""
    ring = [(r * math.cos(2 * math.pi * i / n), 0, r * math.sin(2 * math.pi * i / n)) for i in range(n)]
    bot = xf(ring, rx, ry, rz, tx, ty, tz)
    top = xf(ring, rx, ry, rz, tx, ty + h, tz)
    for i in range(n):
        j = (i + 1) % n
        add_tri(bot[i], bot[j], top[j])
        add_tri(bot[i], top[j], top[i])
        add_tri(bot[i], top[j], bot[j])
    for j in range(1, n - 1):
        add_tri(top[0], top[j + 1], top[j])
        add_tri(bot[0], bot[j], bot[j + 1])


def add_sphere(r, n=14, tx=0, ty=0, tz=0, squish=1.0):
    base = len(TRIS)
    pts = []
    for i in range(n + 1):
        phi = math.pi * i / n
        row = []
        for j in range(2 * n):
            th = 2 * math.pi * j / (2 * n)
            row.append((r * math.sin(phi) * math.cos(th),
                        r * math.cos(phi) * squish,
                        r * math.sin(phi) * math.sin(th)))
        pts.append(row)
    for i in range(n):
        for j in range(2 * n):
            j2 = (j + 1) % (2 * n)
            a, b = pts[i][j], pts[i][j2]
            c, d = pts[i + 1][j], pts[i + 1][j2]
            if i > 0:
                add_tri(a, b, d)
            if i < n - 1:
                add_tri(a, d, c)
    for i in range(base, len(TRIS)):
        t = TRIS[i]
        TRIS[i] = (t[0],
                   (t[1][0] + tx, t[1][1] + ty, t[1][2] + tz),
                   (t[2][0] + tx, t[2][1] + ty, t[2][2] + tz),
                   (t[3][0] + tx, t[3][1] + ty, t[3][2] + tz))


def seg(p1, p2, r, n=10):
    """Cylinder between two points p1, p2."""
    dx, dy, dz = p2[0] - p1[0], p2[1] - p1[1], p2[2] - p1[2]
    length = math.sqrt(dx * dx + dy * dy + dz * dz)
    if length < 1e-9:
        return
    dot = dy / length  # +Y dotted with normalized dir
    cx, cy, cz = dz, 0.0, -dx  # cross(+Y, dir) = (1*dz - 0*dy, 0*dx - 0*dz, 0*dy - 1*dx)
    cl = math.sqrt(cx * cx + cy * cy + cz * cz)
    base = len(TRIS)
    if cl < 1e-12:
        if dy < 0:
            add_cylinder(r, length, n, rx=math.pi, tx=p1[0], ty=p1[1], tz=p1[2])
        else:
            add_cylinder(r, length, n, tx=p1[0], ty=p1[1], tz=p1[2])
        return
    cx, cy, cz = cx / cl, cy / cl, cz / cl
    ang = math.acos(max(-1.0, min(1.0, dot)))
    add_cylinder(r, length, n)
    ca, sa = math.cos(ang), math.sin(ang)

    def rodrigues(p):
        x, y, z = p
        d = cx * x + cy * y + cz * z
        px = cy * z - cz * y
        py = cz * x - cx * z
        pz = cx * y - cy * x
        return (x * ca + px * sa + d * cx * (1 - ca),
                y * ca + py * sa + d * cy * (1 - ca),
                z * ca + pz * sa + d * cz * (1 - ca))

    p1t = tuple(p1)
    for i in range(base, len(TRIS)):
        t = TRIS[i]
        TRIS[i] = (t[0],
                   tuple(v + m for v, m in zip(rodrigues(t[1]), p1t)),
                   tuple(v + m for v, m in zip(rodrigues(t[2]), p1t)),
                   tuple(v + m for v, m in zip(rodrigues(t[3]), p1t)))


def build_skier():
    # skis: two flat boards with raised tips
    for side in (-1, 1):
        x = side * 0.13
        add_box(0.068, 0.012, 1.55, tx=x, ty=0.006, tz=0.05)
        add_box(0.068, 0.012, 0.18, rx=-math.radians(18), tx=x, ty=0.035, tz=0.83)

    # boots
    for side in (-1, 1):
        add_box(0.09, 0.14, 0.26, tx=side * 0.13, ty=0.09, tz=0.0)

    # legs: crouched, knees forward
    for side in (-1, 1):
        x = side * 0.12
        seg((x, 0.55, -0.10), (x, 0.36, 0.10), 0.048)
        seg((x, 0.36, 0.10), (x, 0.20, -0.02), 0.044)

    # hips / pelvis, leaning forward with the torso
    add_box(0.26, 0.16, 0.18, rx=math.radians(35), tx=0, ty=0.58, tz=-0.12)

    # torso leaning forward
    add_box(0.26, 0.38, 0.17, rx=math.radians(38), tx=0, ty=0.78, tz=-0.04)

    # shoulders
    add_sphere(0.07, 10, -0.16, 0.94, -0.10)
    add_sphere(0.07, 10, 0.16, 0.94, -0.10)

    # arms: shoulders -> elbows -> hands
    for side in (-1, 1):
        sh = (side * 0.17, 0.93, -0.08)
        el = (side * 0.22, 0.72, 0.14)
        hand = (side * 0.20, 0.62, 0.38)
        seg(sh, el, 0.038)
        seg(el, hand, 0.034)
        add_sphere(0.045, 10, hand[0], hand[1], hand[2])

    # poles: hands -> snow behind, with baskets
    for side in (-1, 1):
        hand = (side * 0.20, 0.62, 0.38)
        tip = (side * 0.26, 0.01, -0.28)
        seg(hand, tip, 0.010)
        add_sphere(0.02, 8, side * 0.26, 0.015, -0.30)

    # head, helmet, goggles
    add_sphere(0.10, 14, 0, 1.01, 0.07)
    add_sphere(0.11, 14, 0, 1.04, 0.06, squish=0.85)
    add_box(0.15, 0.05, 0.03, tx=0, ty=1.02, tz=0.16)

    # backpack
    add_box(0.18, 0.22, 0.08, rx=math.radians(38), tx=0, ty=0.82, tz=-0.16)


def write_stl(path):
    with open(path, 'wb') as f:
        f.write(b'low-poly skier'.ljust(80, b' '))
        f.write(struct.pack('<I', len(TRIS)))
        for n, a, b, c in TRIS:
            f.write(struct.pack('<3f', *n))
            f.write(struct.pack('<3f', *a))
            f.write(struct.pack('<3f', *b))
            f.write(struct.pack('<3f', *c))
            f.write(struct.pack('<H', 0))


if __name__ == '__main__':
    build_skier()
    write_stl('/workspace/skieur.stl')
    print(f'triangles: {len(TRIS)}')
    print('written /workspace/skieur.stl')
