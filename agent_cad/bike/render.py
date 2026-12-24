"""Off-screen renders of an assembly with VTK (pyvista): shaded, lit, one colour per part.
Needs an OpenGL library for off-screen use (libosmesa6 or EGL) in a headless container."""
from __future__ import annotations
import numpy as np


def _mesh(shape, tol):
    import pyvista as pv
    v, t = shape.tessellate(tol, 0.2)
    if not t:
        return None
    V = np.array([(p.X, p.Y, p.Z) for p in v], dtype=float)
    F = np.hstack([np.full((len(t), 1), 3), np.array(t)]).ravel()
    return pv.PolyData(V, F)


VIEWS = {
    "side_drive": ((0, 1, 0), (0, 0, 1)),         # camera on the drive side (-Y, rider's right), looking +Y
    "side_left": ((0, -1, 0), (0, 0, 1)),
    "three_quarter": ((-0.75, 0.9, -0.45), (0, 0, 1)),
    "front": ((-1, 0, -0.05), (0, 0, 1)),
    "top": ((0, 0, -1), (1, 0, 0)),
}


def render(items, path, view="three_quarter", size=(1800, 1200), tol=0.15, zoom=1.0, title=None, focus=None, fit=False):
    """items: [(shape_in_world, rgb[, opacity])], view: key of VIEWS or (direction, up)."""
    import pyvista as pv
    pl = pv.Plotter(off_screen=True, window_size=size)
    pl.set_background("white")
    for it in items:
        shape, rgb = it[0], it[1]
        op = it[2] if len(it) > 2 else 1.0
        m = _mesh(shape, tol)
        if m is not None:
            pl.add_mesh(m, color=rgb, smooth_shading=True, split_sharp_edges=True, specular=0.25, specular_power=20, opacity=op)
    d, up = VIEWS[view] if isinstance(view, str) else view
    pl.enable_parallel_projection()
    b = pl.bounds
    c = np.array(focus) if focus is not None else np.array([(b[0] + b[1]) / 2, (b[2] + b[3]) / 2, (b[4] + b[5]) / 2])
    d = np.array(d, float); d /= np.linalg.norm(d)
    pl.camera.focal_point = c
    pl.camera.position = c - d * 4000
    pl.camera.up = up
    pl.reset_camera()
    if focus is not None:                       # reset_camera aims at the middle of the whole scene
        pl.camera.focal_point = c
        pl.camera.position = c - d * 4000
        pl.renderer.ResetCameraClippingRange()
    if size[0] > size[1]:                       # parallel scale is the half height: keep tall parts in the picture
        up_ = np.array(up, float) - np.dot(up, d) * d
        ext = np.array([b[1] - b[0], b[3] - b[2], b[5] - b[4]])
        pl.camera.parallel_scale = max(pl.camera.parallel_scale, 0.54 * float(np.abs(up_ / np.linalg.norm(up_)) @ ext)) if fit else pl.camera.parallel_scale
    pl.camera.zoom(zoom)
    pl.enable_anti_aliasing("ssaa")
    if title:
        pl.add_text(title, position="upper_left", font_size=12, color="black")
    pl.screenshot(path)
    pl.close()
    return path
