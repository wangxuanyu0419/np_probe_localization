# AI-authored; not yet reviewed by a human. See README, section 'How this code was written'.
"""Rigid orientation of a four-shank probe.

The probe is one rigid body. Its insertion axis points straight down (+dv) and its shank-spacing axis
along +ml (larger ml index) before any rotation. Three angles rotate both:

    yaw_deg    about the vertical axis: turns the shank-spacing axis (0 = along ml, positive turns
               it from +ml towards +ap index, i.e. towards posterior);
    pitch_deg  in the ap-dv plane: > 0 tilts the tip anterior;
    roll_deg   in the dv-ml plane: > 0 tilts the tip towards larger ml index (left).

Vectors have components (ap, dv, ml) in the axis directions of :mod:`probe_loc.atlas`.
"""
from __future__ import annotations

import numpy as np

N_SHANKS = 4
SHANK_SPACING_UM = 250.0
#: Offset of each shank from the array centre along the shank-spacing axis: [-375, -125, 125, 375] um.
SHANK_CENTER_OFFSETS_UM = (np.arange(N_SHANKS) - (N_SHANKS - 1) / 2.0) * SHANK_SPACING_UM

_INSERTION0 = np.array([0.0, 1.0, 0.0])   # straight down (+dv)
_SHANK_AXIS0 = np.array([0.0, 0.0, 1.0])  # +ml


def _rotate_about_dv(vec, yaw_deg):
    """Rotate within the (ap, ml) plane, i.e. about the dv axis. Used for `yaw`."""
    yaw = np.radians(yaw_deg)
    ap, dv, ml = vec[..., 0], vec[..., 1], vec[..., 2]
    new_ap = np.cos(yaw) * ap + np.sin(yaw) * ml
    new_ml = -np.sin(yaw) * ap + np.cos(yaw) * ml
    return np.stack([new_ap, dv, new_ml], axis=-1)


def _rotate_about_ml(vec, pitch_deg):
    """Rotate within the (ap, dv) plane, i.e. about the ml axis. Used for `pitch`."""
    pitch = np.radians(pitch_deg)
    ap, dv, ml = vec[..., 0], vec[..., 1], vec[..., 2]
    new_ap = np.cos(pitch) * ap - np.sin(pitch) * dv
    new_dv = np.sin(pitch) * ap + np.cos(pitch) * dv
    return np.stack([new_ap, new_dv, ml], axis=-1)


def _rotate_about_ap(vec, roll_deg):
    """Rotate within the (dv, ml) plane, i.e. about the ap axis. Used for `roll`."""
    roll = np.radians(roll_deg)
    ap, dv, ml = vec[..., 0], vec[..., 1], vec[..., 2]
    new_dv = np.cos(roll) * dv - np.sin(roll) * ml
    new_ml = np.sin(roll) * dv + np.cos(roll) * ml
    return np.stack([ap, new_dv, new_ml], axis=-1)


def compute_rigid_axes(yaw_deg, pitch_deg, roll_deg):
    """Compute (insertion_dir, shank_axis) unit vectors for M candidates.

    Composition order: yaw first (rotates the shank-spacing axis only; the nominal insertion
    axis (0,1,0) is itself the yaw rotation axis, so it is unaffected), then pitch, then roll,
    applied identically to both vectors (rigid body: the whole probe tilts together).

    Parameters
    ----------
    yaw_deg, pitch_deg, roll_deg : (M,) arrays (or broadcastable scalars).

    Returns
    -------
    insertion_dir : (M, 3) unit vectors, the shared shank long-axis / insertion direction.
    shank_axis    : (M, 3) unit vectors, the direction along which the 4 shanks are spaced.
    """
    yaw_deg, pitch_deg, roll_deg = np.broadcast_arrays(
        np.asarray(yaw_deg, dtype=np.float64), np.asarray(pitch_deg, dtype=np.float64),
        np.asarray(roll_deg, dtype=np.float64))
    batch_shape = yaw_deg.shape
    insertion = np.broadcast_to(_INSERTION0, batch_shape + (3,)).copy()
    shank = np.broadcast_to(_SHANK_AXIS0, batch_shape + (3,)).copy()

    shank = _rotate_about_dv(shank, yaw_deg)
    insertion = _rotate_about_ml(insertion, pitch_deg)
    shank = _rotate_about_ml(shank, pitch_deg)
    insertion = _rotate_about_ap(insertion, roll_deg)
    shank = _rotate_about_ap(shank, roll_deg)

    insertion = insertion / np.linalg.norm(insertion, axis=-1, keepdims=True)
    shank = shank / np.linalg.norm(shank, axis=-1, keepdims=True)
    return insertion, shank
