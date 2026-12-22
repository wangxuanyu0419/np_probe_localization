# AI-authored; not yet reviewed by a human. See README, section 'How this code was written'.
"""Access to the Allen Mouse Brain CCFv3 annotation (10 um) and the bregma conversion.

Atlas source
    ``brainglobe-atlasapi``, atlas ``allen_mouse_10um``. It is downloaded by that package on first use
    into its own folder; nothing of it is stored in this repository.

Axes
    ``annotation`` is indexed [ap, dv, ml], shape (1320, 800, 1140), 10 um voxels. Increasing ap index
    = posterior, increasing dv index = ventral, index 0 on ml = right.
    The annotation gives left and right homologues the same id, so it cannot tell the hemispheres
    apart: every function that needs a hemisphere takes it as an argument.

Bregma
    Bregma is a skull landmark and cannot be derived from the annotation. The default is the position
    used by the International Brain Laboratory: AP 5400, DV 332, ML 5739 um. It was set on the average
    template; the skull bregma of one animal can differ from it.
"""
from __future__ import annotations

ATLAS_NAME = "allen_mouse_10um"
VOXEL_UM = 10.0  # isotropic voxel size, all three axes

#: Bregma in CCF micrometres (voxel index = um / VOXEL_UM).
BREGMA_CCF_UM_DEFAULT = {"ap": 5400.0, "dv": 332.0, "ml": 5739.0}

_atlas_singleton = None  # lazy-loaded BrainGlobeAtlas, see load_atlas()


def load_atlas(check_latest: bool = False):
    """``BrainGlobeAtlas("allen_mouse_10um")`` with its annotation loaded, cached per process.

    The first call takes several seconds (decompression), and downloads the atlas if brainglobe has
    not done so before. ``check_latest=False`` avoids a network version check.
    """
    global _atlas_singleton
    if _atlas_singleton is None:
        from brainglobe_atlasapi import BrainGlobeAtlas
        a = BrainGlobeAtlas(ATLAS_NAME, check_latest=check_latest)
        _ = a.annotation  # load now, so that a broken installation fails here
        _atlas_singleton = a
    return _atlas_singleton


def bregma_to_ccf_voxel(ap_um, ml_um, dv_um, bregma_ccf_um=None):
    """Bregma-relative stereotaxic coordinates -> CCF voxel indices.

    Parameters
    ----------
    ap_um : positive = anterior of bregma.
    ml_um : positive = right hemisphere (smaller ml index); negate it for the left hemisphere.
    dv_um : positive = ventral of bregma (deeper).
    bregma_ccf_um : dict with keys ap, dv, ml (CCF um), default BREGMA_CCF_UM_DEFAULT.

    Returns
    -------
    (ap_idx, dv_idx, ml_idx) : float voxel indices (not rounded).
    """
    b = bregma_ccf_um or BREGMA_CCF_UM_DEFAULT
    ap_idx = (b["ap"] - ap_um) / VOXEL_UM
    dv_idx = (b["dv"] + dv_um) / VOXEL_UM
    ml_idx = (b["ml"] - ml_um) / VOXEL_UM
    return ap_idx, dv_idx, ml_idx


def ccf_voxel_to_bregma_um(ap_idx, dv_idx, ml_idx, bregma_ccf_um=None):
    """Inverse of :func:`bregma_to_ccf_voxel`: (ap_um, dv_um, ml_um), ml_um > 0 on the right."""
    b = bregma_ccf_um or BREGMA_CCF_UM_DEFAULT
    ap_um = b["ap"] - ap_idx * VOXEL_UM
    dv_um = dv_idx * VOXEL_UM - b["dv"]
    ml_um = b["ml"] - ml_idx * VOXEL_UM
    return ap_um, dv_um, ml_um
