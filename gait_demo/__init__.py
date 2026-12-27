"""Video-based SkeletonGait++ gait identification demo.

The package reuses the existing OpenGait SkeletonGait++ architecture,
preprocessing code, configuration files, and checkpoints.  It only adds the
video-facing pieces (detection, pose, tracking, silhouettes, matching and
visualization) on top of them.
"""

__all__ = ["__version__"]
__version__ = "1.0.0"
