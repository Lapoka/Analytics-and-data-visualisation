"""Course ML workspace: config-driven experiments with file-based versioning."""
__version__ = "0.1.0"

# Windows: LightGBM's native library must be loaded before pyarrow, otherwise
# LightGBM crashes with an access violation (allocator conflict inside the DLL).
# Importing it here fixes the order for every entry point of the package.
try:  # pragma: no cover
    import lightgbm  # noqa: F401
except Exception:
    pass

