"""fm_serve: Agent-facing Model Execution Plane.

Keep this module import-free: ``fm_serve.worker`` and ``fm_serve.adaptors``
are imported inside model sandboxes where only the standard library and the
model's own dependencies are installed.
"""

__version__ = "0.1.0"
