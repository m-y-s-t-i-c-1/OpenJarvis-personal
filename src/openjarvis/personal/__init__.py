"""Personal extensions for OpenJarvis (ported from the original jarvis-assistant).

Everything custom lives under this package so upstream merges stay clean.
Tools register themselves through ``ToolRegistry`` exactly like built-ins and
are loaded by a single guarded import at the end of ``openjarvis.tools``.
"""
