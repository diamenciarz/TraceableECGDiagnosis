"""Interchangeable ECG delineation strategy implementations.

Selectable modules: OpenEcg (the only default, for the app, the demo, and
evaluation), NeurokitProminence, NeurokitDwt, and GroundTruthLudb
(LUDB cardiologist fiducials, optional seeded offset).
``neurokit_base`` holds the shared NeuroKit pipeline and is not a strategy.
An empty request resolves to OpenEcg. Nothing is substituted for it.
"""
