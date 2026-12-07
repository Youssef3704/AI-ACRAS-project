"""Training-side pipeline: splits over days, and a Dataset over the packaged files.

Reads a dataset directory written by `dataset_preparation.build_detection_dataset`
and needs nothing else -- no API key, no database, no network. That is what makes
it portable to a cluster node.
"""
