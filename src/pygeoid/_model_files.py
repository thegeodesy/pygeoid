"""Lazy package boundary for model file operations."""


def _from_file(path, **options):
    from .io._model_input import _model_input

    return _model_input(path, **options)


def _to_file(model, path, **options):
    from .io._static_export import _export_model

    return _export_model(model, path, **options)


def _to_temporal_file(model, path, **options):
    from .io._temporal_export import _export_temporal_model

    return _export_temporal_model(model, path, **options)
