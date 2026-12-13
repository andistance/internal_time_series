"""Identical benchmark options, with the token-state service substituted locally."""
from scripts.transformer_bon_multi_signal.cli import add_multi_signal_arguments, parse_percentages
from scripts.transformer_bon_multi_signal import cli as original_cli
from .service import TokenBestOfNConfig, make_token_service, DEFAULT_LEGACY_SCRIPT


def build_service(args, **kwargs):
    # Reuse the original exhaustive CLI -> config mapping without temporarily
    # mutating its service constructor or creating a generator/model instance.
    import ast
    import inspect
    namespace = dict(vars(original_cli))
    namespace.update(MultiSignalBestOfNConfig=TokenBestOfNConfig,
                     MultiSignalBestOfNService=make_token_service,
                     DEFAULT_LEGACY_SCRIPT=DEFAULT_LEGACY_SCRIPT)
    exec(compile(ast.parse(inspect.getsource(original_cli.build_service)), __file__, "exec"), namespace)
    return namespace["build_service"](args, **kwargs)
