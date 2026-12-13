"""Preserve the original exhaustive benchmark CLI -> service configuration mapping."""
import ast
import inspect

from scripts.transformer_bon_multi_signal import cli as original
from scripts.transformer_bon_multi_signal.cli import parse_percentages


def add_arguments(parser,signal,prefix="bon_"):
    parser.add_argument(f"--{prefix}transformer_signal",choices=[signal],default=signal)
    parser.add_argument(f"--{prefix}useless_token_percent",type=parse_percentages,default=[0.])
    parser.add_argument(f"--{prefix}transformer_useless_token_percent",type=float,default=0.)
    parser.add_argument(f"--{prefix}representation_model_path",default=None)
    parser.add_argument(f"--{prefix}embedding_path",default=None)


def build(args,config_class,service_class,default_script,**kwargs):
    prefix=kwargs.get("prefix","bon_")
    def config_factory(**values):
        values.update(representation_model_path=getattr(args,prefix+"representation_model_path",None),
                      embedding_path=getattr(args,prefix+"embedding_path",None))
        return config_class(**values)
    namespace=dict(vars(original))
    namespace.update(MultiSignalBestOfNConfig=config_factory,MultiSignalBestOfNService=service_class,DEFAULT_LEGACY_SCRIPT=default_script)
    exec(compile(ast.parse(inspect.getsource(original.build_service)),__file__,"exec"),namespace)
    return namespace["build_service"](args,**kwargs)
