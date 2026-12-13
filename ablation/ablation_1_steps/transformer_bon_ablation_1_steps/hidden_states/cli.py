from ..cli import add_arguments,build,parse_percentages
from .service import TokenBestOfNConfig,TokenBestOfNService,DEFAULT_LEGACY_SCRIPT
def add_multi_signal_arguments(parser,*,prefix="bon_"):
    return add_arguments(parser,'hidden_states',prefix)
def build_service(args,**kwargs):
    return build(args,TokenBestOfNConfig,TokenBestOfNService,DEFAULT_LEGACY_SCRIPT,**kwargs)
