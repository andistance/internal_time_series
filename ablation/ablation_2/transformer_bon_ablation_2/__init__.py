"""Token-state scoring with the unchanged benchmark generation/reporting APIs."""

def __getattr__(name):
    if name in {"TokenBestOfNConfig", "TokenBestOfNService"}:
        from .service import TokenBestOfNConfig, TokenBestOfNService
        return {"TokenBestOfNConfig": TokenBestOfNConfig, "TokenBestOfNService": TokenBestOfNService}[name]
    raise AttributeError(name)
