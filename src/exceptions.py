"""QA system exception definitions."""


class BaijiuQAException(Exception):
    
    pass


class VaultNotFoundError(BaijiuQAException):
    
    pass


class IndexNotBuiltError(BaijiuQAException):
    
    pass


class EmbeddingModelError(BaijiuQAException):
    
    pass


class LLMAPIError(BaijiuQAException):
    
    pass


class RetrievalTimeoutError(BaijiuQAException):
    
    pass


class ConfigError(BaijiuQAException):
    
    pass
