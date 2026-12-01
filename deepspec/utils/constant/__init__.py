# Site-specific settings may override any subset of the public defaults.
from .public import *

try:
    import hfai
    from .internal import *
except Exception:
    pass
