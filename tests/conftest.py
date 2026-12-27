"""Import scikit-learn before torch.

On Windows/Python 3.13 the interpreter crashes with an access violation at
shutdown when torch is loaded before scikit-learn. conftest is imported before
any test module, so this pins a safe load order for the whole suite.
"""
import sklearn  # noqa: F401  (must stay above any torch import)
