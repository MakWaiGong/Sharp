"""Keep synthetic H5AD string storage portable; never change project runtime settings."""
from contextlib import ExitStack


def portable_fixture_strings(case):
    # AnnData 0.12.6 cannot serialize pandas 3's inferred ArrowStringArray indices.
    # Scope the pre-pandas-3 object-string convention to these fixture classes only.
    import pandas as pd
    if getattr(getattr(pd.options, 'future', None), 'infer_string', False):
        stack = ExitStack()
        case.addClassCleanup(stack.close)
        stack.enter_context(pd.option_context('future.infer_string', False))
