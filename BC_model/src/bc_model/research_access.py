"""Lexical exclusions for current TNBC development inputs; not proof of consent."""
import re
import unicodedata

from .joint_split import _hospital


def check_development_source(*values):
    """Reject known sealed raw and derivative aliases, before touching their data."""
    for value in values:
        text = unicodedata.normalize('NFKC', str(value)).casefold()
        parts = set(re.split(r'[^a-z0-9]+', text))
        if (_hospital(text) or 'hospital' in parts or '医院' in text or '院内' in text
                or 'neotrip' in re.sub('[^a-z0-9]', '', text)
                or parts.intersection({'sealed', 'protected', 'holdout', 'conflict'})):
            raise PermissionError('sealed or restricted source is not a development input')
