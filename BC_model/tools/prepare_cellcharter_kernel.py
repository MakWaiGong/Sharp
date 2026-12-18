"""Copy just the reviewed BSD numeric aggregation kernel from the pinned source.

No execution of upstream setup, notebooks, data or pretrained weights. Keep
the original BSD-3-Clause notice in the isolated derivative.
"""
import argparse
import hashlib
from pathlib import Path


def prepare(root, dest):
    source=(root/'src/cellcharter/gr/_aggr.py').read_bytes()
    license_text=(root/'LICENSE').read_bytes()
    if (hashlib.sha256(source).hexdigest()!='1395c7d984feb6a9849c7108b760eb409abc6610b7e9ce53f70f37c79a0a7bae'
            or hashlib.sha256(license_text).hexdigest()!='139a8b6c8d706ea9a4cebbf0b0656dbd96d9c68fcbd6057419bf1314a0c0cace'):
        raise ValueError('Unexpected CellCharter source or license')
    lines=source.decode().splitlines(keepends=True)
    text=''.join('# '+line+'\n' for line in license_text.decode().splitlines())
    text+='# CellCharter be3e7e87, gr/_aggr.py: numeric kernel only.\n'
    text+=''.join(lines[i-1] for i in (1,3,5,6,8,11))+''.join(lines[16:106])
    if hashlib.sha256(text.encode()).hexdigest()!='412546d16a13eb5fd93af60b3b29b08faeab27e20616094ce33536c288906e79':
        raise ValueError('Unexpected derived kernel')
    with (dest/'cc_public_kernel.py').open('xb') as handle:
        handle.write(text.encode())


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('source',type=Path)
    p.add_argument('destination',type=Path)
    args=p.parse_args()
    prepare(args.source,args.destination)
