#!/data/conda/miniconda3/envs/yat_bc/bin/python
"""Archived full-cohort preparer. The historical split is not an enrollment rule."""
if __name__ == '__main__':
    raise SystemExit('Archived: do not re-split the full TONIC cohort. See docs/TASK_PROTOCOL.md.')
import random


def split_patients(patients,seed=7):
    ids=sorted(set(patients))
    if len(ids)<7: raise ValueError('at least seven paired patients required')
    random.Random(seed).shuffle(ids)
    n=len(ids); nval=round(n*.15); ntest=round(n*.15)
    ntrain=n-nval-ntest
    if min(ntrain,nval,ntest)<1: raise ValueError('empty split')
    return {p:('train' if i<ntrain else 'validation' if i<ntrain+nval else 'test') for i,p in enumerate(ids)}


def prepare():
    raise PermissionError('Archived: full TONIC re-splitting is forbidden')
