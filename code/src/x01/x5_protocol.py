"""Frozen leave-one-subject-out split-contract validation only.

Training is deliberately not exposed while the required per-window error
columns are unavailable in the verified Galaxy derived table.
"""
from stats import canonical_id

def nested_loso_ids(subject_ids):
 ids=sorted(set(str(x) for x in subject_ids),key=canonical_id)
 if len(ids)<3:raise ValueError('NESTED_LOSO_REQUIRES_AT_LEAST_3_SUBJECTS')
 for holdout in ids:
  outer_training=[s for s in ids if s!=holdout]
  inner=[]
  for inner_holdout in outer_training:
   train=[s for s in outer_training if s!=inner_holdout]
   assert holdout not in train and holdout!=inner_holdout
   assert inner_holdout not in train
   inner.append(dict(inner_held_out=inner_holdout,train_subjects=train))
  yield dict(outer_held_out=holdout,outer_training_subjects=outer_training,inner_folds=inner)
