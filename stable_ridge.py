"""Streaming orthogonal compression of [Phi,Y], then SVD ridge.
Never forms Phi.T @ Phi for the regression solution.
"""
import numpy as np
from scipy.linalg import qr, svd
class Ridge:
 def __init__(self):self.R=None;self.n=0;self.p=None
 def add(self,F,Y):
  F=np.asarray(F,float);Y=np.asarray(Y,float)
  if not np.isfinite(F).all() or not np.isfinite(Y).all():raise ValueError('Nonfinite training features/targets')
  if self.p is None:self.p=F.shape[1]
  if F.shape[1]!=self.p or F.shape[0]!=Y.shape[0]:raise ValueError('Feature dimensions differ')
  B=np.hstack((F,Y));self.n+=len(F)
  B=B if self.R is None else np.vstack((self.R,B))
  self.R=qr(B,mode='r',check_finite=False)[0][:min(B.shape)].copy()
 def compressed(self):
  return self.R[:,:self.p]/np.sqrt(self.n),self.R[:,self.p:]/np.sqrt(self.n)
 def solve(self,beta):
  if beta<=0:raise ValueError('Positive ridge penalty required')
  A,B=self.compressed();u,s,vh=svd(A,full_matrices=False,check_finite=False,lapack_driver='gesdd')
  W=((vh.T*(s/(s*s+beta)))@(u.T@B)).T
  return W,dict(rows=self.n,features=self.p,singular_max=float(s.max()),singular_min=float(s.min()),condition_augmented=float(np.sqrt((s.max()**2+beta)/(s.min()**2+beta))) if A.shape[0]>=A.shape[1] else float(np.sqrt((s.max()**2+beta)/beta)))
