#!/usr/bin/env python3
"""K-nearest neighbors classifier."""
import sys, math, collections
def dist(a,b): return math.sqrt(sum((ai-bi)**2 for ai,bi in zip(a,b)))
class KNN:
    def __init__(self,k=3): self.k=k; self.data=[]
    def fit(self,X,y): self.data=list(zip(X,y))
    def predict(self,x):
        dists=sorted(self.data,key=lambda p:dist(x,p[0]))[:self.k]
        return collections.Counter(l for _,l in dists).most_common(1)[0][0]
# Demo: Iris-like data
X=[[5.1,3.5],[4.9,3.0],[7.0,3.2],[6.4,3.2],[5.9,3.0],[5.0,3.4],[6.3,3.3],[6.5,2.8]]
y=['setosa','setosa','versicolor','versicolor','versicolor','setosa','versicolor','versicolor']
knn=KNN(3); knn.fit(X,y)
tests=[[5.0,3.3],[6.5,3.0],[5.5,3.1]]
for t in tests: print(f"  {t} → {knn.predict(t)}")
