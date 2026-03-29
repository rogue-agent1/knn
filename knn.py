#!/usr/bin/env python3
"""knn: K-nearest neighbors classifier."""
import math, sys
from collections import Counter

def distance(a, b):
    return math.sqrt(sum((x-y)**2 for x,y in zip(a,b)))

def knn_classify(train_X, train_y, query, k=3):
    dists = [(distance(query, x), y) for x, y in zip(train_X, train_y)]
    dists.sort(key=lambda t: t[0])
    neighbors = [y for _, y in dists[:k]]
    return Counter(neighbors).most_common(1)[0][0]

def knn_regress(train_X, train_y, query, k=3):
    dists = [(distance(query, x), y) for x, y in zip(train_X, train_y)]
    dists.sort(key=lambda t: t[0])
    neighbors = [y for _, y in dists[:k]]
    return sum(neighbors) / len(neighbors)

def accuracy(train_X, train_y, test_X, test_y, k=3):
    correct = sum(1 for x, y in zip(test_X, test_y) if knn_classify(train_X, train_y, x, k) == y)
    return correct / len(test_y)

def test():
    X = [[0,0],[0,1],[1,0],[1,1],[5,5],[5,6],[6,5],[6,6]]
    y = [0,0,0,0,1,1,1,1]
    assert knn_classify(X, y, [0.5, 0.5], k=3) == 0
    assert knn_classify(X, y, [5.5, 5.5], k=3) == 1
    # Regression
    yr = [0,1,1,2,10,11,11,12]
    assert abs(knn_regress(X, yr, [0,0], k=1) - 0) < 0.01
    # Accuracy
    acc = accuracy(X, y, [[0,0],[6,6]], [0,1], k=3)
    assert acc == 1.0
    # Edge: k=1
    assert knn_classify(X, y, [1,1], k=1) == 0
    print("All tests passed!")

if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "test": test()
    else: print("Usage: knn.py test")
