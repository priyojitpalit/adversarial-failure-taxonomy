from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.cluster import KMeans

from aftax.taxonomy.encoder import EncodedFailures


@dataclass(slots=True)
class ClusterResult:
    labels: np.ndarray
    centroids: np.ndarray


class FailureClusterer:
    def __init__(self, n_clusters: int, random_state: int) -> None:
        self.n_clusters = n_clusters
        self.random_state = random_state

    def cluster(self, encoded: EncodedFailures) -> ClusterResult:
        model = KMeans(n_clusters=self.n_clusters, random_state=self.random_state, n_init=10)
        labels = model.fit_predict(encoded.matrix)
        return ClusterResult(labels=labels, centroids=model.cluster_centers_)
