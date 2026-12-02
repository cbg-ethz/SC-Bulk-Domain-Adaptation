import networkx as nx
import numpy as np
from igraph import ADJ_UNDIRECTED, Graph
from scipy.spatial import distance


def calculateKNNgraphDistanceMatrix(featureMatrix, distanceType="euclidean", k=10):
    distMat = distance.cdist(featureMatrix, featureMatrix, distanceType)
    edgeList = []

    for i in np.arange(distMat.shape[0]):
        res = distMat[:, i].argsort()[:k]
        for j in np.arange(k):
            edgeList.append((i, res[j], distMat[i, j]))

    return edgeList


def generateLouvainCluster(edgeList):
    """
    Louvain Clustering using igraph
    """
    Gtmp = nx.Graph()
    Gtmp.add_weighted_edges_from(edgeList)
    W = nx.adjacency_matrix(Gtmp)
    W = W.todense()
    graph = Graph.Weighted_Adjacency(W.tolist(), mode=ADJ_UNDIRECTED, attr="weight", loops=False)
    louvain_partition = graph.community_multilevel(weights=graph.es["weight"], return_levels=False)
    size = len(louvain_partition)
    hdict = {}
    count = 0
    for i in range(size):
        tlist = louvain_partition[i]
        for j in range(len(tlist)):
            hdict[tlist[j]] = i
            count += 1

    listResult = []
    for i in range(count):
        listResult.append(hdict[i])

    return listResult, size
