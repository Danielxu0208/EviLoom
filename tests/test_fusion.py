import numpy as np

from eviloom.retrieval.fusion import gate_visual_ranking, rrf_fuse


def test_rrf_weights_and_tie_order():
    assert rrf_fuse([[0, 1], [1, 0]]) == [0, 1]                   # equal scores keep first-seen order
    assert rrf_fuse([[1, 0], [0, 1]]) == [1, 0]
    assert rrf_fuse([[0, 1, 2], [2, 1, 0]]) == [0, 2, 1]          # 1/61 + 1/63 > 2/62
    assert rrf_fuse([[0, 1, 2], [2]], weights=[1.0, 0.75])[0] == 2
    assert rrf_fuse([[3, 4], []], k=60) == [3, 4]


def test_visual_gate_drops_zero_rows_seen_items_and_low_scores():
    raw = np.array([0.9, 0.0, 0.8, 0.31, 0.30, 0.7, 0.6], dtype=np.float32)
    order = np.argsort(-raw)
    gated = gate_visual_ranking(order, raw, min_similarity=0.30, rank_cap=3, exclude={2})
    assert gated == [0, 5, 6]                                       # 2 seen, 4 not above 0.30, 1 is a zero row
    assert gate_visual_ranking(order, raw, min_similarity=0.30, rank_cap=10, exclude=set()) == [0, 2, 5, 6, 3]
