"""Tests for online softmax."""
import numpy as np
import pytest
from ..learning.online_softmax import OnlineSoftmaxModel


class TestOnlineSoftmax:
    def test_init(self):
        m = OnlineSoftmaxModel(num_classes=5, feature_dim=4)
        assert m.W.shape == (5, 4)
        assert m.b.shape == (5,)
    
    def test_forward_valid_probs(self):
        m = OnlineSoftmaxModel(num_classes=5, feature_dim=4)
        x = np.random.randn(4).astype(np.float32)
        p = m.forward(x)
        assert p.shape == (5,)
        assert np.allclose(p.sum(), 1.0)
        assert np.all(p >= 0) and np.all(p <= 1)
    
    def test_predict(self):
        m = OnlineSoftmaxModel(num_classes=5, feature_dim=4)
        pred = m.predict(np.random.randn(4).astype(np.float32))
        assert 0 <= pred < 5
    
    def test_update_decreases_loss(self):
        np.random.seed(42)
        m = OnlineSoftmaxModel(num_classes=3, feature_dim=2, learning_rate=0.5)
        
        # simple pattern: class based on x[0]
        def label(x): return 0 if x[0] < -0.3 else (2 if x[0] > 0.3 else 1)
        
        X = np.random.randn(100, 2).astype(np.float32)
        y = np.array([label(x) for x in X])
        
        initial = np.mean([m.compute_loss(X[i], y[i]) for i in range(20)])
        for _ in range(5):
            for i in range(len(X)):
                m.update(X[i], y[i])
        final = np.mean([m.compute_loss(X[i], y[i]) for i in range(20)])
        
        assert final < initial * 0.5
    
    def test_sample_count(self):
        m = OnlineSoftmaxModel(num_classes=3, feature_dim=2)
        assert m.num_samples == 0
        m.update(np.random.randn(2).astype(np.float32), 0)
        assert m.num_samples == 1
    
    def test_batch_update(self):
        m = OnlineSoftmaxModel(num_classes=3, feature_dim=2)
        X = np.random.randn(10, 2).astype(np.float32)
        y = np.array([0, 1, 2] * 3 + [0])
        m.update_batch(X, y)
        assert m.num_samples == 10
    
    def test_reset(self):
        m = OnlineSoftmaxModel(num_classes=3, feature_dim=2)
        for _ in range(10):
            m.update(np.random.randn(2).astype(np.float32), np.random.randint(0, 3))
        assert np.any(m.W != 0)
        m.reset()
        assert np.all(m.W == 0) and m.num_samples == 0
    
    def test_params_roundtrip(self):
        m = OnlineSoftmaxModel(num_classes=3, feature_dim=2)
        m.W = np.random.randn(3, 2).astype(np.float32)
        m.b = np.random.randn(3).astype(np.float32)
        W, b = m.get_params()
        
        m2 = OnlineSoftmaxModel(num_classes=3, feature_dim=2)
        m2.set_params(W, b)
        
        x = np.random.randn(2).astype(np.float32)
        assert np.allclose(m.forward(x), m2.forward(x))
    
    def test_numerical_stability(self):
        m = OnlineSoftmaxModel(num_classes=3, feature_dim=2)
        m.W = np.array([[100, 100], [-100, -100], [0, 0]], dtype=np.float32)
        p = m.forward(np.array([1.0, 1.0], dtype=np.float32))
        assert not np.any(np.isnan(p)) and not np.any(np.isinf(p))
    
    def test_confidence_increases(self):
        np.random.seed(42)
        m = OnlineSoftmaxModel(num_classes=3, feature_dim=2, learning_rate=0.3)
        
        test_x = np.array([1.0, -1.0], dtype=np.float32)
        initial = m.get_confidence(test_x)
        
        for _ in range(50):
            x = np.random.randn(2).astype(np.float32)
            m.update(x, 0 if x[0] > x[1] else 1)
        
        assert m.get_confidence(test_x) > initial
