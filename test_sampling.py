"""Check the reverse process with a predictable denoiser, without training."""

import unittest
from unittest.mock import patch

import numpy as np

import train
import train_minimal
import train_pure


class SamplingTests(unittest.TestCase):
    def check_schedule(self, run, length, steps, rate, mask):
        seen = []

        def predict(x, t):
            seen.append(t)
            count = round(length * rate(t))
            np.testing.assert_equal((x == mask).sum(axis=1), [count, count])
            # MASK must never be sampled, even if it has the highest logit.
            logits = np.zeros((*x.shape, mask + 1))
            logits[..., mask] = 2000
            logits[..., 0] = 1000
            return logits

        self.assertEqual(run(predict), ["a" * length] * 2)
        self.assertTrue(any(0 < t <= steps // 2 for t in seen))

    def test_minimal(self):
        m = train_minimal

        def run(predict):
            with patch.object(m, "forward", lambda x, t: (predict(x, t), None)):
                return m.sample(2)

        self.check_schedule(run, m.max_len, m.T, m.mask_rate, m.MASK)

    def test_pure(self):
        m = train_pure

        def run(predict):
            with patch.object(m, "forward", lambda x, t: (predict(x, t), None)):
                return m.sample(2, verbose=False)

        self.check_schedule(run, m.max_len, m.T, lambda t: m.cosine_mask_rate(t, m.T), m.MASK_TOKEN)

    @unittest.skipIf(train.torch is None, "PyTorch is optional")
    def test_transformer(self):
        m = train

        def run(predict):
            class Model(m.torch.nn.Module):
                def forward(self, x, t):
                    return m.torch.as_tensor(predict(x.cpu().numpy(), t), device=x.device)

            return m.sample(Model(), 2, verbose=False)

        self.check_schedule(run, m.max_len, m.T, lambda t: m.cosine_mask_rate(t, m.T), m.MASK_TOKEN)
