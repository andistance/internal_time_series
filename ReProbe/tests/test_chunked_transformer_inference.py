from __future__ import annotations

import unittest

try:
    import torch
except ImportError:  # The lightweight source-test environment has no PyTorch.
    torch = None


@unittest.skipIf(torch is None, "PyTorch is not installed in this test environment")
class ChunkedTransformerInferenceTests(unittest.TestCase):
    def test_matches_pytorch_encoder_with_padding_mask(self):
        from luh.heads.chunked_transformer_inference import (
            chunked_transformer_encoder_inference,
        )

        torch.manual_seed(7)
        layer = torch.nn.TransformerEncoderLayer(
            d_model=16,
            nhead=4,
            dim_feedforward=32,
            dropout=0.0,
            batch_first=True,
        )
        encoder = torch.nn.TransformerEncoder(
            layer,
            num_layers=2,
            enable_nested_tensor=False,
        ).eval()
        hidden = torch.randn(2, 11, 16)
        padding = torch.zeros(2, 11, dtype=torch.bool)
        padding[0, -2:] = True

        with torch.inference_mode():
            expected = encoder(hidden, src_key_padding_mask=padding)
            actual = chunked_transformer_encoder_inference(
                encoder,
                hidden,
                padding,
                query_chunk_size=3,
            )

        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)


if __name__ == "__main__":
    unittest.main()
