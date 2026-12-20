"""A batch of one must score; torch 2.16's oneDNN LSTM failed on it on macOS."""

import torch

from naampy.nnets import CharacterBiLSTM


def test_batch_of_one_matches_its_row_in_a_batch():
    torch.manual_seed(0)
    model = CharacterBiLSTM(vocabulary_size=40).eval()
    names = torch.randint(1, 40, (3, 10))
    lengths = torch.tensor([10, 7, 4])
    with torch.no_grad():
        one = model(names[:1], lengths[:1])
        batch = model(names, lengths)
    torch.testing.assert_close(one, batch[:1])
