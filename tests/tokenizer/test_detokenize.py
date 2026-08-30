from freetoken.message import DetokenizeMsg
from freetoken.tokenizer.detokenize import DetokenizeManager


class PieceTokenizer:
    eos_token_id = 99

    def __init__(self):
        self.pieces = {1: "1", 2: " ", 3: "2", 4: " "}

    def batch_decode(self, rows):
        return ["".join(self.pieces[token] for token in row) for row in rows]


def message(uid: int, token: int, *, finished: bool = False) -> DetokenizeMsg:
    return DetokenizeMsg(uid=uid, next_token=token, finished=finished)


def test_same_request_burst_advances_decode_offsets_token_by_token():
    manager = DetokenizeManager(PieceTokenizer())

    outputs = manager.detokenize(
        [
            message(7, 1),
            message(7, 2),
            message(7, 3),
            message(7, 4, finished=True),
        ]
    )

    assert outputs == ["1", " ", "2", " "]
    assert "".join(outputs) == "1 2 "
    assert 7 not in manager.decode_map


def test_interleaved_request_bursts_remain_isolated():
    manager = DetokenizeManager(PieceTokenizer())

    outputs = manager.detokenize(
        [
            message(7, 1),
            message(8, 3),
            message(7, 2, finished=True),
            message(8, 4, finished=True),
        ]
    )

    assert outputs == ["1", "2", " ", " "]
    assert manager.decode_map == {}
