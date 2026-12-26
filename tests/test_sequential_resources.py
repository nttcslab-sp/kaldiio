import numpy as np
import pytest

from kaldiio import load_scp_sequential, save_ark
from kaldiio import matio


@pytest.fixture
def track_archives(monkeypatch):
    opened = []
    open_like_kaldi = matio.open_like_kaldi

    def track(name, mode="r"):
        handle = open_like_kaldi(name, mode)
        if mode == "rb":
            opened.append(handle)
        return handle

    monkeypatch.setattr(matio, "open_like_kaldi", track)
    yield opened
    for handle in opened:
        handle.close()


@pytest.mark.parametrize("early_close", [False, True], ids=["exhausted", "closed"])
def test_sequential_loader_closes_archive(tmp_path, track_archives, early_close):
    scp = str(tmp_path / "audio.scp")
    samples = np.array([1, 2], dtype=np.float32)
    save_ark(str(tmp_path / "audio.ark"), {"a": samples, "b": samples}, scp=scp)

    reader = load_scp_sequential(scp)
    if early_close:
        key, array = next(reader)
        assert key == "a"
        np.testing.assert_array_equal(array, samples)
        assert not track_archives[0].closed
        reader.close()
    else:
        assert [key for key, _ in reader] == ["a", "b"]

    assert len(track_archives) == 1
    assert track_archives[0].closed


@pytest.mark.parametrize("after_switch", [False, True], ids=["first", "switched"])
def test_sequential_loader_closes_archive_on_read_error(
    tmp_path, monkeypatch, track_archives, after_switch
):
    scp = tmp_path / "audio.scp"
    broken = tmp_path / "broken.ark"
    broken.touch()
    if after_switch:
        samples = np.array([1, 2], dtype=np.float32)
        save_ark(str(tmp_path / "audio.ark"), {"a": samples}, scp=str(scp))
    with scp.open("a") as handle:
        handle.write("b {}:0\n".format(broken))

    load_mat = matio._load_mat

    def load(handle, *args, **kwargs):
        if handle.name == str(broken):
            raise OSError("could not read archive")
        return load_mat(handle, *args, **kwargs)

    monkeypatch.setattr(matio, "_load_mat", load)
    with pytest.raises(OSError, match="could not read archive"):
        list(load_scp_sequential(str(scp)))

    assert len(track_archives) == (2 if after_switch else 1)
    assert all(handle.closed for handle in track_archives)
