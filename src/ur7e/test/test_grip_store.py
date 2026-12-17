import os
import time

import pytest
import yaml

from ur7e import grip_store


def test_roundtrip(tmp_path):
    p = str(tmp_path / 'g.yaml')
    grip_store.save({'play_wrist_z': 0.1234, 'striker_bottom_height': 0.068}, p)
    d = grip_store.load(p)
    assert d['play_wrist_z'] == pytest.approx(0.1234)
    assert not os.path.exists(p + '.tmp')


def test_missing_file(tmp_path):
    with pytest.raises(RuntimeError, match='does not exist'):
        grip_store.load(str(tmp_path / 'nope.yaml'))


def test_too_old(tmp_path):
    p = str(tmp_path / 'g.yaml')
    grip_store.save({'play_wrist_z': 0.1}, p)
    d = yaml.safe_load(open(p))
    d['saved_unix'] = time.time() - 7 * 3600
    yaml.safe_dump(d, open(p, 'w'))
    with pytest.raises(RuntimeError, match='old'):
        grip_store.load(p, max_age_h=6.0)
