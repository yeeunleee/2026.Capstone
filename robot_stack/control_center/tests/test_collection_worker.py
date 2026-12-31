"""Use original core, frozen observation and one drop side; never launch devices."""
import importlib.util
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace
import pytest

NAV=Path(__file__).resolve().parents[2]


@pytest.fixture
def worker(tmp_path,monkeypatch):
    monkeypatch.setattr(sys, 'path', sys.path.copy())
    spec=importlib.util.spec_from_file_location('collection_worker_test',NAV/'grasp_skill/collection_worker.py')
    w=importlib.util.module_from_spec(spec);spec.loader.exec_module(w)
    p={k:tmp_path/k for k in ('setup','handeye_file','robot','mobile_config')}
    w.profile_record=lambda:(p,{'same':'profile'})
    calls=[]
    def pick(*a,**kw):
        calls.append((a,kw));return dict(status='preview')
    monkeypatch.setitem(sys.modules,'capstone_curobo.picking',SimpleNamespace(pick_rgbd=pick))
    monkeypatch.setitem(sys.modules,'capstone_curobo.app',SimpleNamespace(prepare_runtime=lambda:None))
    (tmp_path/'request.json').write_text(json.dumps(dict(mode='plan')))
    (tmp_path/'snapshot.npz').write_bytes(b'frozen snapshot')
    (tmp_path/'target-mask.npz').write_bytes(b'frozen mask')
    (tmp_path/'observation.json').write_text(json.dumps(dict(profile={'same':'profile'},captured_monotonic=time.monotonic(),
                                                           observation_id=w.observation_digest(tmp_path))))
    (tmp_path/'decision.json').write_text(json.dumps(dict(category='trash')))
    return w,tmp_path,calls


@pytest.mark.parametrize('category,side',[('trash','left'),('lost_property','right')])
def test_collect_reuses_snapshot_and_mask_and_previews_by_default(worker,category,side):
    w,folder,calls=worker
    (folder/'decision.json').write_text(json.dumps(dict(category=category)))
    w.collect(folder)
    args,kw=calls[0]
    assert args[0]==NAV.parent/'grasp_pipeline'
    assert kw['snapshot']==folder/'snapshot.npz' and kw['target_mask']==folder/'target-mask.npz'
    assert kw['drop_bin']==side and kw['move'] is False and kw['stop_after']=='grasp'


def test_profile_change_and_old_capture_never_call_pick(worker):
    w,folder,calls=worker
    (folder/'observation.json').write_text(json.dumps(dict(profile={'changed':True},captured_monotonic=time.monotonic())))
    with pytest.raises(ValueError):w.collect(folder)
    (folder/'observation.json').write_text(json.dumps(dict(profile={'same':'profile'},captured_monotonic=time.monotonic()-121)))
    with pytest.raises(ValueError):w.collect(folder)
    assert not calls


def test_mask_changed_after_brain_inspection_is_rejected(worker):
    w,folder,calls=worker
    (folder/'target-mask.npz').write_bytes(b'other target')
    with pytest.raises(ValueError,match='마스크'):w.collect(folder)
    assert not calls
