# coding: utf-8
"""按模型归档的标签档案：档案键、标签名解析、追踪集合、检测过滤。"""
import numpy as np
import pytest

from deadeye.detection_module.label_profile import (
    as_text,
    normalize_profiles,
    parse_list,
    parse_track,
    profile_key,
    unmatched_track_items,
)
from deadeye.detection_module.postprocess import filter_by_class


# ---------------------------------------------------------------- 档案键

@pytest.mark.parametrize('path,expected', [
    ('weights/apex_v11s_320.onnx', 'apex_v11s_320'),
    ('apex_v11s_320.onnx', 'apex_v11s_320'),
    ('weights/apex_v11s_320.fp16.onnx', 'apex_v11s_320'),
    ('weights/apex_v11s_320.fp16.engine', 'apex_v11s_320'),
    ('D:/APEX/apex_v26s_320.onnx', 'apex_v26s_320'),
    ('best.pt', 'best'),
    ('', ''),
])
def test_profile_key_strips_ext_and_fp16_suffix(path, expected):
    """同一个模型的 fp16 变体必须落进同一份档案。"""
    assert profile_key(path) == expected


# ---------------------------------------------------------------- 文本解析

def test_parse_list_handles_both_commas_and_blanks():
    assert parse_list(' 敌人 , 队友 ,, 倒地 ') == ['敌人', '队友', '倒地']
    assert parse_list('敌人，队友') == ['敌人', '队友']
    assert parse_list('') == []
    assert parse_list(None) == []


def test_as_text_normalizes_lists_to_csv():
    assert as_text(['敌人', '队友']) == '敌人,队友'
    assert as_text('敌人,队友') == '敌人,队友'
    assert as_text(None) == ''


# ---------------------------------------------------------------- 追踪集合

def test_empty_track_means_all_labels_tracked():
    assert parse_track('') is None
    assert parse_track(None) is None


def test_track_accepts_indices():
    assert parse_track('0,2') == {0, 2}


def test_track_accepts_label_names():
    names = ['敌人', '队友', '倒地', '负标签']
    assert parse_track('敌人,倒地', names) == {0, 2}


def test_track_mixes_names_and_indices_and_ignores_unknown():
    names = ['敌人', '队友', '倒地', '负标签']
    assert parse_track('敌人,3,不存在的名字', names) == {0, 3}


# ---------------------------------------------------------------- 追踪写错的兜底

def test_unmatched_track_items_reports_typos():
    """名字打错 → 追踪集合为空 → 所有目标被滤掉，必须能被挑出来。"""
    names = ['敌人', '队友', '倒地', '负标签']
    assert unmatched_track_items('敌,队友', names) == ['敌']
    assert unmatched_track_items('敌人,倒地', names) == []


def test_unmatched_track_items_reports_out_of_range_index():
    names = ['敌人', '队友', '倒地', '负标签']
    assert unmatched_track_items('0,7', names) == ['7']
    assert unmatched_track_items('0,2', names) == []


def test_unmatched_track_items_empty_text_is_clean():
    assert unmatched_track_items('', ['敌人']) == []
    assert unmatched_track_items(None, ['敌人']) == []


def test_unmatched_track_items_without_names_only_checks_indices():
    """模型没有类名元数据时，名字无从比对，只有下标范围可查。"""
    assert unmatched_track_items('敌人', []) == ['敌人']
    assert unmatched_track_items('0,1', []) == []


# ---------------------------------------------------------------- 档案整理

def test_normalize_profiles_drops_dirty_entries():
    raw = {
        'a320': {'names': '敌人,队友', 'track': '0'},
        'b320': 'not a dict',
        'c320': {'names': ['甲', '乙'], 'track': ['0', '1']},
    }
    profiles = normalize_profiles(raw)
    assert profiles == {
        'a320': {'names': '敌人,队友', 'track': '0'},
        'c320': {'names': '甲,乙', 'track': '0,1'},
    }
    assert normalize_profiles(None) == {}
    assert normalize_profiles('nope') == {}


# ---------------------------------------------------------------- 检测过滤

def _dets(*rows):
    """构造 [x1,y1,x2,y2,score,cls] 检出表。"""
    return np.array(rows, dtype=np.float32)


def test_filter_by_class_keeps_only_selected_classes():
    dets = _dets([0, 0, 10, 10, 0.9, 0],
                 [20, 20, 30, 30, 0.8, 1],
                 [40, 40, 50, 50, 0.7, 2])
    kept = filter_by_class(dets, {0, 2})
    assert len(kept) == 2
    assert kept[:, 5].tolist() == [0.0, 2.0]


def test_filter_by_class_none_keeps_everything():
    dets = _dets([0, 0, 10, 10, 0.9, 0], [20, 20, 30, 30, 0.8, 1])
    assert len(filter_by_class(dets, None)) == 2


def test_filter_by_class_on_empty_dets():
    empty = np.zeros((0, 6), dtype=np.float32)
    assert len(filter_by_class(empty, {0})) == 0
