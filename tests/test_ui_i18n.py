# coding: utf-8
"""界面文案与主题的静态检查：字段标签双语全覆盖、分组合法、主题令牌齐全。"""
from deadeye.base.configurable import ConfigurableMixin
from deadeye.ui import i18n, theme
from deadeye.ui.controller import build_module_maps


def _all_configurable_classes():
    class_maps, _selected = build_module_maps({})
    for stage_map in class_maps.values():
        for cls in stage_map.values():
            if issubclass(cls, ConfigurableMixin):
                yield cls


def _class_by_name(name: str):
    class_maps, _ = build_module_maps({})
    for stage_map in class_maps.values():
        for cls in stage_map.values():
            if cls.__name__ == name:
                return cls
    raise AssertionError(f'找不到模块类 {name}')


def test_every_field_has_bilingual_label_and_valid_group():
    missing = []
    for cls in _all_configurable_classes():
        for field in cls.get_config_spec():
            meta = i18n.FIELD_META.get(cls.__name__, {}).get(field.key)
            if meta is None:
                missing.append(f'{cls.__name__}.{field.key} 缺字段元数据')
                continue
            if not meta.get('zh') or not meta.get('en'):
                missing.append(f'{cls.__name__}.{field.key} 缺中/英标签')
            if meta.get('group') not in i18n.GROUPS:
                missing.append(f'{cls.__name__}.{field.key} 分组 {meta.get("group")!r} 未定义')
    assert not missing, '\n'.join(missing)


def test_module_names_cover_all_modules():
    class_maps, _selected = build_module_maps({})
    names = {name for stage_map in class_maps.values() for name in stage_map}
    assert names <= set(i18n.MODULE_NAMES), f'缺模块显示名: {names - set(i18n.MODULE_NAMES)}'


def test_hidden_fields_are_the_two_runtime_switches():
    assert i18n.HIDDEN_FIELDS == {
        ('DeadEyeAutoAimingModule', 'enable_auto_aim'),
        ('DeadEyeAutoAimingModule', 'enable_auto_shoot'),
    }


def test_ui_text_keys_match_across_languages():
    assert set(i18n.UI_TEXT['zh']) == set(i18n.UI_TEXT['en'])


def test_theme_qss_has_every_token_in_both_modes():
    for mode, tokens in theme.TOKENS.items():
        rendered = theme._QSS.substitute(tokens)  # 缺令牌会抛 KeyError
        assert rendered
        for key in tokens:
            assert f'${key}' not in rendered, f'{mode}: 令牌 {key} 未被替换'


def test_theme_modes_are_system_light_dark():
    assert theme.MODES == ('system', 'light', 'dark')
    assert set(theme.TOKENS) == {'light', 'dark'}


def test_field_visibility_rules_reference_real_choice_fields():
    for (class_name, key), (depends_on, allowed) in i18n.FIELD_VISIBILITY.items():
        spec = {f.key: f for f in _class_by_name(class_name).get_config_spec()}
        assert key in spec, f'{class_name}.{key} 不在 spec 里'
        assert depends_on in spec, f'{class_name}.{depends_on} 不在 spec 里'
        assert spec[depends_on].field_type == 'choice'
        assert set(allowed) <= set(spec[depends_on].choices or [])


def test_choice_labels_are_valid_choices():
    for (class_name, key), mapping in i18n.CHOICE_LABELS.items():
        spec = {f.key: f for f in _class_by_name(class_name).get_config_spec()}
        assert spec[key].field_type == 'choice'
        assert set(mapping) <= set(spec[key].choices or [])
        for value, labels in mapping.items():
            assert labels.get('zh') and labels.get('en'), f'{class_name}.{key}={value} 缺中/英标签'
