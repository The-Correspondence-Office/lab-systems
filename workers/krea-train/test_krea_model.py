"""Tests against the exact pinned methods/constants, without importing Toolkit/CUDA."""
import ast
import os
from pathlib import Path
from types import SimpleNamespace, ModuleType
import unittest
from unittest.mock import Mock, patch

from krea_model import make_model_class, setup_model
from krea_contract import LOADER_IDENTITY

ROOT = Path(os.environ.get('AI_TOOLKIT_ROOT', '/tmp/lab-ai-toolkit-upstream'))


def upstream_namespace(relative, names, namespace=None):
    path = ROOT / relative
    if not path.is_file():
        raise unittest.SkipTest('pinned Toolkit source unavailable')
    nodes = [node for node in ast.parse(path.read_text()).body
             if (isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in names)
             or (isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id in names for t in node.targets))
             or (isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.target.id in names)]
    module = ast.Module(body=[ast.ImportFrom(module='__future__', names=[ast.alias(name='annotations')], level=0), *nodes], type_ignores=[])
    ns = {} if namespace is None else namespace
    exec(compile(ast.fix_missing_locations(module), str(path), 'exec'), ns)
    return ns


def template():
    return SimpleNamespace(**upstream_namespace(
        'extensions_built_in/diffusion_models/krea2/src/text_encoder.py',
        {'PROMPT_TEMPLATE_ENCODE_PREFIX', 'PROMPT_TEMPLATE_ENCODE_SUFFIX',
         'PROMPT_TEMPLATE_ENCODE_START_IDX', 'SELECT_LAYERS'}))


class ModelTests(unittest.TestCase):
    def setUp(self):
        class Native:
            arch = 'krea2'
            def _load_transformer(self):
                return 'untouched native quantized transformer loader'
        self.krea = SimpleNamespace(Krea2Model=Native, AutoTokenizer=Mock(), Qwen2TokenizerFast=Mock(),
            Qwen3VLTextEncoder=Mock(), QwenImageVAE=Mock(), load_file=Mock(), flush=Mock())
        self.convert = Mock(return_value={'converted': 'state'})
        self.cls = make_model_class(self.krea, Path('/models/krea2-training'), self.convert)
        self.model = self.cls()
        self.model.max_text_length = 512
        self.model.torch_dtype = self.model.vae_torch_dtype = 'bf16'
        self.model.model_config = SimpleNamespace(model_kwargs={'text_encoder_path': '/models/te.safetensors',
                                                                'vae_path': '/models/vae.safetensors'})

    def test_only_auxiliary_loaders_are_overridden(self):
        self.assertEqual('krea2', self.cls.arch)
        self.assertEqual('untouched native quantized transformer loader', self.model._load_transformer())
        self.assertNotIn('_load_transformer', self.cls.__dict__)
        self.assertNotIn('get_prompt_embeds', self.cls.__dict__)
        self.assertNotIn('get_generation_pipeline', self.cls.__dict__)

    def test_both_tokenizers_local_config_path_subfolder_and_frozen_vision_removal(self):
        result = self.model._load_text_encoder()
        local = '/models/krea2-training/qwen3vl'
        for loader in (self.krea.AutoTokenizer, self.krea.Qwen2TokenizerFast):
            loader.from_pretrained.assert_called_once_with(local, max_length=512, local_files_only=True)
        self.krea.Qwen3VLTextEncoder.load_model.assert_called_once_with('/models/te.safetensors',
            dtype='bf16', config_path=local, subfolder='', use_comfy_weights=False, local_files_only=True)
        encoder = self.krea.Qwen3VLTextEncoder.load_model.return_value
        encoder.drop_vision_tower.assert_called_once_with()
        encoder.eval.assert_called_once_with()
        encoder.requires_grad_.assert_called_once_with(False)
        self.assertIsNone(result[2])

    def test_vae_conversion_local_config_strict_assignment_and_mismatch_is_fatal(self):
        self.model._load_vae()
        self.krea.QwenImageVAE.load_config.assert_called_once_with(
            '/models/krea2-training/qwen-image/vae', local_files_only=True)
        self.krea.load_file.assert_called_once_with('/models/vae.safetensors')
        self.convert.assert_called_once_with(self.krea.load_file.return_value)
        vae = self.krea.QwenImageVAE.aitk_from_config.return_value
        vae.load_state_dict.assert_called_once_with({'converted': 'state'}, strict=True, assign=True)
        vae.to.assert_called_once_with(dtype='bf16')
        vae.requires_grad_.assert_called_once_with(False)
        vae.load_state_dict.side_effect = ValueError('missing key / wrong shape')
        with self.assertRaisesRegex(ValueError, 'missing key'):
            self.model._load_vae()

    def test_upstream_te_conversion_keeps_tied_lm_head_and_native_hidden_taps(self):
        ns = upstream_namespace('toolkit/models/v2/text_encoders/qwen3_vl.py', {'Qwen3VLTextEncoder'},
            {'Qwen3VLForConditionalGeneration': type('TE', (), {}), 'OstrisTransformersMixin': type('Mixin', (), {})})
        embed, layer, visual = object(), object(), object()
        result = ns['Qwen3VLTextEncoder'].convert_state_dict_on_load({
            'model.embed_tokens.weight': embed, 'model.layers.1.weight': layer, 'visual.weight': visual})
        self.assertIs(embed, result['lm_head.weight'])
        self.assertIs(embed, result['model.language_model.embed_tokens.weight'])
        self.assertIs(layer, result['model.language_model.layers.1.weight'])
        self.assertIs(visual, result['model.visual.weight'])
        self.assertEqual(34, template().PROMPT_TEMPLATE_ENCODE_START_IDX)
        self.assertEqual(tuple(range(2, 36, 3)), template().SELECT_LAYERS)

    def test_discovery_is_restricted_to_only_our_native_subclass(self):
        resolver = SimpleNamespace(get_all_models=lambda: ['unwanted discovery'])
        converter = ModuleType('diffusers.loaders.single_file_utils')
        converter.convert_wan_vae_to_diffusers = self.convert
        modules = {'diffusers': ModuleType('diffusers'), 'diffusers.loaders': ModuleType('diffusers.loaders'),
                   'diffusers.loaders.single_file_utils': converter}
        with patch.dict('sys.modules', modules), patch('importlib.import_module', side_effect=[self.krea, resolver]) as load:
            setup_model({'assets': {'loader': LOADER_IDENTITY, 'bundle': '/models/krea2-training'}})
        self.assertEqual(2, load.call_count)
        models = resolver.get_all_models()
        self.assertEqual(1, len(models))
        self.assertTrue(issubclass(models[0], self.krea.Krea2Model))
        self.assertEqual('krea2', models[0].arch)
        self.krea.load_file.assert_not_called()
