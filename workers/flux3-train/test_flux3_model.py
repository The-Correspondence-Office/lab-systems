"""Loader overrides against fakes; no Toolkit, CUDA or weights."""
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from flux3_model import make_model_class, offline_text_encoder, setup_model
from flux3_contract import LOADER_IDENTITY


class Tensor:
    def __init__(self, floating):
        self.floating = floating

    def is_floating_point(self):
        return self.floating


class FakeEncoder:
    loads = []

    @classmethod
    def convert_state_dict_on_load(cls, state_dict):
        # Upstream: the tied lm_head is copied from the embedding, whatever its dtype.
        return {**state_dict, 'lm_head.weight': state_dict['model.language_model.embed_tokens.weight']}

    @staticmethod
    def _load_state_dict_with_quantized(model, state_dict):
        FakeEncoder.loads.append(state_dict)


class TextEncoderTests(unittest.TestCase):
    def setUp(self):
        self.cls = offline_text_encoder(FakeEncoder)
        FakeEncoder.loads.clear()

    def test_float_embedding_keeps_upstream_tied_head(self):
        embed = Tensor(True)
        state = self.cls.convert_state_dict_on_load({'model.language_model.embed_tokens.weight': embed})
        self.assertIs(embed, state['lm_head.weight'])

    def test_int8_embedding_is_retied_to_the_imported_table(self):
        state = self.cls.convert_state_dict_on_load({'model.language_model.embed_tokens.weight': Tensor(False)})
        self.assertNotIn('lm_head.weight', state)
        table = Tensor(True)
        model = Mock()
        model.get_submodule.return_value.weight = table
        self.cls._load_state_dict_with_quantized(model, state)
        model.get_submodule.assert_called_once_with('model.language_model.embed_tokens')
        self.assertIs(table, FakeEncoder.loads[0]['lm_head.weight'])


class ModelTests(unittest.TestCase):
    def setUp(self):
        class Native:
            arch = 'flux3'
            def _load_transformer(self):
                return 'untouched native transformer loader'
        self.encoder = Mock()
        self.flux3 = SimpleNamespace(Flux3Model=Native, Flux3TextEncoder=FakeEncoder, flush=Mock())
        with patch('flux3_model.offline_text_encoder', return_value=self.encoder):
            self.cls = make_model_class(self.flux3, Path('/models/flux3-training'))
        self.model = self.cls()
        self.model.model_config = SimpleNamespace(te_name_or_path='/models/te.safetensors')
        self.model.component_load_kwargs = lambda role: {'dtype': 'bf16', 'qtype': 'convrot8'}

    def test_only_offline_hooks_are_overridden(self):
        self.assertEqual('flux3', self.cls.arch)
        self.assertEqual('untouched native transformer loader', self.model._load_transformer())
        self.assertEqual({'_load_package_config', '_load_text_encoder'},
                         {name for name in self.cls.__dict__ if name.startswith('_load')})
        self.assertIsNone(self.model._load_package_config())  # canonical Klein layout, no hub config

    def test_text_encoder_config_and_processor_come_from_the_bundle(self):
        processor, encoder = self.model._load_text_encoder()
        local = '/models/flux3-training/qwen3vl'
        self.encoder.load_model.assert_called_once_with(
            '/models/te.safetensors', dtype='bf16', config_path=local, subfolder='', qtype='convrot8',
            quantize_on_load=False, use_comfy_weights=False)
        self.encoder.load_processor.assert_called_once_with(local, subfolder='', local_files_only=True)
        self.assertEqual('right', processor.tokenizer.padding_side)
        encoder.drop_vision_tower.assert_called_once_with()
        encoder.requires_grad_.assert_called_once_with(False)

    def test_discovery_is_restricted_to_our_subclass(self):
        resolver = SimpleNamespace(get_all_models=lambda: ['unwanted discovery'])
        with patch('importlib.import_module', side_effect=[self.flux3, resolver]):
            setup_model({'assets': {'loader': LOADER_IDENTITY, 'bundle': '/models/flux3-training'}})
        models = resolver.get_all_models()
        self.assertEqual(1, len(models))
        self.assertTrue(issubclass(models[0], self.flux3.Flux3Model))
        with self.assertRaisesRegex(ValueError, 'identity'):
            setup_model({'assets': {'loader': 'krea2', 'bundle': '/x'}})
