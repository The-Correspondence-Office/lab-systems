"""Local loader tests against fakes, without importing Toolkit/CUDA."""
from pathlib import Path
from types import SimpleNamespace, ModuleType
import unittest
from unittest.mock import Mock, patch

from zimage_model import make_loaders, rebind_quantized, setup_model
from zimage_contract import LOADER_IDENTITY

BUNDLE = Path('/models/zimage-training')


class ModelTests(unittest.TestCase):
    def setUp(self):
        self.calls = []
        test = self
        class TE:
            @classmethod
            def load(cls, name_or_path, **kwargs):
                test.calls.append((name_or_path, kwargs))
                return cls.convert_state_dict_on_load({'model.embed_tokens.weight': 'embed'})
        self.vae = Mock()
        class VAE:
            load_config = Mock(return_value={'down_block_types': []})
            aitk_from_config = Mock(return_value=self.vae)
        self.network = SimpleNamespace(unet_loras=[])
        network = self.network
        class ZImageModel:
            def load_model(self):
                self.assistant_lora = network
        self.zimage = SimpleNamespace(Qwen3TextEncoder=TE, KLVAE=VAE, ZImageModel=ZImageModel)
        self.load_file = Mock(return_value={'encoder.conv_in.weight': 'w'})
        self.convert = Mock(return_value={'converted': 'state'})
        self.te, self.vae_cls = make_loaders(self.zimage, BUNDLE, '/models/te.safetensors',
                                             '/models/ae.safetensors', self.load_file, self.convert)

    def test_text_encoder_loads_comfy_file_with_local_config_and_tied_head(self):
        state = self.te.load(str(BUNDLE), qtype=None, dtype='bf16')
        self.assertEqual([('/models/te.safetensors', {'config_path': str(BUNDLE), 'subfolder': 'text_encoder',
                                                       'qtype': None, 'dtype': 'bf16'})], self.calls)
        self.assertEqual('embed', state['lm_head.weight'])
        with self.assertRaisesRegex(ValueError, 'unexpected'):
            self.te.load('Tongyi-MAI/Z-Image-Turbo')

    def test_vae_converts_flux_keys_into_local_config_strictly(self):
        self.assertIs(self.vae, self.vae_cls.load_model(str(BUNDLE), dtype='bf16'))
        self.vae_cls.load_config.assert_called_once_with(str(BUNDLE / 'vae'), local_files_only=True)
        self.load_file.assert_called_once_with('/models/ae.safetensors')
        self.convert.assert_called_once_with(self.load_file.return_value, {'down_block_types': []})
        self.vae.load_state_dict.assert_called_once_with({'converted': 'state'}, strict=True, assign=True)
        self.vae.to.assert_called_once_with(dtype='bf16')
        self.vae.requires_grad_.assert_called_once_with(False)
        with self.assertRaisesRegex(ValueError, 'unexpected'):
            self.vae_cls.load_model('Tongyi-MAI/Z-Image-Turbo')

    def test_setup_swaps_only_auxiliary_loaders_and_restricts_discovery(self):
        resolver = SimpleNamespace(get_all_models=lambda: ['unwanted discovery'])
        modules = {name: ModuleType(name) for name in ('diffusers', 'diffusers.loaders',
                   'diffusers.loaders.single_file_utils', 'safetensors', 'safetensors.torch')}
        modules['diffusers.loaders.single_file_utils'].convert_ldm_vae_checkpoint = self.convert
        modules['safetensors.torch'].load_file = self.load_file
        native = self.zimage.ZImageModel
        assets = {'loader': LOADER_IDENTITY, 'bundle': str(BUNDLE), 'text_encoder': '/te', 'vae': '/vae'}
        with patch.dict('sys.modules', modules), patch('importlib.import_module', side_effect=[self.zimage, resolver]):
            setup_model({'assets': assets})
        self.assertEqual([native], resolver.get_all_models())
        self.assertTrue(issubclass(self.zimage.KLVAE, self.vae_cls.__mro__[1]))
        self.zimage.Qwen3TextEncoder.load(str(BUNDLE))
        self.assertEqual('/te', self.calls[-1][0])
        self.load_file.assert_not_called()
        native().load_model()  # the wrapped loader rebinds the assistant adapter
        with self.assertRaisesRegex(ValueError, 'identity'):
            setup_model({'assets': {**assets, 'loader': 'krea2-native-comfy-convrot-v1'}})


class RebindTests(unittest.TestCase):
    def test_assistant_layers_use_the_quantized_forward_after_conversion(self):
        class Linear:
            def forward(self, x):
                return 'dequantize'
        class Quantized(Linear):
            def forward(self, x):
                return f'int8 {x}'
        layer = Linear()
        lora = SimpleNamespace(org_module=[layer], org_forward=layer.forward)  # captured by apply_to
        layer.__class__ = Quantized  # convert_linear_to_ostris swaps the class in place
        rebind_quantized(SimpleNamespace(unet_loras=[lora]))
        self.assertEqual('int8 x', lora.org_forward('x'))
