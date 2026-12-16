"""The offline loader against mocks; the drift check reads the pinned upstream source."""
import ast
import os
from pathlib import Path
from types import SimpleNamespace, ModuleType
import unittest
from unittest.mock import Mock, patch

from qwen_contract import LOADER_IDENTITY
from qwen_model import make_model_class, setup_model
from qwen_sampling import QwenToolkitPreview

ROOT = Path(os.environ.get('AI_TOOLKIT_ROOT', '/tmp/lab-ai-toolkit-upstream'))
UPSTREAM = 'extensions_built_in/diffusion_models/qwen_image_2/qwen_image_2.py'


def assigned(function):
    return {target.attr for node in ast.walk(function) if isinstance(node, ast.Assign)
            for target in node.targets if isinstance(target, ast.Attribute)
            and isinstance(target.value, ast.Name) and target.value.id == 'self'}


class ModelTests(unittest.TestCase):
    def setUp(self):
        class Native:
            arch = 'qwen_image_2'
            is_turbo = False
            def print_and_status_update(self, text):
                pass
            def component_load_kwargs(self, role):
                return {'role': role}
            @staticmethod
            def get_train_scheduler():
                return SimpleNamespace(kind='train scheduler')
        names = ('QwenImage21Transformer2DModel', 'QwenImage21TextEncoder', 'AutoencoderKLQwenImage21',
                 'QwenImage21PromptEncoder', 'QwenImage21Pipeline', 'flush')
        self.qwen = SimpleNamespace(QwenImage2Model=Native, **{name: Mock() for name in names})
        self.cls = make_model_class(self.qwen, Path('/models/qwen2-training'))
        self.model = self.cls()
        self.model.torch_dtype = 'bf16'
        self.model.model_config = SimpleNamespace(
            name_or_path='/models/dit.safetensors', assistant_lora_path=None,
            model_kwargs={'text_encoder_path': '/models/te.safetensors', 'vae_path': '/models/vae.safetensors'})

    def test_every_component_comes_from_its_pinned_file_and_the_local_bundle(self):
        self.model.load_model()
        q, local = self.qwen, '/models/qwen2-training'
        q.QwenImage21Transformer2DModel.load.assert_called_once_with(
            '/models/dit.safetensors', config_path=local, role='transformer')
        q.QwenImage21TextEncoder.load_processor.assert_called_once_with(local, local_files_only=True)
        q.QwenImage21TextEncoder.load_model.assert_called_once_with(
            '/models/te.safetensors', dtype='bf16', config_path=local, subfolder='text_encoder')
        encoder = q.QwenImage21TextEncoder.load_model.return_value
        encoder.patch_vision_patch_embed.assert_called_once_with()
        encoder.aitk_post_load.assert_called_once_with(role='te')
        encoder.requires_grad_.assert_called_once_with(False)
        q.AutoencoderKLQwenImage21.load.assert_called_once_with(
            '/models/vae.safetensors', config_path=local, role='vae')
        processor = q.QwenImage21TextEncoder.load_processor.return_value
        self.assertEqual(([encoder], [processor.tokenizer]), (self.model.text_encoder, self.model.tokenizer))
        q.QwenImage21PromptEncoder.assert_called_once_with(encoder, processor)

    def test_previews_step_one_scheduler_the_toolkit_hook_can_wrap(self):
        self.model.load_model()
        scheduler = self.model.get_sample_scheduler()
        self.assertIs(self.model.pipeline.scheduler, scheduler)
        self.assertIs(scheduler, self.model.get_sample_scheduler())
        self.assertIsNot(self.model.noise_scheduler, scheduler)

    def test_turbo_and_assistant_adapters_are_refused(self):
        for change in ({'is_turbo': True}, {'model_config': SimpleNamespace(assistant_lora_path='x', model_kwargs={})}):
            model = self.cls()
            model.__dict__.update(change)
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, 'base'):
                model.load_model()

    def test_preview_prompts_are_not_truncated_so_need_no_token_check(self):
        sd = Mock(spec=[])
        QwenToolkitPreview(Path('/run'), 'f' * 64, {}, runtime=object()).validate_prompt(sd, 'x' * 2000)

    def test_discovery_is_restricted_to_our_subclass(self):
        resolver = SimpleNamespace(get_all_models=lambda: ['unwanted'])
        with patch('importlib.import_module', side_effect=[self.qwen, resolver]):
            setup_model({'assets': {'loader': LOADER_IDENTITY, 'bundle': '/models/qwen2-training'}})
        [model] = resolver.get_all_models()
        self.assertTrue(issubclass(model, self.qwen.QwenImage2Model))
        with self.assertRaisesRegex(ValueError, 'identity'):
            setup_model({'assets': {'loader': 'other', 'bundle': '/x'}})

    def test_override_sets_everything_upstream_load_model_sets(self):
        path = ROOT / UPSTREAM
        if not path.is_file():
            self.skipTest('pinned Toolkit source unavailable')
        upstream = next(node for node in ast.walk(ast.parse(path.read_text()))
                        if isinstance(node, ast.FunctionDef) and node.name == 'load_model')
        ours = next(node for node in ast.walk(ast.parse(Path(__file__).with_name('qwen_model.py').read_text()))
                    if isinstance(node, ast.FunctionDef) and node.name == 'load_model')
        self.assertLessEqual(assigned(upstream), assigned(ours))


if __name__ == '__main__':
    unittest.main()
