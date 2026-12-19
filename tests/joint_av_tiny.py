"""Small random official components for local joint video/audio API checks."""

import torch
from PIL import Image


def tiny_transformer(video_channels=4, audio_channels=2):
    from diffusers import MiniMaxH3Transformer3DModel

    return MiniMaxH3Transformer3DModel(
        num_attention_heads=2, attention_head_dim=16, hidden_size=24, num_layers=2,
        num_refiner_layers=2, ffn_dim=32, in_channels=video_channels, audio_in_channels=audio_channels,
        patch_size=(1, 2, 2), text_dim=8, freq_dim=8, time_embed_hidden_dim=24,
        time_embed_dim=16, rope_freq_dim=2,
    ).eval()


def _conditioner():
    from transformers import (
        Qwen2TokenizerFast,
        Qwen2VLImageProcessor,
        Qwen3VLConfig,
        Qwen3VLForConditionalGeneration,
        Qwen3VLProcessor,
        Qwen3VLVideoProcessor,
    )

    # Both families read hidden_states[50] before final normalization.
    encoder = Qwen3VLForConditionalGeneration(Qwen3VLConfig(
        text_config={'vocab_size': 16, 'hidden_size': 8, 'intermediate_size': 16,
                     'num_hidden_layers': 51, 'num_attention_heads': 1, 'num_key_value_heads': 1,
                     'head_dim': 8, 'use_cache': False,
                     'rope_parameters': {'rope_type': 'default', 'mrope_section': [1, 1, 2]}},
        vision_config={'depth': 1, 'hidden_size': 8, 'intermediate_size': 16,
                       'num_heads': 1, 'out_hidden_size': 8, 'patch_size': 2,
                       'spatial_merge_size': 1, 'temporal_patch_size': 1},
        image_token_id=12, video_token_id=13, vision_start_token_id=14, vision_end_token_id=15,
    )).eval()
    tokenizer = Qwen2TokenizerFast(vocab={
        '<|endoftext|>': 0, 'b': 1, 'o': 2, 'a': 3, 't': 4, 'd': 5, 'r': 6, 'u': 7,
        'm': 8, 'e': 9, 's': 10, 'n': 11, '<|image_pad|>': 12, '<|video_pad|>': 13,
        '<|vision_start|>': 14, '<|vision_end|>': 15,
    }, merges=[])
    processor = Qwen3VLProcessor(
        image_processor=Qwen2VLImageProcessor(size={'shortest_edge': 256, 'longest_edge': 256},
                                            patch_size=2, temporal_patch_size=1, merge_size=1),
        tokenizer=tokenizer, video_processor=Qwen3VLVideoProcessor(),
    )
    return {'text_encoder': encoder, 'tokenizer': tokenizer, 'processor': processor}


def tiny_pipeline(pika, workflow, *, native_geometry=False):
    from diffusers import (
        AutoencoderKLMiniMaxH3,
        AutoencoderKLMiniMaxH3Audio,
        ComponentsManager,
        MiniMaxH3Blocks,
        MiniMaxH3Scheduler,
        PikaH3FlexBlocks,
    )
    from diffusers.video_processor import VideoProcessor

    blocks = PikaH3FlexBlocks() if pika else MiniMaxH3Blocks()
    pipeline = blocks.get_workflow(workflow).init_pipeline(
        components_manager=ComponentsManager(), collection='fixture-owner')
    partition = 'transformer_ref' if workflow == 'ref2va' else 'transformer'
    # The standalone denoise stage reads the official defaults without the VAEs.
    # Match the trained latent geometry when testing split stages and muxing.
    video_channels, audio_channels = (24, 32) if native_geometry else (4, 2)
    transformer = tiny_transformer(video_channels, audio_channels)
    vae = AutoencoderKLMiniMaxH3(
        latent_channels=video_channels, block_out_channels=(8, 8, 8, 8), layers_per_block=1,
        spatial_downsample_factors=(2, 2, 2, 2), temporal_downsample_factors=(1, 2, 2, 1),
        norm_num_groups=8, decoder_num_layers=2, decoder_num_attention_heads=2,
        decoder_attention_head_dim=8, decoder_num_register_tokens=2, decoder_ffn_mult=2,
        clip_length=17, token_drop=3, latents_mean=(0.,) * video_channels, latents_std=(1.,) * video_channels,
    ).eval()
    # Export tests use the native 800-sample hop. API-only tests use a short
    # waveform to check channel packing and PEFT changes with less CPU work.
    audio_config = {'encoder_dim': 2, 'latent_dim': 32, 'decoder_dim': 128} if native_geometry else {
        'encoder_dim': 4, 'encoder_rates': (2,), 'latent_dim': 8, 'decoder_dim': 8,
        'decoder_rates': (2,), 'decoder_kernel_sizes': (4,),
    }
    audio_vae = AutoencoderKLMiniMaxH3Audio(
        **audio_config, latent_channels=audio_channels, num_attention_heads=1,
        latents_mean=(0.,) * audio_channels, latents_std=(1.,) * audio_channels,
        resblock_kernel_sizes=(3,), resblock_dilation_sizes=((1, 3, 5),),
    ).eval()
    pipeline.update_components(
        **{partition: transformer}, vae=vae, audio_vae=audio_vae, video_processor=VideoProcessor(vae_scale_factor=16),
        scheduler=MiniMaxH3Scheduler(shift=12., stochastic_sampling=pika, shift_provided_sigmas=True),
        audio_scheduler=MiniMaxH3Scheduler(shift=3., stochastic_sampling=pika, shift_provided_sigmas=True),
        **_conditioner(),
    )
    return pipeline


def install_tiny_pika_adapter(cache, workflow, monkeypatch):
    import hashlib
    from dataclasses import replace

    from peft import LoraConfig, get_peft_model_state_dict
    from safetensors.torch import save_file

    from modiff import joint_av_model_adapters as adapters

    trained = tiny_transformer()
    trained.add_adapter(LoraConfig(r=128, lora_alpha=128, target_modules=['to_q']),
                        adapter_name=adapters.ADAPTER_NAME)
    contract = adapters.required_joint_av_adapter(
        adapters.PIKA_PIPELINE, adapters.PIKA_REPOSITORY, adapters.PIKA_REVISION, workflow)
    snapshot = cache / ('models--' + adapters.PIKA_REPOSITORY.replace('/', '--')) / 'snapshots' / adapters.PIKA_REVISION
    artifact = snapshot / contract.weight_name
    artifact.parent.mkdir(parents=True)
    # The pinned Pika header uses PEFT's .default. infix without a component
    # prefix. The official H3 loader recognizes this exact published layout.
    state = get_peft_model_state_dict(trained, adapter_name=adapters.ADAPTER_NAME)
    # PEFT initializes B to zero. A nonzero fixture must change the actual generated outputs.
    state = {name: torch.randn_like(value) * 0.1 if '.lora_B.' in name else value for name, value in state.items()}
    state = {name.replace('.lora_A.weight', '.lora_A.default.weight')
                 .replace('.lora_B.weight', '.lora_B.default.weight'): value for name, value in state.items()}
    save_file(state, str(artifact))
    fixture = replace(contract, sha256=hashlib.sha256(artifact.read_bytes()).hexdigest(),
                      byte_size=artifact.stat().st_size)
    monkeypatch.setattr(adapters, '_REFERENCE_ADAPTER' if workflow == 'ref2va' else '_FRAME_ADAPTER', fixture)
    return fixture


def generate(pipeline, pika, workflow):
    args = {
        'prompt': 'boat', 'height': 32, 'width': 32, 'num_frames': 124,
        'generator': torch.Generator('cpu').manual_seed(11), 'output_type': 'pt',
    }
    if not pika:
        args['num_inference_steps'] = 3
    if workflow != 't2va':
        image = Image.new('RGB', (32, 32), (20, 96, 46))
        if workflow == 'fl2va':
            args['image'] = image
        else:
            from diffusers.modular_pipelines.minimax_h3 import MiniMaxH3ImageReference
            from diffusers.modular_pipelines.pika_h3_flex import PikaH3FlexImageReference

            reference = PikaH3FlexImageReference if pika else MiniMaxH3ImageReference
            args['references'] = [reference(image=image)]
    return pipeline(**args)
