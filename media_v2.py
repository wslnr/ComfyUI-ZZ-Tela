"""Composable MIE_TELA_OPTIONS for file-based renders. No extra socket types."""

import math
from types import SimpleNamespace

from comfy_api.latest import io

from .ideogram_node import TelaIdeogramImage
from .image_node import TelaImage
from .nodes import TelaRuntimeNode, plato_key_input
from .sampler_node import effective_vram_budget
from .sampler_v2 import TelaOptions, settings_schema
from .refine_request import validate_sigmas
from .upscaler import TelaImageUpscaler, TelaVideoUpscaler, settings_inputs, upscale_values
from .viggle_node import TelaViggleRemake


class MediaOptions(io.ComfyNode):
    """Share the same selectors and defaults as the original standalone nodes."""

    @classmethod
    def define_schema(cls):
        inputs = [p for p in cls.source.define_schema().inputs if p.id in cls.fields]
        return settings_schema(cls.node_id, cls.title, inputs)

    @classmethod
    def execute(cls, options=None, **settings):
        # Keep model-specific keys out of Runtime Settings. Last model selection wins.
        return io.NodeOutput({**(options or {}), "media": (cls.node_id, settings)})


class TelaIdeogramOptions(MediaOptions):
    node_id = "MieTelaIdeogramOptions"
    title = "Tela Ideogram Options"
    source = TelaIdeogramImage
    fields = {"checkpoint", "text_encoder", "vae", "snapback", "lora_stack"}


class TelaH3ImageOptions(MediaOptions):
    node_id = "MieTelaH3ImageOptions"
    title = "Tela H3 Image Options"
    source = TelaImage
    fields = {"checkpoint", "text_encoder", "video_vae", "image_vae", "lora_stack", "plato_key"}

    @classmethod
    def define_schema(cls):
        schema = super().define_schema()
        schema.inputs.append(plato_key_input())
        return schema


class TelaViggleOptions(MediaOptions):
    node_id = "MieTelaViggleOptions"
    title = "Tela Viggle Options"
    source = TelaViggleRemake
    fields = {"checkpoint", "text_encoder", "video_vae", "audio_vae", "task_type", "pins", "knots"}

    @classmethod
    def define_schema(cls):
        inputs = [p for p in cls.source.define_schema().inputs if p.id in cls.fields - {"pins", "knots"}]
        # The pin rows serialize to the original API field. Old custom schedules
        # remain readable, while new workflows can omit both strings entirely.
        return settings_schema(cls.node_id, cls.title, [
            *inputs,
            io.String.Input("pins", optional=True, default=""),
            io.String.Input("knots", optional=True, default="", advanced=True, display_name="Legacy Knots"),
        ], extra_inputs=[
            io.Sigmas.Input("sigmas", optional=True, tooltip="Overrides the default schedule for Swap or Edit."),
        ])

    @classmethod
    def execute(cls, options=None, sigmas=None, **settings):
        if sigmas is not None:
            settings["knots"] = ",".join(format(x, ".9g") for x in validate_sigmas(sigmas).tolist())
        settings.setdefault("knots", "")
        settings.setdefault("pins", "")
        return super().execute(options, **settings)


class TelaUpscalerOptions(MediaOptions):
    node_id = "MieTelaUpscalerOptions"
    title = "Tela Upscaler Options"
    source = TelaImageUpscaler
    fields = {"upscaler", "decoder", "scale", "quant", "seed", "family"}

    @classmethod
    def define_schema(cls):
        schema = super().define_schema()
        schema.is_deprecated = True
        return schema


class TelaUpscalerOptionsV2(TelaUpscalerOptions):
    node_id = "MieTelaUpscalerOptionsV2"

    @classmethod
    def define_schema(cls):
        return settings_schema(cls.node_id, cls.title, settings_inputs(numeric=True))

    @classmethod
    def execute(cls, options=None, **settings):
        # Both versions produce the same media tag understood by existing render nodes.
        return TelaUpscalerOptions.execute(options, **upscale_values(settings))


class MediaRender(TelaRuntimeNode):
    @classmethod
    def define_schema(cls):
        base = cls.source.define_schema()
        inputs = [p for p in base.inputs if p.id not in cls.config.fields and p.id != "vram_budget"]
        return io.Schema(
            node_id=base.node_id + "V2", display_name=cls.title + " V2 🐑", category=base.category,
            description=base.description, not_idempotent=base.not_idempotent,
            inputs=[TelaOptions.Input("options", tooltip=f"Connect {cls.config.title}. "
                                      "Chain Tela Runtime Settings for VRAM, RAM or GPU limits."), *inputs],
            outputs=base.outputs,
        )

    @classmethod
    def execute(cls, options, **inputs):
        settings = dict(options)
        kind, model = settings.pop("media", (None, None))
        if kind != cls.config.node_id:
            raise ValueError(f"Connect {cls.config.title} to {cls.title} V2. "
                             "You can chain Tela Runtime Settings before or after it.")
        if not model.keys() <= cls.config.fields:
            raise ValueError(f"Invalid fields in {cls.config.title}.")
        default = "8gb" if cls.source is TelaImage else "auto"
        budget = effective_vram_budget(settings.pop("vram_budget", default), settings.pop("custom_vram_budget", ""))
        return cls.source.execute(**model, **inputs, vram_budget=budget, runtime_options=settings)


class TelaIdeogramImageV2(MediaRender):
    title = "Tela Ideogram Image"
    source = TelaIdeogramImage
    config = TelaIdeogramOptions


class TelaIdeogramCanvasV2(TelaIdeogramImageV2):
    title = "Tela Ideogram Canvas"

    @classmethod
    def define_schema(cls):
        from .cli_media import pictures_input
        return io.Schema(
            node_id="MieTelaIdeogramCanvasV2", display_name=cls.title + " V2 🐑", category="Mie/Tela",
            description="Use the canvas size for Ideogram 4.6 img2img. Connect a mask for local edits.",
            inputs=[
                TelaOptions.Input("options", tooltip="Connect Tela Ideogram Options."),
                io.Image.Input("canvas"),
                io.Mask.Input("mask", optional=True, tooltip="White edits, black preserves. Omit for img2img."),
                io.String.Input("prompt", multiline=True),
                io.Float.Input("denoise", default=0.7, min=0.01, max=1.0, step=0.01),
                io.Int.Input("steps", default=0, min=0, max=1000, display_name="Steps (0 = Default)"),
                io.Int.Input("seed", default=42, min=0, max=0xFFFFFFFFFFFFFFFF, control_after_generate=True),
                io.Combo.Input("diff_diffusion", options=["auto", "on", "off"]),
                io.Boolean.Input("facefix", default=False, tooltip="Use Tela's masked face crop and blend."),
                io.Boolean.Input("invert", default=False, display_name="Invert Mask"),
                io.Int.Input("grow", default=0, min=0, max=4096, display_name="Grow Mask (px)"),
                io.Int.Input("feather", default=0, min=0, max=4096, display_name="Feather Mask (px)"),
                pictures_input(),
            ], outputs=[io.Image.Output("image")],
        )

    @classmethod
    def execute(cls, options, canvas, **inputs):
        return super().execute(options, canvas=canvas, size_mode="canvas", width=0, height=0, **inputs)


class TelaH3ImageV2(MediaRender):
    title = "Tela H3 Image"
    source = TelaImage
    config = TelaH3ImageOptions

    @classmethod
    def define_schema(cls):
        from .h3_canvas import CanvasInput
        schema = super().define_schema()
        sampler = io.Combo.Input("sampler", default="euler", options=[
            "euler", "lcm", "piflow", "res_2s", "euler_ancestral", "res_multistep",
            "dpmpp_2m", "dpmpp_2m_sde", "er_sde", "dpmpp_3m_sde",
        ])
        schema.inputs = [sampler if p.id == "sampler" else p for p in schema.inputs]
        schema.inputs.append(CanvasInput.Input("canvas", optional=True))
        return schema


class TelaImageUpscalerV2(MediaRender):
    title = "Tela Image Upscaler"
    source = TelaImageUpscaler
    config = TelaUpscalerOptions


class TelaVideoUpscalerV2(MediaRender):
    title = "Tela Video Upscaler"
    source = TelaVideoUpscaler
    config = TelaUpscalerOptions


class TelaViggleRemakeV2(MediaRender):
    title = "Tela Viggle Remake"
    source = TelaViggleRemake
    config = TelaViggleOptions

class _ImageSequenceVideo:
    """Video-compatible adapter for an IMAGE batch and its declared frame rate."""

    def __init__(self, images, fps):
        self._components = SimpleNamespace(images=images, frame_rate=fps, audio=None)

    def get_components(self):
        return self._components

    def get_dimensions(self):
        return int(self._components.images.shape[2]), int(self._components.images.shape[1])


class TelaViggleRemakeV2ZZ(MediaRender):
    title = "Tela Viggle Remake V2 zz"
    source = TelaViggleRemake
    config = TelaViggleOptions

    @classmethod
    def define_schema(cls):
        base = cls.source.define_schema()
        inputs = [p for p in base.inputs
                  if p.id not in cls.config.fields and p.id not in ("video", "frames", "vram_budget")]
        return io.Schema(
            node_id="MieTelaViggleRemakeV2ZZ",
            display_name="Tela Viggle Remake V2 zz",
            category=base.category,
            description=("Viggle Remake from an IMAGE frame batch. The input frame count is trimmed "
                         "to the nearest valid 17k+5 length. Current Tela H3 Runtime requires 24 FPS. "
                         "The rendered video is decoded and returned as an IMAGE batch."),
            not_idempotent=base.not_idempotent,
            inputs=[
                TelaOptions.Input("options", tooltip=f"Connect {cls.config.title}."),
                io.Image.Input("guide_frames", tooltip="IMAGE batch [F,H,W,C]. Trailing frames are trimmed to a valid 17k+5 length."),
                io.Float.Input("fps", default=24.0, min=1.0, max=120.0, step=0.1,
                               tooltip="Source frame rate. Current Tela H3 Runtime accepts 24 FPS only."),
                *inputs,
            ],
            outputs=[io.Image.Output("images"), io.Float.Output("fps")],
        )

    @classmethod
    def execute(cls, options, guide_frames, fps=24.0, **inputs):
        if guide_frames is None or not hasattr(guide_frames, "shape") or len(guide_frames.shape) != 4:
            raise ValueError("guide_frames must be a ComfyUI IMAGE batch with shape [F, H, W, C].")
        frame_count, height, width, channels = map(int, guide_frames.shape)
        if frame_count < 5 or height < 1 or width < 1 or channels not in (3, 4):
            raise ValueError("guide_frames must contain at least 5 RGB/RGBA frames with non-empty dimensions.")
        try:
            fps = float(fps)
        except (TypeError, ValueError):
            raise ValueError("FPS must be a positive number.") from None
        if not math.isfinite(fps) or fps <= 0:
            raise ValueError("FPS must be a positive finite number.")
        if not math.isclose(fps, 24.0, rel_tol=0.0, abs_tol=1e-6):
            raise ValueError("The current Tela H3 Runtime requires 24 FPS. Non-24 FPS input is not supported yet.")

        valid_frames = 17 * ((frame_count - 5) // 17) + 5
        guide_frames = guide_frames[:valid_frames]
        settings = dict(options or {})
        kind, model = settings.pop("media", (None, None))
        if kind != cls.config.node_id or not isinstance(model, dict):
            raise ValueError(f"Connect {cls.config.title} to {cls.title}.")
        if not model.keys() <= cls.config.fields:
            raise ValueError(f"Invalid fields in {cls.config.title}.")

        if model.get("pins"):
            pins = model["pins"].lower().replace(",", " ").split()
            pictures = inputs.get("reference_images") or {}
            count = sum(len(batch) for batch in pictures.values() if batch is not None)
            if len(pins) > count:
                raise ValueError(f"Picture {count + 1} has no reference image. Reduce Picture Count to {count} "
                                 "or connect more images.")
            for index, pin in enumerate(pins):
                if pin in ("none", "off", "-", "x"):
                    continue
                if not (pin.isascii() and pin.isdecimal()) or int(pin) >= valid_frames:
                    raise ValueError(f"Choose a valid zero-based frame for picture {index + 1}; "
                                     f"the effective guide length is {valid_frames} frames.")

        default = "auto"
        budget = effective_vram_budget(settings.pop("vram_budget", default),
                                       settings.pop("custom_vram_budget", ""))
        inputs["video"] = _ImageSequenceVideo(guide_frames, fps)
        inputs["frames"] = valid_frames
        return cls.source.execute(**model, **inputs, vram_budget=budget,
                                  runtime_options=settings, return_frames=True)


class TelaViggleRemakeV2ZZ(MediaRender):
    title = "Tela Viggle Remake V2 zz"
    source = TelaViggleRemake
    config = TelaViggleOptions

    @classmethod
    def define_schema(cls):
        base = cls.source.define_schema()
        inputs = [p for p in base.inputs
                  if p.id not in cls.config.fields and p.id not in ("video", "frames", "vram_budget")]
        return io.Schema(
            node_id="MieTelaViggleRemakeV2ZZ",
            display_name="Tela Viggle Remake V2 zz",
            category=base.category,
            description=("Viggle Remake from an IMAGE frame batch. The frame count is automatically "
                         "trimmed down to the nearest valid 17k+5 length. Current Tela H3 Runtime requires 24 FPS."),
            not_idempotent=base.not_idempotent,
            inputs=[
                TelaOptions.Input("options", tooltip=f"Connect {cls.config.title}."),
                io.Image.Input("guide_frames", tooltip="IMAGE batch [F,H,W,C]. Trailing frames are trimmed to a valid 17k+5 length."),
                io.Float.Input("fps", default=24.0, min=1.0, max=120.0, step=0.1,
                               tooltip="Source frame rate. Current Tela H3 Runtime accepts 24 FPS only."),
                *inputs,
            ],
            outputs=base.outputs,
        )

    @classmethod
    def execute(cls, options, guide_frames, fps=24.0, **inputs):
        if guide_frames is None or not hasattr(guide_frames, "shape") or len(guide_frames.shape) != 4:
            raise ValueError("guide_frames must be a ComfyUI IMAGE batch with shape [F, H, W, C].")
        frame_count, height, width, channels = map(int, guide_frames.shape)
        if frame_count < 5 or height < 1 or width < 1 or channels not in (3, 4):
            raise ValueError("guide_frames must contain at least 5 RGB/RGBA frames with non-empty dimensions.")
        try:
            fps = float(fps)
        except (TypeError, ValueError):
            raise ValueError("FPS must be a positive number.") from None
        if not math.isfinite(fps) or fps <= 0:
            raise ValueError("FPS must be a positive finite number.")
        if not math.isclose(fps, 24.0, rel_tol=0.0, abs_tol=1e-6):
            raise ValueError("The current Tela H3 Runtime requires 24 FPS. Non-24 FPS input is not supported yet.")

        valid_frames = 17 * ((frame_count - 5) // 17) + 5
        guide_frames = guide_frames[:valid_frames]
        kind, model = options.get("media", (None, None))
        if kind == cls.config.node_id and model.get("pins"):
            pins = model["pins"].lower().replace(",", " ").split()
            pictures = inputs.get("reference_images") or {}
            count = sum(len(batch) for batch in pictures.values() if batch is not None)
            if len(pins) > count:
                raise ValueError(f"Picture {count + 1} has no reference image. Reduce Picture Count to {count} "
                                 "or connect more images.")
            for index, pin in enumerate(pins):
                if pin in ("none", "off", "-", "x"):
                    continue
                if not (pin.isascii() and pin.isdecimal()) or int(pin) >= valid_frames:
                    raise ValueError(f"Choose a valid zero-based frame for picture {index + 1}; "
                                     f"the effective guide length is {valid_frames} frames.")

        inputs["video"] = _ImageSequenceVideo(guide_frames, fps)
        inputs["frames"] = valid_frames
        return super().execute(options, **inputs)

    @classmethod
    def execute(cls, options, **inputs):
        kind, model = options.get("media", (None, None))
        if kind == cls.config.node_id and model.get("pins"):
            pins = model["pins"].lower().replace(",", " ").split()
            pictures = inputs.get("reference_images") or {}
            count = sum(len(batch) for batch in pictures.values() if batch is not None)
            frames = inputs.get("frames", 0)
            if len(pins) > count:
                raise ValueError(f"Picture {count + 1} has no reference image. Reduce Picture Count to {count} "
                                 "or connect more images.")
            for index, pin in enumerate(pins):
                if pin in ("none", "off", "-", "x"):
                    continue
                if not (pin.isascii() and pin.isdecimal()) or (frames and int(pin) >= frames):
                    raise ValueError(f"Choose a valid zero-based frame for picture {index + 1}.")
        return super().execute(options, **inputs)
